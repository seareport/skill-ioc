from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import xarray as xr
from holoviews.util.transform import lon_lat_to_easting_northing

from ._constants import DEFAULT_SURGE_MODEL
from ._constants import MAX_ELEVATION_DIR
from ._constants import STORM_TRACKS_ARCHIVE
from ._storm_tracks import _track_data
from ._storm_tracks import distance_degrees
from ._storm_tracks import load_storm_spans
from ._storm_tracks import station_distance_threshold


def max_elevation_file(
    storm: pd.Series, model: str, directory: pathlib.Path = MAX_ELEVATION_DIR,
) -> pathlib.Path | None:
    summary = directory / "summary.csv"
    if summary.exists():
        rows = pd.read_csv(summary, dtype={"storm_sid": str, "model_version": str})
        if {"file", "storm_sid", "model_version"}.issubset(rows.columns):
            matches = rows[rows.storm_sid.eq(str(storm["sid"])) & rows.model_version.eq(model)]
            for filename in matches.file:
                path = directory / filename
                if path.exists():
                    return path
    # storm["name"], not storm.name: on a Series .name is the index label
    candidates = [
        directory / f"{storm['name']}_{model}.nc",
        directory / f"{storm['sid']}_{model}.nc",
        directory / f"{storm['start']:%Y%m%d}_{storm['sid']}_{storm['name']}.nc",
    ]
    return next((path for path in candidates if path.exists()), None)


def load_surge_events(ds: xr.Dataset, model: str = DEFAULT_SURGE_MODEL) -> pd.DataFrame:
    variables = {
        "extreme_observed": "observed",
        "extreme_model": "model",
        "extreme_time_observed": "time",
        "extreme_error": "error",
        "extreme_abs_error": "abs_error",
    }
    missing = sorted(set(variables).difference(ds.data_vars))
    if missing:
        raise ValueError("stats store has no surge extremes; rerun skill-ioc assess")
    if model not in ds.source.values:
        raise ValueError(f"model {model!r} is not present in the stats store")
    events = ds[list(variables)].sel(source=model).to_dataframe().reset_index()
    events = events.dropna(subset=["extreme_observed", "extreme_model", "extreme_time_observed"]).copy()
    if events.empty:
        raise ValueError(f"stats store has no surge extremes for {model!r}; rerun skill-ioc assess")
    events = events.rename(columns=variables)
    events["ioc_code"] = events["station"].str.split("_").str[0]
    x, y = lon_lat_to_easting_northing(events.lon.to_numpy(), events.lat.to_numpy())
    events["x"], events["y"] = x, y
    if "value" in ds and "tide" in ds.wl_type.values and "tidal_range" in ds.metric.values:
        tidal_range = ds["value"].sel(wl_type="tide", source=model, metric="tidal_range").to_series()
        events["tidal_range"] = events["station"].map(tidal_range)
    else:
        events["tidal_range"] = np.nan
    columns = [
        "station", "ioc_code", "location", "country", "lon", "lat", "x", "y", "time",
        "observed", "model", "error", "abs_error", "tidal_range",
    ]
    return events[columns].reset_index(drop=True)


def available_surge_models(ds: xr.Dataset) -> list[str]:
    if "extreme_observed" not in ds.data_vars:
        return []
    has = ds["extreme_observed"].notnull().any(["station", "surge_event"]).to_series()
    return [str(s) for s in has.index if has[s] and s != "obs"]


def storm_label(storm: pd.Series | object) -> str:
    if isinstance(storm, pd.Series):
        name, provider, start = storm[["name", "provider", "start"]]
    else:
        name, provider, start = storm.name, storm.provider, storm.start
    source = "cds" if provider == "CDS" else "ibtracs"
    return f"{name} - {source} - {start:%Y-%m-%d}"


def threshold_message(n_storms: int, threshold: float) -> str:
    return f"*{n_storms} storms with an observed surge peak ≥ {threshold:.2f} m*"


class StormCatalogue:
    def __init__(
        self,
        ds: xr.Dataset,
        model: str = DEFAULT_SURGE_MODEL,
        archive: pathlib.Path = STORM_TRACKS_ARCHIVE,
    ):
        self.ds = ds
        self.model = model
        self.archive = archive
        self.events = load_surge_events(ds, model)
        self.twl_events = self._load_twl_events()
        self.stations = self._station_frame()
        self.tracks, self.spans = self._storm_catalogue()
        self._nearby_cache: dict[int, pd.DataFrame] = {}
        self._event_cache: dict[tuple[int, str], pd.DataFrame] = {}

    def _station_frame(self) -> pd.DataFrame:
        columns = ["location", "country", "lon", "lat"]
        stations = self.ds[columns].to_dataframe().reset_index()
        availability = (
            self.ds[["start", "end"]]
            .sel(source=self.model, wl_type="surge")
            .to_dataframe()
            .reset_index()
        )
        stations = stations.merge(availability[["station", "start", "end"]], on="station", how="left")
        stations["ioc_code"] = stations.station.str.split("_").str[0]
        return stations.dropna(subset=["lon", "lat"]).reset_index(drop=True)

    def _storm_catalogue(self) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
        start = self.stations.start.min()
        end = self.stations.end.max()
        if pd.isna(start) or pd.isna(end):
            start, end = self.events.time.min(), self.events.time.max()
        if pd.isna(start) or pd.isna(end):
            raise ValueError("stats store has no obs/model availability bounds")

        points, _ = _track_data(str(self.archive))
        points = points[points.time.between(start, end)]
        tracks = {
            int(storm_idx): track.assign(time=track.time.dt.round("s")).sort_values("time").reset_index(drop=True)
            for storm_idx, track in points.groupby("storm_idx", sort=False)
        }
        spans = load_storm_spans(start, end, self.archive)
        spans = spans[spans.storm_idx.isin(tracks)].copy()
        if spans.empty:
            raise ValueError("no storm tracks overlap the obs/model data availability")
        spans["start"] = [tracks[int(i)].time.iloc[0] for i in spans.storm_idx]
        spans["end"] = [tracks[int(i)].time.iloc[-1] for i in spans.storm_idx]
        spans = spans.sort_values(["start", "name"]).reset_index(drop=True)
        return tracks, spans

    def storm(self, storm_idx: int) -> pd.Series:
        return self.spans.loc[self.spans.storm_idx.eq(storm_idx)].iloc[0]

    def nearby(self, storm_idx: int) -> pd.DataFrame:
        if storm_idx not in self._nearby_cache:
            storm = self.storm(storm_idx)
            track = self.tracks[storm_idx]
            distances = distance_degrees(
                track.lat.to_numpy()[:, None], track.lon.to_numpy()[:, None],
                self.stations.lat.to_numpy()[None, :], self.stations.lon.to_numpy()[None, :],
            )
            available = self.stations.start.le(storm.end) & self.stations.end.ge(storm.start)
            closest = distances.min(axis=0) <= station_distance_threshold(storm.provider)
            nearby = self.stations[available & closest].copy()
            nearby["distance_deg"] = distances.min(axis=0)[available & closest]
            self._nearby_cache[storm_idx] = nearby.reset_index(drop=True)
        return self._nearby_cache[storm_idx]

    def storm_peaks(self, storm_idx: int, wl_type: str = "surge") -> pd.DataFrame:
        key = (storm_idx, wl_type)
        if key not in self._event_cache:
            events = self.events if wl_type == "surge" else self.twl_events
            storm = self.storm(storm_idx)
            nearby = self.nearby(storm_idx)
            time_column = "time" if wl_type == "surge" else "surge_time"
            selected = events[
                events.station.isin(nearby.station)
                & events[time_column].between(storm.start, storm.end)
            ].copy()
            if not selected.empty:
                selected = selected.loc[selected.groupby("station")["observed"].idxmax()]
            self._event_cache[key] = selected.sort_values("station").reset_index(drop=True)
        return self._event_cache[key]

    def storm_max_surge(self, storm_idx: int) -> float:
        peaks = self.storm_peaks(storm_idx)
        return float(peaks.observed.max()) if not peaks.empty else np.nan

    def select(self, threshold: float) -> pd.DataFrame:
        records = []
        for row in self.spans.itertuples(index=False):
            storm_idx = int(row.storm_idx)
            nearby = self.nearby(storm_idx)
            if nearby.empty:
                continue
            peak = self.storm_max_surge(storm_idx)
            if threshold > 0 and not peak >= threshold:
                continue
            track = self.tracks[storm_idx]
            records.append({
                **row._asdict(),
                "max_obs_surge": peak,
                "nearby_stations": len(nearby),
                "lon_min": float(track.lon.min()),
                "lon_max": float(track.lon.max()),
                "lat_min": float(track.lat.min()),
                "lat_max": float(track.lat.max()),
            })
        columns = [
            *self.spans.columns, "max_obs_surge", "nearby_stations",
            "lon_min", "lon_max", "lat_min", "lat_max",
        ]
        return pd.DataFrame(records, columns=columns)

    def _load_twl_events(self) -> pd.DataFrame:
        columns = [
            "station", "ioc_code", "location", "country", "time", "time_model", "surge_time",
            "observed", "model", "error", "abs_error", "at_surge_observed", "at_surge_model",
            "tdiff_observed", "tdiff_model",
        ]
        generic = "wl_type" in self.ds["extreme_observed"].dims
        if generic:
            names = {
                "observed": "extreme_observed", "model": "extreme_model",
                "time": "extreme_time_observed",
            }
            auxiliary = {}
        else:
            names = {
                "observed": "extreme_twl_observed", "model": "extreme_twl_model",
                "time": "extreme_twl_time_observed",
            }
            auxiliary = {
                "time_model": "extreme_twl_time_model",
                "surge_time": "extreme_time_observed",
                "at_surge_observed": "extreme_twl_at_surge_observed",
                "at_surge_model": "extreme_twl_at_surge_model",
                "tdiff_observed": "extreme_twl_tdiff_observed",
                "tdiff_model": "extreme_twl_tdiff_model",
            }
        if not set(names.values()).issubset(self.ds.data_vars):
            return pd.DataFrame(columns=columns)
        auxiliary = {k: v for k, v in auxiliary.items() if v in self.ds.data_vars}
        variables = {**names, **auxiliary}
        selection = {"source": self.model, **({"wl_type": "twl"} if generic else {})}
        selected = self.ds[list(variables.values())].sel(**selection)
        events = selected.to_dataframe().reset_index()
        events = events.dropna(subset=list(names.values())).rename(
            columns={source: target for target, source in variables.items()},
        )
        if events.empty:
            return pd.DataFrame(columns=columns)
        events["ioc_code"] = events.station.str.split("_").str[0]
        events["error"] = events.model - events.observed
        events["abs_error"] = events.error.abs()
        if "surge_time" not in events:
            events["surge_time"] = events["time"]
        for column in ("time_model",):
            if column not in events:
                events[column] = pd.NaT
        for column in ("at_surge_observed", "at_surge_model", "tdiff_observed", "tdiff_model"):
            if column not in events:
                events[column] = np.nan
        return events[columns].reset_index(drop=True)


def storm_options(selected: pd.DataFrame) -> dict[str, int]:
    options: dict[str, int] = {}
    for row in selected.itertuples(index=False):
        label = storm_label(row)
        if label in options:
            label = f"{label} ({row.sid})"
        options[label] = int(row.storm_idx)
    return options


def log_storms(selected: pd.DataFrame, model: str, threshold: float) -> None:
    print(f"storm events ({model}): {threshold_message(len(selected), threshold).strip('*')}")
    for row in selected.itertuples(index=False):
        label = storm_label(row)
        print(
            f"  {label:<45} max obs surge {row.max_obs_surge:6.3f} m  "
            f"{row.nearby_stations:3d} nearby stations",
        )
    print(flush=True)
