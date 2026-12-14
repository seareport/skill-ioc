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
    # meshes are elevation-only: "r1205-elev" and "r1205" name the same run
    model = model.removesuffix("-elev")
    summary = directory / "summary.csv"
    if summary.exists():
        rows = pd.read_csv(summary, dtype={"storm_sid": str, "model_version": str})
        if {"file", "storm_sid", "model_version"}.issubset(rows.columns):
            matches = rows[rows.storm_sid.eq(str(storm["sid"])) & rows.model_version.str.removesuffix("-elev").eq(model)]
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


def _tidal_range(ds: xr.Dataset, model: str, stations: pd.Series) -> pd.Series:
    if "value" in ds and "tide" in ds.wl_type.values and "tidal_range" in ds.metric.values:
        tidal_range = ds["value"].sel(wl_type="tide", source=model, metric="tidal_range").to_series()
        return stations.map(tidal_range)
    return pd.Series(np.nan, index=stations.index)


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
    events["tidal_range"] = _tidal_range(ds, model, events["station"])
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
    # storms span the union of the models' coverage; each storm is shown with the
    # preferred model when it covers the track, otherwise with the best-covering one
    def __init__(
        self,
        ds: xr.Dataset,
        model: str = DEFAULT_SURGE_MODEL,
        archive: pathlib.Path = STORM_TRACKS_ARCHIVE,
        models: list[str] | None = None,
    ):
        self.ds = ds
        self.model = model
        self.models = [model, *(m for m in (models or [model]) if m != model)]
        self.archive = archive
        self.events = load_surge_events(ds, model)
        self.twl_events = self._load_twl_events()
        self._events = {(model, "surge"): self.events, (model, "twl"): self.twl_events}
        self.availability = self._availability()
        self.stations = self._station_frame()
        self.tracks, self.spans = self._storm_catalogue()
        self._nearby_cache: dict[int, pd.DataFrame] = {}
        self._event_cache: dict[tuple[int, str], pd.DataFrame] = {}
        self._model_cache: dict[int, str] = {}

    def _availability(self) -> pd.DataFrame:
        frame = self.ds[["start", "end"]].sel(source=self.models, wl_type="surge").to_dataframe()
        return frame.reset_index()[["station", "source", "start", "end"]]

    def _station_frame(self) -> pd.DataFrame:
        columns = ["location", "country", "lon", "lat"]
        stations = self.ds[columns].to_dataframe().reset_index()
        union = self.availability.groupby("station").agg(start=("start", "min"), end=("end", "max"))
        stations = stations.merge(union.reset_index(), on="station", how="left")
        stations["ioc_code"] = stations.station.str.split("_").str[0]
        return stations.dropna(subset=["lon", "lat"]).reset_index(drop=True)

    def model_events(self, model: str, wl_type: str = "surge") -> pd.DataFrame:
        key = (model, wl_type)
        if key not in self._events:
            if wl_type == "surge":
                self._events[key] = load_surge_events(self.ds, model)
            else:
                self._events[key] = self._load_twl_events(model)
        return self._events[key]

    def storm_model(self, storm_idx: int) -> str:
        if storm_idx not in self._model_cache:
            storm = self.storm(storm_idx)
            stations = self.nearby(storm_idx).station
            available = self.availability[self.availability.station.isin(stations)]
            coverage = available.groupby("source").agg(start=("start", "min"), end=("end", "max"))
            coverage = coverage.reindex(self.models)
            overlap = coverage.end.clip(upper=storm.end) - coverage.start.clip(lower=storm.start)
            full = coverage.start.le(storm.start) & coverage.end.ge(storm.end)
            if full.any():
                choice = full.idxmax()  # first, i.e. preferred, model covering the whole track
            elif overlap.notna().any():
                choice = overlap.idxmax()
            else:
                choice = self.model
            self._model_cache[storm_idx] = str(choice)
        return self._model_cache[storm_idx]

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
            events = self.model_events(self.storm_model(storm_idx), wl_type)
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

    def storm_entries(self, storm_idx: int) -> pd.DataFrame:
        # largest stored surge peak per nearby station inside the track window (as in the
        # scatters), plus one empty row per nearby station without a peak (hollow on the map)
        model = self.storm_model(storm_idx)
        storm = self.storm(storm_idx)
        nearby = self.nearby(storm_idx)
        surge = self.model_events(model)
        surge = surge[
            surge.station.isin(nearby.station) & surge.time.between(storm.start, storm.end)
        ][["station", "time", "observed", "model", "error"]]
        if not surge.empty:
            surge = surge.loc[surge.groupby("station")["observed"].idxmax()]
        twl = self.model_events(model, "twl")
        twl_columns = {"observed": "twl_observed", "model": "twl_model", "error": "twl_error"}
        if twl.empty:
            surge = surge.assign(**{column: np.nan for column in twl_columns.values()})
        else:
            twl = twl[["station", "surge_time", *twl_columns]].rename(
                columns={"surge_time": "time", **twl_columns},
            )
            surge = surge.merge(twl, on=["station", "time"], how="left")
        columns = ["station", "ioc_code", "location", "country", "distance_deg"]
        entries = nearby[columns].merge(surge, on="station", how="left")
        entries["tidal_range"] = _tidal_range(self.ds, model, entries["station"])
        entries = entries.sort_values(
            ["observed", "station"], ascending=[False, True], na_position="last",
        )
        return entries.reset_index(drop=True)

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
                "model": self.storm_model(storm_idx),
                "max_obs_surge": peak,
                "nearby_stations": len(nearby),
                "lon_min": float(track.lon.min()),
                "lon_max": float(track.lon.max()),
                "lat_min": float(track.lat.min()),
                "lat_max": float(track.lat.max()),
            })
        columns = [
            *self.spans.columns, "model", "max_obs_surge", "nearby_stations",
            "lon_min", "lon_max", "lat_min", "lat_max",
        ]
        return pd.DataFrame(records, columns=columns)

    def _load_twl_events(self, model: str | None = None) -> pd.DataFrame:
        model = model or self.model
        columns = [
            "station", "ioc_code", "location", "country", "time", "twl_model_time", "surge_time",
            "observed", "model", "error", "abs_error", "tidal_range", "at_surge_observed", "at_surge_model",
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
                "twl_model_time": "extreme_twl_time_model",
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
        selection = {"source": model, **({"wl_type": "twl"} if generic else {})}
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
        if "twl_model_time" not in events:
            events["twl_model_time"] = pd.NaT
        events["tidal_range"] = _tidal_range(self.ds, model, events["station"])
        for column in ("at_surge_observed", "at_surge_model", "tdiff_observed", "tdiff_model"):
            if column not in events:
                events[column] = np.nan
        return events[columns].reset_index(drop=True)


_CATALOGUES: dict[tuple, tuple[xr.Dataset, StormCatalogue]] = {}


def shared_catalogue(
    ds: xr.Dataset, model: str, archive: pathlib.Path, models: list[str],
) -> StormCatalogue:
    # one catalogue per store and model for the server process; sessions only read it
    key = (id(ds), model, str(archive), tuple(models))
    cached = _CATALOGUES.get(key)
    if cached is None or cached[0] is not ds:
        cached = _CATALOGUES[key] = (ds, StormCatalogue(ds, model, archive, models=models))
    return cached[1]


def storm_options(selected: pd.DataFrame) -> dict[str, int]:
    options: dict[str, int] = {}
    for row in selected.itertuples(index=False):
        label = storm_label(row)
        if label in options:
            label = f"{label} ({row.sid})"
        options[label] = int(row.storm_idx)
    return options


def log_storms(selected: pd.DataFrame, model: str, threshold: float) -> None:
    print(f"storm events (preferred {model}): {threshold_message(len(selected), threshold).strip('*')}")
    for row in selected.itertuples(index=False):
        label = storm_label(row)
        print(
            f"  {label:<45} {row.model:<12} max obs surge {row.max_obs_surge:6.3f} m  "
            f"{row.nearby_stations:3d} nearby stations",
        )
    print(flush=True)
