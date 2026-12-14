from __future__ import annotations

import functools
import os
import pathlib
import urllib.request

import holoviews as hv
import numpy as np
import pandas as pd
import xarray as xr
from zarr.storage import ZipStore

from ._constants import CDS_STATION_DISTANCE_DEG
from ._constants import IBTRACS_STATION_DISTANCE_DEG
from ._constants import STORM_BAND_OPTS
from ._constants import STORM_TRACKS_ARCHIVE
from ._constants import STORM_TRACKS_URL


def _utc_naive(value: str | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_convert("UTC").tz_localize(None) if stamp.tz is not None else stamp


def _archive(path: pathlib.Path) -> pathlib.Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f"{path.suffix}.{os.getpid()}.part")
    try:
        urllib.request.urlretrieve(STORM_TRACKS_URL, partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


@functools.lru_cache(maxsize=4)
def _track_data(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    archive = _archive(pathlib.Path(path))
    with ZipStore(archive, mode="r") as store:
        with xr.open_dataset(store, group="storm_tracks.zarr", engine="zarr", consolidated=False) as ds:
            points = ds[["storm_idx", "time", "lat", "lon"]].to_dataframe().reset_index(drop=True)
            metadata = ds[["sid", "name", "provider"]].to_dataframe()
    return points, metadata


@functools.lru_cache(maxsize=4)
def _all_storm_spans(path: str) -> pd.DataFrame:
    points, metadata = _track_data(path)
    spans = points.groupby("storm_idx")["time"].agg(start="min", end="max")
    spans = metadata.join(spans, how="inner").dropna(subset=["start", "end"])
    spans.index.name = "storm_idx"
    spans["start"] = spans["start"].dt.round("s")
    spans["end"] = spans["end"].dt.round("s")
    return spans.reset_index().sort_values("start").reset_index(drop=True)


def distance_degrees(
    latitude: np.ndarray | float,
    longitude: np.ndarray | float,
    other_latitude: np.ndarray | float,
    other_longitude: np.ndarray | float,
) -> np.ndarray:
    lat = np.radians(np.asarray(latitude, dtype=float))
    lon = np.radians(np.asarray(longitude, dtype=float))
    other_lat = np.radians(np.asarray(other_latitude, dtype=float))
    other_lon = np.radians(np.asarray(other_longitude, dtype=float))
    dlat = lat - other_lat
    dlon = (lon - other_lon + np.pi) % (2 * np.pi) - np.pi
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(other_lat) * np.sin(dlon / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def station_distance_threshold(provider: str) -> float:
    return CDS_STATION_DISTANCE_DEG if provider == "CDS" else IBTRACS_STATION_DISTANCE_DEG


@functools.lru_cache(maxsize=128)
def _nearby_storm_spans(path: str, latitude: float, longitude: float) -> pd.DataFrame:
    points, _ = _track_data(path)
    distance = distance_degrees(points["lat"], points["lon"], latitude, longitude)
    nearest = (
        pd.DataFrame({"storm_idx": points["storm_idx"], "min_distance_deg": distance})
        .groupby("storm_idx")["min_distance_deg"].min()
    )
    spans = _all_storm_spans(path).merge(nearest, on="storm_idx", how="left")
    threshold = np.where(
        spans["provider"].eq("CDS"), CDS_STATION_DISTANCE_DEG, IBTRACS_STATION_DISTANCE_DEG,
    )
    return spans[spans["min_distance_deg"].le(threshold)].reset_index(drop=True)


def load_storm_spans(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    archive: pathlib.Path = STORM_TRACKS_ARCHIVE,
    latitude: float | None = None,
    longitude: float | None = None,
) -> pd.DataFrame:
    if (latitude is None) != (longitude is None):
        raise ValueError("latitude and longitude must be provided together")
    start, end = _utc_naive(start), _utc_naive(end)
    if latitude is None:
        spans = _all_storm_spans(str(archive))
    else:
        spans = _nearby_storm_spans(str(archive), float(latitude), float(longitude))
    selected = spans[spans["start"].le(end) & spans["end"].ge(start)]
    return selected.reset_index(drop=True)


def underlay_storm_spans(plot, spans: pd.DataFrame):
    if spans.empty:
        return plot
    bands = hv.VSpans(
        spans[["start", "end", "name", "provider"]],
        kdims=["start", "end"],
        vdims=["name", "provider"],
    ).opts(**STORM_BAND_OPTS)
    return bands * plot
