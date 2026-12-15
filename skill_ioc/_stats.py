"""seastats metrics, tidy -> xarray cube, Zarr store."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import seastats
import xarray as xr

from ._constants import CLUSTER
from ._constants import QUANTILES
from ._constants import RESAMPLE_DETIDE
from ._constants import RESAMPLE_STATS
from ._constants import STATS_STORE
from ._constants import SURGE_EXTREME_CLUSTER
from ._constants import SURGE_EXTREME_QUANTILE
from ._constants import TAYLOR_METRICS
from ._constants import TIDAL_FOCUS_CONSTITUENTS
from ._constants import TIDAL_METRICS
from ._constants import TIDAL_SUMMED_CONSTITUENTS
from ._constants import TWL_EXTREME_WINDOW
from ._constants import WL_TYPES
from ._utils import META
from ._utils import assign_oceans
from ._utils import sim_on_obs
from ._utils import split_station_id

# General metrics describe the whole signal and do NOT depend on the quantile,
# so they are computed once (quantile=0, no subsetting) and stored with
# quantile=NaN. Only the storm (peak-matched) metrics are swept over quantiles.
#   22 general + 9 storm x 4 quantiles per water-level type; tide also carries
#   the observed tidal range, replicated for each assessed source.
GENERAL_METRICS = seastats.GENERAL_METRICS_ALL  # 22
STORM_METRICS = seastats.STORM_METRICS_ALL      # 9


# ── compute ─────────────────────────────────────────────────────────────────────


def compute_ts_stats(
    obs: pd.Series,
    sims: dict[str, pd.Series],
    **kwargs,
) -> pd.DataFrame:
    """Default ``seastats.get_stats`` for each simulated series against ``obs``.

    Series are aligned with :func:`sim_on_obs` (obs is the reference, no
    extrapolation beyond the simulated coverage).
    Returns a DataFrame indexed by metric name with one column per source.
    """
    obs = obs.dropna()
    cols: dict[str, pd.Series] = {}
    for name, sim in sims.items():
        try:
            sim_, obs_ = sim_on_obs(sim.dropna(), obs)
            cols[name] = pd.Series(seastats.get_stats(sim_, obs_, round=3, **kwargs))
        except Exception as exc:  # noqa: BLE001
            print(f"stats failed for '{name}': {exc}")
            cols[name] = pd.Series(dtype=float)
    return pd.DataFrame(cols)


TWL_EXTREME_COLUMNS = [
    "twl_at_surge_observed", "twl_at_surge_model", "twl_observed", "twl_model",
    "twl_time_observed", "twl_time_model", "twl_error", "twl_abs_error",
    "twl_tdiff_observed", "twl_tdiff_model",
]


def _window_max(series: pd.Series, time: pd.Timestamp, hours: int) -> tuple[float, pd.Timestamp]:
    window = series.loc[time - pd.Timedelta(hours=hours):time + pd.Timedelta(hours=hours)].dropna()
    if window.empty:
        return np.nan, pd.NaT
    peak_time = window.idxmax()
    return float(window.loc[peak_time]), peak_time


def _add_twl_extremes(
    matched: pd.DataFrame,
    obs: pd.Series | None,
    sim: pd.Series | None,
    window_hours: int,
) -> pd.DataFrame:
    for column in TWL_EXTREME_COLUMNS:
        matched[column] = pd.NaT if column.startswith("twl_time") else np.nan
    if obs is None or sim is None:
        return matched

    obs = obs.dropna()
    sim = sim.dropna()
    times = pd.DatetimeIndex(matched["time_observed"])
    matched["twl_at_surge_observed"] = obs.reindex(times).to_numpy(dtype=float)
    if not obs.empty and not sim.empty:
        sim_at_obs, _ = sim_on_obs(sim, obs)
        matched["twl_at_surge_model"] = sim_at_obs.reindex(times).to_numpy(dtype=float)

    for idx, time in matched["time_observed"].items():
        if pd.isna(time):
            continue
        obs_peak, obs_time = _window_max(obs, time, window_hours)
        sim_peak, sim_time = _window_max(sim, time, window_hours)
        matched.loc[idx, ["twl_observed", "twl_time_observed"]] = [obs_peak, obs_time]
        matched.loc[idx, ["twl_model", "twl_time_model"]] = [sim_peak, sim_time]

    matched["twl_error"] = matched["twl_model"] - matched["twl_observed"]
    matched["twl_abs_error"] = matched["twl_error"].abs()
    for source in ("observed", "model"):
        offset = matched[f"twl_time_{source}"] - matched["time_observed"]
        matched[f"twl_tdiff_{source}"] = offset.dt.total_seconds() / 3600
    return matched


def compute_surge_extremes(
    station: str,
    series: dict[str, dict[str, pd.Series]],
    quantile: float = SURGE_EXTREME_QUANTILE,
    cluster: int = SURGE_EXTREME_CLUSTER,
    twl_window: int = TWL_EXTREME_WINDOW,
) -> pd.DataFrame:
    sources = series.get("surge", {})
    twl_sources = series.get("twl", {})
    obs = sources.get("obs")
    columns = [
        "station", "source", "observed", "model", "time_observed", "time_model",
        "error", "abs_error", "abs_error_norm", "tdiff", *TWL_EXTREME_COLUMNS,
    ]
    if obs is None:
        return pd.DataFrame(columns=columns)
    obs = obs.dropna()
    if obs.empty:
        return pd.DataFrame(columns=columns)
    frames = []
    for source, sim in sources.items():
        if source == "obs":
            continue
        matched = seastats.match_extremes(sim.dropna(), obs, quantile=quantile, cluster=cluster)
        if matched.empty:
            continue
        matched = matched.reset_index().rename(columns={
            "time observed": "time_observed", "time model": "time_model",
        })
        matched = _add_twl_extremes(
            matched, twl_sources.get("obs"), twl_sources.get(source), twl_window,
        )
        matched.insert(0, "source", source)
        matched.insert(0, "station", station)
        frames.append(matched[columns])
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


def compute_full_stats(
    station: str,
    series: dict[str, dict[str, pd.Series]],
    general_metrics: list[str] = GENERAL_METRICS,
    storm_metrics: list[str] = STORM_METRICS,
    quantiles: tuple[float, ...] = QUANTILES,
    cluster: int = CLUSTER,
) -> pd.DataFrame:
    """Compute every seastats metric for each (wl_type, source).

    General metrics characterise the whole signal and are quantile-independent:
    they are computed once and stored with ``quantile = NaN``. Storm metrics are
    peak-matched and swept over ``quantiles``. Per water-level type this gives
    ``22 + 9 * len(quantiles)`` metric rows per source; tide additionally carries
    ``tidal_range = max(obs) - min(obs)`` over the full observed tidal series.

    Parameters
    ----------
    station
        IOC code, stored as a column so per-station files can be concatenated.
    series
        ``{wl_type: {source_name: series}}`` where ``source_name == "obs"`` is the
        reference for that water-level type. ``obs`` itself is skipped as a source.

    Returns
    -------
    Long/tidy DataFrame with columns
    ``station, wl_type, source, stats_type, quantile, metric, value``
    plus the diagnostics ``n_samples, start, end, n_extremes``.
    """
    rows: list[dict] = []
    for wl_type, sources in series.items():
        obs = sources.get("obs")
        if obs is None:
            continue
        obs = obs.dropna()
        for source, sim in sources.items():
            if source == "obs":
                continue
            sim_, obs_ = sim_on_obs(sim.dropna(), obs)
            if sim_.empty:
                print(f"no overlap for {wl_type}/{source}, skipping")
                continue
            meta = dict(
                station=station,
                wl_type=wl_type,
                source=source,
                n_samples=len(sim_),
                start=sim_.index[0],
                end=sim_.index[-1],
            )
            if wl_type == "tide":
                rows.append({
                    **meta, "stats_type": "general", "quantile": np.nan,
                    "metric": "tidal_range", "value": float(obs.max() - obs.min()),
                    "n_extremes": -1,
                })

            # General metrics: whole signal, no quantile subsetting
            try:
                stats = seastats.get_stats(sim_, obs_, metrics=general_metrics, quantile=0)
                for metric, value in stats.items():
                    rows.append({**meta, "stats_type": "general", "quantile": np.nan,
                                 "metric": metric, "value": float(value),
                                 "n_extremes": -1})
            except Exception as exc:  # noqa: BLE001
                print(f"general stats failed {wl_type}/{source}: {exc}")

            # Storm metrics: peak-matched, one set per POT quantile
            for q in quantiles:
                try:
                    stats = seastats.get_stats(
                        sim_, obs_, metrics=storm_metrics, quantile=q, cluster=cluster
                    )
                    n_ext = len(seastats.match_extremes(sim_, obs_, quantile=q, cluster=cluster))
                except Exception as exc:  # noqa: BLE001
                    print(f"storm stats failed {wl_type}/{source}/q={q}: {exc}")
                    continue
                for metric, value in stats.items():
                    rows.append({**meta, "stats_type": "storm", "quantile": q,
                                 "metric": metric, "value": float(value),
                                 "n_extremes": n_ext})
            

    df = pd.DataFrame(rows)
    if not df.empty:
        df["wl_type"] = pd.Categorical(df["wl_type"], categories=WL_TYPES, ordered=True)
    return df


# ── tidy -> xarray -> Zarr ──────────────────────────────────────────────────────


def metric_label(metric: str, quantile: float) -> str:
    """Flat metric name: storm metrics carry their POT quantile, general ones don't.

    ``("R1", 0.99) -> "R1_q99"``, ``("rmsd", nan) -> "rmsd"``.
    """
    if pd.isna(quantile):
        return metric
    return f"{metric}_q{round(quantile * 100):02d}"


def _station_coords(ds: xr.Dataset, meta: pd.DataFrame = META) -> xr.Dataset:
    """(Re)attach per-station metadata coords (lon/lat/location/country/sector/ocean)."""
    stations = pd.Index(ds["station"].to_numpy(), name="station")
    # station id = ``<ioc_code>_<sensor>``; meta has one row per ioc_code
    codes = [split_station_id(s)[0] for s in stations]
    st = meta.set_index("ioc_code").reindex(codes).assign(station=stations.to_numpy()).reset_index()
    st = st[st["lon"].notna()]
    st = (
        assign_oceans(st)
        .drop_duplicates(subset="station", keep="first")
        .set_index("station")
        .reindex(stations)
    )
    ds = ds.assign_coords(
        lon=("station", st["lon"].to_numpy(dtype="float64")),
        lat=("station", st["lat"].to_numpy(dtype="float64")),
        location=("station", st["location"].astype(str).to_numpy()),
        country=("station", st["country"].astype(str).to_numpy()),
        sector=("station", st["sector"].astype(str).to_numpy()),
        ocean=("station", st["ocean"].astype(str).to_numpy()),
    )
    ds["sector"].attrs["long_name"] = "maritime sector (sub-basin)"
    ds["ocean"].attrs["long_name"] = "ocean basin"
    ds["lon"].attrs.update(units="degrees_east", standard_name="longitude")
    ds["lat"].attrs.update(units="degrees_north", standard_name="latitude")
    ds["station"].attrs["cf_role"] = "timeseries_id"
    return ds


def add_surge_extremes(ds: xr.Dataset, extremes: pd.DataFrame) -> xr.Dataset:
    if extremes.empty:
        return ds
    event = extremes.copy()
    event["surge_event"] = event.groupby(["station", "source"], sort=False).cumcount()
    variables = {
        "observed": "extreme_observed",
        "model": "extreme_model",
        "time_observed": "extreme_time_observed",
        "time_model": "extreme_time_model",
        "error": "extreme_error",
        "abs_error": "extreme_abs_error",
        "abs_error_norm": "extreme_abs_error_norm",
        "tdiff": "extreme_tdiff",
        "twl_at_surge_observed": "extreme_twl_at_surge_observed",
        "twl_at_surge_model": "extreme_twl_at_surge_model",
        "twl_observed": "extreme_twl_observed",
        "twl_model": "extreme_twl_model",
        "twl_time_observed": "extreme_twl_time_observed",
        "twl_time_model": "extreme_twl_time_model",
        "twl_error": "extreme_twl_error",
        "twl_abs_error": "extreme_twl_abs_error",
        "twl_tdiff_observed": "extreme_twl_tdiff_observed",
        "twl_tdiff_model": "extreme_twl_tdiff_model",
    }
    event = event.rename(columns=variables)
    idx = ["station", "source", "surge_event"]
    event_ds = event.set_index(idx)[list(variables.values())].to_xarray()
    ds = ds.merge(event_ds, join="outer")
    ds["extreme_observed"].attrs.update(units="m", long_name="observed surge peak")
    ds["extreme_model"].attrs.update(units="m", long_name="matched model surge peak")
    ds["extreme_error"].attrs.update(units="m", long_name="model minus observed surge peak")
    ds["extreme_abs_error"].attrs.update(units="m", long_name="absolute surge peak error")
    ds["extreme_abs_error_norm"].attrs.update(long_name="absolute surge peak error divided by observed magnitude")
    ds["extreme_tdiff"].attrs.update(units="h", long_name="model peak time minus observed peak time")
    ds["extreme_twl_at_surge_observed"].attrs.update(
        units="m", long_name="observed total water level at the observed surge peak",
    )
    ds["extreme_twl_at_surge_model"].attrs.update(
        units="m", long_name="model total water level interpolated to the observed surge peak",
    )
    ds["extreme_twl_observed"].attrs.update(
        units="m", long_name="observed total water level maximum near the observed surge peak",
    )
    ds["extreme_twl_model"].attrs.update(
        units="m", long_name="model total water level maximum near the observed surge peak",
    )
    ds["extreme_twl_error"].attrs.update(
        units="m", long_name="model minus observed total water level maximum",
    )
    ds["extreme_twl_abs_error"].attrs.update(
        units="m", long_name="absolute total water level maximum error",
    )
    ds["extreme_twl_tdiff_observed"].attrs.update(
        units="h", long_name="observed total water level maximum time minus observed surge peak time",
    )
    ds["extreme_twl_tdiff_model"].attrs.update(
        units="h", long_name="model total water level maximum time minus observed surge peak time",
    )
    ds.attrs["surge_extreme_quantile"] = SURGE_EXTREME_QUANTILE
    ds.attrs["surge_extreme_cluster_hours"] = SURGE_EXTREME_CLUSTER
    ds.attrs["surge_extreme_definition"] = "seastats.match_extremes on unaligned surge series"
    ds.attrs["twl_extreme_window_hours"] = TWL_EXTREME_WINDOW
    ds.attrs["twl_extreme_definition"] = (
        "independent observed/model total water level maxima within +/-12 hours "
        "of the observed surge peak"
    )
    ds.attrs["twl_at_surge_definition"] = (
        "observed total water level and model total water level linearly interpolated "
        "to the observed surge-peak time, without extrapolation"
    )
    return ds


def stats_to_xarray(
    df: pd.DataFrame,
    meta: pd.DataFrame = META,
    consts: pd.DataFrame | None = None,
    extremes: pd.DataFrame | None = None,
) -> xr.Dataset:
    """Pivot the tidy stats table into a geo-aware ``(station, wl_type, source, metric)`` cube.

    Storm metrics are flattened onto the metric axis with a ``_q<pct>`` suffix
    (see :func:`metric_label`), giving ``22 + 9 * n_quantiles`` time-series
    metrics per water-level type, plus the harmonic metrics on ``wl_type="tide"``.
    ``lon``/``lat`` are attached as non-dimension coordinates on ``station`` so a
    map dashboard can scatter any metric directly:

        ds.value.sel(wl_type="surge", source="r1201", metric="rmsd")  # 1-D over station

    When ``consts`` is given (output of :func:`compute_tidal_stats`) the raw
    harmonic constants are added as ``amplitude``/``phase`` on a separate
    ``(station, source, constituent)`` grid, keeping the flat metric axis small
    while letting the reader recompute any per-constituent difference:

        ds.amplitude.sel(source="r1201") - ds.amplitude.sel(source="obs")

    Padded with NaN wherever a (station, wl_type, source) combination is missing.
    """
    df = df.copy()
    # Zarr/netCDF cannot encode pandas categoricals → keep the order, drop the dtype
    wl_order = [w for w in WL_TYPES if w in set(df["wl_type"])]
    df["wl_type"] = df["wl_type"].astype(str)
    df["metric"] = [metric_label(m, q) for m, q in zip(df["metric"], df["quantile"])]

    idx = ["station", "wl_type", "source", "metric"]
    ds = df.set_index(idx)["value"].to_xarray().rename("value").to_dataset()
    # Per-series diagnostics do not vary with metric. Harmonic rows carry none,
    # so drop them first or they would mask the time-series values.
    diag_src = df[df["n_samples"].notna()] if "n_samples" in df else df.iloc[:0]
    if not diag_src.empty:
        diag = diag_src.drop_duplicates(["station", "wl_type", "source"]).set_index(
            ["station", "wl_type", "source"]
        )[["n_samples", "start", "end"]]
        ds = ds.merge(diag.to_xarray(), join="outer")
    ds = ds.reindex(wl_type=wl_order)  # restore physical order after the merge sort

    # Raw harmonic constants on their own (station, source, constituent) grid
    if consts is not None and not consts.empty:
        cidx = ["station", "source", "constituent"]
        cds = consts.drop_duplicates(cidx).set_index(cidx)[["amplitude", "phase"]].to_xarray()
        ds = ds.merge(cds, join="outer")
        ds = ds.reindex(constituent=[c for c in TIDAL_SUMMED_CONSTITUENTS
                                     if c in set(ds.constituent.values)])
        ds["amplitude"].attrs.update(
            units="m", long_name="tidal constituent amplitude",
            comment=f"pytides/detide harmonic fit, {RESAMPLE_DETIDE} min resampling",
        )
        ds["phase"].attrs.update(
            units="degrees", long_name="tidal constituent phase",
            comment="pytides convention; differences must be wrapped to [-180, 180)",
        )

    if extremes is not None:
        ds = add_surge_extremes(ds, extremes)

    ds = _station_coords(ds, meta)

    ds["value"].attrs["long_name"] = "skill and station metric value"
    ds.attrs["featureType"] = "timeSeries"
    ds.attrs["tidal_range_definition"] = "max(observed tide) - min(observed tide) over the assessment period"
    ds.attrs["tidal_range_units"] = "m"
    ds.attrs["cluster_hours"] = CLUSTER
    ds.attrs["general_metrics"] = ", ".join(GENERAL_METRICS)
    ds.attrs["storm_metrics"] = ", ".join(STORM_METRICS)
    ds.attrs["storm_quantiles"] = ", ".join(str(q) for q in QUANTILES)
    ds.attrs["harmonic_metrics"] = ", ".join(
        list(TIDAL_METRICS)
        + [f"{c}_{s}" for c in TIDAL_FOCUS_CONSTITUENTS for s in ("damp", "dpha", "rmse")]
    )
    ds.attrs["stats_resample"] = RESAMPLE_STATS
    ds.attrs["harmonic_resample"] = RESAMPLE_DETIDE
    ds.attrs["harmonic_constituents"] = ", ".join(TIDAL_SUMMED_CONSTITUENTS)
    return ds


def save_stats(
    df: pd.DataFrame,
    store: pathlib.Path = STATS_STORE,
    meta: pd.DataFrame = META,
    consts: pd.DataFrame | None = None,
    extremes: pd.DataFrame | None = None,
) -> pathlib.Path:
    """Upsert one or more stations into the ``(station, wl_type, source, metric)`` Zarr store.

    Stations already present are replaced, new ones are appended, and the station
    axis is kept sorted. Reads the existing store, merges in memory and rewrites:
    the cube is a few MB even for ~1000 stations, so this is cheap and avoids
    region-write alignment headaches.
    """
    ds = stats_to_xarray(df, meta=meta, consts=consts, extremes=extremes)
    store = pathlib.Path(store)
    if store.exists():
        # consolidated=False: legacy stores predate consolidated metadata (small store anyway)
        old = xr.open_zarr(store, consolidated=False).load()
        keep = [s for s in old.station.values if s not in set(ds.station.values)]
        if keep:
            # the store may predate station coords added later (e.g. location):
            # re-derive them from meta so concat sees the same coord set
            old = _station_coords(old.sel(station=keep), meta)
            ds = xr.concat([old, ds], dim="station", join="outer")
        ds = ds.sortby("station")
        # concat may reorder wl_type / constituent alphabetically
        ds = ds.reindex(wl_type=[w for w in WL_TYPES if w in set(ds.wl_type.values)])
        if "constituent" in ds.dims:
            ds = ds.reindex(constituent=[c for c in TIDAL_SUMMED_CONSTITUENTS
                                         if c in set(ds.constituent.values)])
    if "extreme_observed" in ds:
        ds.attrs["surge_extreme_quantile"] = SURGE_EXTREME_QUANTILE
        ds.attrs["surge_extreme_cluster_hours"] = SURGE_EXTREME_CLUSTER
        ds.attrs["surge_extreme_definition"] = "seastats.match_extremes on unaligned surge series"
    if "extreme_twl_observed" in ds:
        ds.attrs["twl_extreme_window_hours"] = TWL_EXTREME_WINDOW
        ds.attrs["twl_extreme_definition"] = (
            "independent observed/model total water level maxima within +/-12 hours "
            "of the observed surge peak"
        )
        ds.attrs["twl_at_surge_definition"] = (
            "observed total water level and model total water level linearly interpolated "
            "to the observed surge-peak time, without extrapolation"
        )
    store.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(store, mode="w", consolidated=False)
    return store


# ── views on the stored cube ────────────────────────────────────────────────────


def load_stats(store: pathlib.Path = STATS_STORE) -> xr.Dataset:
    """Open the stats Zarr store fully in memory (a few MB for ~1000 stations)."""
    store = pathlib.Path(store)
    if not store.exists():
        raise FileNotFoundError(f"stats store not found: {store}")
    return xr.open_zarr(store, consolidated=False).load()


def stats_to_geodataframe(
    ds: xr.Dataset,
    wl_type: str | None = None,
    source: str | None = None,
) -> pd.DataFrame:
    """Flatten the stats cube to one row per station for geo-scatter plotting.

    Metrics become columns, so the result drops straight into
    ``hvplot.points(x="lon", y="lat", c="rmsd", geo=True)``. Select a single
    ``wl_type``/``source`` to get exactly one row per station.
    """
    sub = ds
    if wl_type is not None:
        sub = sub.sel(wl_type=wl_type)
    if source is not None:
        sub = sub.sel(source=source)
    wide = sub["value"].to_dataset(dim="metric")
    # carry the per-series diagnostics alongside the metric columns
    for v in ("n_samples", "start", "end"):
        if v in sub:
            wide[v] = sub[v]
    # amplitude/phase live on the constituent dim and would multiply the rows
    wide = wide.drop_dims("constituent", errors="ignore")
    df = wide.to_dataframe().reset_index()
    return df.dropna(axis=1, how="all")


def stats_to_taylor(
    da: xr.DataArray | xr.Dataset,
) -> pd.DataFrame:
    """Station x diagram-metric frame from ``ds.sel(wl_type=..., source=...)``."""
    if isinstance(da, xr.Dataset):
        val = da["value"]
        n_samples = da["n_samples"] if "n_samples" in da else None
    else:
        val = da
        n_samples = None
    metrics = [m for m in TAYLOR_METRICS if m in set(val.metric.values)]
    ds = val.sel(metric=metrics).to_dataset(dim="metric")
    if n_samples is not None:
        ds["n_samples"] = n_samples
    df = ds.to_dataframe().reset_index()
    return df.reset_index(drop=True)
