"""Tidal part: harmonic analysis, FES reference and harmonic (tidal) metrics.

Harmonic analysis is delegated to `detide` (oceanmodeling/detide) so that obs,
FES and every model go through one peer-reviewed, traceable estimator.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pyTMD
import pyTMD.io
import pyTMD.io.dataset  # noqa: F401
import timescale
import xarray as xr
from detide.constants import NOAA as NOAA_CONSTITUENTS
from pytides2.tide import Tide

from ._constants import FES_DIR
from ._constants import FES_MODEL
from ._constants import RESAMPLE_DETIDE
from ._constants import TIDAL_FOCUS_CONSTITUENTS
from ._constants import TIDAL_SUMMED_CONSTITUENTS
from ._utils import station_meta

FULL = NOAA_CONSTITUENTS  # detide.constants.NOAA == pytides2.constituent.noaa (37)


# ── harmonic analysis (delegated to detide) ─────────────────────────────────────


def split_tide_surge_coefs(ts: pd.Series, constituents) -> tuple[pd.Series, pd.Series, Tide]:
    from detide.detide import pytides_get_coefs
    from detide.detide import pytides_surge
    from detide.detide import resample

    ts = ts.dropna()
    coefs = pytides_get_coefs(resample(ts, RESAMPLE_DETIDE), constituents)
    surge = pytides_surge(ts, coefs)
    return ts - surge, surge, coefs


def tide_constituents(tide: Tide) -> dict[str, dict[str, float]]:
    """Return {constituent_name: {"amplitude": ..., "phase": ...}} from a fitted pytides Tide.

    Names are uppercased to match CONSTITUENTS convention.
    Phase is in degrees.
    """
    return {
        m.name.upper(): {"amplitude": float(a), "phase": float(p)}
        for m, a, p in zip(tide.model["constituent"], tide.model["amplitude"], tide.model["phase"])
    }


def _norm_constituents(constituents) -> list[str]:
    """Normalize a constituent list to uppercase name strings.

    Accepts pytides ``BaseConstituent`` objects (``FULL``/``SHORT``/``BCTIDE``)
    or plain strings, and returns uppercase names matching the keys produced by
    :func:`tide_constituents` and ``CATEGORY_MAP``. Duplicates dropped, order kept.
    """
    out: list[str] = []
    for c in constituents:
        name = (c if isinstance(c, str) else getattr(c, "name", str(c))).upper()
        if name not in out:
            out.append(name)
    return out


# ── FES reference tide ──────────────────────────────────────────────────────────

def load_fes_grid(directory: str | pathlib.Path = FES_DIR, model: str = FES_MODEL) -> xr.Dataset:
    return pyTMD.io.model(directory).from_database(model).open_dataset(group="z", chunks={})


def _extract_hc(fes: xr.Dataset, lon, lat) -> xr.Dataset:
    lon = np.atleast_1d(np.asarray(lon, dtype=float))
    lat = np.atleast_1d(np.asarray(lat, dtype=float))
    x, y = fes["x"].values, fes["y"].values
    dx, dy = x[1] - x[0], y[1] - y[0]
    nx, ny = x.size, y.size
    fx = (lon % 360.0) / dx
    fy = (lat - y[0]) / dy
    ix0 = np.floor(fx).astype(int)
    iy0 = np.clip(np.floor(fy).astype(int), 0, ny - 2)
    wx, wy = fx - ix0, np.clip(fy - iy0, 0.0, 1.0)
    ix0 %= nx
    ix = np.stack([ix0, (ix0 + 1) % nx], axis=1)  # (point, 2)
    iy = np.stack([iy0, iy0 + 1], axis=1)  # (point, 2)
    # corner order: y0x0, y0x1, y1x0, y1x1
    w = np.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx], axis=1)

    cons = fes.tmd.constituents
    shape = (lon.size, 2, 2)
    sub = fes[cons].isel(
        y=xr.DataArray(np.broadcast_to(iy[:, :, None], shape), dims=("point", "cy", "cx")),
        x=xr.DataArray(np.broadcast_to(ix[:, None, :], shape), dims=("point", "cy", "cx")),
    ).compute()
    z = sub.to_dataarray("constituent").transpose("point", "constituent", "cy", "cx").values
    z = z.reshape(lon.size, len(cons), 4)
    ok = np.isfinite(z)
    wz = w[:, None, :] * ok
    den = wz.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        hc = np.where(den > 0, (np.where(ok, z, 0) * wz).sum(-1) / den, np.nan)
    out = xr.Dataset(
        {c: ("point", hc[:, k]) for k, c in enumerate(cons)},
        coords={"lon": ("point", lon), "lat": ("point", lat)},
    )
    for c in cons:
        out[c].attrs["units"] = "meter"
    return out


def _predict_tide(hc: xr.Dataset, t: pd.DatetimeIndex, max_bytes: float = 2e8) -> np.ndarray:
    npt = hc.sizes["point"]
    step = max(1000, int(max_bytes / (npt * len(hc.tmd.constituents) * 8)))
    out = np.empty((npt, len(t)))
    for i in range(0, len(t), step):
        ts = timescale.from_datetime(t[i : i + step])
        kw = dict(deltat=ts.tt_ut1, corrections="FES")
        tide = hc.tmd.predict(ts.tide, **kw) + hc.tmd.infer(ts.tide, **kw)
        out[:, i : i + step] = np.atleast_2d(tide.transpose("point", ...).values)
    return out


def _station_hc(station: str, fes: xr.Dataset) -> xr.Dataset:
    st = station_meta(station)
    lon, lat = float(st.lon.values[0]), float(st.lat.values[0])
    hc = _extract_hc(fes, lon, lat)
    if not np.isfinite(hc.to_dataarray("c").values).any():
        raise ValueError(f"no FES data around '{station}' (lon={lon:.3f}, lat={lat:.3f}): land or outside the model")
    return hc


def get_fes_series_grid(station: str, fes: xr.Dataset, start: str, end: str) -> pd.Series:
    hc = _station_hc(station, fes)
    print(f"FES bilinear at lon={float(hc.lon[0]):.4f}, lat={float(hc.lat[0]):.4f}")
    t = pd.date_range(start, end, freq="600s")
    return pd.Series(_predict_tide(hc, t)[0], index=t)


def get_fes_constituents_grid(station: str, fes: xr.Dataset) -> dict[str, dict[str, float]]:
    sel = _station_hc(station, fes)
    result = {}
    for var in sel.data_vars:
        val = complex(sel[var].values.flat[0])
        result[var.upper()] = {
            "amplitude": abs(val),
            "phase": float(-np.degrees(np.angle(val))) % 360,
        }
    return result


# ── harmonic (tidal) metrics -- closed-form functions of the stored constants ───
def const_to_frame(
    const: dict[str, dict[str, float]],
    constituents: list[str] | None = None,
) -> pd.DataFrame:
    """Reindex a ``{constituent: {"amplitude", "phase"}}`` dict onto a fixed axis.

    Missing constituents are filled with zero amplitude / zero phase, the same
    convention as ``auto_reports._tide.reduce_coef_to_fes``: a constituent the
    analysis could not resolve contributes nothing to the tide.
    """
    constituents = TIDAL_SUMMED_CONSTITUENTS if constituents is None else constituents
    return pd.DataFrame(
        [
            {
                "amplitude": const.get(c, {}).get("amplitude", 0.0),
                "phase": const.get(c, {}).get("phase", 0.0),
            }
            for c in constituents
        ],
        index=pd.Index(constituents, name="constituent"),
        dtype="float64",
    )


def pair_frame(
    obs_const: dict[str, dict[str, float]],
    sim_const: dict[str, dict[str, float]],
    constituents: list[str] | None = None,
) -> pd.DataFrame:
    """Stack obs/sim constants into a ``(constituent, method)`` MultiIndex frame.

    This is the input shape expected by :func:`compute_rss` and
    :func:`complex_rmse` (identical to the ``auto_reports._tide`` convention).
    """
    df = pd.concat(
        {
            "obs": const_to_frame(obs_const, constituents),
            "sim": const_to_frame(sim_const, constituents),
        }
    )
    df.index.names = ["method", "constituent"]
    return df.swaplevel().sort_index()


def assign_complex(df: pd.DataFrame) -> pd.DataFrame:
    """Add the complex harmonic constant ``H = A exp(i phi)`` (phi in radians)."""
    df = df.copy()
    df.loc[:, "phi_rad"] = np.deg2rad(df["phase"])
    df.loc[:, "H"] = df["amplitude"] * np.exp(1j * df["phi_rad"])
    return df


def wrap_phase_diff(d):
    """Wrap a phase difference onto ``[-180, 180)`` degrees."""
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


def compute_rss(df: pd.DataFrame, param: str, a: str, b: str) -> float:
    """Residual sum of squares of ``param`` between methods ``a`` and ``b`` [m^2]."""
    df_ = df[param].unstack(level="method")
    df_["rss"] = (df_[a] - df_[b]) ** 2
    return float(df_["rss"].sum())


def complex_rmse(df: pd.DataFrame) -> float:
    """Vector (complex) RMSE over the constituent set: ``sqrt(mean(|H_sim - H_obs|^2))`` [m].

    Captures amplitude and phase error in a single number. ``df`` must carry the
    ``H`` column from :func:`assign_complex`.
    """
    H = df["H"].unstack("method")
    dH = H["sim"] - H["obs"]
    return float(np.sqrt(np.mean(np.abs(dH) ** 2)))


def constituent_rmse(df: pd.DataFrame) -> pd.Series:
    """Per-constituent vector RMSE ``sqrt(0.5 |H_sim - H_obs|^2)`` [m].

    The 1/2 factor is the standard harmonic convention (RMS of the error
    oscillation over one cycle), matching ``auto_reports._tide.table_tide_rmse``.
    """
    H = df["H"].unstack("method")
    return np.sqrt(0.5 * np.abs(H["sim"] - H["obs"]) ** 2)


def compute_tidal_stats(
    station: str,
    constants: dict[str, dict[str, dict[str, float]]],
    constituents: list[str] | None = None,
    focus: tuple[str, ...] = TIDAL_FOCUS_CONSTITUENTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Harmonic metrics and raw constants for every source against ``obs``.

    Parameters
    ----------
    constants
        ``{source_name: {constituent: {"amplitude", "phase"}}}``; the entry keyed
        ``"obs"`` is the reference and is skipped as a source for the metrics.
    focus
        Constituents for which per-constituent metrics (``<C>_damp``,
        ``<C>_dpha``, ``<C>_rmse``) are emitted.

    Returns
    -------
    metrics
        Tidy frame sharing the schema of :func:`compute_full_stats`
        (``stats_type = "harmonic"``, ``wl_type = "tide"``, ``quantile = NaN``).
    consts
        Long frame ``station, source, constituent, amplitude, phase`` covering
        *all* sources including ``obs``, feeding the ``constituent``-dim variables.
    """
    constituents = TIDAL_SUMMED_CONSTITUENTS if constituents is None else constituents
    obs_const = constants.get("obs")
    if not obs_const:
        return pd.DataFrame(), pd.DataFrame()

    const_rows: list[pd.DataFrame] = []
    for source, const in constants.items():
        frame = const_to_frame(const, constituents).reset_index()
        frame.insert(0, "station", station)
        frame.insert(1, "source", source)
        const_rows.append(frame)
    consts = pd.concat(const_rows, ignore_index=True)

    rows: list[dict] = []
    for source, const in constants.items():
        if source == "obs" or not const:
            continue
        pair = assign_complex(pair_frame(obs_const, const, constituents))
        amp = pair["amplitude"].unstack("method")
        pha = pair["phase"].unstack("method")
        rmse_j = constituent_rmse(pair)
        values = {
            "rss_amp": compute_rss(pair, "amplitude", "sim", "obs"),
            "complex_rmse": complex_rmse(pair),
        }
        for c in focus:
            if c not in amp.index:
                continue
            values[f"{c}_damp"] = float(amp.loc[c, "sim"] - amp.loc[c, "obs"])
            values[f"{c}_dpha"] = float(wrap_phase_diff(pha.loc[c, "sim"] - pha.loc[c, "obs"]))
            values[f"{c}_rmse"] = float(rmse_j.loc[c])
        meta = dict(station=station, wl_type="tide", source=source,
                    stats_type="harmonic", quantile=np.nan)
        rows.extend({**meta, "metric": m, "value": float(v)} for m, v in values.items())

    return pd.DataFrame(rows), consts
