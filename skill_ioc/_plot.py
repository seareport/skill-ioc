"""Plotting: palettes, time-series helpers, bar charts, stats boxes and the figure builder."""
from __future__ import annotations

import pathlib
import textwrap

import holoviews as hv
import hvplot.pandas  # noqa: F401
import numpy as np
import pandas as pd
import panel as pn
from holoviews.util.transform import lon_lat_to_easting_northing

from ._constants import BARCHART_COMPARATIVE
from ._constants import BOXPLOT_OPTS
from ._constants import BOXPLOT_YLIMS
from ._constants import CMAP_CONTINUOUS
from ._constants import COLOR_FES
from ._constants import COLOR_OBS
from ._constants import CONSTITUENTS
from ._constants import FES_DIR
from ._constants import FES_MODEL
from ._constants import INVERTED_CMAP_METRICS
from ._constants import MAP_SIZE
from ._constants import MODEL_COLORS
from ._constants import MODELS_DIR
from ._constants import OPTS
from ._constants import RESAMPLE_STATS
from ._constants import STATSBOX
from ._constants import _constituent_to_category
from ._stats import compute_ts_stats
from ._storm_tracks import load_storm_spans
from ._storm_tracks import underlay_storm_spans
from ._tidal import FULL
from ._tidal import _norm_constituents
from ._tidal import compute_tidal_stats
from ._tidal import get_fes_constituents_grid
from ._tidal import get_fes_series_grid
from ._tidal import load_fes_grid
from ._tidal import split_tide_surge_coefs
from ._tidal import tide_constituents
from ._utils import split_station_id
from ._utils import station_page_name
from ._utils import station_meta
from ._utils import get_json_file
from ._utils import load_series
from ._utils import sim_on_obs

from detide.detide import resample as _detide_resample

pn.extension("tabulator")

# ── palettes ────────────────────────────────────────────────────────────────────


def _source_cmap(model_names: list[str]) -> list[str]:
    """Ordered color list for comparative plot: obs, fes, model1, model2, ..."""
    # return [COLOR_OBS] + [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(model_names))]
    return [COLOR_OBS, COLOR_FES] + [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(model_names))]


def _diff_cmap(model_names: list[str]) -> list[str]:
    """Ordered color list for relative plot: fes − obs, model1 − obs, model2 − obs, ..."""
    return [COLOR_FES] + [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(model_names))]


# ── time-series helpers ─────────────────────────────────────────────────────────


def break_gaps(
    s: pd.Series,
    max_gap: str | pd.Timedelta = pd.Timedelta(days=1),
    factor: float = 3.0,
) -> pd.Series:
    if len(s) < 3:
        return s
    dt = s.index.to_series().diff()
    thr = pd.Timedelta(max_gap) if max_gap is not None else factor * dt.median()
    gaps = np.flatnonzero((dt > thr).to_numpy())
    if gaps.size == 0:
        return s
    markers = s.index[gaps - 1] + (s.index[gaps] - s.index[gaps - 1]) / 2
    filler = pd.Series(np.nan, index=markers, name=s.name)
    return pd.concat([s, filler]).sort_index()


def _prep(s: pd.Series, value_name: str, gaps: bool = True) -> pd.Series:
    """Rename/label a series for plotting, optionally breaking lines over gaps."""
    s = s.copy()
    s.index.name = "time"
    s = s.rename(value_name)
    return break_gaps(s) if gaps else s


def _share_x_hook(shared: dict):
    """Bokeh hook linking the x-axis of plots living in separate Panel panes."""

    def hook(plot, element):  # noqa: ARG001
        fig = plot.handles["plot"]
        if shared.get("x_range") is None:
            shared["x_range"] = fig.x_range
        else:
            fig.x_range = shared["x_range"]

    return hook


# ── amplitude / phase bar charts ────────────────────────────────────────────────


def _var_label(var: str) -> str:
    """Human-readable axis label for a variable."""
    if var == "amplitude":
        return "Amplitude [m]"
    elif var == "phase":
        return "Phase [°]"
    else:
        raise ValueError(f"Unknown var: {var!r} (expected 'amplitude' or 'phase')")


def _build_constituent_df(
    obs_data: dict[str, dict[str, float]],
    fes_data: dict[str, dict[str, float]],
    model_data: dict[str, dict[str, dict[str, float]]],
    var: str = "amplitude",
    constituents: list[str] | None = None,
) -> pd.DataFrame:
    """Build a tidy DataFrame of constituent values for plotting.

    Parameters
    ----------
    obs_data, fes_data : {constituent: {"amplitude": ..., "phase": ...}}
    model_data : {model_name: {constituent: {"amplitude": ..., "phase": ...}}}
    var : "amplitude" or "phase"

    Returns DataFrame with columns: constituent, source, value, category, label
    """
    constituents = CONSTITUENTS if constituents is None else _norm_constituents(constituents)
    rows = []
    for c in constituents:
        cat = _constituent_to_category.get(c, "Other")
        label = f"{cat}\n{c}"
        # Always emit a row per source; use 0 when the constituent is missing
        rows.append(dict(constituent=c, source="obs", value=obs_data.get(c, {}).get(var, 0), category=cat, label=label))
        rows.append(dict(constituent=c, source="fes", value=fes_data.get(c, {}).get(var, 0), category=cat, label=label))
        for model_name, mdata in model_data.items():
            rows.append(dict(constituent=c, source=model_name, value=mdata.get(c, {}).get(var, 0), category=cat, label=label))
    return pd.DataFrame(rows)


def plot_comparative_amplitudes(
    obs_data: dict[str, dict[str, float]],
    fes_data: dict[str, dict[str, float]],
    model_data: dict[str, dict[str, dict[str, float]]],
    var: str = "amplitude",
    constituents: list[str] | None = None,
    color_list: list[str] | None = None,
):
    """Horizontal grouped bar chart comparing obs / fes / model values side-by-side.

    ``var`` selects "amplitude" (log-scaled) or "phase" (linear, degrees).
    """
    constituents = CONSTITUENTS if constituents is None else _norm_constituents(constituents)
    df = _build_constituent_df(obs_data, fes_data, model_data, var, constituents)
    # df = _build_constituent_df(obs_data, model_data, var, constituents)
    if df.empty:
        return hv.Div(f"<i>no {var} data</i>")

    if color_list is None:
        color_list = _source_cmap(list(model_data.keys()))

    vlabel = _var_label(var)
    label_order = [f"{_constituent_to_category.get(c, 'Other')}\n{c}" for c in constituents][::-1]
    df["label"] = pd.Categorical(df["label"], categories=label_order, ordered=True)

    # Log scale only for amplitude (positive values); linear for phase
    # use_log = var == "amplitude"
    hvplot_kwargs: dict = dict(
        y="value",
        x="label",
        by="source",
        ylabel=vlabel,
        xlabel="Tidal Constituent",
        grid=True,
        color=color_list,
        title=f"Tidal {vlabel}: Obs / FES / Models",
        legend="bottom_right",
    )
    opts_kwargs: dict = dict(
        **BARCHART_COMPARATIVE,
        default_tools=["pan"],
        fontsize={"title": 12, "labels": 11, "xticks": 7, "yticks": 7},
        line_color=None,
        show_legend=True,
        bar_width=0.8,
        shared_axes=False,
    )

    # if use_log:
    #     amp_floor = 1e-5
    #     df["value"] = df["value"].clip(lower=amp_floor)
    #     hvplot_kwargs["logx"] = True
    #     opts_kwargs["xlim"] = (amp_floor, None)

    return df.hvplot.barh(**hvplot_kwargs).opts(**opts_kwargs)


def plot_relative_amplitudes(
    obs_data: dict[str, dict[str, float]],
    fes_data: dict[str, dict[str, float]],
    model_data: dict[str, dict[str, dict[str, float]]],
    var: str = "amplitude",
    constituents: list[str] | None = None,
    color_list: list[str] | None = None,
):
    """Horizontal bar chart of constituent differences relative to obs (tide gauge).

    Shows (fes - obs) and (model_i - obs) for each constituent.
    ``var`` selects "amplitude" or "phase".
    """
    constituents = CONSTITUENTS if constituents is None else _norm_constituents(constituents)
    if color_list is None:
        color_list = _diff_cmap(list(model_data.keys()))

    vlabel = _var_label(var)
    records = []
    for c in constituents:
        cat = _constituent_to_category.get(c, "Other")
        label = f"{cat}\n{c}"
        obs_v = obs_data.get(c, {}).get(var, 0)
        fes_v = fes_data.get(c, {}).get(var, 0)
        records.append(dict(label=label, source="fes \u2212 obs", diff=fes_v - obs_v))
        for model_name, mdata in model_data.items():
            model_v = mdata.get(c, {}).get(var, 0)
            records.append(dict(label=label, source=f"{model_name} \u2212 obs", diff=model_v - obs_v))

    df = pd.DataFrame(records)
    if df.empty:
        return hv.Div(f"<i>no {var} data</i>")

    # Reverse so the first constituent is at the top
    label_order = [f"{_constituent_to_category.get(c, 'Other')}\n{c}" for c in constituents][::-1]
    df["label"] = pd.Categorical(df["label"], categories=label_order, ordered=True)

    return df.hvplot.barh(
        y="diff",
        x="label",
        by="source",
        ylabel=f"Δ {vlabel}",
        xlabel="Tidal Constituent",
        grid=True,
        title=f"{vlabel}: difference vs Obs (reference)",
        legend="bottom_right",
        stacked=False,
        color=color_list,
    ).opts(
        **BARCHART_COMPARATIVE,
        shared_axes=False,
        default_tools=["pan"],
        fontsize={"title": 12, "labels": 11, "xticks": 7, "yticks": 7},
    )


# ── seastats text boxes ─────────────────────────────────────────────────────────


def stats_div(title: str, df: pd.DataFrame, colors: dict[str, str]) -> pn.pane.HTML:
    """Render a stats DataFrame (metrics x sources) as an HTML text box."""
    if df.empty:
        return pn.pane.HTML(f"<i>no stats for {title}</i>", **STATSBOX)

    head = "".join(
        f'<th style="color:{colors.get(c, "#333")};text-align:right;padding:1px 4px">{c}</th>'
        for c in df.columns
    )
    body = ""
    for metric, row in df.iterrows():
        cells = "".join(
            f'<td style="text-align:right;padding:1px 4px">'
            f'{"" if pd.isna(v) else f"{v:.3f}"}</td>'
            for v in row
        )
        body += (
            f'<tr><td style="padding:1px 4px;font-weight:600">{metric}</td>{cells}</tr>'
        )

    html = f"""
    <div style="font-family:monospace;font-size:11px;padding:4px">
      <div style="font-weight:700;font-size:12px;margin-bottom:4px">{title}
        &mdash; seastats vs obs</div>
      <table style="border-collapse:collapse">
        <tr><th style="text-align:left;padding:1px 4px">metric</th>{head}</tr>
        {body}
      </table>
    </div>
    """
    return pn.pane.HTML(html, **STATSBOX)


# ── plots over the whole stats store (dashboard) ─────────────────────────────


def _no_data(what: str):
    return hv.Div(f"<i>no data: {what}</i>")


def plot_metric_map(df: pd.DataFrame, metric: str, title: str | None = None, label: str | None = None):
    """One metric per station on a tile map; colour limits = 2-98th percentile.

    ``df`` is the output of :func:`skill_ioc._stats.stats_to_geodataframe`
    (one row per station, metrics as columns); ``label`` replaces the metric name in the
    colorbar and hover.
    """
    label = label or metric
    cmap = f"{CMAP_CONTINUOUS}_r" if metric in INVERTED_CMAP_METRICS else CMAP_CONTINUOUS
    if metric not in df.columns or df[metric].notna().sum() == 0:
        return _no_data(f"'{metric}' for this selection")
    d = df.dropna(subset=[metric])
    lo, hi = np.nanpercentile(d[metric], [2, 98])
    if not hi > lo:  # constant (or single-station) metric
        lo, hi = lo - 0.5, hi + 0.5
    x, y = lon_lat_to_easting_northing(d.lon.to_numpy(), d.lat.to_numpy())
    points = hv.Points(
        d.assign(x=x, y=y),
        kdims=[hv.Dimension("x", label="Longitude"), hv.Dimension("y", label="Latitude")],
        vdims=[metric, "station", "location", "ocean"],
    ).opts(
        color=metric, cmap=cmap, clim=(float(lo), float(hi)), colorbar=True, clabel=label,
        size=10, line_color="k", tools=["pan", "wheel_zoom", "hover", "tap"],
        active_tools=["pan", "wheel_zoom", "tap"],
        hover_tooltips=[("station", "@station"), ("location", "@location"), ("ocean", "@ocean"), (label, f"@{metric}")],
    )
    return (hv.element.tiles.OSM() * points).opts(
        title=title or f"{label} - {len(d)} stations", data_aspect=1, **MAP_SIZE,
    )


def plot_metric_boxes(
    df: pd.DataFrame, metrics: list[str], names: dict[str, str] | None = None,
    box_opts: dict | None = None, ylims: dict[str, tuple[float, float]] | None = None,
):
    """One boxplot per metric (title carries the median); metrics without data are skipped.

    ``names`` maps a metric to the full name used in its title; ``box_opts`` and ``ylims``
    replace ``BOXPLOT_OPTS`` and ``BOXPLOT_YLIMS``.
    """
    plots = []
    for m in metrics:
        if m not in df.columns or df[m].notna().sum() == 0:
            continue
        name = textwrap.fill(names[m], 16) if names and m in names else m
        title = f"{name}\nmedian:{df[m].median():.3f}"
        ylim = (ylims or BOXPLOT_YLIMS).get(m)
        if m.startswith(("R1_", "R3_")):
            ylim = (0, 1) if "_abs_" in m else (-1, 1)
        opts = dict(title=title, **({"ylim": ylim} if ylim is not None else {}))
        plots.append(df.hvplot.box(y=m, **(box_opts or BOXPLOT_OPTS)).opts(**opts))
    if not plots:
        return _no_data("none of the selected metrics for this selection")
    ncols = len(metrics)
    return hv.Layout(plots).cols(ncols).opts(shared_axes=False)


# ── main figure builder ─────────────────────────────────────────────────────────


def build_figure(
    station,
    models,
    start,
    end,
    const,
    average: bool = False,
    fes_dir: pathlib.Path = FES_DIR,
    include_stats: bool = True,
):
    meta = station_meta(station).iloc[0]
    location = meta.location

    json_file = get_json_file(station)
    if json_file is None:
        raise FileNotFoundError(f"No observation parquet found for '{station}'")
    obs = load_series(json_file, start, end, obs=True)
    if obs.dropna().empty:
        raise ValueError(f"no valid observations for '{station}' between {start} and {end}")
    obs_mean = np.nanmean(obs)
    print(f"decomposing observations ({len(obs)} samples), from {start} to {end}")
    obs_tide, obs_surge, obs_tide_coefs = split_tide_surge_coefs(obs, const)
    if average:
        obs_surge = _detide_resample(obs_surge.dropna(), RESAMPLE_STATS)
        obs_tide = _detide_resample(obs_tide.dropna(), RESAMPLE_STATS)
        obs = _detide_resample(obs.dropna(), RESAMPLE_STATS)

    twl_plot = _prep(obs, "twl").hvplot(label="obs", color=COLOR_OBS)
    tide_plot = _prep(obs_tide, "tide").hvplot(label="obs", color=COLOR_OBS)
    surge_plot = _prep(obs_surge, "surge").hvplot(label="obs", color=COLOR_OBS)
    try:
        storm_spans = load_storm_spans(
            start, end, latitude=float(meta.lat), longitude=float(meta.lon),
        )
    except Exception as exc:  # noqa: BLE001 - an unavailable catalogue must not hide the comparison
        print(f"skipping storm-window shading ({exc})")
        storm_spans = pd.DataFrame()

    # Collect constituent data (amplitude + phase) for the bar charts
    obs_const = tide_constituents(obs_tide_coefs)
    fes_const: dict[str, dict[str, float]] = {}
    model_const: dict[str, dict[str, dict[str, float]]] = {}

    # Series collected per panel for the seastats text boxes
    twl_sims: dict[str, pd.Series] = {}
    tide_sims: dict[str, pd.Series] = {}
    surge_sims: dict[str, pd.Series] = {}
    colors: dict[str, str] = {"obs": COLOR_OBS, "FES": COLOR_FES}

    # FES overlay + constituent extraction
    try:
       fes_grid = load_fes_grid(fes_dir, FES_MODEL)
       fes = get_fes_series_grid(station, fes_grid, start, end) + obs_mean
       fes, obs_ = sim_on_obs(fes, obs)
       tide_plot *= _prep(fes, "tide").hvplot(label="FES", color=COLOR_FES, line_dash="dashed")
       fes_const = get_fes_constituents_grid(station, fes_grid)
       tide_sims["FES"] = fes
    except Exception as exc:  # noqa: BLE001
       print(f"skipping FES ({exc})")

    for i, model in enumerate(models):
        sim = load_series(MODELS_DIR / model / f"IOC-{split_station_id(station)[0]}.parquet", start, end)
        sim = sim - (np.nanmean(sim) - obs_mean)
        print(f"decomposing model '{model}' ({len(sim)} samples)...")
        sim_tide, sim_surge, sim_tide_coefs = split_tide_surge_coefs(sim, const)
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        twl_plot *= _prep(sim, "twl").hvplot(label=model, color=color)
        tide_plot *= _prep(sim_tide, "tide").hvplot(label=model, color=color)
        surge_plot *= _prep(sim_surge, "surge").hvplot(label=model, color=color, ylim=(-1, 1))
        model_const[model] = tide_constituents(sim_tide_coefs)
        twl_sims[model] = sim
        tide_sims[model] = sim_tide
        surge_sims[model] = sim_surge
        colors[model] = color

    # ── Time-series layout opts ──────────────────────────────────────────
    twl_opts = {**OPTS, **{"title": f"Station '{location}' - TWL", "ylabel": "Water Level (m)"}}
    tide_opts = {**OPTS, **{"title": f"Station '{location}' - tide only", "ylabel": "Water Level (m)"}}
    surge_opts = {**OPTS, **{"title": f"Station '{location}' - surge", "ylabel": "Residual (m)"}}
    twl_plot = underlay_storm_spans(twl_plot, storm_spans).opts(**twl_opts)
    tide_plot = underlay_storm_spans(tide_plot, storm_spans).opts(**tide_opts)
    surge_plot = underlay_storm_spans(surge_plot, storm_spans).opts(**surge_opts)

    # Panel Rows break holoviews' Layout axis linking → share the x_range manually
    shared_x: dict = {}
    twl_plot = twl_plot.opts(hooks=[_share_x_hook(shared_x)])
    tide_plot = tide_plot.opts(hooks=[_share_x_hook(shared_x)])
    surge_plot = surge_plot.opts(hooks=[_share_x_hook(shared_x)])

    # ── Amplitude & phase bar charts ─────────────────────────────────────
    comp_amp_plot = plot_comparative_amplitudes(obs_const, fes_const, model_const, var="amplitude")
    comp_phase_plot = plot_comparative_amplitudes(obs_const, fes_const, model_const, var="phase")
    rel_amp_plot = plot_relative_amplitudes(obs_const, fes_const, model_const, var="amplitude")
    rel_phase_plot = plot_relative_amplitudes(obs_const, fes_const, model_const, var="phase")

    # ── Compose layout ───────────────────────────────────────────────────
    storm_note = pn.pane.Markdown(
        "*Grey bands show the full start–end span of tracks passing within 10° (CDS) or 5° "
        "(IBTrACS) of the station in the "
        "[compiled global storm archive](https://doi.org/10.5281/zenodo.24130859). "
        "Hover over a band for its name and dates.*",
        margin=(0, 10),
    )

    if include_stats:
        # ── seastats text boxes (one per time-series panel) ──────────────
        twl_div = stats_div("TWL", compute_ts_stats(obs, twl_sims), colors)
        tide_div = stats_div("Tide only", compute_ts_stats(obs_tide, tide_sims), colors)
        surge_div = stats_div("Surge only", compute_ts_stats(obs_surge, surge_sims), colors)

        # All harmonic constants keyed by source, for the tidal metrics + export
        all_constants = {"obs": obs_const, "FES": fes_const, **model_const}
        tidal_stats, tidal_consts = compute_tidal_stats(station, all_constants)
        harm_div = stats_div(
            "Tide harmonics",
            (
                tidal_stats.pivot(index="metric", columns="source", values="value")
                if not tidal_stats.empty else pd.DataFrame()
            ),
            colors,
        )
        ts_col = pn.Column(
            storm_note,
            pn.Row(twl_plot, twl_div),
            pn.Row(tide_plot, tide_div, harm_div),
            pn.Row(surge_plot, surge_div),
        )
    else:
        tidal_stats = pd.DataFrame()
        tidal_consts = pd.DataFrame()
        ts_col = pn.Column(
            storm_note,
            twl_plot,
            tide_plot,
            surge_plot,
        )

    tidal_row = pn.Row(
        comp_amp_plot,
        comp_phase_plot,
        rel_amp_plot,
        rel_phase_plot,
    )

    pane = pn.Tabs(
        ("Time series", ts_col),
        ("Tidal amplitudes", tidal_row),
    )

    # All series keyed by water-level type, for the full stats export
    all_series = {
        "twl": {"obs": obs, **twl_sims},
        "tide": {"obs": obs_tide, **tide_sims},
        "surge": {"obs": obs_surge, **surge_sims},
    }
    return pane, all_series, tidal_stats, tidal_consts


def export_station_page(
    station: str,
    models: list[str],
    start: str,
    end: str,
    html_dir: pathlib.Path,
    fes_dir: pathlib.Path = FES_DIR,
) -> pathlib.Path:
    """Build the per-station figure and save it as a static page; return its path.

    Same time-series and tidal-amplitude tabs as ``skill-ioc assess`` without the
    seastats / harmonic stats boxes, and nothing is written to the stats store.
    """
    # sorted so the same selection always gives the same file *and* the same colours
    models = sorted(models)
    pane, *_ = build_figure(
        station, models, start, end, const=FULL, fes_dir=fes_dir, include_stats=False,
    )
    html_dir.mkdir(parents=True, exist_ok=True)
    output = html_dir / station_page_name(station, models, start, end)
    # write next to the target then rename, so a reader never sees a half-written page
    partial = output.with_name(f".{output.stem}.part.html")
    pane.save(partial, title=station)
    partial.replace(output)
    return output
