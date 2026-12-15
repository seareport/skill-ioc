from __future__ import annotations

from typing import Any

import colorcet as cc
import numpy as np
import pandas as pd
from bokeh.models import HoverTool, Legend
from multimetricdiagram import bokeh as mmd_bokeh
from multimetricdiagram.bokeh import taylor as mmd_taylor

from ._constants import (
    CMAP_CATEGORICAL,
    CMAP_CONTINUOUS,
    DEFAULT_DIAGRAM_TYPE,
    DIAGRAM_TYPES,
    TAYLOR_METRICS,
    TAYLOR_SIZE,
)

_MARKER_STYLE: dict[str, Any] = {
    "size": 7,
    "line_width": 1.1,
    "marker_line_width": 1.5,
    "alpha": 0.75,
}
_HOVER_EXTRA_CATEGORICAL = (("Location", "location"), ("Country", "country"), ("Sector", "sector"))
_HOVER_EXTRA_CONTINUOUS = (
    ("Location", "location"),
    ("Country", "country"),
    ("Ocean", "ocean"),
    ("Sector", "sector"),
)


def dataframe_to_metrics(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, float | int]]]:
    if df.empty or not all(col in df.columns for col in TAYLOR_METRICS):
        return df.iloc[0:0].copy(), []

    valid = np.ones(len(df), dtype=bool)
    for col in TAYLOR_METRICS:
        valid &= np.isfinite(df[col].to_numpy(dtype=float))
    valid &= df["obs_std"].to_numpy(dtype=float) > 0.0
    valid &= df["sim_std"].to_numpy(dtype=float) >= 0.0

    filtered = df.loc[valid].reset_index(drop=True)
    if filtered.empty:
        return filtered, []

    has_n = "n_samples" in filtered.columns
    metrics: list[dict[str, float | int]] = []
    for row in filtered.itertuples(index=False):
        n_raw = getattr(row, "n_samples", np.nan) if has_n else np.nan
        if np.isfinite(n_raw) and n_raw >= 2:
            n = int(round(float(n_raw)))
            # seastats uses ddof=1 for sim_std/obs_std and ddof=0 for urmsd/rmsd
            scale = float(np.sqrt((n - 1.0) / n))
        else:
            n = 2
            scale = 1.0

        msd = float(row.sim_std) * scale
        osd = float(row.obs_std) * scale
        cc_val = float(np.clip(row.cc, -1.0, 1.0))
        urmsd = float(row.urmsd)
        rmsd = float(row.rmsd)
        mb = float(row.mb)

        k = msd / osd
        sdq = float(np.hypot(msd, osd))
        vs = float(2.0 * msd * osd / (msd**2 + osd**2))

        if not (
            np.isclose((urmsd / osd) ** 2, k**2 + 1.0 - 2.0 * k * cc_val)
            and np.isclose((rmsd / osd) ** 2, (urmsd / osd) ** 2 + (mb / osd) ** 2)
            and np.isclose((urmsd / sdq) ** 2, 1.0 - vs * cc_val)
        ):
            urmsd = float(np.sqrt(max(0.0, msd**2 + osd**2 - 2.0 * msd * osd * cc_val)))
            rmsd = float(np.hypot(urmsd, mb))

        vd = float(np.sign(msd - osd) * (1.0 - vs))
        mb_on_sdq = mb / sdq
        metrics.append(
            {
                "MSD": msd,
                "OSD": osd,
                "CC": cc_val,
                "RMSD": rmsd,
                "URMSD": urmsd,
                "MB": mb,
                "n": n,
                "ddof": 0,
                "MSDonOSD": k,
                "RMSDonOSD": rmsd / osd,
                "URMSDonOSD": urmsd / osd,
                "MBonOSD": mb / osd,
                "SDQ": sdq,
                "RMSDonSDQ": rmsd / sdq,
                "URMSDonSDQ": urmsd / sdq,
                "MBonSDQ": mb_on_sdq,
                "VS": vs,
                "VD": vd,
                "DIAS": vs * cc_val - mb_on_sdq**2,
            }
        )
    return filtered, metrics


def _hover_data(
    df: pd.DataFrame,
    fields: tuple[tuple[str, str], ...],
) -> dict[str, list[Any]] | None:
    data = {
        label: df[col].fillna("").astype(str).tolist()
        for label, col in fields
        if col in df.columns
    }
    return data or None


def _relabel_marker_hover(
    polar: Any,
    marker_renderers: list[Any],
    *,
    group_label: str | None = None,
) -> None:
    renderer_set = set(marker_renderers)
    marker_hovers = [
        tool
        for tool in polar.tools
        if isinstance(tool, HoverTool) and tool.renderers and set(tool.renderers) <= renderer_set
    ]
    if not marker_hovers:
        return
    primary = marker_hovers[0]
    primary.renderers = list(marker_renderers)
    if isinstance(primary.tooltips, list):
        renamed = []
        for name, val in primary.tooltips:
            if name == "Label" and val == "@label":
                renamed.append(("Station", val))
            elif group_label is not None and name == "Group" and val == "@group":
                renamed.append((group_label, val))
            else:
                renamed.append((name, val))
        primary.tooltips = renamed
    if len(marker_hovers) > 1:
        drop = set(marker_hovers[1:])
        polar.tools = [tool for tool in polar.tools if tool not in drop]


def _move_legend_right(polar: Any, title: str) -> None:
    legend = next((item for item in polar.above if isinstance(item, Legend)), None)
    if legend is None:
        return
    polar.above.remove(legend)
    legend.orientation = "vertical"
    legend.title = title
    polar.add_layout(legend, "right")


def skill_diagram(
    df: pd.DataFrame,
    *,
    diagram: str = DEFAULT_DIAGRAM_TYPE,
    colouring: str = "ocean",
    title: str | None = None,
    width: int = TAYLOR_SIZE["width"],
    cmap_categorical: str = CMAP_CATEGORICAL,
    cmap_continuous: str = CMAP_CONTINUOUS,
) -> Any | None:
    if diagram not in DIAGRAM_TYPES:
        raise ValueError(f"Unknown diagram type {diagram!r}; expected one of {DIAGRAM_TYPES}")

    filtered, metrics = dataframe_to_metrics(df)
    if not metrics:
        return None

    if diagram == "Taylor diagram":
        fig = mmd_taylor.make_figure(metrics=metrics, width=width, title=title)
        add_fn = mmd_taylor.add_markersticks
        polar = fig
    else:
        fig = mmd_bokeh.make_figure(width=width, title=title)
        add_fn = mmd_bokeh.add_markersticks
        polar = mmd_bokeh.get_polar_figure(fig)

    has_station = "station" in filtered.columns

    if colouring == "ocean" and "ocean" in filtered.columns:
        palette = list(cc.palette[cmap_categorical])
        oceans = filtered["ocean"].fillna("unknown").astype(str)
        marker_renderers: list[Any] = []
        for i, (ocean, grp) in enumerate(filtered.groupby(oceans, sort=True)):
            idx = grp.index.to_numpy()
            grp_metrics = [metrics[j] for j in idx]
            labels = grp["station"].astype(str).tolist() if has_station else None
            res = add_fn(
                fig,
                grp_metrics,
                labels=labels,
                group=str(ocean),
                style={**_MARKER_STYLE, "color": palette[i % len(palette)]},
                hover_data=_hover_data(grp, _HOVER_EXTRA_CATEGORICAL),
            )
            marker_renderers.append(res.markers)
        _relabel_marker_hover(polar, marker_renderers, group_label="Ocean")
        _move_legend_right(polar, title="Ocean")
        return fig

    values = filtered[colouring].to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if len(finite):
        lo, hi = np.nanpercentile(finite, [2, 98])
        vmin, vmax = (float(lo), float(hi)) if hi > lo else (None, None)
    else:
        vmin, vmax = None, None

    color_by: str | np.ndarray = "CC" if colouring == "cc" else values
    labels = filtered["station"].astype(str).tolist() if has_station else None
    res = add_fn(
        fig,
        metrics,
        labels=labels,
        style=_MARKER_STYLE,
        color_by=color_by,
        color_label=colouring,
        palette=cmap_continuous,
        vmin=vmin,
        vmax=vmax,
        hover_data=_hover_data(filtered, _HOVER_EXTRA_CONTINUOUS),
    )
    _relabel_marker_hover(polar, [res.markers])
    return fig
