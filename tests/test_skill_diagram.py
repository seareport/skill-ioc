from __future__ import annotations

import numpy as np
import pandas as pd
import panel as pn
import pytest
import xarray as xr
from bokeh.document import Document
from bokeh.layouts import Column
from bokeh.models import ColorBar, HoverTool, Legend, Plot
from multimetricdiagram import bokeh as mmd_bokeh
from multimetricdiagram._geometry import validate_metrics, validate_taylor_metrics

from skill_ioc import _dashboards, _taylor
from skill_ioc._constants import DEFAULT_DIAGRAM_TYPE, DIAGRAM_TYPES, TAYLOR_COLOR_OPTIONS


def _synthetic_station_df(include_negative_cc: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    specs = [
        ("s1_rad", "Atlantic NE", "North Sea", "Site 1", "UK", 1.0, 0.2, 0.05),
        ("s2_rad", "Atlantic NE", "North Sea", "Site 2", "UK", 1.2, 0.3, -0.04),
        ("s3_rad", "Mediterranean", "Adriatic Sea", "Site 3", "Italy", 0.8, 0.15, 0.02),
        ("s4_rad", "Pacific NE", "Gulf", "Site 4", "USA", 1.1, 0.25, -0.08),
    ]
    for i, (station, ocean, sector, loc, country, scale, noise, bias) in enumerate(specs):
        n = 500 + 100 * i
        obs = pd.Series(rng.normal(0.0, 0.4, n))
        sign = -1.0 if (include_negative_cc and i == len(specs) - 1) else 1.0
        sim = pd.Series(sign * scale * obs + bias + rng.normal(0.0, noise, n))
        diff = sim - obs
        centered = (sim - sim.mean()) - (obs - obs.mean())
        rows.append(
            {
                "station": station,
                "ocean": ocean,
                "sector": sector,
                "location": loc,
                "country": country,
                "n_samples": float(n),
                "cc": float(sim.corr(obs)),
                "sim_std": float(sim.std()),  # ddof=1, matching seastats
                "obs_std": float(obs.std()),  # ddof=1, matching seastats
                "rmsd": float(np.sqrt((diff**2).mean())),
                "urmsd": float(np.sqrt((centered**2).mean())),
                "mb": float(sim.mean() - obs.mean()),
            }
        )
    return pd.DataFrame(rows)


def _synthetic_stats_dataset() -> xr.Dataset:
    df = _synthetic_station_df(include_negative_cc=True)
    metrics = ["cc", "sim_std", "obs_std", "rmsd", "urmsd", "mb"]
    values = np.full((len(df), 1, 1, len(metrics)), np.nan)
    for j, m in enumerate(metrics):
        values[:, 0, 0, j] = df[m].to_numpy(dtype=float)

    n_samples = df["n_samples"].to_numpy(dtype=float)[:, None, None]
    return xr.Dataset(
        data_vars={
            "value": (("station", "wl_type", "source", "metric"), values),
            "n_samples": (("station", "wl_type", "source"), n_samples),
        },
        coords={
            "station": df["station"].to_numpy(),
            "wl_type": ["tide"],
            "source": ["r1205-elev"],
            "metric": metrics,
            "ocean": ("station", df["ocean"].to_numpy()),
            "sector": ("station", df["sector"].to_numpy()),
            "location": ("station", df["location"].to_numpy()),
            "country": ("station", df["country"].to_numpy()),
            "lon": ("station", np.linspace(-10.0, 20.0, len(df))),
            "lat": ("station", np.linspace(35.0, 55.0, len(df))),
        },
    )


def test_dataframe_to_metrics_passes_mmd_and_taylor_validators():
    df = _synthetic_station_df(include_negative_cc=True)
    extra = df.iloc[[0]].copy()
    extra["obs_std"] = 0.0
    df_with_invalid = pd.concat([df, extra], ignore_index=True)

    filtered, metrics = _taylor.dataframe_to_metrics(df_with_invalid)

    assert len(filtered) == len(df)
    assert len(metrics) == len(df)
    for m in metrics:
        validate_metrics(m)
        validate_taylor_metrics(m)


def test_dataframe_to_metrics_without_n_samples_stays_consistent():
    df = _synthetic_station_df().drop(columns=["n_samples"])

    filtered, metrics = _taylor.dataframe_to_metrics(df)

    assert len(filtered) == len(df)
    for m in metrics:
        validate_metrics(m)
        validate_taylor_metrics(m)


@pytest.mark.parametrize("diagram", DIAGRAM_TYPES)
def test_skill_diagram_categorical_ocean_legend_and_single_marker_hover(diagram: str):
    df = _synthetic_station_df(include_negative_cc=True)

    fig = _taylor.skill_diagram(df, diagram=diagram, colouring="ocean", title="Test")

    if diagram == "Taylor diagram":
        assert isinstance(fig, Plot)
        assert fig.name == "mmd_taylor"
        assert fig.x_range.start < -1.0  # negative CC -> 2 quadrants
        polar = fig
    else:
        assert isinstance(fig, Column)
        polar = mmd_bokeh.get_polar_figure(fig)
        assert polar.name == "mmd_polar"
        assert len(fig.children) == 2  # polar figure + MSD/OSD grayscale bar

    legends = [item for item in polar.right if isinstance(item, Legend)]
    assert len(legends) == 1
    assert legends[0].orientation == "vertical"
    assert legends[0].click_policy == "hide"
    assert [item.label.value for item in legends[0].items] == [
        "Atlantic NE",
        "Mediterranean",
        "Pacific NE",
    ]
    assert not any(isinstance(item, Legend) for item in polar.above)

    station_hovers = [
        tool
        for tool in polar.tools
        if isinstance(tool, HoverTool)
        and isinstance(tool.tooltips, list)
        and any(label == "Station" for label, _ in tool.tooltips)
    ]
    assert len(station_hovers) == 1
    assert len(station_hovers[0].renderers) == 3
    assert any(label == "Ocean" for label, _ in station_hovers[0].tooltips)

    pn.pane.Bokeh(fig).get_root(Document())


@pytest.mark.parametrize("diagram", DIAGRAM_TYPES)
@pytest.mark.parametrize("colouring", ["rmsd", "cc", "mb"])
def test_skill_diagram_continuous_colouring_colorbar(diagram: str, colouring: str):
    df = _synthetic_station_df()

    fig = _taylor.skill_diagram(df, diagram=diagram, colouring=colouring, title="Test")
    polar = fig if diagram == "Taylor diagram" else mmd_bokeh.get_polar_figure(fig)

    colorbars = [item for item in polar.right if isinstance(item, ColorBar)]
    assert len(colorbars) == 1
    assert colorbars[0].title == colouring
    assert not any(isinstance(item, Legend) for item in (*polar.above, *polar.right))

    station_hovers = [
        tool
        for tool in polar.tools
        if isinstance(tool, HoverTool)
        and isinstance(tool.tooltips, list)
        and any(label == "Station" for label, _ in tool.tooltips)
    ]
    assert len(station_hovers) == 1
    if colouring == "cc":
        cc_tips = [label for label, _ in station_hovers[0].tooltips if label.lower() == "cc"]
        assert len(cc_tips) == 1

    pn.pane.Bokeh(fig).get_root(Document())


def test_skill_diagram_empty_and_invalid_type():
    assert _taylor.skill_diagram(pd.DataFrame()) is None
    with pytest.raises(ValueError, match="Unknown diagram type"):
        _taylor.skill_diagram(_synthetic_station_df(), diagram="unknown")


def test_skill_dashboard_switches_between_taylor_and_multimetric(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_dashboards.SkillDashboard, "_build_storm_views", lambda self, ds, model: None)
    dash = _dashboards.SkillDashboard(_synthetic_stats_dataset(), wl_type="tide", source="r1205-elev")

    assert dash.diagram_type.value == DEFAULT_DIAGRAM_TYPE
    assert list(dash.diagram_type.options) == list(DIAGRAM_TYPES)
    assert list(dash.diagram_color.options) == list(TAYLOR_COLOR_OPTIONS)

    for diagram_type in DIAGRAM_TYPES:
        for colouring in ("ocean", "rmsd"):
            pane = dash._diagram("tide", "r1205-elev", diagram_type, colouring)
            assert isinstance(pane, pn.pane.Bokeh)
            pane.get_root(Document())
