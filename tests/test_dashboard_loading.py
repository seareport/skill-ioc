from __future__ import annotations

import pathlib
from types import SimpleNamespace

import geoviews as gv
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest
import xarray as xr
from bokeh.document import Document
from bokeh.models import Plot
from holoviews.operation.datashader import rasterize

from skill_ioc import _dashboards
from skill_ioc import _storm_selection


def test_demo_dashboard_has_only_storm_events_without_tabs(monkeypatch: pytest.MonkeyPatch):
    class FakeStormEvents:
        def __init__(self, ds, model, demo):
            assert demo is True
            self.dashboard = pn.pane.Markdown("storm events")

    monkeypatch.setattr(_dashboards, "StormEventsDashboard", FakeStormEvents)
    demo = _dashboards.DemoSkillDashboard(xr.Dataset(coords={"station": ["a_rad"]}))

    assert demo.dashboard.title == "Seareport - Extreme Storm Events"
    assert len(demo.dashboard.main) == 1
    assert demo.dashboard.main[0].object == "storm events"
    assert not any(isinstance(view, pn.Tabs) for view in demo.dashboard.main)
    assert not hasattr(demo, "wl_select")


def test_storm_peak_prediction_interval_widens_with_observed():
    rng = np.random.default_rng(0)
    observed = np.linspace(0.2, 2.0, 40)
    events = pd.DataFrame({"observed": observed, "model": observed * (1 + rng.normal(0, 0.15, 40))})

    interval = _dashboards.storm_peak_prediction_interval(events, (0.0, 2.0))

    width = interval.obs_ci_upper - interval.obs_ci_lower
    assert width.iloc[-1] > 5 * width.iloc[0]  # proportional funnel (intercept uncertainty floors it near 0)
    assert interval["mean"].iloc[-1] == pytest.approx(2.0, abs=0.2)
    assert _dashboards.storm_peak_prediction_interval(events.iloc[:2], (0.0, 2.0)) is None


def _twl_events() -> pd.DataFrame:
    observed = np.array([0.5, 1.0, 1.5])
    model = observed + np.array([-0.1, 0.1, 0.2])
    times = pd.date_range("2020-01-01", periods=3)
    return pd.DataFrame({
        "station": ["a_rad", "b_rad", "c_rad"],
        "ioc_code": ["a", "b", "c"],
        "location": ["A", "B", "C"],
        "time": times,
        "observed": observed,
        "model": model,
        "error": model - observed,
        "tidal_range": [1.0, 2.0, 3.0],
        "twl_model_time": times,
        "surge_time": times,
        "at_surge_observed": observed,
        "at_surge_model": model,
        "tdiff_observed": [0.0, 0.0, 0.0],
        "tdiff_model": [0.0, 0.0, 0.0],
    })


def test_scatter_highlights_selected_station_and_plots_prediction_interval():
    dashboard = object.__new__(_dashboards.StormEventsDashboard)
    dashboard.events = _twl_events()

    scatter = dashboard._scatter(dashboard.events, "twl", "r1205-elev", "b_rad")

    selected = [
        element for element in scatter
        if isinstance(element, hv.Points) and element.data.station.eq("b_rad").all()
    ]
    assert len(selected) == 1
    root = pn.pane.HoloViews(scatter).get_root(Document())
    highlight_opts = selected[0].opts.get().kwargs
    assert highlight_opts["color"] == "red" and highlight_opts["fill_alpha"] == 0
    assert highlight_opts["line_width"] == 2
    assert any(isinstance(element, hv.Polygons) for element in scatter)
    assert "fitted errors" not in scatter.opts.get().kwargs["title"]
    # only the station points carry a tooltip, not the red ring drawn on top of one of them
    hovered = [
        len(renderer.data_source.data["observed"])
        for hover in root.select({"type": _dashboards.HoverTool}) for renderer in hover.renderers
    ]
    assert hovered == [len(dashboard.events)]
    plot = next(iter(root.select({"type": Plot})))
    assert (plot.xaxis[0].axis_label, plot.yaxis[0].axis_label) == ("observed TWL (m)", "model TWL (m)")
    assert type(plot.toolbar.active_tap).__name__ == "TapTool"


def test_scatter_click_selects_nearest_station_within_pixel_tolerance():
    clicked: list[str] = []
    selector = _dashboards.ScatterStationSelector(
        clicked.append, source=None, frame=dict(frame_width=500, frame_height=500),
    )
    selector.attach(_twl_events(), (0.0, 2.0))

    selector.tap.event(x=1.01, y=1.1)  # ~2.5 px from b_rad
    selector.tap.event(x=1.25, y=1.25)  # ~60 px from anything
    selector.viewport.event(x_range=(0.95, 1.05), y_range=(1.05, 1.15))
    selector.tap.event(x=1.01, y=1.1)  # zoomed in: now ~50 px off

    assert clicked == ["b_rad"]


def test_demo_station_timeseries_only_loads_r1205(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
):
    for model in ("r1201-elev", "r1205-elev"):
        directory = tmp_path / model
        directory.mkdir()
        (directory / "IOC-a.parquet").touch()
    monkeypatch.setattr(_dashboards, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(_dashboards, "get_json_file", lambda _station: tmp_path / "obs.parquet")
    index = pd.date_range("2020-01-01", periods=3, freq="h")
    monkeypatch.setattr(
        _dashboards, "load_series",
        lambda _path, _start, _end, obs=False: pd.Series(1.0 if obs else 2.0, index=index),
    )
    dashboard = object.__new__(_dashboards.StormEventsDashboard)
    dashboard.demo = True
    dashboard.models = ["r1201-elev", "r1205-elev"]
    dashboard.storm_select = SimpleNamespace(value=0)
    dashboard._time_window = lambda _idx: (index[0], index[-1])
    dashboard.stations = pd.DataFrame({"station": ["a_rad"], "location": ["A"]})
    dashboard.timeseries_pane = SimpleNamespace(object=None)
    selections = []
    dashboard.station_selection = SimpleNamespace(event=lambda **kwargs: selections.append(kwargs))
    dashboard.event_table = SimpleNamespace(
        value=pd.DataFrame({"station": ["b_rad", "a_rad", "a_rad"]}), selection=[],
    )

    dashboard._show_station("a_rad")

    assert selections == [{"station": "a_rad"}]
    assert dashboard.event_table.selection == [1, 2]
    assert [curve.label for curve in dashboard.timeseries_pane.object] == [
        "obs", "seareport model - r1205",
    ]


def test_shared_catalogue_is_built_once_per_store(monkeypatch: pytest.MonkeyPatch):
    built = []

    class FakeCatalogue:
        def __init__(self, ds, model, archive, models=None):
            built.append(model)

    monkeypatch.setattr(_storm_selection, "StormCatalogue", FakeCatalogue)
    monkeypatch.setattr(_storm_selection, "_CATALOGUES", {})
    ds, other = xr.Dataset(), xr.Dataset()
    args = ("r1205-elev", pathlib.Path("tracks.zip"), ["r1205-elev", "r1201-elev"])

    first = _storm_selection.shared_catalogue(ds, *args)
    assert _storm_selection.shared_catalogue(ds, *args) is first
    assert _storm_selection.shared_catalogue(other, *args) is not first
    assert built == ["r1205-elev", "r1205-elev"]


def test_max_elevation_mesh_is_native_and_dynamically_rasterized(tmp_path: pathlib.Path):
    path = tmp_path / "mesh.nc"
    xr.Dataset({
        "SCHISM_hgrid_node_x": ("node", [0.0, 1.0, 0.0, 1.0]),
        "SCHISM_hgrid_node_y": ("node", [0.0, 0.0, 1.0, 1.0]),
        "max_elevation": ("node", [0.12345, 0.5, 1.0, 2.0]),
        "SCHISM_hgrid_face_nodes": (("face", "max_face_nodes"), [[1, 2, 3, -1], [2, 4, 3, -1]]),
    }).to_netcdf(path)

    mesh = _dashboards.max_elevation_mesh(path)

    assert isinstance(mesh, gv.TriMesh)
    np.testing.assert_array_equal(mesh.data[["v0", "v1", "v2"]].values, [[0, 1, 2], [1, 3, 2]])
    np.testing.assert_array_equal(mesh.nodes.data["max_elevation"].values, [0.12345, 0.5, 1.0, 2.0])

    layer = rasterize(mesh, precompute=True)
    assert isinstance(layer, hv.DynamicMap)
    assert any(isinstance(stream, hv.streams.RangeXY) for stream in layer.streams)
    assert isinstance(layer[()], gv.Image)


def test_storm_map_rasterizes_mesh_without_nested_dynamic_maps():
    fake = SimpleNamespace(
        demo=False,
        tracks={0: pd.DataFrame({"lon": [0.0], "lat": [0.0]})},
        catalogue=SimpleNamespace(storm_model=lambda _idx: "r1205"),
        _storm=lambda _idx: pd.Series(),
        _storm_label=lambda _storm: "Test storm",
        _nearby=lambda _idx: pd.DataFrame(columns=["station", "lon", "lat", "ioc_code"]),
        _storm_peaks=lambda _idx: pd.DataFrame(),
        _max_elevation_mesh=lambda _idx: _dashboards.empty_max_elevation(0.0, 0.0),
        _mesh_rasterizer=_dashboards.rasterize.instance(precompute=True, dynamic=False),
        _framed_storm=None,
        map_selector=SimpleNamespace(attach=lambda *_args: None),
    )

    overlay = _dashboards.StormEventsDashboard._map_view(fake, 0, show_mesh=True)

    assert isinstance(overlay, hv.Overlay)
    assert not isinstance(overlay, hv.DynamicMap)
    assert any(isinstance(element, gv.Image) for element in overlay)
    root = pn.pane.HoloViews(overlay).get_root(Document())
    assert root is not None


def test_storm_map_rings_selected_station():
    nearby = pd.DataFrame({
        "station": ["a_rad", "b_rad"], "ioc_code": ["a", "b"], "lon": [0.0, 1.0], "lat": [0.0, 1.0],
    })
    fake = SimpleNamespace(
        demo=False,
        tracks={0: pd.DataFrame({"lon": [0.0, 1.0], "lat": [0.0, 1.0]})},
        catalogue=SimpleNamespace(storm_model=lambda _idx: "r1205"),
        _storm=lambda _idx: pd.Series(),
        _storm_label=lambda _storm: "Test storm",
        _nearby=lambda _idx: nearby,
        _storm_peaks=lambda _idx: pd.DataFrame({"station": ["a_rad"], "observed": [1.0]}),
        _mesh_rasterizer=_dashboards.rasterize.instance(precompute=True, dynamic=False),
        _framed_storm=None,
        map_selector=SimpleNamespace(attach=lambda *_args: None),
    )

    def rings(station: str | None) -> pd.DataFrame:
        overlay = _dashboards.StormEventsDashboard._map_view(fake, 0, station=station)
        (ring,) = [element for element in overlay if element.group == _dashboards.SCATTER_HIGHLIGHT]
        return ring.data

    assert rings(None).empty
    assert rings("b_rad").station.tolist() == ["b_rad"]
    assert rings("unknown").empty


def test_storm_entries_keep_largest_peak_per_station():
    times = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-02", "2020-01-10"])
    surge = pd.DataFrame({
        "station": ["a_rad", "a_rad", "b_rad", "b_rad"], "time": times,
        "observed": [0.4, 0.9, 0.5, 2.0], "model": [0.3, 0.8, 0.6, 1.0],
    }).assign(error=lambda df: df.model - df.observed)
    catalogue = object.__new__(_storm_selection.StormCatalogue)
    catalogue.ds = xr.Dataset()
    catalogue.storm_model = lambda _idx: "m"
    catalogue.storm = lambda _idx: pd.Series({"start": times[0], "end": times[1]})
    catalogue.nearby = lambda _idx: pd.DataFrame({
        "station": ["a_rad", "b_rad", "c_rad"], "ioc_code": ["a", "b", "c"],
        "location": ["A", "B", "C"], "country": ["X"] * 3, "distance_deg": [1.0, 2.0, 3.0],
    })
    catalogue.model_events = lambda _model, wl_type="surge": surge if wl_type == "surge" else pd.DataFrame()

    entries = catalogue.storm_entries(0)

    # b_rad's 2.0 m peak is outside the track window; c_rad has no peak (hollow)
    assert entries.station.tolist() == ["a_rad", "b_rad", "c_rad"]
    assert entries.observed.tolist()[:2] == [0.9, 0.5]
    assert np.isnan(entries.observed.iloc[2])
