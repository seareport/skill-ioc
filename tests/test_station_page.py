from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import panel as pn

from skill_ioc import _plot


def _stub_build_figure_inputs(monkeypatch, tmp_path: pathlib.Path) -> None:
    times = pd.date_range("2020-01-08", periods=24, freq="h")
    obs = pd.Series(np.sin(np.linspace(0, 2 * np.pi, len(times))), index=times)
    sim = obs * 0.9

    meta = pd.DataFrame([{"ioc_code": "aaa", "location": "Testville", "lat": 45.0, "lon": 5.0}])
    monkeypatch.setattr(_plot, "station_meta", lambda station: meta)
    monkeypatch.setattr(_plot, "get_json_file", lambda station: tmp_path / f"{station}.json")
    monkeypatch.setattr(_plot, "load_series", lambda path, start, end, obs=False: obs_or_sim(obs))

    def obs_or_sim(is_obs: bool) -> pd.Series:
        return obs.copy() if is_obs else sim.copy()

    monkeypatch.setattr(
        _plot,
        "split_tide_surge_coefs",
        lambda s, const: (s * 0.8, s * 0.2, {"M2": {"amplitude": 0.5, "phase": 10.0}}),
    )
    monkeypatch.setattr(_plot, "tide_constituents", lambda coefs: coefs)
    monkeypatch.setattr(_plot, "load_storm_spans", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(_plot, "load_fes_grid", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no fes")))


def _walk_panes(obj) -> list:
    out = [obj]
    if isinstance(obj, (pn.Column, pn.Row, pn.Tabs)):
        for child in obj:
            out.extend(_walk_panes(child))
    return out


def test_build_figure_without_stats_skips_stats_computation_and_boxes(monkeypatch, tmp_path: pathlib.Path) -> None:
    _stub_build_figure_inputs(monkeypatch, tmp_path)

    def fail(*_a, **_k):
        raise AssertionError("stats should not be computed when include_stats=False")

    monkeypatch.setattr(_plot, "compute_ts_stats", fail)
    monkeypatch.setattr(_plot, "compute_tidal_stats", fail)

    pane, all_series, tidal_stats, tidal_consts = _plot.build_figure(
        "aaa_rad", ["m1"], "2020-01-08", "2020-01-09", const=["M2"], include_stats=False,
    )

    assert isinstance(pane, pn.Tabs)
    assert pane._names == ["Time series", "Tidal amplitudes"]
    assert tidal_stats.empty
    assert tidal_consts.empty
    assert set(all_series) == {"twl", "tide", "surge"}
    ts_col = pane[0]
    assert len(ts_col) == 4  # storm_note + twl, tide, surge plots
    assert not any(isinstance(item, pn.pane.HTML) for item in _walk_panes(ts_col))


def test_build_figure_with_stats_includes_stats_boxes(monkeypatch, tmp_path: pathlib.Path) -> None:
    _stub_build_figure_inputs(monkeypatch, tmp_path)
    ts_calls: list[str] = []

    def fake_ts_stats(obs, sims):
        ts_calls.append(obs.name or "ts")
        return pd.DataFrame({"m1": {"rmsd": 0.1}})

    tidal_df = pd.DataFrame([{"station": "aaa_rad", "source": "m1", "metric": "rss_amp", "value": 0.05}])
    monkeypatch.setattr(_plot, "compute_ts_stats", fake_ts_stats)
    monkeypatch.setattr(_plot, "compute_tidal_stats", lambda station, consts: (tidal_df, pd.DataFrame()))

    pane, _, tidal_stats, _ = _plot.build_figure(
        "aaa_rad", ["m1"], "2020-01-08", "2020-01-09", const=["M2"],
    )

    assert len(ts_calls) == 3
    assert not tidal_stats.empty
    html_panes = [item for item in _walk_panes(pane[0]) if isinstance(item, pn.pane.HTML)]
    assert len(html_panes) == 4


def test_export_station_page_skips_stats(monkeypatch, tmp_path: pathlib.Path) -> None:
    captured: dict = {}

    class Pane:
        def save(self, output, title):
            pathlib.Path(output).write_text(f"<html>{title}</html>")

    def fake_build_figure(station, models, start, end, const, **kwargs):
        captured["station"] = station
        captured["models"] = models
        captured.update(kwargs)
        return Pane(), {}, pd.DataFrame(), pd.DataFrame()

    monkeypatch.setattr(_plot, "build_figure", fake_build_figure)

    out = _plot.export_station_page("aaa_rad", ["m2", "m1"], "2020-01-08", "2020-01-09", tmp_path)

    assert captured["models"] == ["m1", "m2"]
    assert captured["include_stats"] is False
    assert out.exists()
    assert out.read_text() == "<html>aaa_rad</html>"


def test_storm_spans_extending_past_series_render_without_link_axes_error(
    monkeypatch, tmp_path: pathlib.Path,
) -> None:
    _stub_build_figure_inputs(monkeypatch, tmp_path)
    spans = pd.DataFrame({
        "storm_idx": [1, 2],
        "sid": ["s1", "s2"],
        "name": ["EARLY", "LATE"],
        "provider": ["CDS", "CDS"],
        "start": pd.to_datetime(["2020-01-06 00:00", "2020-01-08 18:00"]),
        "end": pd.to_datetime(["2020-01-08 06:00", "2020-01-12 00:00"]),
        "min_distance_deg": [1.0, 2.0],
    })
    monkeypatch.setattr(_plot, "load_storm_spans", lambda *a, **k: spans)

    pane, *_ = _plot.build_figure(
        "aaa_rad", ["m1"], "2020-01-08", "2020-01-09", const=["M2"], include_stats=False,
    )
    out = tmp_path / "page.html"
    pane.save(out, title="aaa_rad")
    assert out.exists()
    assert "seastats vs obs" not in out.read_text()

