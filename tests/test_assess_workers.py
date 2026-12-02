from __future__ import annotations

import pathlib

import pandas as pd

from skill_ioc import _assess


def test_sequential_assess_upserts_in_parent(monkeypatch, tmp_path: pathlib.Path) -> None:
    class Pane:
        def save(self, output, title):
            pathlib.Path(output).write_text(title)

    stats = pd.DataFrame({"station": ["aaa_rad"], "value": [1.0]})
    saved = []
    monkeypatch.setattr(_assess, "build_figure", lambda *a, **k: (Pane(), {}, pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(_assess, "compute_full_stats", lambda station, series: stats)
    monkeypatch.setattr(_assess, "compute_surge_extremes", lambda station, series: pd.DataFrame())
    monkeypatch.setattr(_assess, "save_stats", lambda df, store, consts, extremes: saved.append(df) or store)
    failed = _assess.run_assess(
        ["aaa_rad"], models=["m"], start="2020", end="2021", html_dir=tmp_path,
        stats_store=tmp_path / "s.zarr", average=False, fes_dir=tmp_path, workers=1,
    )
    assert failed == []
    assert len(saved) == 1
    assert (tmp_path / "aaa_rad_tide_surge.html").read_text() == "aaa_rad"


def test_parallel_assess_reports_failures_without_writing_store(tmp_path: pathlib.Path, capsys) -> None:
    todo = ["zzz1_rad", "zzz2_rad", "zzz3_rad"]
    failed = _assess.run_assess(
        todo, models=["m"], start="2020", end="2021", html_dir=tmp_path,
        stats_store=tmp_path / "s.zarr", average=False, fes_dir=tmp_path, workers=2,
    )
    assert sorted(failed) == todo
    assert not (tmp_path / "s.zarr").exists()
    out = capsys.readouterr()
    assert "with 2 workers" in out.out
    assert out.err.count("FAILED") == 3
