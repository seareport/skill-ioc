from __future__ import annotations

import pathlib

import pandas as pd

from skill_ioc._storm_selection import StormCatalogue
from skill_ioc._storm_selection import max_elevation_file
from skill_ioc._storm_selection import storm_options


def test_dashboard_select_uses_stored_observed_surge(tmp_path: pathlib.Path, monkeypatch):
    catalogue = StormCatalogue.__new__(StormCatalogue)
    catalogue.spans = pd.DataFrame({
        "storm_idx": [0, 1],
        "sid": ["LOW", "HIGH"],
        "name": ["UNNAMED", "UNNAMED"],
        "provider": ["NOAA", "NOAA"],
        "start": pd.to_datetime(["2020-01-01", "2020-01-02"]),
        "end": pd.to_datetime(["2020-01-02", "2020-01-03"]),
    })
    catalogue.tracks = {
        0: pd.DataFrame({"lon": [0.0, 1.0], "lat": [2.0, 3.0]}),
        1: pd.DataFrame({"lon": [10.0, 11.0], "lat": [12.0, 13.0]}),
    }
    monkeypatch.setattr(
        StormCatalogue,
        "nearby",
        lambda self, storm_idx: pd.DataFrame({"station": ["a", "b"]}),
    )
    monkeypatch.setattr(
        StormCatalogue,
        "storm_max_surge",
        lambda self, storm_idx: {0: 0.8, 1: 1.4}[storm_idx],
    )

    selected = catalogue.select(1.0)
    assert selected.sid.tolist() == ["HIGH"]
    assert selected.iloc[0].nearby_stations == 2
    assert selected.iloc[0].lon_min == 10.0
    assert list(storm_options(selected).values()) == [1]


def test_max_elevation_file_uses_summary_sid_and_model(tmp_path: pathlib.Path):
    target = tmp_path / "UNNAMED_HIGH_r1205-elev.nc"
    target.touch()
    (tmp_path / "summary.csv").write_text(
        "file,storm_sid,model_version\n"
        f"{target.name},HIGH,r1205-elev\n"
        f"other.nc,HIGH,r1201-elev\n",
    )
    storm = pd.Series({"sid": "HIGH", "name": "UNNAMED", "start": pd.Timestamp("2020-01-02")})
    assert max_elevation_file(storm, "r1205-elev", tmp_path) == target
    assert max_elevation_file(storm, "r1201-elev", tmp_path) is None
