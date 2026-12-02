from __future__ import annotations

import pathlib

import pandas as pd

from skill_ioc._tidal import split_tide_surge_coefs
from skill_ioc._utils import load_series


def test_assess_observation_loading_delegates_to_spost(monkeypatch, tmp_path: pathlib.Path):
    source = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-01", "2020-01-02"]))
    calls = []

    def load(station, obs_dir):
        calls.append((station, obs_dir))
        return source

    monkeypatch.setattr("spost._storm_obs.load_ioc_observation", load)
    result = load_series(tmp_path / "aaa_rad.json", "2020-01-01", "2020-01-01", obs=True)
    assert calls[0][0] == "aaa_rad"
    assert result.tolist() == [1.0]


def test_assess_tide_surge_split_delegates_to_spost(monkeypatch):
    source = pd.Series([1.0], index=pd.to_datetime(["2020-01-01"]))
    expected = (source, source - 1.0, "coefs")
    calls = []

    def split(ts, constituents, resample_minutes):
        calls.append((ts, constituents, resample_minutes))
        return expected

    monkeypatch.setattr("spost._storm_obs.split_tide_surge_coefs", split)
    result = split_tide_surge_coefs(source, ["M2"])
    assert result[0] is source
    assert result[1].tolist() == [0.0]
    assert result[2] == "coefs"
    assert calls[0][1:] == (["M2"], 20)
