from __future__ import annotations

import pathlib

import pandas as pd

from skill_ioc._tidal import split_tide_surge_coefs
from skill_ioc._utils import load_series


def test_obs_loading_cleans_and_demeans_with_ioc_cleanup(monkeypatch, tmp_path: pathlib.Path) -> None:
    raw = pd.Series(
        [3.0, 1.0, 5.0], index=pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-03"]).tz_localize("UTC"),
    )
    calls = []
    monkeypatch.setattr("ioc_cleanup.load_station", lambda code, obs_dir: calls.append((code, obs_dir)) or "df")
    monkeypatch.setattr("ioc_cleanup.clean", lambda df, code, sensor: calls.append((df, code, sensor)) or raw)
    monkeypatch.setattr("ioc_cleanup._tools.demean_signal", lambda ts: ts - 3.0)
    result = load_series(tmp_path / "aaa_rad.json", "2020-01-01", "2020-01-02", obs=True)
    assert calls[0][0] == "aaa"
    assert calls[1] == ("df", "aaa", "rad")
    assert result.index.tz is None
    assert result.index.is_monotonic_increasing
    assert result.attrs["sensor"] == "rad"
    assert result.tolist() == [-2.0, 0.0]  # demeaned on the full record, then clipped to the window


def test_model_loading_drops_duplicate_timestamps(tmp_path: pathlib.Path) -> None:
    index = pd.to_datetime(
        ["2020-05-24 00:00", "2020-05-24 00:02", "2020-05-24 00:02", "2020-05-24 00:04"],
    ).tz_localize("UTC")
    path = tmp_path / "IOC-aaa.parquet"
    pd.DataFrame({"elev": [1.0, 2.0, 2.005, 3.0]}, index=index).to_parquet(path)
    result = load_series(path, "2020-05-24", "2020-05-25")
    assert result.index.is_unique
    assert result.tolist() == [1.0, 2.0, 3.0]


def test_tide_surge_split_uses_detide(monkeypatch) -> None:
    source = pd.Series([1.0, None, 3.0], index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]))
    calls = []

    def fit(ts, constituents):
        calls.append((ts.tolist(), constituents))
        return "coefs"

    monkeypatch.setattr("detide.detide.resample", lambda ts, minutes: calls.append(minutes) or ts)
    monkeypatch.setattr("detide.detide.pytides_get_coefs", fit)
    monkeypatch.setattr("detide.detide.pytides_surge", lambda ts, coefs: ts - 1.0)
    tide, surge, coefs = split_tide_surge_coefs(source, ["M2"])
    assert calls == [20, ([1.0, 3.0], ["M2"])]
    assert tide.tolist() == [1.0, 1.0]
    assert surge.tolist() == [0.0, 2.0]
    assert coefs == "coefs"
