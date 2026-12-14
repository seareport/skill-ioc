from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from skill_ioc._stats import _add_twl_extremes
from skill_ioc._stats import add_surge_extremes
from skill_ioc._stats import compute_surge_extremes
from skill_ioc._storm_selection import StormCatalogue

T_SURGE = pd.Timestamp("2020-01-02 00:00")


@pytest.fixture
def twl_extremes(monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    matched = pd.DataFrame({
        "observed": [0.8],
        "time observed": [T_SURGE],
        "model": [0.7],
        "time model": [T_SURGE + pd.Timedelta(hours=1)],
        "error": [-0.1],
        "abs_error": [0.1],
        "abs_error_norm": [0.125],
        "tdiff": [1.0],
    }).set_index("time observed")
    monkeypatch.setattr(
        "skill_ioc._stats.seastats.match_extremes",
        lambda *args, **kwargs: matched.copy(),
    )

    obs_index = pd.date_range(T_SURGE - pd.Timedelta(hours=24), T_SURGE + pd.Timedelta(hours=24), freq="h")
    obs_twl = pd.Series(0.0, index=obs_index)
    obs_twl.loc[T_SURGE] = 1.0
    obs_twl.loc[T_SURGE + pd.Timedelta(hours=6)] = 2.0
    obs_twl.loc[T_SURGE + pd.Timedelta(hours=13)] = 5.0

    model_index = pd.date_range(
        T_SURGE - pd.Timedelta(hours=24), T_SURGE + pd.Timedelta(hours=24), freq="30min",
    )
    model_twl = pd.Series(0.0, index=model_index)
    model_twl.loc[T_SURGE - pd.Timedelta(minutes=30)] = 1.0
    model_twl.loc[T_SURGE + pd.Timedelta(minutes=30)] = 1.4
    model_twl.loc[T_SURGE - pd.Timedelta(hours=5)] = 2.5
    model_twl.loc[T_SURGE + pd.Timedelta(hours=13)] = 8.0
    model_twl = model_twl.drop(index=T_SURGE)

    surge = pd.Series([0.8], index=[T_SURGE])
    return compute_surge_extremes(
        "test_rad",
        {
            "surge": {"obs": surge, "model": surge},
            "twl": {"obs": obs_twl, "model": model_twl},
        },
    )


def test_twl_extremes_use_independent_maxima_around_observed_surge(twl_extremes: pd.DataFrame) -> None:
    event = twl_extremes.iloc[0]
    assert event.station == "test_rad"
    assert event.source == "model"
    assert event.twl_at_surge_observed == 1.0
    assert event.twl_at_surge_model == pytest.approx(1.2)
    assert event.twl_observed == 2.0
    assert event.twl_model == 2.5
    assert event.twl_time_observed == T_SURGE + pd.Timedelta(hours=6)
    assert event.twl_time_model == T_SURGE - pd.Timedelta(hours=5)
    assert event.twl_error == pytest.approx(0.5)
    assert event.twl_abs_error == pytest.approx(0.5)
    assert event.twl_tdiff_observed == 6.0
    assert event.twl_tdiff_model == -5.0


def test_twl_at_surge_does_not_extrapolate_but_keeps_available_window_maximum() -> None:
    obs_index = pd.date_range(T_SURGE, T_SURGE + pd.Timedelta(hours=3), freq="h")
    obs = pd.Series([1.0, 1.5, 2.0, 1.0], index=obs_index)
    sim = pd.Series([2.0, 4.0, 3.0], index=obs_index[1:])
    matched = pd.DataFrame({"time_observed": [T_SURGE]})

    event = _add_twl_extremes(matched, obs, sim, 12).iloc[0]

    assert np.isnan(event.twl_at_surge_model)
    assert event.twl_at_surge_observed == 1.0
    assert event.twl_observed == 2.0
    assert event.twl_model == 4.0
    assert event.twl_time_observed == T_SURGE + pd.Timedelta(hours=2)
    assert event.twl_time_model == T_SURGE + pd.Timedelta(hours=2)
    assert event.twl_tdiff_observed == 2.0
    assert event.twl_tdiff_model == 2.0


def test_twl_maxima_at_surge_peak_have_zero_offsets() -> None:
    index = pd.date_range(T_SURGE - pd.Timedelta(hours=1), T_SURGE + pd.Timedelta(hours=1), freq="h")
    obs = pd.Series([0.0, 2.0, 0.0], index=index)
    sim = pd.Series([0.0, 3.0, 0.0], index=index)

    event = _add_twl_extremes(pd.DataFrame({"time_observed": [T_SURGE]}), obs, sim, 12).iloc[0]

    assert event.twl_at_surge_observed == 2.0
    assert event.twl_at_surge_model == 3.0
    assert event.twl_time_observed == T_SURGE
    assert event.twl_time_model == T_SURGE
    assert event.twl_tdiff_observed == 0.0
    assert event.twl_tdiff_model == 0.0


def test_twl_extremes_roundtrip_and_storm_association(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    twl_extremes: pd.DataFrame,
) -> None:
    ds = add_surge_extremes(xr.Dataset(), twl_extremes).assign_coords(
        location=("station", ["Test station"]),
        country=("station", ["Test country"]),
        lon=("station", [0.0]),
        lat=("station", [0.0]),
    )
    store = tmp_path / "stats.zarr"
    ds.to_zarr(store, mode="w", consolidated=False)
    loaded = xr.open_zarr(store, consolidated=False).load()

    assert loaded.attrs["twl_extreme_window_hours"] == 12
    assert loaded.extreme_twl_at_surge_model.item() == pytest.approx(1.2)
    assert loaded.extreme_twl_tdiff_observed.item() == 6.0
    assert loaded.extreme_twl_tdiff_model.item() == -5.0

    catalogue = StormCatalogue.__new__(StormCatalogue)
    catalogue.ds = loaded
    catalogue.model = "model"
    events = catalogue._load_twl_events()
    assert len(events) == 1
    assert events.iloc[0].surge_time == T_SURGE
    assert events.iloc[0].time == T_SURGE + pd.Timedelta(hours=6)
    assert events.iloc[0].twl_model_time == T_SURGE - pd.Timedelta(hours=5)
    assert events.iloc[0].at_surge_observed == 1.0
    assert events.iloc[0].at_surge_model == pytest.approx(1.2)

    catalogue.events = pd.DataFrame()
    catalogue.twl_events = events
    catalogue._events = {("model", "twl"): events}
    catalogue._event_cache = {}
    monkeypatch.setattr(catalogue, "storm_model", lambda storm_idx: "model")
    monkeypatch.setattr(
        catalogue,
        "storm",
        lambda storm_idx: pd.Series({"start": T_SURGE, "end": T_SURGE + pd.Timedelta(hours=1)}),
    )
    monkeypatch.setattr(
        catalogue,
        "nearby",
        lambda storm_idx: pd.DataFrame({"station": ["test_rad"]}),
    )
    peaks = catalogue.storm_peaks(0, "twl")
    assert len(peaks) == 1
    assert peaks.iloc[0].observed == 2.0
