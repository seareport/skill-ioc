from __future__ import annotations

import pathlib

import geopandas as gp
import pytest

from skill_ioc import _utils


def test_load_world_oceans_reads_bundled_asset(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    real_read_file = gp.read_file

    def spy(source: object, *args: object, **kwargs: object) -> gp.GeoDataFrame:
        seen.append(source)
        return real_read_file(source, *args, **kwargs)

    monkeypatch.setattr(_utils.gp, "read_file", spy)
    _utils.load_world_oceans.clear()

    df = _utils.load_world_oceans()

    assert seen == [_utils.WORLD_OCEANS_GEOJSON]
    assert _utils.WORLD_OCEANS_GEOJSON.is_file()
    assert {"sector", "ocean", "geometry"}.issubset(df.columns)
    assert len(df) == 42


def test_load_world_oceans_falls_back_to_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
) -> None:
    seen: list[object] = []

    def fake_read_file(source: object) -> gp.GeoDataFrame:
        seen.append(source)
        return gp.GeoDataFrame({"name": ["Adriatic Sea"], "ocean": ["Mediterranean"]})

    monkeypatch.setattr(_utils, "WORLD_OCEANS_GEOJSON", tmp_path / "missing.json")
    monkeypatch.setattr(_utils.gp, "read_file", fake_read_file)
    _utils.load_world_oceans.clear()

    df = _utils.load_world_oceans()

    assert seen == [_utils.WORLD_OCEANS_URL]
    assert list(df["sector"]) == ["Adriatic Sea"]
