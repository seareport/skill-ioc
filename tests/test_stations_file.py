from __future__ import annotations

import pathlib

from skill_ioc._utils import read_stations_file


def test_stations_file_csv_reads_ioc_code_column(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "meta.csv"
    path.write_text(",ioc_code,country\n0,abas,Japan\n1,,Nowhere\n2,beno,France\n")
    assert read_stations_file(path) == ["abas", "beno"]


def test_stations_file_text_strips_comments(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "stations.txt"
    path.write_text("abas beno_rad  # Japan, France\n# whole line comment\ncuxh\n")
    assert read_stations_file(path) == ["abas", "beno_rad", "cuxh"]
