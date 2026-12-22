"""Observation / model I/O, time alignment and geo helpers."""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import re
import urllib.request

import geopandas as gp
import pandas as pd
import panel as pn
import shapely

from ._constants import JSON_DIR
from ._constants import META_CSV
from ._constants import META_URL
from ._constants import MODELS_DIR
from ._constants import OBS_DIR
from ._constants import WORLD_OCEANS_GEOJSON
from ._constants import WORLD_OCEANS_URL


if not META_CSV.exists():
    META_CSV.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(META_URL, META_CSV)
META = pd.read_csv(META_CSV, index_col=0)


# ── observation I/O and alignment ───────────────────────────────────────────────


def split_station_id(station: str) -> tuple[str, str | None]:
    """``"beno_prs"`` -> ``("beno", "prs")``; a bare code ``"beno"`` -> ``("beno", None)``."""
    code, _, sensor = station.partition("_")
    return code, (sensor or None)


def station_meta(station: str) -> pd.DataFrame:
    return META[META.ioc_code == split_station_id(station)[0]]


def read_stations_file(path: pathlib.Path) -> list[str]:
    # .csv: the ``ioc_code`` column (meta.csv layout); otherwise whitespace-separated tokens, ``#`` comments
    if path.suffix == ".csv":
        return pd.read_csv(path, usecols=["ioc_code"]).ioc_code.dropna().astype(str).tolist()
    return [tok for line in path.read_text().splitlines() for tok in line.split("#", 1)[0].split()]


def expand_stations(tokens: list[str], warn_unknown: bool = True) -> list[str]:
    """Resolve tokens to ``<code>_<sensor>`` transformation ids in JSON_DIR.

    A token is either a full ``code_sensor`` id or a bare code, which expands to
    *every* sensor with a transformation (``beno`` -> ``beno_prs``, ``beno_rad``).
    Transformations flagged ``skip: true`` are excluded. The number of ids each
    token expands to is printed; unknown tokens are skipped, with a warning each
    when ``warn_unknown`` and as a single count otherwise.
    Order is preserved, duplicates removed.
    """
    import sys

    resolved: list[str] = []
    unknown = 0
    for token in tokens:
        exact = JSON_DIR / f"{token}.json"
        matches = [exact] if exact.exists() else sorted(JSON_DIR.glob(f"{token}_*.json"))
        kept = [m for m in matches if not is_skipped_transformation(m)]
        if not kept:
            if matches:
                print(f"  ⚠ '{token}' flagged skip=true: skipped", file=sys.stderr)
            elif warn_unknown:
                print(f"  ⚠ unknown station '{token}' (no transformation json): skipped", file=sys.stderr)
            else:
                unknown += 1
            continue
        if len(kept) < len(matches):
            dropped = ' '.join(m.stem for m in matches if m not in kept)
            print(f"  ⚠ '{token}': {dropped} flagged skip=true: excluded", file=sys.stderr)
        print(f"{token}: cleaning {len(kept)} sensor(s): {' '.join(m.stem for m in kept)}")
        for m in kept:
            if m.stem not in resolved:
                resolved.append(m.stem)
    if unknown:
        print(f"{unknown} code(s) without a transformation json: skipped", file=sys.stderr)
    return resolved


def is_skipped_transformation(path: pathlib.Path) -> bool:
    """True when the transformation json carries ``\"skip\": true``."""
    try:
        return bool(json.loads(path.read_text()).get("skip"))
    except (OSError, json.JSONDecodeError):
        return False


def available_models(station: str) -> list[str]:
    """Water-level model runs holding ``IOC-<code>.parquet`` for ``station`` (sorted).

    Only files with an ``elev`` column count: ``data/models`` also holds wind,
    pressure, salinity... runs that must not be plotted as sea level. Directories
    starting with ``-`` (e.g. ``-elev``) are skipped: they are stray folders and
    would be parsed as command-line options.
    """
    import pyarrow.parquet as pq

    if not MODELS_DIR.is_dir():
        return []
    fname = f"IOC-{split_station_id(station)[0]}.parquet"
    found = []
    for d in sorted(MODELS_DIR.iterdir()):
        f = d / fname
        if d.name.startswith("-") or not f.is_file() or f.stat().st_size == 0:
            continue
        try:  # footer only: cheap even for hundreds of files
            if "elev" in pq.read_schema(f).names:
                found.append(d.name)
        except Exception:  # noqa: BLE001 - unreadable / truncated parquet: not offered
            continue
    return found


def station_page_name(station: str, models: list[str], start: str, end: str) -> str:
    """Deterministic file name of an on-demand page: station + models + window.

    Distinct from the ``<station>_tide_surge.html`` pages written by ``assess`` so a
    custom selection never overwrites them. The same selection always maps to the
    same name (order of ``models`` does not matter), which is what lets the
    dashboard reuse a page that was already built.
    """
    tag = "-".join(sorted(models)) or "obs"
    if len(tag) > 60:  # keep well under the 255-byte file-name limit
        tag = f"{len(models)}models-{hashlib.sha1(tag.encode()).hexdigest()[:10]}"
    compact = lambda d: re.sub(r"\D", "", str(d))  # noqa: E731 - 2020-01-08 -> 20200108
    name = f"{station}_{tag}_{compact(start)}-{compact(end)}_tide_surge_storms_v3.html"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def get_json_file(station: str) -> pathlib.Path | None:
    """json file name of a ``code_sensor`` id; a bare code falls back to its first sensor."""
    exact = JSON_DIR / f"{station}.json"
    if exact.exists():
        return exact
    return next(iter(sorted(JSON_DIR.glob(f"{station}_*.json"))), None)


def load_series(
    path: pathlib.Path, start: datetime, end: datetime, obs: bool = False
) -> pd.Series:
    if obs:
        import ioc_cleanup as C

        code, sensor = split_station_id(path.stem)
        if sensor is None:
            raise ValueError(f"IOC station must include its sensor (code_sensor): {path.stem!r}")
        ts = C._tools.demean_signal(C.clean(C.load_station(code, OBS_DIR), code, sensor))
        ts.attrs["sensor"] = sensor
    else:
        ts = pd.read_parquet(path).iloc[:, 0]
    if ts.index.tz is not None:
        ts.index = ts.index.tz_localize(None)
    # r1201-elev parquets hold 2020-05-24..28 twice (values differ by <6 mm): keep the first copy
    ts = ts[~ts.index.duplicated(keep="first")]
    return ts.sort_index().loc[start:end]


def sim_on_obs(sim, obs):
    """Interpolate ``sim`` onto the ``obs`` timestamps, without extrapolating.

    Only gaps *bracketed* by valid sim samples are filled (``limit_area="inside"``),
    so timestamps outside the sim coverage stay NaN and are dropped instead of
    being padded with a constant. Both series are returned on an identical index.
    """
    obs = pd.Series(obs, name="obs")
    sim = pd.Series(sim, name="sim")
    df = pd.merge(sim, obs, left_index=True, right_index=True, how="outer")
    df = df[~df.index.duplicated()]
    df["sim"] = df["sim"].interpolate(method="linear", limit_area="inside")
    df = df.dropna(subset=["obs", "sim"])
    return df["sim"], df["obs"]


# ── geo helpers ─────────────────────────────────────────────────────────────────


@pn.cache
def load_world_oceans() -> gp.GeoDataFrame:
    """Maritime sector polygons; the GeoJSON ``name`` is renamed to ``sector`` here, once."""
    source = WORLD_OCEANS_GEOJSON if WORLD_OCEANS_GEOJSON.exists() else WORLD_OCEANS_URL
    df = gp.read_file(source)
    return df.rename(columns={"name": "sector"})


def find_ocean_for_station(station: pd.DataFrame, oceans_df: pd.DataFrame, xstr="lon", ystr="lat"):
    """Return ``(sector, ocean)`` for a station, e.g. ``("Adriatic Sea", "Mediterranean")``.

    ``(None, None)`` when the point falls outside every polygon.
    """
    point = shapely.geometry.Point(station[xstr], station[ystr])
    for _, ocean in oceans_df.iterrows():
        if point.within(ocean["geometry"].buffer(0)):
            return ocean["sector"], ocean["ocean"]
    return None, None


def assign_oceans(df: pd.DataFrame):
    oceans_ = load_world_oceans()
    unique_stations = df.station.unique()
    mapping = {}
    for unique_station in unique_stations:
        s = df[df.station == unique_station].iloc[0]
        mapping[unique_station] = find_ocean_for_station(s, oceans_, "lon", "lat")
    df[["sector", "ocean"]] = df.apply(
        lambda station: mapping[station.station],
        axis=1,
        result_type="expand",
    )
    return df
