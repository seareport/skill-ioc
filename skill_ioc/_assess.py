"""Per-station assessment, run sequentially or in a process pool.

Workers compute and write the HTML page; the parent alone upserts the stats store,
because ``save_stats`` rewrites the whole Zarr store and concurrent writers would
clobber each other.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import multiprocessing
import os
import pathlib
import sys
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed

import pandas as pd

from ._plot import build_figure
from ._stats import compute_full_stats
from ._stats import compute_surge_extremes
from ._stats import save_stats
from ._tidal import FULL

# one BLAS/OpenMP thread per worker, otherwise N workers x N cores oversubscribe the node
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


@dataclasses.dataclass
class StationResult:
    station: str
    stats: pd.DataFrame = dataclasses.field(default_factory=pd.DataFrame)
    consts: pd.DataFrame = dataclasses.field(default_factory=pd.DataFrame)
    extremes: pd.DataFrame = dataclasses.field(default_factory=pd.DataFrame)
    log: str = ""
    error: str | None = None


def assess_station(
    station: str,
    *,
    models: Sequence[str],
    start: str,
    end: str,
    html_dir: pathlib.Path,
    average: bool,
    fes_dir: pathlib.Path,
    capture: bool = False,
) -> StationResult:
    # capture=True buffers the output so parallel stations print as whole blocks
    buffer = io.StringIO()
    with contextlib.ExitStack() as stack:
        if capture:
            stack.enter_context(contextlib.redirect_stdout(buffer))
            stack.enter_context(contextlib.redirect_stderr(buffer))
        try:
            pane, all_series, tidal_stats, tidal_consts = build_figure(
                station, list(models), start, end, const=FULL, average=average, fes_dir=fes_dir,
            )
            output = html_dir / f"{station}_tide_surge.html"
            pane.save(output, title=station)
            print(f"saved {output}")
            df = compute_full_stats(station, all_series)
            extremes = compute_surge_extremes(station, all_series)
            df = pd.concat([s for s in (df, tidal_stats) if not s.empty], ignore_index=True)
            result = StationResult(station, stats=df, consts=tidal_consts, extremes=extremes)
        except Exception as exc:  # noqa: BLE001 - one bad station must not stop the batch
            traceback.print_exc()
            result = StationResult(station, error=str(exc))
    result.log = buffer.getvalue()
    return result


def _upsert(result: StationResult, stats_store: pathlib.Path) -> str | None:
    if result.error is not None:
        return result.error
    if result.stats.empty:
        print("no stats computed")
        return None
    try:
        store = save_stats(result.stats, stats_store, consts=result.consts, extremes=result.extremes)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return f"upsert failed: {exc}"
    print(f"upserted {result.station} into {store} ({len(result.stats)} rows, {len(result.extremes)} surge extremes)")
    return None


def _report(result: StationResult, stats_store: pathlib.Path, failed: list[str]) -> None:
    error = _upsert(result, stats_store)
    if error is not None:
        print(f"  ⚠ FAILED: {result.station}: {error}", file=sys.stderr, flush=True)
        failed.append(result.station)


def run_assess(
    todo: Sequence[str],
    *,
    models: Sequence[str],
    start: str,
    end: str,
    html_dir: pathlib.Path,
    stats_store: pathlib.Path,
    average: bool,
    fes_dir: pathlib.Path,
    workers: int = 1,
) -> list[str]:
    kwargs = dict(models=list(models), start=start, end=end, html_dir=html_dir, average=average, fes_dir=fes_dir)
    n = len(todo)
    failed: list[str] = []

    if workers <= 1:
        for i, station in enumerate(todo, 1):
            print(f"── {station} ({i}/{n}) ──", flush=True)
            _report(assess_station(station, **kwargs), stats_store, failed)
        return failed

    for var in THREAD_ENV_VARS:
        os.environ.setdefault(var, "1")
    workers = min(workers, n)
    print(f"assessing {n} stations with {workers} workers", flush=True)
    # spawn: forking a process that already holds numpy/pyTMD/bokeh state is unsafe
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = {pool.submit(assess_station, station, capture=True, **kwargs): station for station in todo}
        for i, future in enumerate(as_completed(futures), 1):
            station = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - e.g. BrokenProcessPool when a worker is OOM-killed
                result = StationResult(station, error=f"worker died ({exc!r}); retry with fewer --workers")
            print(f"── {station} ({i}/{n}) ──", flush=True)
            print(result.log, end="", flush=True)
            _report(result, stats_store, failed)
    return failed
