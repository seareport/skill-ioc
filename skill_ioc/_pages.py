"""On-demand station pages for the dashboard.

A page is the static HTML built for a user-chosen set of models (time-series and
tidal-amplitude tabs, without the stats boxes). The build is CPU heavy (harmonic analysis of obs and
every model), so it runs in a ``skill-ioc page`` subprocess:

* the dashboard's event loop is never blocked and a crash cannot take it down;
* a hung build can be killed (``PAGE_TIMEOUT_S``);
* at most ``MAX_PARALLEL_PAGES`` builds run at once, across all browser sessions;
* the same (station, models, window) requested twice - by one or several
  sessions - is built once; an existing page is reused as is.
"""
from __future__ import annotations

import asyncio
import pathlib
import sys

from ._constants import FES_DIR
from ._constants import HTML_URL_PREFIX
from ._constants import MAX_PARALLEL_PAGES
from ._constants import PAGE_TIMEOUT_S
from ._utils import station_page_name

_inflight: dict[str, asyncio.Future[pathlib.Path]] = {}
_slots: asyncio.Semaphore | None = None


def page_url(path: pathlib.Path) -> str:
    """URL of a page relative to the dashboard root (served via ``static_dirs``)."""
    return f"{HTML_URL_PREFIX}/{path.name}"


async def _run_build(
    station: str, models: list[str], start: str, end: str, html_dir: pathlib.Path, out: pathlib.Path,
    fes_dir: pathlib.Path,
) -> pathlib.Path:
    global _slots
    if _slots is None:
        _slots = asyncio.Semaphore(MAX_PARALLEL_PAGES)
    async with _slots:
        if out.exists():  # built while we were queued
            return out
        # argv list, no shell: station/model names are never interpreted
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "skill_ioc", "page", station,
            "--models", *models, "--start", start, "--end", end, "--html-dir", str(html_dir),
            "--fes-dir", str(fes_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), PAGE_TIMEOUT_S)
        except BaseException:  # timeout or cancellation: never leave the child running
            proc.kill()
            await proc.wait()
            raise
        if proc.returncode != 0 or not out.exists():
            tail = "\n".join(stdout.decode(errors="replace").strip().splitlines()[-8:])
            raise RuntimeError(f"page build failed (exit {proc.returncode}):\n{tail}")
        return out


async def build_page(
    station: str, models: list[str], start: str, end: str, html_dir: pathlib.Path,
    fes_dir: pathlib.Path = FES_DIR,
) -> pathlib.Path:
    """Path of the page for this selection, building it first if it does not exist."""
    models = sorted(models)
    out = html_dir / station_page_name(station, models, start, end)
    if out.exists():
        return out
    fut = _inflight.get(out.name)
    if fut is None:
        fut = asyncio.ensure_future(_run_build(station, models, start, end, html_dir, out, fes_dir))
        _inflight[out.name] = fut
        fut.add_done_callback(lambda _f: _inflight.pop(out.name, None))
    # shield: a browser tab closing (cancelling this await) must not kill a build
    # another session is waiting for
    return await asyncio.shield(fut)
