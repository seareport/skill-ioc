"""cyclopts command implementations.

Heavy imports are done inside the command bodies so ``--help`` stays fast
(same convention as the ``meteo`` package).
"""
from __future__ import annotations

import pathlib
import sys
from typing import Annotated

from cyclopts import Parameter

from ._constants import DEFAULT_END
from ._constants import DEFAULT_MODELS
from ._constants import DEFAULT_PORT
from ._constants import DEFAULT_SOURCE
from ._constants import DEFAULT_START
from ._constants import DEFAULT_SURGE_MODEL
from ._constants import DEFAULT_WL_TYPE
from ._constants import DEMO_PORT
from ._constants import DEMO_SOURCE
from ._constants import DEMO_TITLE
from ._constants import DEMO_WL_TYPE
from ._constants import FES_DIR
from ._constants import HTML_DIR
from ._constants import ASSETS_DIR
from ._constants import ASSETS_URL_PREFIX
from ._constants import HTML_URL_PREFIX
from ._constants import META_CSV
from ._constants import STATS_STORE


def cli_assess(
    stations: Annotated[list[str], Parameter(consume_multiple=True)] = [],  # noqa: B006
    *,
    stations_file: pathlib.Path = META_CSV,
    models: Annotated[list[str], Parameter(name=["--models", "-m"], consume_multiple=True)] = DEFAULT_MODELS,  # noqa: B006
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    html_dir: pathlib.Path = HTML_DIR,
    stats_store: pathlib.Path = STATS_STORE,
    average: bool = False,
    fes_dir: pathlib.Path = FES_DIR,
    workers: int = 1,
) -> None:
    """
    Assess stations against obs: write one HTML page each and upsert the stats store.

    Per station: decompose obs and every model into tide + surge (detide/pytides),
    overlay FES2022, draw amplitude/phase bar charts and seastats boxes, save
    ``<html-dir>/<station>_tide_surge.html`` and upsert the station into the Zarr
    store read by ``skill-ioc dashboard``. A failing station is reported and
    skipped; the exit code is 1 if any station failed.

    For every observed surge POT peak, the store also contains observed/model TWL at
    that timestamp and their independent TWL maxima within +/-12 hours. The maximum
    timestamps and their offsets from the observed surge peak are stored as
    ``extreme_twl_time_*`` and ``extreme_twl_tdiff_*`` (hours); the coincident values
    use ``extreme_twl_at_surge_*`` and the local maxima use ``extreme_twl_observed``
    and ``extreme_twl_model``.

    Parameters
    ----------
    stations : list[str]
        Station ids ``<ioc_code>_<sensor>`` as named in the obs folder, e.g.
        ``skill-ioc assess beno_rad beno_prs``; a bare code expands to *every*
        sensor with a transformation (``beno`` -> ``beno_prs``, ``beno_rad``).
        When given, ``--stations-file`` is ignored.
    stations_file : Path
        Station codes to assess when no station is given: a ``.csv`` is read from its
        ``ioc_code`` column (``meta.csv`` layout), any other file as whitespace or
        newline separated codes with ``#`` comments. Codes without a transformation
        are skipped.
    models : list[str]
        Model runs, read from ``data/models/<model>/IOC-<station>.parquet``.
    start, end : str
        Analysis window (anything ``pandas`` parses).
    html_dir : Path
        Output directory for the per-station HTML pages.
    stats_store : Path
        Zarr store upserted with each station's seastats + harmonic metrics.
    average : bool
        Average obs and models over ``RESAMPLE`` bins (labelled at bin centre)
        before the analysis.
    fes_dir : Path
        Directory pyTMD resolves FES2022 against: it must hold
        ``fes2022b/ocean_tide_extrapolated/*_fes2022.nc``. FES is skipped if not found.
    workers : int
        Stations processed in parallel (one process each). ``1`` runs sequentially
        in-process, which is easiest to debug. Workers build the pages and stats; the
        parent alone upserts the stats store, as each station finishes. Each worker is
        pinned to one BLAS/OpenMP thread unless ``OMP_NUM_THREADS`` etc. are set. On HPC,
        size it to the cores and memory of the allocation: an OOM-killed worker fails
        the stations still pending.
    """
    from ._assess import run_assess
    from ._utils import expand_stations
    from ._utils import read_stations_file

    if stations:
        todo = expand_stations(list(stations))
    else:
        todo = expand_stations(read_stations_file(stations_file), warn_unknown=False)
    if not todo:
        print("no station to assess", file=sys.stderr)
        sys.exit(2)

    html_dir.mkdir(parents=True, exist_ok=True)
    failed = run_assess(
        todo, models=models, start=start, end=end, html_dir=html_dir, stats_store=stats_store,
        average=average, fes_dir=fes_dir, workers=workers,
    )
    if failed:
        print(f"\n{len(failed)}/{len(todo)} failed: {' '.join(failed)}", file=sys.stderr)
        sys.exit(1)


def cli_page(
    station: str,
    *,
    models: Annotated[list[str], Parameter(name=["--models", "-m"], consume_multiple=True)] = DEFAULT_MODELS,  # noqa: B006
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    html_dir: pathlib.Path = HTML_DIR,
    fes_dir: pathlib.Path = FES_DIR,
) -> None:
    """
    Build the HTML page of one station for a chosen set of models (no stats store update).

    Same figure as ``skill-ioc assess``; the file is named after the station, models and
    window so it never overwrites the ``assess`` pages. This is what the dashboard
    runs when a map point is confirmed. The last line printed is the output path.

    Parameters
    ----------
    station : str
        Station id ``<ioc_code>_<sensor>``, e.g. ``beno_rad``.
    models : list[str]
        Model runs, read from ``data/models/<model>/IOC-<code>.parquet``.
    start, end : str
        Analysis window (anything ``pandas`` parses).
    html_dir : Path
        Output directory.
    fes_dir : Path
        Directory holding ``fes2022b/ocean_tide_extrapolated/*_fes2022.nc``.
    """
    from ._plot import export_station_page

    print(export_station_page(station, list(models), start, end, html_dir, fes_dir))


def cli_dashboard(
    *,
    stats_store: pathlib.Path = STATS_STORE,
    wl_type: str = DEFAULT_WL_TYPE,
    model: str = DEFAULT_SOURCE,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    html_dir: pathlib.Path = HTML_DIR,
    fes_dir: pathlib.Path = FES_DIR,
    surge_model: str = DEFAULT_SURGE_MODEL,
    address: str = "localhost",
    port: int = DEFAULT_PORT,
    show: bool = True,
    allow_websocket_origin: Annotated[list[str], Parameter(consume_multiple=True)] = [],  # noqa: B006
) -> None:
    """
    Serve the interactive skill dashboard (map, boxplots, Taylor diagram) from the stats store.

    The Storm events tab adds a surge-threshold storm selector, track/station map,
    a stored TWL-maximum scatter and a station-click TWL plot.
    Its map and time-series axes are independent of the other tabs.

    Water level and model switch all three plots; the map metric changes the map
    only, the boxplot metrics change the boxplots only, and the Taylor colouring
    changes the Taylor diagram only.

    Clicking a station on the map opens a dialog to pick the models; confirming
    builds that station's time-series page (like ``skill-ioc page``) in a subprocess
    and returns its URL. Pages are written to ``--html-dir`` and served under
    ``/html/``.

    The server has no authentication, and anyone who can reach it can trigger page
    builds (CPU heavy). It binds to localhost by default; only change ``--address``
    on a network you trust.

    Parameters
    ----------
    stats_store : Path
        Zarr store written by ``skill-ioc assess``.
    wl_type : str
        Initial water level: ``twl``, ``tide`` or ``surge``.
    model : str
        Initial model / source (falls back to the first available one).
    start, end : str
        Analysis window used for the pages built from the map.
    html_dir : Path
        Where on-demand pages are written (and served from, under ``/html/``).
    fes_dir : Path
        FES2022 directory passed to the on-demand page builds (see ``assess``).
    surge_model : str
        Initial model of the storm-surge tabs; a widget per tab lets you switch
        between all models with surge extremes in the store (e.g. ``r1201-elev``,
        ``r1205-elev``).
    address : str
        Interface to bind.
    port : int
        Port to serve on.
    show : bool
        Open a browser tab. Use ``--no-show`` on a remote machine.
    allow_websocket_origin : list[str]
        Extra ``host:port`` origins allowed to connect (e.g. when behind a proxy).
    """
    from ._dashboards import SkillDashboard

    _serve(
        SkillDashboard, "Skill dashboard", stats_store, wl_type, model, start, end, html_dir, fes_dir,
        surge_model, address, port, show, allow_websocket_origin,
    )


def cli_dashboard_demo(
    *,
    stats_store: pathlib.Path = STATS_STORE,
    wl_type: str = DEMO_WL_TYPE,
    model: str = DEMO_SOURCE,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    html_dir: pathlib.Path = HTML_DIR,
    fes_dir: pathlib.Path = FES_DIR,
    surge_model: str = DEFAULT_SURGE_MODEL,
    address: str = "localhost",
    port: int = DEMO_PORT,
    show: bool = True,
    allow_websocket_origin: Annotated[list[str], Parameter(consume_multiple=True)] = [],  # noqa: B006
) -> None:
    """
    Serve the simplified skill dashboard for management demos (two tabs).

    Skill assessment: station map, Taylor diagram and one boxplot per headline metric
    (correlation coefficient, KGE, MSE, mean bias, RMSD, error quantile 99), titled with
    their full names. Storm events: the same tab as ``skill-ioc dashboard``, with the
    model max water level mesh always on and a fixed 1 m minimum observed surge peak
    (no threshold or mesh widgets). The storm-surge extremes and model-vs-obs error tabs
    are left out. An "About the model" header button opens, from every tab, a
    short model description next to a globe image linking to the interactive SeaReport globe. ``skill-ioc dashboard`` is unchanged.

    The server has no authentication, and anyone who can reach it can trigger page
    builds (CPU heavy). It binds to localhost by default; only change ``--address``
    on a network you trust.

    Parameters
    ----------
    stats_store : Path
        Zarr store written by ``skill-ioc assess``.
    wl_type : str
        Initial water level: ``twl``, ``tide`` or ``surge``.
    model : str
        Initial model / source (falls back to the first available one).
    start, end : str
        Analysis window used for the pages built from the map.
    html_dir : Path
        Where on-demand pages are written (and served from, under ``/html/``).
    fes_dir : Path
        FES2022 directory passed to the on-demand page builds (see ``assess``).
    surge_model : str
        Preferred model of the Storm events tab.
    address : str
        Interface to bind.
    port : int
        Port to serve on (the core dashboard uses 5006, so both can run together).
    show : bool
        Open a browser tab. Use ``--no-show`` on a remote machine.
    allow_websocket_origin : list[str]
        Extra ``host:port`` origins allowed to connect (e.g. when behind a proxy).
    """
    from ._dashboards import DemoSkillDashboard

    _serve(
        DemoSkillDashboard, DEMO_TITLE, stats_store, wl_type, model, start, end, html_dir,
        fes_dir, surge_model, address, port, show, allow_websocket_origin,
    )


def _serve(
    dashboard_cls, title, stats_store, wl_type, model, start, end, html_dir, fes_dir, surge_model,
    address, port, show, allow_websocket_origin,
) -> None:
    import panel as pn

    from ._stats import load_stats

    ds = load_stats(stats_store)  # loaded once, shared read-only across sessions

    html_dir.mkdir(parents=True, exist_ok=True)

    def app():
        return dashboard_cls(
            ds, wl_type=wl_type, source=model, start=start, end=end, html_dir=html_dir,
            surge_model=surge_model, fes_dir=fes_dir.resolve(),
        ).dashboard

    pn.serve(
        app,
        static_dirs={HTML_URL_PREFIX: str(html_dir.resolve()), ASSETS_URL_PREFIX: str(ASSETS_DIR)},
        address=address,
        port=port,
        show=show,
        title=title,
        allow_websocket_origin=allow_websocket_origin or None,
    )
