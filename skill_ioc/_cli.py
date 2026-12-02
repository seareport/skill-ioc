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
from ._constants import FES_DIR
from ._constants import HTML_DIR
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
    """
    import traceback

    import pandas as pd

    from ._plot import build_figure
    from ._stats import compute_full_stats
    from ._stats import compute_surge_extremes
    from ._stats import save_stats
    from ._tidal import FULL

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
    failed: list[str] = []
    for i, station in enumerate(todo):
        print(f"── {station} ({i}/{len(todo)}) ──", flush=True)
        try:
            pane, all_series, tidal_stats, tidal_consts = build_figure(
                station, models, start, end, const=FULL, average=average, fes_dir=fes_dir,
            )
            output = html_dir / f"{station}_tide_surge.html"
            pane.save(output, title=station)
            print(f"saved {output}")
            df = compute_full_stats(station, all_series)
            extremes = compute_surge_extremes(station, all_series)
            df = pd.concat([s for s in (df, tidal_stats) if not s.empty], ignore_index=True)
            if df.empty:
                print("no stats computed")
                continue
            store = save_stats(df, stats_store, consts=tidal_consts, extremes=extremes)
            print(f"upserted {station} into {store} ({len(df)} rows, {len(extremes)} surge extremes)")
        except Exception as exc:  # noqa: BLE001 - one bad station must not stop the batch
            traceback.print_exc()
            print(f"  ⚠ FAILED: {station}: {exc}", file=sys.stderr, flush=True)
            failed.append(station)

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
    import panel as pn

    from ._dashboards import SkillDashboard
    from ._stats import load_stats

    ds = load_stats(stats_store)  # loaded once, shared read-only across sessions

    html_dir.mkdir(parents=True, exist_ok=True)

    def app():
        return SkillDashboard(
            ds, wl_type=wl_type, source=model, start=start, end=end, html_dir=html_dir,
            surge_model=surge_model, fes_dir=fes_dir.resolve(),
        ).dashboard

    pn.serve(
        app,
        static_dirs={HTML_URL_PREFIX: str(html_dir.resolve())},
        address=address,
        port=port,
        show=show,
        title="Skill dashboard",
        allow_websocket_origin=allow_websocket_origin or None,
    )
