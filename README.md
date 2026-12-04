# skill-ioc

Tide/surge assessment against IOC tide gauges: observations are cleaned with `ioc_cleanup` and
decomposed into tide + surge with `detide`; model analysis, skill metrics, dashboards, and reporting
live here.

## CLI reference

Generated from the cyclopts app by `scripts/update_readme.py`; do not edit by hand.

<!-- CLI:START -->

### skill-ioc

```console
skill-ioc COMMAND
```

Tide/surge skill assessment against IOC tide gauges

**Commands**:

* [`assess`](#skill-ioc-assess): Assess stations against obs: write one HTML page each and upsert the stats store.
* [`dashboard`](#skill-ioc-dashboard): Serve the interactive skill dashboard (map, boxplots, Taylor diagram) from the stats store.
* [`dashboard-demo`](#skill-ioc-dashboard-demo): Serve the simplified skill dashboard for management demos (two tabs).
* [`page`](#skill-ioc-page): Build the HTML page of one station for a chosen set of models (no stats store update).

#### skill-ioc assess

```console
skill-ioc assess [OPTIONS] [ARGS]
```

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

**Parameters**:

* `STATIONS, --stations, --empty-stations`: Station ids ``<ioc_code>_<sensor>`` as named in the obs folder, e.g.
    ``skill-ioc assess beno_rad beno_prs``; a bare code expands to *every*
    sensor with a transformation (``beno`` -> ``beno_prs``, ``beno_rad``).
    When given, ``--stations-file`` is ignored. *[default: []]*
* `--stations-file PATH`: Station codes to assess when no station is given: a ``.csv`` is read from its
    ``ioc_code`` column (``meta.csv`` layout), any other file as whitespace or
    newline separated codes with ``#`` comments. Codes without a transformation
    are skipped. *[default: data/meta.csv]*
* `--models, -m STR..., --empty-models`: Model runs, read from ``data/models/<model>/IOC-<station>.parquet``. *[default: ['r1201-elev', 'r1205-elev']]*
* `--start STR`: *[default: 2020-01-08]*
* `--end STR`: *[default: 2021-03-31]*
* `--html-dir PATH`: Output directory for the per-station HTML pages. *[default: html]*
* `--stats-store PATH`: Zarr store upserted with each station's seastats + harmonic metrics. *[default: stats.zarr]*
* `--average, --no-average`: Average obs and models over ``RESAMPLE`` bins (labelled at bin centre)
    before the analysis. *[default: False]*
* `--fes-dir PATH`: Directory pyTMD resolves FES2022 against: it must hold
    ``fes2022b/ocean_tide_extrapolated/*_fes2022.nc``. FES is skipped if not found. *[default: .]*
* `--workers INT`: Stations processed in parallel (one process each). ``1`` runs sequentially
    in-process, which is easiest to debug. Workers build the pages and stats; the
    parent alone upserts the stats store, as each station finishes. Each worker is
    pinned to one BLAS/OpenMP thread unless ``OMP_NUM_THREADS`` etc. are set. On HPC,
    size it to the cores and memory of the allocation: an OOM-killed worker fails
    the stations still pending. *[default: 1]*

#### skill-ioc page

```console
skill-ioc page [OPTIONS] STATION
```

Build the HTML page of one station for a chosen set of models (no stats store update).

Same figure as ``skill-ioc assess``; the file is named after the station, models and
window so it never overwrites the ``assess`` pages. This is what the dashboard
runs when a map point is confirmed. The last line printed is the output path.

**Parameters**:

* `STATION, --station`: Station id ``<ioc_code>_<sensor>``, e.g. ``beno_rad``. **[required]**
* `--models, -m STR..., --empty-models`: Model runs, read from ``data/models/<model>/IOC-<code>.parquet``. *[default: ['r1201-elev', 'r1205-elev']]*
* `--start STR`: *[default: 2020-01-08]*
* `--end STR`: *[default: 2021-03-31]*
* `--html-dir PATH`: Output directory. *[default: html]*
* `--fes-dir PATH`: Directory holding ``fes2022b/ocean_tide_extrapolated/*_fes2022.nc``. *[default: .]*

#### skill-ioc dashboard

```console
skill-ioc dashboard [OPTIONS]
```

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

**Parameters**:

* `--stats-store PATH`: Zarr store written by ``skill-ioc assess``. *[default: stats.zarr]*
* `--wl-type STR`: Initial water level: ``twl``, ``tide`` or ``surge``. *[default: tide]*
* `--model STR`: Initial model / source (falls back to the first available one). *[default: r1205]*
* `--start STR`: *[default: 2020-01-08]*
* `--end STR`: *[default: 2021-03-31]*
* `--html-dir PATH`: Where on-demand pages are written (and served from, under ``/html/``). *[default: html]*
* `--fes-dir PATH`: FES2022 directory passed to the on-demand page builds (see ``assess``). *[default: .]*
* `--surge-model STR`: Initial model of the storm-surge tabs; a widget per tab lets you switch
    between all models with surge extremes in the store (e.g. ``r1201-elev``,
    ``r1205-elev``). *[default: r1205-elev]*
* `--address STR`: Interface to bind. *[default: localhost]*
* `--port INT`: Port to serve on. *[default: 5006]*
* `--show, --no-show`: Open a browser tab. Use ``--no-show`` on a remote machine. *[default: True]*
* `--allow-websocket-origin STR..., --empty-allow-websocket-origin`: Extra ``host:port`` origins allowed to connect (e.g. when behind a proxy). *[default: []]*

#### skill-ioc dashboard-demo

```console
skill-ioc dashboard-demo [OPTIONS]
```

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

**Parameters**:

* `--stats-store PATH`: Zarr store written by ``skill-ioc assess``. *[default: stats.zarr]*
* `--wl-type STR`: Initial water level: ``twl``, ``tide`` or ``surge``. *[default: twl]*
* `--model STR`: Initial model / source (falls back to the first available one). *[default: r1205-elev]*
* `--start STR`: *[default: 2020-01-08]*
* `--end STR`: *[default: 2021-03-31]*
* `--html-dir PATH`: Where on-demand pages are written (and served from, under ``/html/``). *[default: html]*
* `--fes-dir PATH`: FES2022 directory passed to the on-demand page builds (see ``assess``). *[default: .]*
* `--surge-model STR`: Preferred model of the Storm events tab. *[default: r1205-elev]*
* `--address STR`: Interface to bind. *[default: localhost]*
* `--port INT`: Port to serve on (the core dashboard uses 5006, so both can run together). *[default: 5007]*
* `--show, --no-show`: Open a browser tab. Use ``--no-show`` on a remote machine. *[default: True]*
* `--allow-websocket-origin STR..., --empty-allow-websocket-origin`: Extra ``host:port`` origins allowed to connect (e.g. when behind a proxy). *[default: []]*

<!-- CLI:END -->

## Layout

```
skill_ioc/
├── __main__.py           # cyclopts entry point: assess / page / dashboard commands
├── _cli.py               # command implementations
├── _constants.py         # paths, default models/window, thresholds
├── _plot.py              # per-station tide/surge HTML figure
├── _tidal.py             # harmonic analysis (detide), FES2022 reference, tidal metrics
├── _stats.py             # seastats metrics, surge/TWL extremes, Zarr stats store I/O
├── _dashboards.py        # panel dashboard: map, boxplots, Taylor diagram, Storm events tab
├── _pages.py             # on-demand station pages built in subprocesses (from the dashboard)
├── _storm_selection.py   # StormCatalogue: storms ↔ nearby stations ↔ stored extremes
├── _storm_tracks.py      # storm track loading, station–track distances
├── _taylor.py            # Taylor diagram
└── _utils.py             # station id expansion, page naming
tests/
```

Local inputs and outputs are not tracked (see `.gitignore`):

```
data/                   # symlink: obs/, models/<model>/IOC-<station>.parquet, storm_tracks.zarr.zip
transformations/        # symlink: ioc_cleanup transformations
fes2022b/               # symlink: FES2022 tidal atlas
html/, html_avg/        # per-station pages written by `assess`
max_elevation/          # spost storm-max meshes + summary.csv
stats*.zarr             # stats stores read by `dashboard`
```

## Storm maximum-elevation extraction

Select storms and extract SCHISM maximum elevation directly with `spost`; no `stats.zarr` input is
required:

```bash
spost extract storm-max \
    --input-path r1200/r1205/runs \
    --obs-path data/obs \
    --tracks data/storm_tracks.zarr.zip \
    --threshold 1.0 \
    --output-dir max_elevation
```

`spost` cleans and detides the IOC observations, applies the threshold only to observed surge, and
writes `storms.txt`, one cropped `{storm}_{model}.nc` per storm, and `summary.csv`. Use `--dry-run`
to inspect the selection and extraction windows without computing elevations.

The downstream Storm events dashboard can still use model-aware stored extremes for analysis. It
locates maximum-elevation meshes by storm SID and model version in `summary.csv`, with legacy
filename matching as a fallback.
