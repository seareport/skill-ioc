"""Paths, defaults, palettes and metric configuration.

Dependency-free on purpose (stdlib only) so the CLI can import defaults for
``--help`` without pulling in holoviews/xarray/pyTMD.
"""
from __future__ import annotations

import pathlib

import ioc_cleanup as C

# ── paths & defaults ─────────────────────────────────────────────────────────
OBS_DIR = pathlib.Path("data/obs")
JSON_DIR = C._tools.JSON_DIR
MODELS_DIR = pathlib.Path("data/models")
STATS_STORE = pathlib.Path("stats.zarr")
HTML_DIR = pathlib.Path("html")
# directory pyTMD resolves the FES2022_extrapolated files against: <fes-dir>/fes2022b/ocean_tide_extrapolated/*_fes2022.nc
FES_DIR = pathlib.Path(".")
FES_MODEL = "FES2022_extrapolated"
FES_VARIABLE = "FES2022_extrapolated"
META_CSV = pathlib.Path("data/meta.csv")
META_URL = "https://zenodo.org/records/23241131/files/meta.csv"
STORM_TRACKS_ARCHIVE = pathlib.Path("data/storm_tracks.zarr.zip")
# per-storm SCHISM max elevation meshes: {name}_{model}.nc (legacy: {YYYYMMDD}_{sid}_{name}.nc)
MAX_ELEVATION_DIR = pathlib.Path("max_elevation")
STORM_TRACKS_URL = "https://zenodo.org/api/records/24130859/files/storm_tracks.zarr.zip/content"
CDS_STATION_DISTANCE_DEG = 10.0
IBTRACS_STATION_DISTANCE_DEG = 5.0
DEFAULT_MODELS = ["r1201-elev", "r1205-elev"]
DEFAULT_START = "2020-01-08"
DEFAULT_END = "2021-03-31"
RESAMPLE_DETIDE = 20  # harmonic analysis sampling interval, fed to detide.resample
RESAMPLE_STATS = 60  # --average bin width; labels are shifted to the bin centre

# ── unified color palette ────────────────────────────────────────────────────
# Same colors in time-series lines AND amplitude bar charts.
COLOR_OBS = "black"
COLOR_FES = "#888888"  # grey
MODEL_COLORS = ["#2ca02c", "#d4b800", "#d62728"]  # green, gold, red

# ── layout ───────────────────────────────────────────────────────────────────
OPTS = dict(
    width=1200, height=400, xlabel="Time",
    legend_position="top_left", show_grid=True,
)
# Bar-chart sizing (matches auto_reports convention)
BARCHART_COMPARATIVE = {"height": 1200, "width": 450}
# Stats text-box sizing (one per time-series panel)
STATSBOX = {"width": 340, "height": OPTS["height"]}

# ── tidal constituents ───────────────────────────────────────────────────────
# Constituents to display in amplitude plots (ordered by tidal category)
CONSTITUENTS = [
    "M2", "S2", "N2", "K2", "2N2",       # Semi-diurnal
    "K1", "O1", "P1", "Q1", "J1", "S1",  # Diurnal
    "MF", "MM", "MSF", "SA", "SSA",      # Long period
    "M4", "MS4", "M6", "MN4",            # Short period (overtides)
]

CATEGORY_MAP = {
    "Semi-diurnal": [
        "M2", "S2", "N2", "K2", "2N2", "NU2", "MU2", "LAMBDA2",
        "T2", "R2", "L2", "2SM2",
    ],
    "Diurnal": [
        "K1", "O1", "P1", "Q1", "J1", "S1", "M1", "OO1", "RHO1", "2Q1",
    ],
    "Long-period": ["MF", "MM", "MSF", "SA", "SSA"],
    "Short-period": [
        "M3", "M4", "MS4", "M6", "MN4", "M8", "S4", "S6", "MK3", "2MK3",
    ],
}
_constituent_to_category = {c: cat for cat, cs in CATEGORY_MAP.items() for c in cs}

# ── harmonic (tidal) stats configuration ─────────────────────────────────────
# Scalar metrics derived from the harmonic constants. Every one is a closed-form
# function of the stored ``amplitude``/``phase`` arrays, so a user can recompute
# it from the same Zarr store — nothing is hidden behind a tuned coefficient.
# Same 20 constituents as the bar charts (= set of ``detide.constants.SHORT``).
TIDAL_SUMMED_CONSTITUENTS = CONSTITUENTS
TIDAL_FOCUS_CONSTITUENTS = ("M2",)  # per-constituent metrics emitted for these
TIDAL_METRICS = ("rss_amp", "complex_rmse")

# ── seastats export configuration ────────────────────────────────────────────
QUANTILES = (0.0, 0.90, 0.95, 0.99)
CLUSTER = 72  # hours, POT declustering window
SURGE_EXTREME_QUANTILE = 0.95
SURGE_EXTREME_CLUSTER = 24  # hours; notebook dashboard event matching
TWL_EXTREME_WINDOW = 12  # hours either side of the observed surge peak
WL_TYPES = ("twl", "tide", "surge")
# Columns skill_diagram() reads for Taylor and multimetric diagrams
TAYLOR_METRICS = ("cc", "sim_std", "obs_std", "rmsd", "urmsd", "mb")
DIAGRAM_TYPES = ("Taylor diagram", "Multimetric diagram")
DEFAULT_DIAGRAM_TYPE = DIAGRAM_TYPES[0]

# ── dashboard defaults ───────────────────────────────────────────────────────
DEFAULT_PORT = 5006
# permessage-deflate on the Bokeh websocket (Bokeh's default is off); the mesh raster compresses ~6x
WEBSOCKET_COMPRESSION_LEVEL = 6
HTML_URL_PREFIX = "html"  # the dashboard serves HTML_DIR under /<prefix>/
MAX_MODELS_PER_PAGE = len(MODEL_COLORS)  # one palette colour per model line
PAGE_TIMEOUT_S = 1800  # kill an on-demand page build after this long
MAX_PARALLEL_PAGES = 2  # concurrent on-demand builds across all dashboard sessions
TAP_TOLERANCE = 0.015  # map click -> station: max distance, as a fraction of the visible map width
DEFAULT_WL_TYPE = "tide"
DEFAULT_SOURCE = "r1205"
DEFAULT_SURGE_MODEL = "r1205-elev"
DEFAULT_MAP_METRIC = "rmsd"
DEFAULT_BOX_METRICS = [
    "cc", "kge", "lambda", "mse", "mb", "rmsd", "slope", "vd",
    "R1_abs_q99", "R3_abs_q99"
]
# Taylor marker colouring: categorical "ocean" (as in the notebook) or any Taylor metric
TAYLOR_COLOR_OPTIONS = ("ocean", *TAYLOR_METRICS)
CMAP_CONTINUOUS = "rainbow4"
# metrics where high is good: reversed colormap on the skill map (both dashboards)
INVERTED_CMAP_METRICS = ("cc",)
CMAP_CATEGORICAL = "glasbey"
MAP_SIZE = {"width": 1000, "height": 600}
TAYLOR_SIZE = {"width": 600, "height": 600}
BOXPLOT_OPTS = dict(width=170, height=400, grid=True)
BOXPLOT_YLIMS = {
    "cc": (0.7, 1),
    "kge": (0, 1),
    "lambda": (0.7, 1),
    "mb": (-0.05, 0.05),
    "mse": (0, 0.4),
    "rmsd": (0, 0.5),
    "slope": (0.5, 1.5),
    "vd": (-0.1, 0.1),
}
HEADER_BACKGROUND = "#007BFF"

# ── demo dashboard (skill-ioc dashboard-demo) ─────────────────────────────────
DEMO_PORT = DEFAULT_PORT + 1  # next to the core dashboard, so both can run side by side
DEMO_TITLE = "Seareport - Extreme Storm Events"
DEMO_TS_MODEL = "r1205-elev"
DEMO_SURGE_THRESHOLD = 1.0  # m; fixed min observed surge peak of the demo's Storm events tab
DEMO_INFO_BUTTON = "About the model"
ASSETS_DIR = pathlib.Path(__file__).parent / "assets"
ASSETS_URL_PREFIX = "assets"  # the dashboards serve ASSETS_DIR under /<prefix>/
WORLD_OCEANS_GEOJSON = ASSETS_DIR / "world_maritime_sectors.json"
WORLD_OCEANS_URL = (
    "https://gist.githubusercontent.com/tomsail/2fa52d9667312b586e7d3baee123b57b/"
    "raw/f121bd446e7c276e7230fb9896e4d487d63a8cb1/world_maritime_sectors.json"
)
DEMO_INFO_IMAGE = f"{ASSETS_URL_PREFIX}/seareport_globe.png"  # left of the pop-up
DEMO_GLOBE_URL = "https://tomsail.github.io/the.earth.seareport/"
# The Material dialog surface is capped at 560 px; while the modal body carries WIDE_MODAL_CLASS
# (info pop-up) it takes 80% of the window instead. Station dialogs keep the default size.
WIDE_MODAL_CLASS = "wide-modal"
WIDE_MODAL_CSS = f"""
.mdc-dialog__surface:has(.{WIDE_MODAL_CLASS}) {{ width: 80vw; max-width: 80vw !important; }}
.mdc-dialog__surface:has(.{WIDE_MODAL_CLASS}) .pn-modal-content {{ width: 100% !important; }}
"""
# image and text share the pop-up and stack on narrow screens
DEMO_INFO_LAYOUT = """
<div style="display:flex;flex-wrap:wrap;gap:24px;align-items:flex-start">
<a href="{globe_url}" target="_blank" rel="noopener" style="flex:1 1 280px;max-width:640px">
<img src="{image}" alt="SeaReport interactive globe" style="width:100%;height:auto;display:block">
</a>
<div style="flex:2 1 360px;min-width:0">{text}</div>
</div>
"""
# shared with management: keep it short; {n_stations}, {start}, {end}, {globe_url} are filled at runtime
DEMO_INFO_HTML = """
<h2>SeaReport global model</h2>
<p>SeaReport is a global 3D baroclinic ocean model developed by the JRC E.1 Floods team (Disaster Risk Management Unit)
to strengthen JRC expertise on coastal risks.</p>
<ul>
<li>Solver: <a href="https://schism-dev.github.io/schism/master/index.html" target="_blank" rel="noopener">SCHISM</a>,
developed by Y. J. Zhang at <a href="https://www.vims.edu/ccrm/" target="_blank" rel="noopener">VIMS</a>,
with monthly technical meetings with VIMS and NOAA OCS.</li>
<li>Mesh: global unstructured grid down to the coastline, about 11 million nodes, 33 vertical levels.</li>
<li>Forcing: ECMWF IFS HRES operational forecasts (MARS archive, ~9 km), hourly wind, pressure,
air temperature and humidity, radiation and precipitation.</li>
<li>Version shown: <code>r12</code> (runs r1201: ERA5 forcing, r1205: IFS HRES forcing). It adds full tidal self-attraction and loading,
developed at JRC and contributed to SCHISM.</li>
<li>Skill: model against {n_stations} IOC tide gauges (cleaned with
<a href="https://github.com/oceanmodeling/ioc_cleanup" target="_blank" rel="noopener">ioc_cleanup</a>),
{start} to {end}.</li>
</ul>
<p><b>Interactive globe:</b> explore the model's water levels and temperatures (qualitative) on
<a href="{globe_url}" target="_blank" rel="noopener">the.earth.seareport</a>.</p>
<h3>EuroHPC</h3>
<p>The model runs on <a href="https://eurohpcsupport.eu/supported-project/seareport/" target="_blank" rel="noopener">EuroHPC</a>
supercomputers: MeluXina (LuxProvide, Regular Access, 160,000 node-hours) and MareNostrum 5
(BSC, Extreme Scale Access, 240,000 node-hours). About 0.5 h of wall-clock time per simulated day
on 6,000-10,000 cores. SeaReport received the Best EuroHPC User 2026 award (EuroHPC User Days, Dublin).</p>
<h3>Acknowledgements</h3>
<ul>
<li><a href="https://github.com/oceanmodeling" target="_blank" rel="noopener">oceanmodeling GitHub community</a></li>
<li><a href="https://schism-dev.github.io/schism/master/index.html" target="_blank" rel="noopener">SCHISM</a> community</li>
<li><a href="https://www.luxprovide.lu/" target="_blank" rel="noopener">LuxProvide</a> and
<a href="https://bsc.es" target="_blank" rel="noopener">BSC</a> for the MeluXina and MareNostrum 5 EuroHPC facilities</li>
<li><a href="https://epicure-hpc.eu/2026/02/28/advancing-global-coastal-risk-modelling-through-reproducible-hpc-workflows-with-epicure/" target="_blank" rel="noopener">EPICURE</a> support team</li>
</ul>
<h3>Articles and publications</h3>
<ul>
<li><a href="https://eurohpcsupport.eu/supported-project/seareport/" target="_blank" rel="noopener">EuroHPC</a> project page</li>
<li><a href="https://epicure-hpc.eu/2026/02/28/advancing-global-coastal-risk-modelling-through-reproducible-hpc-workflows-with-epicure/" target="_blank" rel="noopener">EPICURE</a> blog post</li>
<li><a href="https://www.eurohpc-ju.europa.eu/eurohpc-user-days-2026-awards-celebrating-innovative-supercomputing-solutions-todays-challenges-2026-09-23_en" target="_blank" rel="noopener">EuroHPC User Days 2026 awards</a></li>
<li><a href="https://hdl.handle.net/20.500.11970/114351" target="_blank" rel="noopener">TELEMAC User Conference 2024</a></li>
<li><a href="https://www.waveworkshop.org/conferences/2025/Presentations/CC1_ThomasSailor_1330_JRC_seareport-STOFS2D-intercomparison_wave_workshop_thomas_saillour_v7.pdf" target="_blank" rel="noopener">Waveworkshop 2025</a></li>
<li><a href="https://doi.org/10.5194/egusphere-egu26-7777" target="_blank" rel="noopener">EGU 2026</a></li>
</ul>
<p><i>Disclaimer: SeaReport is under active development. The results shown are preliminary.</i></p>
"""

# ── storm-surge dashboard plotting ────────────────────────────────────────────
SURGE_BORDER = dict(left=80, right=10)
SURGE_TIME_FORMAT = {"@time": "datetime"}
SURGE_N_LISTED = 10
SURGE_SIZE = dict(map_width=1100, side_width=200, frame_height=800)
SURGE_METRICS = ["R1", "R1_abs", "R3", "R3_abs", "mean_error", "mean_error_abs"]
SURGE_N_TOP_EVENTS = {"R1": 1, "R3": 3, "mean_error": None}
SURGE_SELECTION_LABEL = {
    "R1": "top event", "R3": "mean of top 3 events", "mean_error": "mean of all events",
}
SURGE_MIN_STATIONS = 3
STORM_SURGE_THRESHOLD = 1.0  # m; default storm-selection cut on the max observed surge peak
SURGE_ERROR_LABEL = "model - obs (m)"
SURGE_COLORS = dict(event="#8B8B8BFF", station="#000000A4", median="#ff0000", reference="black")
SURGE_SKILL_SIZE = dict(map_width=1100, map_height=800, side_width=300, scatter_side=500)
SURGE_DIM_LABELS = dict(
    x="Longitude", y="Latitude", value=SURGE_ERROR_LABEL,
    observed="observed surge (m)", model="model surge (m)", peak="observed surge (m)",
    tidal_range="observed tidal range (m)", time="time observed",
)
SURGE_COLOR_OPTS = dict(cmap="rainbow4", logz=True)
STORM_STATION_COLOR = "black"
STORM_STATION_SIZE = 11
STORM_TRACK_COLOR = "#ff00ff"
# kept apart from the max elevation mesh cmap so the two colour scales cannot be confused
STORM_TIDAL_RANGE_CMAP = "kbc"
STORM_MAP_SIZE = dict(frame_width=1000, frame_height=780)
STORM_MAP_PAD = 0.03  # fraction of the storm extent added on each side when reframing
# right-hand column of the Storm events tab, stacked to match the map height
STORM_TS_SIZE = dict(frame_width=600, frame_height=330)
STORM_SCATTER_SIZE = dict(frame_width=550, frame_height=330)
STORM_SCATTER_POINT_SIZE = 9
SCATTER_TAP_TOLERANCE = 12  # scatter click -> station: max distance in screen pixels
MAX_ELEVATION_CMAP = "rainbow4"
MAX_ELEVATION_OPTS = dict(
    cmap=MAX_ELEVATION_CMAP, alpha=0.7, colorbar=True, colorbar_position="right",
    clabel="model max elevation (m)", tools=["hover"],
)
MAX_ELEVATION_CACHE = 8  # native meshes shared read-only; viewport rasters are session-specific
# NaN pixels (dry / outside the mesh) show no tooltip; NaN never reaches a custom formatter
MAX_ELEVATION_FILTER_JS = "return Number.isFinite(cb_data.value);"
SURGE_METRIC_CMAPS = dict(absolute="rainbow4", signed="RdBu_r")
SURGE_HOVER = dict(
    map_station="<b>@ioc_code</b><br>@events{safe}",
    station=[("station", "@ioc_code"), ("tidal range", "@tidal_range{0.00} m")],
    skill_station=[
        ("station", "@ioc_code"), ("location", "@location"), ("country", "@country"),
        ("events", "@n"), ("value", "@value{0.000} m"),
    ],
    event=[
        ("station", "@ioc_code"), ("date", "@time{%Y-%m-%d %H:%M}"),
        ("obs", "@observed{0.000} m"), ("model", "@model{0.000} m"),
        ("model - obs", "@error{0.000} m"),
    ],
    metric=[("station", "@ioc_code"), ("value", "@value{0.000} m")],
    selected=[
        ("station", "@ioc_code"), ("obs", "@observed{0.000} m"),
        ("model", "@model{0.000} m"), ("value", "@value{0.000} m"),
    ],
)
SURGE_OPTS = dict(
    map_points=dict(
        color="peak", size=10, line_color="k", colorbar=True, colorbar_position="bottom",
        tools=["pan", "wheel_zoom", "hover", "tap"], active_tools=["pan", "wheel_zoom", "tap"],
        hover_tooltips=SURGE_HOVER["map_station"],
    ),
    map_frame=dict(
        title="Storm Surge Extremes (Observed)", xlabel="Longitude", ylabel="Latitude", data_aspect=1,
        frame_width=SURGE_SIZE["map_width"], frame_height=SURGE_SIZE["frame_height"], default_tools=[],
    ),
    lat_profile=dict(
        color="observed", colorbar=True, size=5, show_grid=True,
        frame_width=SURGE_SIZE["side_width"], frame_height=SURGE_SIZE["frame_height"],
        tools=["hover"], hover_tooltips=SURGE_HOVER["station"], default_tools=[], toolbar=None,
    ),
    skill_map_points=dict(
        color="value", colorbar=True, size=9, line_color="k",
        tools=["pan", "wheel_zoom", "hover", "tap"], active_tools=["pan", "wheel_zoom", "tap"],
        hover_tooltips=SURGE_HOVER["skill_station"],
    ),
    skill_map_frame=dict(
        xlabel="Longitude", ylabel="Latitude", data_aspect=1, padding=0.05,
        frame_width=SURGE_SKILL_SIZE["map_width"], frame_height=SURGE_SKILL_SIZE["map_height"], default_tools=[],
    ),
    event_dots=dict(
        color=SURGE_COLORS["event"], alpha=0.4, size=5, tools=["hover"],
        hover_tooltips=SURGE_HOVER["event"], hover_formatters=SURGE_TIME_FORMAT,
    ),
    station_bars=dict(color=SURGE_COLORS["station"], line_width=1.5),
    station_caps=dict(
        color=SURGE_COLORS["station"], line_color=SURGE_COLORS["station"], marker="dash", angle=90,
        size=10, line_width=2, tools=["hover"], hover_tooltips=SURGE_HOVER["metric"],
    ),
    station_dots=dict(
        color=SURGE_COLORS["station"], size=6, tools=["hover"], hover_tooltips=SURGE_HOVER["selected"],
    ),
    median=dict(color=SURGE_COLORS["median"], line_width=3),
    reference=dict(color=SURGE_COLORS["reference"], alpha=0.3, line_dash="dotted", line_width=1),
    skill_lat_frame=dict(
        show_grid=True, frame_width=SURGE_SKILL_SIZE["side_width"],
        frame_height=SURGE_SKILL_SIZE["map_height"], default_tools=[], toolbar=None,
    ),
    scatter_frame=dict(
        show_grid=True, frame_width=SURGE_SKILL_SIZE["scatter_side"],
        frame_height=SURGE_SKILL_SIZE["scatter_side"], default_tools=[], toolbar=None,
    ),
)
SURGE_EVENT_TABLE = dict(
    columns=["ioc_code", "location", "country", "time", "observed", "model", "error", "abs_error"],
    titles={
        "ioc_code": "Station", "location": "Location", "country": "Country", "time": "Peak time",
        "observed": "Observed (m)", "model": "Model (m)", "error": "Error (m)", "abs_error": "|Error| (m)",
    },
    date_format="%Y-%m-%d %H:%M",
    number_format="0.000",
    numeric_columns=["observed", "model", "error", "abs_error"],
    show_index=False,
    sortable=True,
    sorters=[{"field": "observed", "dir": "desc"}],
    width=900,
    height=SURGE_SKILL_SIZE["scatter_side"],
    margin=0,
)
# Storm events tab: every stored peak of the selected storm's nearby stations (one row per peak;
# stations without a peak in the track window get one empty row)
STORM_EVENT_TABLE = dict(
    titles={
        "station": "Station", "location": "Location", "country": "Country",
        "distance_deg": "Distance to track (deg)", "time": "Obs surge peak time",
        "observed": "Obs surge (m)", "model": "Model surge (m)", "error": "Surge error (m)",
        "twl_observed": "Obs TWL max (m)", "twl_model": "Model TWL max (m)", "twl_error": "TWL error (m)",
        "tidal_range": "Obs tidal range (m)",
    },
    date_format="%Y-%m-%d %H:%M",
    number_format="0.000",
    height=320,
    margin=(0, 10),
)
SURGE_WIDGET_OPTS = dict(
    surge_value=dict(
        name="Surge values", value="absolute", width=220,
        options={"Absolute (m)": "absolute", "Relative to tidal range": "relative"},
    ),
    metric=dict(name="Variable", options=SURGE_METRICS, value="R1", width=200),
    window=dict(name="Median window (deg)", start=2, end=30, step=1, value=10, width=250),
)
# apply_ranges=False: VSpans emits pd.Timestamp extents that clash with Curve's np.datetime64
# in Panel's link_axes when a storm starts before or ends after the time series; padding=(0, 0.1)
# preserves hvplot's zero x-padding and 10% y-padding when bands are underlaid first.
STORM_BAND_OPTS = dict(
    color="#d3d3d3", alpha=0.25, line_width=0, show_legend=False, tools=["hover"],
    apply_ranges=False, padding=(0, 0.1),
    hover_tooltips=[
        ("Storm", "@name"),
        ("Start", "@start{%Y-%m-%d %H:%M} UTC"),
        ("End", "@end{%Y-%m-%d %H:%M} UTC"),
    ],
    hover_formatters={"@start": "datetime", "@end": "datetime"},
)


def lat_axis_opts() -> dict:
    from bokeh.models import MercatorTickFormatter, MercatorTicker
    return dict(
        yticks=MercatorTicker(dimension="lat"),
        yformatter=MercatorTickFormatter(dimension="lat"),
    )


def mercator_axes_opts() -> dict:
    from bokeh.models import MercatorTickFormatter
    return dict(
        xformatter=MercatorTickFormatter(dimension="lon"),
        yformatter=MercatorTickFormatter(dimension="lat"),
    )
