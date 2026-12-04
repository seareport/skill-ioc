"""Panel dashboard over the stats Zarr store written by ``skill-ioc assess``.

Interaction model (one widget -> the plots it should affect, nothing more):

==========================  =================================================
widget                      re-renders
==========================  =================================================
water level, model          map + boxplots + Taylor (and the metric options)
map metric (Select)         map only
boxplot metrics (Multi)     boxplots only
Taylor colouring (Select)   Taylor diagram only
storm model (Select)        all plots of its storm-surge tab (data redraw via
                            hv streams; the layout itself is never rebuilt)
surge values (Select)       all plots + event table in both storm-surge tabs;
                            the two visible controls stay synchronised
storm event (Select)        its track map + TWL-maximum scatter plot
surge threshold + Apply     storm options
max water level (Checkbox)  storm track map only (SCHISM max elevation mesh)
==========================  =================================================

Clicking a station on the skill maps opens a dialog: pick the models, confirm,
and the station's time-series page (the static HTML ``skill-ioc assess`` writes)
is built on demand by :mod:`skill_ioc._pages`; the dialog then shows the page URL.
On the storm-event map, clicking instead updates that tab's independent TWL plot.

Layout follows ``auto_reports`` (``param.Parameterized`` + ``MaterialTemplate``
+ ``pn.bind``); the dashboard is built per browser session, the dataset is
loaded once and shared read-only.
"""
from __future__ import annotations

import html
import pathlib
from collections.abc import Callable
from urllib.parse import urljoin

import cartopy.crs as ccrs
import datashader
import geoviews as gv
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import param
import xarray as xr
from bokeh.models import CustomJS, DateFormatter, NumberFormatter
from holoviews.operation.datashader import rasterize

from holoviews.util.transform import lon_lat_to_easting_northing

from . import _pages
from . import _taylor
from ._constants import CMAP_CATEGORICAL
from ._constants import CMAP_CONTINUOUS
from ._constants import HEADER_BACKGROUND
from ._constants import SURGE_BORDER as BORDER
from ._constants import STORM_STATION_COLOR
from ._constants import STORM_STATION_SIZE
from ._constants import STORM_TIDAL_RANGE_CMAP
from ._constants import STORM_TRACK_COLOR
from ._constants import STORM_MAP_SIZE
from ._constants import STORM_SCATTER_SIZE
from ._constants import STORM_TS_SIZE
from ._constants import SURGE_COLOR_OPTS
from ._constants import SURGE_DIM_LABELS
from ._constants import SURGE_ERROR_LABEL as ERROR_LABEL
from ._constants import SURGE_EVENT_TABLE
from ._constants import SURGE_HOVER
from ._constants import SURGE_METRIC_CMAPS
from ._constants import SURGE_METRICS as METRICS
from ._constants import SURGE_MIN_STATIONS as MIN_STATIONS
from ._constants import SURGE_N_LISTED as N_LISTED
from ._constants import SURGE_N_TOP_EVENTS as N_TOP_EVENTS
from ._constants import SURGE_OPTS
from ._constants import SURGE_SELECTION_LABEL as SELECTION_LABEL
from ._constants import STORM_TRACKS_ARCHIVE
from ._constants import STORM_SURGE_THRESHOLD
from ._constants import SURGE_WIDGET_OPTS
from ._constants import COLOR_OBS
from ._constants import DEFAULT_BOX_METRICS
from ._constants import DEMO_BOX_OPTS
from ._constants import DEMO_BOX_YLIMS
from ._constants import DEMO_GLOBE_URL
from ._constants import DEMO_INFO_BUTTON
from ._constants import DEMO_INFO_HTML
from ._constants import DEMO_INFO_IMAGE
from ._constants import DEMO_INFO_LAYOUT
from ._constants import WIDE_MODAL_CLASS
from ._constants import WIDE_MODAL_CSS
from ._constants import DEMO_MAP_METRIC
from ._constants import DEMO_METRIC_NAMES
from ._constants import DEMO_TITLE
from ._constants import DEMO_SURGE_THRESHOLD
from ._constants import DEFAULT_END
from ._constants import DEFAULT_MAP_METRIC
from ._constants import DEFAULT_MODELS
from ._constants import DEFAULT_SOURCE
from ._constants import DEFAULT_START
from ._constants import DEFAULT_SURGE_MODEL
from ._constants import DEFAULT_TS_MODELS
from ._constants import DEFAULT_WL_TYPE
from ._constants import FES_DIR
from ._constants import HTML_DIR
from ._constants import MAX_ELEVATION_FILTER_JS
from ._constants import MAX_ELEVATION_OPTS
from ._constants import MAX_MODELS_PER_PAGE
from ._constants import MODEL_COLORS
from ._constants import MODELS_DIR
from ._constants import TAP_TOLERANCE
from ._constants import TAYLOR_COLOR_OPTIONS
from ._constants import TAYLOR_METRICS
from ._constants import TAYLOR_SIZE
from ._constants import WL_TYPES
from ._constants import lat_axis_opts
from ._constants import mercator_axes_opts
from ._plot import plot_metric_boxes
from ._plot import plot_metric_map
from ._stats import stats_to_geodataframe
from ._stats import stats_to_taylor
from ._storm_selection import StormCatalogue
from ._storm_selection import available_surge_models
from ._storm_selection import load_surge_events
from ._storm_selection import log_storms
from ._storm_selection import max_elevation_file
from ._storm_selection import storm_label
from ._storm_selection import storm_options
from ._storm_selection import threshold_message
from ._utils import available_models
from ._utils import get_json_file
from ._utils import load_series
from ._utils import split_station_id

pn.extension()
hv.extension("bokeh")

DIMS = {name: hv.Dimension(name, label=label) for name, label in SURGE_DIM_LABELS.items()}
TILES = hv.element.tiles.OSM()
_NOT_A_SOURCE = {"obs"}  # the reference carries no skill metrics


def _pick(options: list[str], *preferred: str | None) -> str | None:
    """First preferred value that is a valid option, else the first option."""
    for p in preferred:
        if p is not None and p in options:
            return p
    return options[0] if options else None


class SkillDashboard(param.Parameterized):
    """Stations on a map, metric distributions and a Taylor diagram for one (wl_type, model)."""

    title = "Skill dashboard"
    metric_names: dict[str, str] = {}  # metric -> full name shown in map and boxplot titles
    box_kwargs: dict = {}  # extra plot_metric_boxes arguments
    ts_models: list[str] | None = None  # restrict the station time-series pages to these models

    def __init__(
        self,
        ds: xr.Dataset,
        wl_type: str = DEFAULT_WL_TYPE,
        source: str = DEFAULT_SOURCE,
        start: str = DEFAULT_START,
        end: str = DEFAULT_END,
        html_dir: pathlib.Path = HTML_DIR,
        surge_model: str = DEFAULT_SURGE_MODEL,
        fes_dir: pathlib.Path = FES_DIR,
        **params,
    ):
        super().__init__(**params)
        self.ds = ds
        self.start, self.end, self.html_dir = start, end, pathlib.Path(html_dir)
        self.fes_dir = pathlib.Path(fes_dir)
        self._cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}

        wl_types = self.available_wl_types()
        if not wl_types:
            raise ValueError("the stats store contains no skill metrics")
        wl_type = _pick(wl_types, wl_type)
        sources = self.available_sources(wl_type)

        self.wl_select = pn.widgets.Select(name="Water level", options=wl_types, value=wl_type, width=160)
        self.source_select = pn.widgets.Select(
            name="Model", options=sources, value=_pick(sources, source), width=160,
        )
        self.map_metric = pn.widgets.Select(name="Map metric", options=[], width=200)
        self.box_metrics = pn.widgets.MultiSelect(name="Boxplot metrics", options=[], size=16, width=200)
        self.taylor_color = pn.widgets.Select(
            name="Taylor colouring", options=list(TAYLOR_COLOR_OPTIONS), value="ocean", width=200,
        )
        self._refresh_metric_options()

        # Map click -> station. One persistent Tap stream, re-attached to every new
        # map object (the map is rebuilt when the selection changes). ``_pts`` holds
        # the points of the map currently drawn, in the map's web-mercator coordinates.
        self._pts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._tap = hv.streams.Tap(x=None, y=None)
        self._tap.add_subscriber(self._on_tap)
        self._viewport = hv.streams.RangeXY()

        self.wl_select.param.watch(self._on_wl_type, "value")
        self.source_select.param.watch(self._on_source, "value")

        self._modal_body = pn.Column(width=460, margin=10)
        self.surge_views: StormSurgeDashboard | None = None
        self.surge_error: str | None = None
        self.storm_events: StormEventsDashboard | None = None
        self.storm_events_error: str | None = None
        self._build_storm_views(ds, surge_model)
        self.dashboard = self._build_template()

    def _build_storm_views(self, ds: xr.Dataset, surge_model: str) -> None:
        try:
            self.surge_views = StormSurgeDashboard(self.open_station_dialog, ds, surge_model)
        except (FileNotFoundError, ValueError) as exc:
            self.surge_error = str(exc)
        self._build_storm_events(ds, surge_model)

    def _build_storm_events(self, ds: xr.Dataset, surge_model: str, **kwargs) -> None:
        try:
            self.storm_events = StormEventsDashboard(ds, surge_model, **kwargs)
        except Exception as exc:  # noqa: BLE001 - an unavailable catalogue must not break the other tabs
            self.storm_events_error = str(exc)

    # ── what the store offers ────────────────────────────────────────────
    def available_wl_types(self) -> list[str]:
        """Water-level types holding at least one metric value (physical order)."""
        has = self.ds["value"].notnull().any(["station", "source", "metric"]).to_series()
        return [w for w in WL_TYPES if has.get(w, False)] + [
            w for w in has.index if has[w] and w not in WL_TYPES
        ]

    def available_sources(self, wl_type: str) -> list[str]:
        """Sources (models, FES) with metrics for ``wl_type``; ``obs`` excluded."""
        has = self.ds["value"].sel(wl_type=wl_type).notnull().any(["station", "metric"]).to_series()
        return [s for s in has.index if has[s] and s not in _NOT_A_SOURCE]

    def available_metrics(self, wl_type: str, source: str) -> list[str]:
        """Metrics with at least one finite value for the selection, in store order."""
        da = self.ds["value"].sel(wl_type=wl_type, source=source)
        has = da.notnull().any("station").to_series()
        return [str(m) for m in has.index if has[m]]

    # ── data (cached per selection) ──────────────────────────────────────
    def frames(self, wl_type: str, source: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """``(wide, taylor)`` frames, or ``None`` for a (wl_type, source) with no data.

        ``None`` happens transiently when the water level changes and the model
        widget has not been updated yet.
        """
        key = (wl_type, source)
        if key not in self._cache:
            if wl_type not in self.ds.wl_type.values or source not in self.ds.source.values:
                return None
            sub = self.ds.sel(wl_type=wl_type, source=source)
            wide = stats_to_geodataframe(self.ds, wl_type=wl_type, source=source)
            taylor_df = stats_to_taylor(sub["value"])
            cols = [m for m in TAYLOR_METRICS if m in taylor_df.columns]
            taylor_df = taylor_df.dropna(subset=cols).reset_index(drop=True)
            self._cache[key] = (wide, taylor_df)
        return self._cache[key]

    # ── widget bookkeeping ───────────────────────────────────────────────
    def _refresh_metric_options(self) -> None:
        wl, src = self.wl_select.value, self.source_select.value
        metrics = self.available_metrics(wl, src) if src is not None else []

        self.map_metric.options = metrics
        self.map_metric.value = _pick(metrics, self.map_metric.value, DEFAULT_MAP_METRIC)

        kept = [m for m in self.box_metrics.value if m in metrics]
        self.box_metrics.options = metrics
        self.box_metrics.value = kept or [m for m in DEFAULT_BOX_METRICS if m in metrics]

    def _on_wl_type(self, event) -> None:
        sources = self.available_sources(event.new)
        self.source_select.options = sources
        self.source_select.value = _pick(sources, self.source_select.value)
        self._refresh_metric_options()

    def _on_source(self, event) -> None:  # noqa: ARG002
        self._refresh_metric_options()

    # ── plots: each takes only the widget values it depends on ───────────
    def _map(self, wl_type: str, source: str, metric: str | None):
        fr = self.frames(wl_type, source)
        if fr is None or metric is None:
            self._set_map_points(None, None)
            return hv.Div("<i>no data</i>")
        label = self.metric_names.get(metric, metric)
        p = plot_metric_map(
            fr[0], metric, title=f"{label} - {source} - {wl_type} - {len(fr[0])} stations", label=label,
        )
        self._set_map_points(p, fr[0].dropna(subset=[metric]) if metric in fr[0] else None)
        return p

    # ── map click -> station ─────────────────────────────────────────────
    def _set_map_points(self, plot, drawn: pd.DataFrame | None) -> None:
        """Remember the stations drawn on ``plot`` and make the click streams follow it."""
        if plot is None or drawn is None or drawn.empty or not isinstance(plot, hv.Overlay):
            self._pts = None
            self._tap.source = self._viewport.source = None
            return
        x, y = lon_lat_to_easting_northing(drawn["lon"].to_numpy(), drawn["lat"].to_numpy())
        self._pts = (np.asarray(x, dtype=float), np.asarray(y, dtype=float), drawn["station"].to_numpy())
        self._tap.source = self._viewport.source = plot

    def _station_at(self, x: float | None, y: float | None) -> str | None:
        """Nearest drawn station to a click, within ``TAP_TOLERANCE`` of the visible map width."""
        if self._pts is None or x is None or y is None:
            return None
        px, py, names = self._pts
        xr = self._viewport.x_range
        if xr is not None and xr[1] > xr[0]:
            span = float(xr[1] - xr[0])
        else:  # no zoom/pan yet: the initial view is the data extent (+ padding)
            span = float(np.ptp(px)) * 1.2 or 1e6
        d = np.hypot(px - x, py - y)
        i = int(np.argmin(d))
        return str(names[i]) if d[i] <= TAP_TOLERANCE * span else None

    def _on_tap(self, x=None, y=None) -> None:
        station = self._station_at(x, y)
        if station is not None:
            self.open_station_dialog(station)

    # ── dialog: pick models, build the page, show its URL ────────────────
    def open_station_dialog(self, station: str) -> None:
        """Show the model-selection dialog of ``station`` (also callable without a click)."""
        row = self.ds[["location", "country", "lon", "lat"]].sel(station=station)
        title = f"{row['location'].item()} ({station})"
        models = available_models(station)
        if self.ts_models is not None:
            models = [m for m in self.ts_models if m in models]
        if not models:
            self._show_modal(
                pn.pane.Markdown(f"### {html.escape(title)}\n\nNo model time series found for this station."),
            )
            return

        preselected = [m for m in DEFAULT_MODELS if m in models][:MAX_MODELS_PER_PAGE]
        if not preselected and self.source_select.value in models:
            preselected = [self.source_select.value]
        picker = pn.widgets.MultiChoice(
            name=f"Models ({len(models)} available, max {MAX_MODELS_PER_PAGE})",
            options=models, value=preselected, max_items=MAX_MODELS_PER_PAGE, solid=False, width=420,
        )
        build = pn.widgets.Button(name="Build page", button_type="primary", width=130)
        cancel = pn.widgets.Button(name="Close", width=90)
        busy = pn.indicators.Progress(active=False, value=-1, width=420, visible=False)  # indeterminate bar
        status = pn.pane.HTML("", width=420)

        def refresh(*_):
            build.disabled = not (1 <= len(picker.value) <= MAX_MODELS_PER_PAGE)

        async def on_build(_event) -> None:
            chosen = list(picker.value)
            if not 1 <= len(chosen) <= MAX_MODELS_PER_PAGE or not set(chosen) <= set(available_models(station)):
                status.object = '<span style="color:#b00020">Invalid model selection.</span>'
                return
            picker.disabled = build.disabled = True
            busy.visible, busy.active, busy.value = True, True, None
            status.object = (
                f"Building {html.escape(station)} with {html.escape(', '.join(chosen))} "
                f"({html.escape(self.start)} &rarr; {html.escape(self.end)})&hellip; this takes a while; "
                "you can close this dialog, reopening the station later reuses the result."
            )
            try:
                out = await _pages.build_page(station, chosen, self.start, self.end, self.html_dir, self.fes_dir)
            except Exception as exc:  # noqa: BLE001 - report in the dialog, keep the dashboard alive
                status.object = f'<pre style="color:#b00020;white-space:pre-wrap">{html.escape(str(exc) or repr(exc))}</pre>'
            else:
                url = self._absolute_url(_pages.page_url(out))
                status.object = (
                    "Page ready:<br>"
                    f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener">{html.escape(url)}</a>'
                )
            finally:
                busy.active, busy.visible = False, False
                picker.disabled = False
                refresh()

        picker.param.watch(refresh, "value")
        build.on_click(on_build)
        cancel.on_click(lambda _e: self.dashboard.close_modal())
        refresh()

        self._show_modal(
            pn.pane.Markdown(
                f"### {html.escape(title)}\n"
                f"{row['country'].item()} &middot; {float(row['lat']):.3f}&deg;, {float(row['lon']):.3f}&deg;\n\n"
                f"Window: {html.escape(self.start)} &rarr; {html.escape(self.end)}",
                width=420,
            ),
            picker, pn.Row(build, cancel), busy, status,
        )

    def _show_modal(self, *objects, width: int | None = 460) -> None:
        # The template only renders modal roots that exist when the page is served,
        # so the modal holds one persistent container whose *contents* we swap.
        # width=None stretches over the modal box (80% of the window).
        if width is None:
            self._modal_body.param.update(sizing_mode="stretch_width", width=None, css_classes=[WIDE_MODAL_CLASS])
        else:
            self._modal_body.param.update(sizing_mode="fixed", width=width, css_classes=[])
        self._modal_body[:] = list(objects)
        self.dashboard.open_modal()

    @staticmethod
    def _absolute_url(relative: str) -> str:
        """Full URL of a path served by this app (relative if the browser URL is unknown yet)."""
        loc = pn.state.location
        href = getattr(loc, "href", "") if loc is not None else ""
        return urljoin(href, relative) if href else relative

    def _boxes(self, wl_type: str, source: str, metrics: list[str]):
        fr = self.frames(wl_type, source)
        if fr is None:
            return hv.Div("<i>no data</i>")
        return plot_metric_boxes(fr[0], list(metrics), names=self.metric_names, **self.box_kwargs)

    def _taylor(self, wl_type: str, source: str, colouring: str):
        fr = self.frames(wl_type, source)
        if fr is None or fr[1].empty:
            return hv.Div("<i>no Taylor data</i>")
        df = fr[1]
        categorical = colouring == "ocean"
        t = _taylor.taylor_hv(
            df,
            cmap=CMAP_CATEGORICAL if categorical else CMAP_CONTINUOUS,
            colouring=colouring,
            colorbar=not categorical,
            clabel=colouring,
        )
        if not categorical:
            lo, hi = np.nanpercentile(df[colouring], [2, 98])
            if hi > lo:
                t = t.opts(hv.opts.Points(clim=(float(lo), float(hi))), backend="bokeh")
        return t.opts(
            **TAYLOR_SIZE,
            title=f"Taylor diagram - {len(df)} stations - source: {source} - {wl_type}",
        )

    # ── layout ───────────────────────────────────────────────────────────
    def _skill_view(self) -> pn.Column:
        wl, src = self.wl_select, self.source_select
        map_pane = pn.bind(self._map, wl, src, self.map_metric)
        box_pane = pn.bind(self._boxes, wl, src, self.box_metrics)
        taylor_pane = pn.bind(self._taylor, wl, src, self.taylor_color)

        return pn.Column(
            pn.Row(wl, src),
            pn.Row(
                pn.Column(
                    self.map_metric,
                    pn.pane.Markdown("*Click a station to build its time-series page.*", margin=(0, 10)),
                    map_pane,
                ),
                pn.Column(self.taylor_color, taylor_pane),
            ),
            pn.Row(self.box_metrics, box_pane),
        )

    def _storm_tabs(self) -> list[tuple[str, pn.viewable.Viewable]]:
        tabs = []
        if self.storm_events is not None:
            tabs.append(("Storm events", self.storm_events.dashboard))
        else:
            tabs.append((
                "Storm events",
                pn.pane.Markdown(f"Storm-event dashboard unavailable: {self.storm_events_error}"),
            ))
        if self.surge_views is not None:
            tabs.extend([
                ("Storm surge extremes", self.surge_views.surge_dashboard),
                ("Model vs obs errors", self.surge_views.skill_dashboard),
            ])
        else:
            message = pn.pane.Markdown(f"Storm-surge dashboards unavailable: {self.surge_error}")
            tabs.extend([("Storm surge extremes", message), ("Model vs obs errors", message)])
        return tabs

    def _header(self) -> list[pn.viewable.Viewable]:
        return []

    def _build_template(self) -> pn.template.MaterialTemplate:
        return pn.template.MaterialTemplate(
            title=self.title,
            header_background=HEADER_BACKGROUND,
            header=self._header(),
            raw_css=[WIDE_MODAL_CSS],
            modal=[self._modal_body],
            main=pn.Tabs(("Skill assessment", self._skill_view()), *self._storm_tabs()),
        )


class DemoSkillDashboard(SkillDashboard):
    """Reduced dashboard for management demos: six metrics with full names, storm events only."""

    title = DEMO_TITLE
    metric_names = DEMO_METRIC_NAMES
    box_kwargs = dict(box_opts=DEMO_BOX_OPTS, ylims=DEMO_BOX_YLIMS)
    ts_models = DEFAULT_TS_MODELS

    def _refresh_metric_options(self) -> None:
        wl, src = self.wl_select.value, self.source_select.value
        available = self.available_metrics(wl, src) if src is not None else []
        metrics = [m for m in DEMO_METRIC_NAMES if m in available]
        self.map_metric.width = 300
        self.map_metric.options = {DEMO_METRIC_NAMES[m]: m for m in metrics}
        self.map_metric.value = _pick(metrics, self.map_metric.value, DEMO_MAP_METRIC)
        # not displayed: always the six metrics, in DEMO_METRIC_NAMES order
        self.box_metrics.options = metrics
        self.box_metrics.value = metrics

    def _build_storm_views(self, ds: xr.Dataset, surge_model: str) -> None:
        self._build_storm_events(ds, surge_model, demo=True)

    def _info_html(self) -> str:
        text = DEMO_INFO_HTML.format(
            n_stations=self.ds.sizes["station"], start=self.start, end=self.end, globe_url=DEMO_GLOBE_URL,
        )
        return DEMO_INFO_LAYOUT.format(globe_url=DEMO_GLOBE_URL, image=DEMO_INFO_IMAGE, text=text)

    def _show_info(self, _=None) -> None:
        self._show_modal(pn.pane.HTML(self._info_html(), sizing_mode="stretch_width"), width=None)

    def _header(self) -> list[pn.viewable.Viewable]:
        # in the header so it is reachable from every tab; reuses the station dialog's modal
        button = pn.widgets.Button(name=DEMO_INFO_BUTTON, icon="info-circle", button_type="light", width=170)
        button.on_click(self._show_info)
        return [button]

    def _skill_view(self) -> pn.Column:
        wl, src = self.wl_select, self.source_select
        return pn.Column(
            pn.Row(wl, src),
            pn.Row(
                pn.Column(
                    self.map_metric,
                    pn.pane.Markdown("*Click a station to build its time-series page.*", margin=(0, 10)),
                    pn.bind(self._map, wl, src, self.map_metric),
                ),
                pn.Column(self.taylor_color, pn.bind(self._taylor, wl, src, self.taylor_color)),
            ),
            pn.bind(self._boxes, wl, src, self.box_metrics),
        )

    def _storm_tabs(self) -> list[tuple[str, pn.viewable.Viewable]]:
        if self.storm_events is None:
            return [(
                "Storm events",
                pn.pane.Markdown(f"Storm-event dashboard unavailable: {self.storm_events_error}"),
            )]
        return [("Storm events", self.storm_events.dashboard)]


# ── storm-surge event dashboards ─────────────────────────────────────────────

def set_borders(plot, element) -> None:
    plot.state.min_border_left = BORDER["left"]
    plot.state.min_border_right = BORDER["right"]


def to_northing(lat: np.ndarray) -> np.ndarray:
    return lon_lat_to_easting_northing(np.zeros_like(lat), lat)[1]


def in_view(df: pd.DataFrame, x_range: tuple | None = None, y_range: tuple | None = None) -> pd.DataFrame:
    if x_range is None or y_range is None:
        return df
    return df[df.x.between(*x_range) & df.y.between(*y_range)]


def top_events_html(observed: pd.Series) -> str:
    top = observed.sort_values(ascending=False)
    rows = [f"{value:.3f}" for value in top.iloc[:N_LISTED]]
    if len(top) > N_LISTED:
        rows.append(f"… +{len(top) - N_LISTED} more")
    return "<br>".join(rows)


def base_metric(metric: str) -> str:
    return metric.removesuffix("_abs")


def error_column(metric: str) -> str:
    return "abs_error" if metric.endswith("_abs") else "error"


SURGE_VALUE_COLUMNS = ["observed", "model", "error", "abs_error"]
RELATIVE_SURGE_UNAVAILABLE = (
    "<i>Relative surge requires a positive observed tidal range; "
    "regenerate the station stats with skill-ioc assess.</i>"
)


def relative_surge(events: pd.DataFrame) -> pd.DataFrame:
    valid = np.isfinite(events["tidal_range"]) & events["tidal_range"].gt(0)
    relative = events.loc[valid].copy()
    relative[SURGE_VALUE_COLUMNS] = relative[SURGE_VALUE_COLUMNS].div(relative["tidal_range"], axis=0)
    return relative


def surge_dimensions(surge_mode: str) -> dict[str, hv.Dimension]:
    if surge_mode == "relative":
        observed = "observed surge / tidal range"
        model = "model surge / tidal range"
        error = "(model - obs) / tidal range"
    else:
        observed = "observed surge (m)"
        model = "model surge (m)"
        error = ERROR_LABEL
    return {
        "observed": hv.Dimension("observed", label=observed),
        "model": hv.Dimension("model", label=model),
        "peak": hv.Dimension("peak", label=observed),
        "value": hv.Dimension("value", label=error),
    }


def surge_hover(name: str, surge_mode: str) -> list[tuple[str, str]]:
    tooltips = SURGE_HOVER[name]
    if surge_mode == "absolute":
        return tooltips
    return [(label, fmt.replace("{0.000} m", "{0.000}")) for label, fmt in tooltips]


def surge_mode_suffix(surge_mode: str) -> str:
    return " - surge / observed tidal range" if surge_mode == "relative" else ""


def rolling_median(pos: np.ndarray, val: np.ndarray, grid: np.ndarray, half: float) -> np.ndarray:
    inside = np.abs(pos[None, :] - grid[:, None]) <= half
    out = np.full(len(grid), np.nan)
    ok = inside.sum(axis=1) >= MIN_STATIONS
    out[ok] = np.nanmedian(np.where(inside[ok], val[None, :], np.nan), axis=1)
    return out


def padded(lo: float, hi: float, pad: float = 0.02) -> tuple[float, float]:
    margin = pad * (hi - lo)
    return lo - margin, hi + margin


def build_simplices(ds: xr.Dataset) -> pd.DataFrame:
    faces = ds["SCHISM_hgrid_face_nodes"].values.astype("int64") - 1
    return pd.DataFrame(faces[:, :3], columns=["v0", "v1", "v2"])


def max_elevation_hook(show: bool) -> Callable:
    # the layer is always in the overlay (hidden when off), so HoloViews owns its renderer and tools;
    # HoloViews hides the renderer but not its colorbar, and resets the image hover tooltips on update
    def hook(plot, element) -> None:
        plot.handles["colorbar"].visible = show
        hover = plot.handles["hover"]
        hover.tooltips = [("model max water level", "@image{0.00} m")]
        if not hover.filters:
            hover.filters = {"@image": CustomJS(code=MAX_ELEVATION_FILTER_JS)}
    return hook


def empty_max_elevation(x: float, y: float) -> gv.Image:
    return gv.Image(
        np.full((1, 1), np.nan), bounds=(x, y, x + 1, y + 1),
        kdims=["lon", "lat"], vdims=["max_elevation"], crs=ccrs.GOOGLE_MERCATOR,
    )


def max_elevation_image(path: pathlib.Path, upscale: int = 2) -> gv.Image:
    with xr.open_dataset(path) as ds:
        simplices = build_simplices(ds)
        nodes = pd.DataFrame({
            "lon": ds["SCHISM_hgrid_node_x"].values,
            "lat": ds["SCHISM_hgrid_node_y"].values,
            "max_elevation": ds["max_elevation"].values,
        })
    mesh = gv.TriMesh(
        (simplices, gv.Points(nodes, kdims=["lon", "lat"], vdims=["max_elevation"])), crs=ccrs.PlateCarree(),
    )
    mesh = gv.project(mesh, projection=ccrs.GOOGLE_MERCATOR)
    image = rasterize(
        mesh, aggregator=datashader.mean("max_elevation"), dynamic=False,
        width=upscale * STORM_MAP_SIZE["frame_width"], height=upscale * STORM_MAP_SIZE["frame_height"],
    )
    return image.redim(**{image.vdims[0].name: "max_elevation"})


class StationMapSelector:
    def __init__(
        self,
        open_station: Callable[[str], None],
        viewport: hv.streams.RangeXY | None = None,
        source=None,
    ):
        self.open_station = open_station
        self.source = source
        self._pts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.tap = hv.streams.Tap(x=None, y=None)
        self.viewport = viewport or hv.streams.RangeXY()
        self.tap.add_subscriber(self._on_tap)

    def attach(self, plot, drawn: pd.DataFrame) -> None:
        if drawn.empty:
            self._pts = None
            return
        x, y = lon_lat_to_easting_northing(drawn.lon.to_numpy(), drawn.lat.to_numpy())
        self._pts = (np.asarray(x, dtype=float), np.asarray(y, dtype=float), drawn.station.to_numpy())
        source = self.source if self.source is not None else plot
        self.tap.source = source
        if self.viewport.source is None:
            self.viewport.source = source

    def _station_at(self, x: float | None, y: float | None) -> str | None:
        if self._pts is None or x is None or y is None:
            return None
        px, py, names = self._pts
        x_range = self.viewport.x_range
        if x_range is not None and x_range[1] > x_range[0]:
            span = float(x_range[1] - x_range[0])
        else:
            span = float(np.ptp(px)) * 1.2 or 1e6
        distances = np.hypot(px - x, py - y)
        nearest = int(np.argmin(distances))
        return str(names[nearest]) if distances[nearest] <= TAP_TOLERANCE * span else None

    def _on_tap(self, x=None, y=None) -> None:
        station = self._station_at(x, y)
        if station is not None:
            self.open_station(station)


class StormSurgeDashboard:
    def __init__(
        self,
        open_station: Callable[[str], None],
        ds: xr.Dataset,
        model: str = DEFAULT_SURGE_MODEL,
    ):
        self.open_station = open_station
        self.ds = ds
        models = available_surge_models(ds)
        if not models:
            raise ValueError("stats store has no surge extremes; rerun skill-ioc assess")
        self.model = _pick(models, model)
        # One widget per tab: a widget cannot live in two layouts at once. The
        # surge-value controls are synchronised; all controls live in static rows
        # and redraw through hv streams, without rebuilding/reparenting layouts.
        self.surge_model_select = pn.widgets.Select(
            name="Model", options=models, value=self.model, width=160,
        )
        self.skill_model_select = pn.widgets.Select(
            name="Model", options=models, value=self.model, width=160,
        )
        self.surge_value_select = pn.widgets.Select(**SURGE_WIDGET_OPTS["surge_value"])
        self.skill_value_select = pn.widgets.Select(**SURGE_WIDGET_OPTS["surge_value"])
        self.surge_value_select.param.watch(
            lambda event: setattr(self.skill_value_select, "value", event.new), "value",
        )
        self.skill_value_select.param.watch(
            lambda event: setattr(self.surge_value_select, "value", event.new), "value",
        )
        self._events: dict[tuple[str, str], pd.DataFrame] = {}
        self._surge_frames: dict[tuple[str, str], dict] = {}
        self._skill_frames: dict[tuple[str, str], dict] = {}
        self._build_surge_tab()
        self._build_skill_tab()

    def events(self, model: str, surge_mode: str = "absolute") -> pd.DataFrame:
        """Surge events of ``model``, loaded lazily and cached per session and mode."""
        absolute_key = (model, "absolute")
        if absolute_key not in self._events:
            self._events[absolute_key] = load_surge_events(self.ds, model)
        key = (model, surge_mode)
        if key not in self._events:
            self._events[key] = relative_surge(self._events[absolute_key])
        return self._events[key]

    def _surge_frame(self, model: str, surge_mode: str = "absolute") -> dict:
        """Map aggregates of one model and surge mode, cached per session."""
        key = (model, surge_mode)
        if key not in self._surge_frames:
            events = self.events(model, surge_mode)
            if events.empty:
                self._surge_frames[key] = dict(events=events)
                return self._surge_frames[key]
            stations = (
                events.groupby(["station", "ioc_code", "location", "country", "lon", "lat"])["observed"]
                .agg(peak="max", events=top_events_html)
                .reset_index()
            )
            station_x, station_y = lon_lat_to_easting_northing(
                stations.lon.to_numpy(), stations.lat.to_numpy(),
            )
            self._surge_frames[key] = dict(
                events=events,
                stations=stations.assign(x=station_x, y=station_y),
                colors=dict(**SURGE_COLOR_OPTS, clim=(events.observed.min(), events.observed.max())),
            )
        return self._surge_frames[key]

    def _surge_map_view(self, model: str, surge_mode: str = "absolute"):
        frame = self._surge_frame(model, surge_mode)
        if frame["events"].empty:
            self.surge_selector.attach(None, frame["events"])
            return hv.Div(RELATIVE_SURGE_UNAVAILABLE)
        points = hv.Points(
            frame["stations"],
            kdims=[DIMS["x"], DIMS["y"]],
            vdims=[surge_dimensions(surge_mode)["peak"], "ioc_code", "events"],
        ).opts(**SURGE_OPTS["map_points"], **frame["colors"])
        overlay = (TILES * points).opts(
            **dict(
                SURGE_OPTS["map_frame"],
                title=f"Storm Surge Extremes (Observed){surge_mode_suffix(surge_mode)} - {model}",
            ),
            **mercator_axes_opts(), hooks=[set_borders],
        )
        self.surge_selector.attach(overlay, frame["stations"])
        return overlay

    def _surge_lat_view(
        self, model: str, surge_mode: str = "absolute",
        x_range: tuple | None = None, y_range: tuple | None = None,
    ):
        frame = self._surge_frame(model, surge_mode)
        if frame["events"].empty:
            return hv.Div(RELATIVE_SURGE_UNAVAILABLE)
        events = in_view(frame["events"], x_range, y_range)
        colors = frame["colors"]
        if events["tidal_range"].notna().any():
            color_max = float(frame["events"]["tidal_range"].max())
            colors = dict(
                color="tidal_range", cmap=SURGE_METRIC_CMAPS["absolute"], colorbar=True,
                clim=(0, color_max if color_max > 0 else 1),
            )
        options = {**SURGE_OPTS["lat_profile"], **colors, **lat_axis_opts(), "hooks": [set_borders]}
        return hv.Points(
            events, kdims=[surge_dimensions(surge_mode)["observed"], DIMS["y"]],
            vdims=["ioc_code", DIMS["tidal_range"]],
        ).opts(**options)

    def _build_surge_tab(self) -> None:
        model_stream = hv.streams.Params(
            parameterized=self.surge_model_select, parameters=["value"], rename={"value": "model"}, linked=True,
        )
        value_stream = hv.streams.Params(
            parameterized=self.surge_value_select, parameters=["value"],
            rename={"value": "surge_mode"}, linked=True,
        )
        surge_map = hv.DynamicMap(self._surge_map_view, streams=[model_stream, value_stream])
        surge_range = hv.streams.RangeXY(source=surge_map)
        self.surge_selector = StationMapSelector(self.open_station, viewport=surge_range, source=surge_map)
        surge_lat = hv.DynamicMap(self._surge_lat_view, streams=[model_stream, value_stream, surge_range])
        self.surge_dashboard = pn.Column(
            pn.Row(self.surge_model_select, self.surge_value_select),
            pn.pane.Markdown("*Click a station to build its time-series comparison.*", margin=(0, 10)),
            pn.pane.HoloViews(surge_map + surge_lat, margin=0, linked_axes=False),
        )

    @staticmethod
    def _station_means(
        events: pd.DataFrame, station_info: pd.DataFrame, n_top: int | None,
    ) -> pd.DataFrame:
        ranked = events.sort_values("observed", ascending=False)
        selected = ranked if n_top is None else ranked.groupby("station", sort=False).head(n_top)
        means = selected.groupby("station")[["observed", "model", "error", "abs_error"]].mean()
        return means.join(station_info[["ioc_code", "x", "y"]])

    def _skill_frame(self, model: str, surge_mode: str = "absolute") -> dict:
        """Per-station error aggregates of one model and surge mode, cached per session."""
        key = (model, surge_mode)
        if key not in self._skill_frames:
            events = self.events(model, surge_mode)
            if events.empty:
                self._skill_frames[key] = dict(events=events)
                return self._skill_frames[key]
            by_station = events.groupby("station")
            station_info = by_station[
                ["ioc_code", "location", "country", "lon", "lat", "x", "y"]
            ].first().assign(n=by_station.size())
            station_means = {
                base: self._station_means(events, station_info, n_top)
                for base, n_top in N_TOP_EVENTS.items()
            }
            skill_stations = station_info.assign(
                **{
                    metric: station_means[base_metric(metric)][error_column(metric)]
                    for metric in METRICS
                },
            ).reset_index()
            both = events[["observed", "model"]]
            self._skill_frames[key] = dict(
                events=events,
                skill_stations=skill_stations,
                station_means=station_means,
                error_limits={
                    metric: (events[error_column(metric)].min(), events[error_column(metric)].max())
                    for metric in METRICS
                },
                scatter_limits=padded(both.min().min(), both.max().max()),
                lat_grid=np.arange(
                    np.floor(skill_stations.lat.min()), np.ceil(skill_stations.lat.max()) + 0.01, 0.5,
                ),
            )
        return self._skill_frames[key]

    @staticmethod
    def _map_colors(frame: dict, metric: str) -> dict:
        q90 = frame["skill_stations"][metric].abs().quantile(0.9)
        if metric.endswith("_abs"):
            return dict(cmap=SURGE_METRIC_CMAPS["absolute"], clim=(0, q90))
        return dict(cmap=SURGE_METRIC_CMAPS["signed"], clim=(-q90, q90))

    def _skill_map_view(self, metric: str, model: str, surge_mode: str = "absolute"):
        frame = self._skill_frame(model, surge_mode)
        if frame["events"].empty:
            self.skill_selector.attach(None, frame["events"])
            return hv.Div(RELATIVE_SURGE_UNAVAILABLE)
        stations = frame["skill_stations"]
        dimensions = surge_dimensions(surge_mode)
        point_opts = {
            **SURGE_OPTS["skill_map_points"], "hover_tooltips": surge_hover("skill_station", surge_mode),
        }
        points = hv.Points(
            stations.assign(value=stations[metric]),
            kdims=[DIMS["x"], DIMS["y"]],
            vdims=[dimensions["value"], "ioc_code", "location", "country", "n"],
        ).opts(**point_opts, **self._map_colors(frame, metric))
        overlay = (TILES * points).opts(
            **SURGE_OPTS["skill_map_frame"], **mercator_axes_opts(),
            title=f"{metric} ({dimensions['value'].label}) - {model}", hooks=[set_borders],
        )
        self.skill_selector.attach(overlay, stations)
        return overlay

    def _skill_lat_view(
        self, metric: str, model: str, window: int, surge_mode: str = "absolute",
        x_range: tuple | None = None, y_range: tuple | None = None,
    ):
        frame = self._skill_frame(model, surge_mode)
        if frame["events"].empty:
            return hv.Div(RELATIVE_SURGE_UNAVAILABLE)
        stations = in_view(frame["skill_stations"], x_range, y_range)
        view_events = in_view(frame["events"], x_range, y_range)
        kdims = [surge_dimensions(surge_mode)["value"], DIMS["y"]]
        event_opts = {**SURGE_OPTS["event_dots"], "hover_tooltips": surge_hover("event", surge_mode)}
        event_dots = hv.Points(
            view_events.assign(value=view_events[error_column(metric)]),
            kdims=kdims, vdims=["ioc_code", "time", "observed", "model", "error"],
        ).opts(**event_opts)
        station_bars = hv.Segments(
            pd.DataFrame({"x0": 0.0, "y0": stations.y, "x1": stations[metric], "y1": stations.y}),
            kdims=["x0", "y0", "x1", "y1"],
        ).opts(**SURGE_OPTS["station_bars"])
        cap_opts = {**SURGE_OPTS["station_caps"], "hover_tooltips": surge_hover("metric", surge_mode)}
        station_caps = hv.Points(
            stations.assign(value=stations[metric]), kdims=kdims, vdims=["ioc_code"],
        ).opts(**cap_opts)
        median = pd.DataFrame({
            "value": rolling_median(
                stations.lat.to_numpy(), stations[metric].to_numpy(), frame["lat_grid"], window / 2,
            ),
            "y": to_northing(frame["lat_grid"]),
        }).dropna()
        if y_range is not None:
            median = median[median.y.between(*y_range)]
        median_curve = hv.Curve(median, kdims=kdims[0], vdims=kdims[1]).opts(
            **SURGE_OPTS["median"],
        )
        zero_line = hv.VLine(0).opts(**SURGE_OPTS["reference"])

        def lock_error_axis(plot, element) -> None:
            set_borders(plot, element)
            plot.state.x_range.start, plot.state.x_range.end = frame["error_limits"][metric]

        return (event_dots * zero_line * station_bars * station_caps * median_curve).opts(
            **SURGE_OPTS["skill_lat_frame"], **lat_axis_opts(),
            title=f"{metric} vs latitude{surge_mode_suffix(surge_mode)}", hooks=[lock_error_axis],
        )

    def _skill_scatter_view(
        self, metric: str, model: str, surge_mode: str = "absolute",
        x_range: tuple | None = None, y_range: tuple | None = None,
    ):
        frame = self._skill_frame(model, surge_mode)
        if frame["events"].empty:
            return hv.Div(RELATIVE_SURGE_UNAVAILABLE)
        base = base_metric(metric)
        view_events = in_view(frame["events"], x_range, y_range)
        selected = in_view(frame["station_means"][base], x_range, y_range)
        dimensions = surge_dimensions(surge_mode)
        kdims = [dimensions["observed"], dimensions["model"]]
        event_opts = {**SURGE_OPTS["event_dots"], "hover_tooltips": surge_hover("event", surge_mode)}
        event_dots = hv.Points(view_events, kdims=kdims, vdims=["ioc_code", "time", "error"]).opts(
            **event_opts,
        )
        station_opts = {**SURGE_OPTS["station_dots"], "hover_tooltips": surge_hover("selected", surge_mode)}
        station_dots = hv.Points(
            selected.assign(value=selected[error_column(metric)]).reset_index(),
            kdims=kdims, vdims=["ioc_code", "value"],
        ).opts(**station_opts)
        one_to_one = hv.Slope(1, 0).opts(**SURGE_OPTS["reference"])
        return (event_dots * one_to_one * station_dots).opts(
            **SURGE_OPTS["scatter_frame"], xlim=frame["scatter_limits"], ylim=frame["scatter_limits"],
            title=(
                f"model vs obs: {metric} ({SELECTION_LABEL[base]} per station)"
                f"{surge_mode_suffix(surge_mode)} - {model}"
            ),
            hooks=[set_borders],
        )

    def _skill_event_table(
        self, x_range: tuple | None = None, y_range: tuple | None = None,
        model: str | None = None, surge_mode: str = "absolute",
    ):
        columns = SURGE_EVENT_TABLE["columns"]
        view_events = in_view(
            self.events(model or self.model, surge_mode), x_range, y_range,
        ).sort_values("observed", ascending=False)
        titles = dict(SURGE_EVENT_TABLE["titles"])
        if surge_mode == "relative":
            titles.update(
                observed="Observed / tidal range", model="Model / tidal range",
                error="Error / tidal range", abs_error="|Error| / tidal range",
            )
        return pn.widgets.DataFrame(
            view_events[columns].reset_index(drop=True), name="Events", titles=titles,
            formatters={
                "time": DateFormatter(format=SURGE_EVENT_TABLE["date_format"]),
                **{
                    column: NumberFormatter(format=SURGE_EVENT_TABLE["number_format"])
                    for column in SURGE_EVENT_TABLE["numeric_columns"]
                },
            },
            show_index=SURGE_EVENT_TABLE["show_index"],
            sortable=SURGE_EVENT_TABLE["sortable"],
            sorters=SURGE_EVENT_TABLE["sorters"],
            width=SURGE_EVENT_TABLE["width"],
            height=SURGE_EVENT_TABLE["height"],
            margin=SURGE_EVENT_TABLE["margin"],
        )

    def _build_skill_tab(self) -> None:
        self.metric_select = pn.widgets.Select(**SURGE_WIDGET_OPTS["metric"])
        self.window_slider = pn.widgets.IntSlider(**SURGE_WIDGET_OPTS["window"])
        metric_stream = hv.streams.Params(
            parameterized=self.metric_select, parameters=["value"], rename={"value": "metric"}, linked=True,
        )
        window_stream = hv.streams.Params(
            parameterized=self.window_slider, parameters=["value"], rename={"value": "window"},
        )
        model_stream = hv.streams.Params(
            parameterized=self.skill_model_select, parameters=["value"], rename={"value": "model"}, linked=True,
        )
        value_stream = hv.streams.Params(
            parameterized=self.skill_value_select, parameters=["value"],
            rename={"value": "surge_mode"}, linked=True,
        )
        skill_map = hv.DynamicMap(self._skill_map_view, streams=[metric_stream, model_stream, value_stream])
        skill_range = hv.streams.RangeXY(source=skill_map)
        self.skill_selector = StationMapSelector(self.open_station, viewport=skill_range, source=skill_map)
        skill_lat = hv.DynamicMap(
            self._skill_lat_view,
            streams=[metric_stream, model_stream, value_stream, window_stream, skill_range],
        )
        skill_scatter = hv.DynamicMap(
            self._skill_scatter_view, streams=[metric_stream, model_stream, value_stream, skill_range],
        )
        event_table = pn.bind(
            self._skill_event_table,
            skill_range.param.x_range, skill_range.param.y_range,
            self.skill_model_select.param.value, self.skill_value_select.param.value,
        )
        self.skill_dashboard = pn.Column(
            pn.Row(self.skill_model_select, self.skill_value_select, self.metric_select, self.window_slider),
            pn.pane.Markdown("*Click a station to build its time-series comparison.*", margin=(0, 10)),
            pn.pane.HoloViews(skill_map + skill_lat, margin=0, linked_axes=False),
            pn.Row(
                pn.pane.HoloViews(skill_scatter, margin=0, linked_axes=False),
                pn.Column(pn.pane.Markdown("### Events in map view", margin=(0, 10)), event_table, margin=0),
            ),
        )


class StormEventsDashboard:
    def __init__(
        self,
        ds: xr.Dataset,
        model: str = DEFAULT_SURGE_MODEL,
        archive: pathlib.Path = STORM_TRACKS_ARCHIVE,
        demo: bool = False,
    ):
        # demo: no threshold/mesh widgets; fixed min surge peak and the max elevation mesh always on
        self.demo = demo
        self.ds = ds
        self.models = available_surge_models(ds)
        self.model = _pick(self.models, model)
        if self.model is None:
            raise ValueError("stats store has no surge extremes; rerun skill-ioc assess")
        self.archive = archive
        self.catalogue = StormCatalogue(ds, self.model, archive, models=self.models)
        self.events = self.catalogue.events
        self.twl_events = self.catalogue.twl_events
        self.stations = self.catalogue.stations
        self.tracks, self.spans = self.catalogue.tracks, self.catalogue.spans
        self._mesh_cache: dict[int, gv.Image | None] = {}  # last rendered storm only

        threshold = DEMO_SURGE_THRESHOLD if demo else STORM_SURGE_THRESHOLD
        controls = []
        if not demo:
            self.show_mesh = pn.widgets.Checkbox(
                name="Model max water level (mesh)", value=False, margin=(28, 10, 0, 10),
            )
            self.surge_threshold = pn.widgets.FloatInput(
                name="Min observed surge peak (m)", value=threshold, start=0, step=0.1, width=200,
            )
            self.apply_threshold = pn.widgets.Button(name="Apply", button_type="primary", width=80)
            controls = [self.surge_threshold, self.apply_threshold, self.show_mesh]
        self.threshold_status = pn.pane.Markdown("", margin=(20, 10, 0, 10))
        selected = self.catalogue.select(threshold)
        options = storm_options(selected)
        self.threshold_status.object = threshold_message(len(options), threshold)
        log_storms(selected, self.model, threshold)
        self.storm_select = pn.widgets.Select(
            name="Storm", options=options, value=self._default_storm(options), width=420,
        )
        self.timeseries_pane = pn.pane.HoloViews(
            self._empty_timeseries(self.storm_select.value), margin=0, linked_axes=False,
        )
        self.storm_select.param.watch(self._on_storm_change, "value")
        if not demo:
            self.apply_threshold.on_click(self._on_apply_threshold)

        storm_stream = hv.streams.Params(
            parameterized=self.storm_select,
            parameters=["value"],
            rename={"value": "storm_idx"},
            linked=True,
        )
        streams = [storm_stream]
        if not demo:
            streams.append(hv.streams.Params(
                parameterized=self.show_mesh, parameters=["value"], rename={"value": "show_mesh"}, linked=True,
            ))
        storm_map = hv.DynamicMap(self._map_view, streams=streams)
        storm_range = hv.streams.RangeXY(source=storm_map)
        self.map_selector = StationMapSelector(
            self._show_station, viewport=storm_range, source=storm_map,
        )
        twl_scatter = hv.DynamicMap(self._twl_scatter_view, streams=[storm_stream])
        self.dashboard = pn.Column(
            pn.Row(self.storm_select, *controls, self.threshold_status),
            pn.pane.Markdown(
                "*Storms span the coverage of all models; each storm uses the preferred model when it covers "
                "the track, otherwise the model with the most data. Click a nearby station to show its TWL "
                "time series.*",
                margin=(0, 10),
            ),
            pn.Row(
                pn.pane.HoloViews(storm_map, margin=0, linked_axes=False),
                pn.Column(
                    self.timeseries_pane,
                    pn.pane.HoloViews(twl_scatter, margin=0, linked_axes=False),
                    margin=0,
                ),
            ),
        )

    def _default_storm(self, options: dict[str, int]) -> int:
        return next(
            (storm_idx for storm_idx in options.values() if not self._storm_peaks(storm_idx).empty),
            next(iter(options.values())),
        )

    def _on_apply_threshold(self, _event) -> None:
        threshold = max(float(self.surge_threshold.value or 0), 0.0)
        selected = self.catalogue.select(threshold)
        options = storm_options(selected)
        if not options:
            self.threshold_status.object = (
                f"*No storm reaches {threshold:.2f} m; selection unchanged*"
            )
            return
        current = self.storm_select.value
        self.storm_select.options = options
        if current not in options.values():
            self.storm_select.value = self._default_storm(options)
        self.threshold_status.object = threshold_message(len(options), threshold)
        log_storms(selected, self.model, threshold)

    @staticmethod
    def _storm_label(storm) -> str:
        return storm_label(storm)

    def _storm(self, storm_idx: int) -> pd.Series:
        return self.catalogue.storm(storm_idx)

    def _nearby(self, storm_idx: int) -> pd.DataFrame:
        return self.catalogue.nearby(storm_idx)

    def _storm_peaks(self, storm_idx: int, wl_type: str = "surge") -> pd.DataFrame:
        return self.catalogue.storm_peaks(storm_idx, wl_type)

    def _map_view(self, storm_idx: int, show_mesh: bool = False):
        storm = self._storm(storm_idx)
        track = self.tracks[storm_idx].copy()
        track["x"], track["y"] = lon_lat_to_easting_northing(
            track.lon.to_numpy(), track.lat.to_numpy(),
        )
        path = hv.Path(track, kdims=[DIMS["x"], DIMS["y"]]).opts(color=STORM_TRACK_COLOR, line_width=3)
        stations = self._nearby(storm_idx).copy()
        peaks = self._storm_peaks(storm_idx)
        if not stations.empty:
            stations["peak"] = stations.station.map(peaks.groupby("station")["observed"].max())
            stations["x"], stations["y"] = lon_lat_to_easting_northing(
                stations.lon.to_numpy(), stations.lat.to_numpy(),
            )
        else:
            stations = stations.assign(x=[], y=[], peak=[])
        stations["has_peak"] = stations["peak"].notna()
        points = hv.Points(
            stations, kdims=[DIMS["x"], DIMS["y"]], vdims=["ioc_code", DIMS["peak"], "has_peak"],
        ).opts(
            # hollow: obs over the storm but no stored surge peak in the window (absent from the scatter)
            color=STORM_STATION_COLOR, size=STORM_STATION_SIZE, line_color="black", line_width=1,
            fill_color=hv.dim("has_peak").categorize({True: STORM_STATION_COLOR, False: "white"}),
            tools=["pan", "wheel_zoom", "hover", "tap"],
            active_tools=["pan", "wheel_zoom", "tap"],
            hover_tooltips=[("station", "@ioc_code"), ("observed surge peak", "@peak{0.000} m")],
        )
        title = (
            f"{self._storm_label(storm)} [{self.catalogue.storm_model(storm_idx)}] - {len(stations)} nearby stations, "
            f"{int(stations.has_peak.sum())} with a surge peak (hollow: none)"
        )
        show_mesh = show_mesh or self.demo
        mesh = self._max_elevation_image(storm_idx) if show_mesh else None
        if show_mesh:
            title += " - no max elevation file" if mesh is None else " - model max elevation"
        shown = mesh is not None
        if mesh is None:
            mesh = empty_max_elevation(float(track.x.iloc[0]), float(track.y.iloc[0]))
        mesh = mesh.opts(**MAX_ELEVATION_OPTS, visible=shown, hooks=[max_elevation_hook(shown)])
        overlay = (TILES * mesh * path * points).opts(
            title=title,
            xlabel="Longitude", ylabel="Latitude", data_aspect=1,
            **STORM_MAP_SIZE, default_tools=[],
            **mercator_axes_opts(), hooks=[set_borders],
        )
        self.map_selector.attach(overlay, stations)
        return overlay

    def _max_elevation_image(self, storm_idx: int) -> gv.Image | None:
        if storm_idx not in self._mesh_cache:
            path = max_elevation_file(self._storm(storm_idx), self.catalogue.storm_model(storm_idx))
            self._mesh_cache.clear()
            print(f"max elevation mesh for {self._storm_label(self._storm(storm_idx))}: {path}", flush=True)
            self._mesh_cache[storm_idx] = None if path is None else max_elevation_image(path)
        return self._mesh_cache[storm_idx]

    def _scatter(self, events: pd.DataFrame, wl_type: str, model_name: str):
        label = wl_type.upper()
        observed = hv.Dimension("observed", label=f"observed {label} (m)")
        model = hv.Dimension("model", label=f"model {label} (m)")
        vdims = ["ioc_code", "location", "time", "error"]
        hover_tooltips = [
            ("station", "@ioc_code"), ("location", "@location"),
            ("date", "@time{%Y-%m-%d %H:%M}"),
            ("obs", "@observed{0.000} m"), ("model", "@model{0.000} m"),
            ("model - obs", "@error{0.000} m"),
        ]
        point_opts = dict(
            color="#007BFF", alpha=0.65, size=7, tools=["hover"],
            hover_tooltips=hover_tooltips, hover_formatters={"@time": "datetime"},
        )
        vdims.append(DIMS["tidal_range"])
        if events["tidal_range"].notna().any():
            color_max = float(self.events["tidal_range"].max())
            point_opts.update(
                color="tidal_range", cmap=STORM_TIDAL_RANGE_CMAP, colorbar=True,
                clim=(0, color_max if color_max > 0 else 1), line_color="black", line_width=0.5,
            )
        if wl_type == "surge":
            hover_tooltips.append(("observed tidal range", "@tidal_range{0.00} m"))
        else:
            # not "time_model": HoloViews rewrites "@time" inside "@time_model" tooltips
            vdims.extend([
                "twl_model_time", "surge_time", "at_surge_observed", "at_surge_model",
                "tdiff_observed", "tdiff_model",
            ])
            hover_tooltips[2] = ("obs TWL max time", "@time{%Y-%m-%d %H:%M}")
            hover_tooltips.extend([
                ("model TWL max time", "@twl_model_time{%Y-%m-%d %H:%M}"),
                ("observed surge peak", "@surge_time{%Y-%m-%d %H:%M}"),
                ("obs TWL at surge peak", "@at_surge_observed{0.000} m"),
                ("model TWL at surge peak", "@at_surge_model{0.000} m"),
                ("obs TWL max - surge peak", "@tdiff_observed{0.00} h"),
                ("model TWL max - surge peak", "@tdiff_model{0.00} h"),
                ("observed tidal range", "@tidal_range{0.00} m"),
            ])
            point_opts["hover_formatters"].update({
                "@twl_model_time": "datetime", "@surge_time": "datetime",
            })
        points = hv.Points(events, kdims=[observed, model], vdims=vdims).opts(**point_opts)
        title = (
            f"{label} peaks, max observed per station ({len(events)} stations) - {model_name}"
            if wl_type == "surge" else
            f"TWL maxima near observed surge peaks, max observed per station ({len(events)} stations) - {model_name}"
        )
        options = dict(
            title=title,
            show_grid=True, **STORM_SCATTER_SIZE, framewise=True,
            tools=["pan", "wheel_zoom", "box_zoom", "reset"], active_tools=["wheel_zoom"],
        )
        one_to_one = hv.Slope(1, 0).opts(**SURGE_OPTS["reference"])
        bounds = self._scatter_bounds(events)
        return (points * one_to_one).opts(
            **options, xlim=bounds, ylim=bounds, hooks=[self._scatter_range_hook(bounds)],
        )

    @staticmethod
    def _scatter_bounds(events: pd.DataFrame) -> tuple[float, float]:
        # 0-1 m by default, widened only when a stored peak falls outside it
        values = events[["observed", "model"]].to_numpy(dtype=float) if not events.empty else np.array([])
        values = values[np.isfinite(values)]
        lo = min(0.0, float(values.min())) if values.size else 0.0
        hi = max(1.0, float(values.max())) if values.size else 1.0
        margin = 0.02 * (hi - lo)
        return (lo - margin if lo < 0 else lo, hi + margin if hi > 1 else hi)

    @staticmethod
    def _scatter_range_hook(bounds: tuple[float, float]):
        # Bokeh's reset tool returns to reset_start/reset_end, which otherwise keep
        # the auto-range of the first storm drawn in this session
        def reframe(plot, element) -> None:
            set_borders(plot, element)
            for axis_range in (plot.state.x_range, plot.state.y_range):
                axis_range.start, axis_range.end = bounds
                axis_range.reset_start, axis_range.reset_end = bounds
        return reframe

    def _twl_scatter_view(self, storm_idx: int):
        if self.twl_events.empty:
            return hv.Div(
                "<i>TWL peak pairs are not available in this stats store. "
                "No values are recalculated by the dashboard.</i>"
            )
        return self._scatter(self._storm_peaks(storm_idx, "twl"), "twl", self.catalogue.storm_model(storm_idx))

    def _time_window(self, storm_idx: int) -> tuple[pd.Timestamp, pd.Timestamp]:
        storm = self._storm(storm_idx)
        return storm.start - pd.Timedelta(days=2), storm.end + pd.Timedelta(days=2)

    @staticmethod
    def _time_bounds_hook(start: pd.Timestamp, end: pd.Timestamp):
        def reframe(plot, element) -> None:  # noqa: ARG001
            plot.state.x_range.start = start
            plot.state.x_range.end = end
        return reframe

    def _empty_timeseries(self, storm_idx: int):
        start, end = self._time_window(storm_idx)
        frame = pd.DataFrame({"time": pd.DatetimeIndex([]), "value": pd.Series(dtype=float)})
        return hv.Curve(frame, kdims="time", vdims="value").opts(
            title="TWL - click a station on the map",
            xlabel="Time", ylabel="TWL (m)", xlim=(start, end),
            **STORM_TS_SIZE, show_grid=True,
            hooks=[self._time_bounds_hook(start, end)],
        )

    def _on_storm_change(self, event) -> None:
        self.timeseries_pane.object = self._empty_timeseries(event.new)

    @staticmethod
    def _series_curve(series: pd.Series, label: str, color: str):
        frame = series.rename("value").rename_axis("time").reset_index().dropna()
        return hv.Curve(frame, kdims="time", vdims="value", label=label).opts(
            color=color, line_width=1.5,
        )

    def _show_station(self, station: str) -> None:
        storm_idx = self.storm_select.value
        start, end = self._time_window(storm_idx)
        try:
            json_file = get_json_file(station)
            if json_file is None:
                raise FileNotFoundError(f"No observation transformation found for {station}")
            obs = load_series(json_file, start, end, obs=True)
            if obs.dropna().empty:
                raise ValueError("No observations in the storm +/- 2 day window")
            curves = [self._series_curve(obs, "obs", COLOR_OBS)]
            for i, model_name in enumerate(self.models):
                model_path = MODELS_DIR / model_name / f"IOC-{split_station_id(station)[0]}.parquet"
                if not model_path.is_file():
                    continue
                series = load_series(model_path, start, end)
                if series.dropna().empty:
                    continue
                series = series - (np.nanmean(series) - np.nanmean(obs))
                curves.append(self._series_curve(series, model_name, MODEL_COLORS[i % len(MODEL_COLORS)]))
            location = self.stations.loc[self.stations.station.eq(station), "location"].iloc[0]
            self.timeseries_pane.object = hv.Overlay(curves).opts(
                title=f"TWL - {location} ({station})",
                xlabel="Time", ylabel="TWL (m)", xlim=(start, end),
                **STORM_TS_SIZE, show_grid=True,
                legend_position="top_left", tools=["pan", "wheel_zoom", "hover"],
                hooks=[self._time_bounds_hook(start, end)],
            )
        except Exception as exc:  # noqa: BLE001 - report data errors in the plot, keep the dashboard alive
            self.timeseries_pane.object = hv.Div(
                f"<b>{html.escape(station)}</b><br>{html.escape(str(exc))}",
            )
