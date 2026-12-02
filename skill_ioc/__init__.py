"""skill_ioc — tide/surge skill assessment against IOC tide gauges.

Layout
------
_constants  paths, defaults, palettes, metric configuration (stdlib only)
_utils      obs/model I/O, time alignment, geo helpers
_tidal      harmonic analysis (detide), FES reference, harmonic metrics
_stats      seastats metrics, tidy -> xarray -> Zarr
_plot       holoviews/panel plots and the per-station figure builder
_cli        cyclopts command implementations
__main__    cyclopts App wiring + logging

Submodules are deliberately not imported here: they pull in holoviews, xarray
and pyTMD, which would slow down ``skill-ioc --help``.
"""
from __future__ import annotations
