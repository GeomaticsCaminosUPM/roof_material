"""Automatic acquisition of Sentinel-2 and basemap imagery for an AOI.

Building footprints are always user-supplied; only Sentinel-2 and orthophoto
imagery may be auto-downloaded when their config paths are left unset.
"""

from .basemap_source import download_basemap
from .sentinel_source import download_sentinel
from .tile_utils import (
    clamp_zoom_to_tile_budget,
    lonlat_to_tile,
    resolve_basemap_zoom,
    tile_bounds,
    tiles_covering_bbox,
    zoom_for_resolution,
)

__all__ = [
    "clamp_zoom_to_tile_budget",
    "download_basemap",
    "download_sentinel",
    "lonlat_to_tile",
    "resolve_basemap_zoom",
    "tile_bounds",
    "tiles_covering_bbox",
    "zoom_for_resolution",
]
