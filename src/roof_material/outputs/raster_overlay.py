"""Render a cluster raster as a colourized, georeferenced PNG overlay.

Used to show the per-pixel ``kmeans_clusters_4.tif`` directly on the
interactive Folium map, on top of the imagery, instead of only as a file on
disk. NoData pixels are fully transparent.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from affine import Affine
from PIL import Image
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

from ..config import CLUSTER_COLORS
from ..logging_utils import get_logger

LOGGER = get_logger(__name__)


def _color_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert a ``#rrggbb`` string to an (r, g, b) uint8 tuple."""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def render_cluster_overlay_png(
    cluster_raster: np.ndarray, colors: tuple[str, ...] = CLUSTER_COLORS
) -> bytes:
    """Colourize a cluster raster into a transparent-background PNG.

    Args:
        cluster_raster: 2D integer array of cluster ids, -1 = nodata.
        colors: Hex colours, one per cluster id, cycling if there are more
            clusters than colours.

    Returns:
        PNG-encoded image bytes (RGBA), same width/height as the input.
    """
    rows, cols = cluster_raster.shape
    rgba = np.zeros((rows, cols, 4), dtype=np.uint8)
    for cluster_id in np.unique(cluster_raster):
        if cluster_id < 0:
            continue
        color = _color_to_rgb(colors[int(cluster_id) % len(colors)])
        mask = cluster_raster == cluster_id
        rgba[mask, 0] = color[0]
        rgba[mask, 1] = color[1]
        rgba[mask, 2] = color[2]
        rgba[mask, 3] = 255

    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG")
    return buffer.getvalue()


def cluster_overlay_bounds_wgs84(
    transform: Affine, crs: CRS, width: int, height: int
) -> list[list[float]]:
    """Compute a raster's bounds in EPSG:4326, in Folium's [[south, west], [north, east]] form.

    Args:
        transform: Affine transform of the raster.
        crs: CRS of the raster.
        width: Raster width in pixels.
        height: Raster height in pixels.

    Returns:
        ``[[south, west], [north, east]]``, ready for
        ``folium.raster_layers.ImageOverlay(bounds=...)``.
    """
    left, top = transform * (0, 0)
    right, bottom = transform * (width, height)
    west, south, east, north = transform_bounds(
        crs, "EPSG:4326", min(left, right), min(top, bottom), max(left, right), max(top, bottom)
    )
    return [[south, west], [north, east]]


def write_cluster_overlay(
    cluster_raster: np.ndarray, transform: Affine, crs: CRS, output_path: str | Path
) -> tuple[Path, list[list[float]]]:
    """Write the colourized cluster overlay PNG and compute its map bounds.

    Args:
        cluster_raster: 2D integer array of cluster ids, -1 = nodata.
        transform: Affine transform of the raster.
        crs: CRS of the raster.
        output_path: Destination PNG file.

    Returns:
        Tuple of (path written, bounds in Folium's [[south, west], [north, east]] form).
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(render_cluster_overlay_png(cluster_raster))
    bounds = cluster_overlay_bounds_wgs84(transform, crs, cluster_raster.shape[1], cluster_raster.shape[0])
    LOGGER.info("wrote cluster overlay PNG to %s", destination)
    return destination, bounds
