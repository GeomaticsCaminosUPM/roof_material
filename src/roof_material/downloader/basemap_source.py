"""Download and mosaic XYZ basemap tiles into a georeferenced GeoTIFF.

Only the tiles covering the requested bounding box are fetched -- never a
whole provider tile set. Google/Bing/Esri basemap tiles are intended for
evaluation and research use; the caller is responsible for complying with
each provider's terms of service.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

import numpy as np
import requests
from PIL import Image
from rasterio.transform import Affine

from ..logging_utils import get_logger
from ..raster_io import write_geotiff
from .tile_utils import quadkey, tile_bounds, tiles_covering_bbox

LOGGER = get_logger(__name__)

TILE_SIZE = 256
WEB_MERCATOR_CRS = "EPSG:3857"

Source = Literal["google_satellite", "esri", "bing"]


def _tile_url(source: Source, x: int, y: int, z: int) -> str:
    """Build the download URL for one XYZ tile.

    Args:
        source: Basemap provider identifier.
        x: Tile column.
        y: Tile row.
        z: Zoom level.

    Returns:
        The tile URL.

    Raises:
        ValueError: If ``source`` is not a recognised provider.
    """
    if source == "google_satellite":
        return f"https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"
    if source == "esri":
        return (
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            f"World_Imagery/MapServer/tile/{z}/{y}/{x}"
        )
    if source == "bing":
        qk = quadkey(x, y, z)
        return f"http://ecn.t3.tiles.virtualearth.net/tiles/a{qk}.jpeg?g=1"
    raise ValueError(f"unknown basemap source: {source}")


def _fetch_tile(url: str, timeout: float = 10.0) -> bytes | None:
    """Fetch one tile image over HTTP, isolated so tests can mock it.

    Args:
        url: Tile URL.
        timeout: Request timeout in seconds.

    Returns:
        The raw image bytes, or None if every attempt failed.
    """
    for attempt in range(2):
        try:
            response = requests.get(url, timeout=timeout, headers={"User-Agent": "roof-material-pipeline"})
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:  # noqa: BLE001
            LOGGER.warning("tile fetch failed (attempt %d) for %s: %s", attempt + 1, url, exc)
    return None


def _lonlat_to_webmercator(lon: float, lat: float) -> tuple[float, float]:
    """Project a lon/lat pair to EPSG:3857 metres.

    Args:
        lon: Longitude in degrees.
        lat: Latitude in degrees.

    Returns:
        Tuple (x, y) in metres.
    """
    import math

    x = lon * 20037508.34 / 180.0
    y = math.log(math.tan((90 + lat) * math.pi / 360.0)) / (math.pi / 180.0)
    y = y * 20037508.34 / 180.0
    return x, y


def mosaic_tiles(
    tile_images: dict[tuple[int, int], np.ndarray], tiles_x: list[int], tiles_y: list[int], zoom: int
) -> tuple[np.ndarray, Affine]:
    """Assemble fetched tile arrays into one mosaic with a Web Mercator transform.

    Args:
        tile_images: Mapping (x, y) -> array shaped (3, 256, 256).
        tiles_x: Sorted unique tile columns covering the AOI.
        tiles_y: Sorted unique tile rows covering the AOI.
        zoom: Zoom level of the tiles.

    Returns:
        Tuple of (mosaic array shaped (3, rows, cols), affine transform).
    """
    n_cols = len(tiles_x)
    n_rows = len(tiles_y)
    mosaic = np.zeros((3, n_rows * TILE_SIZE, n_cols * TILE_SIZE), dtype=np.uint8)
    for (x, y), array in tile_images.items():
        col = tiles_x.index(x)
        row = tiles_y.index(y)
        mosaic[:, row * TILE_SIZE:(row + 1) * TILE_SIZE, col * TILE_SIZE:(col + 1) * TILE_SIZE] = array

    west, _, _, north = tile_bounds(tiles_x[0], tiles_y[0], zoom)
    origin_x, origin_y = _lonlat_to_webmercator(west, north)
    # Pixel size from a single tile's own width, not the whole mosaic's --
    # dividing the multi-tile mosaic span by one TILE_SIZE previously
    # inflated pixel_size by ~n_cols, corrupting every downstream crop.
    tile_east, _, _, _ = tile_bounds(tiles_x[0] + 1, tiles_y[0], zoom)
    tile_origin_x2, _ = _lonlat_to_webmercator(tile_east, north)
    pixel_size = (tile_origin_x2 - origin_x) / TILE_SIZE
    transform = Affine(pixel_size, 0.0, origin_x, 0.0, -pixel_size, origin_y)
    return mosaic, transform


def download_basemap(
    bbox_wgs84: tuple[float, float, float, float],
    source: Source,
    zoom: int,
    output_path: str | Path,
) -> Path:
    """Download and mosaic the minimal set of XYZ tiles covering a bbox.

    Args:
        bbox_wgs84: (west, south, east, north) in EPSG:4326.
        source: Basemap provider ("google_satellite", "esri" or "bing").
        zoom: XYZ zoom level.
        output_path: Destination GeoTIFF (EPSG:3857).

    Returns:
        The path written.
    """
    west, south, east, north = bbox_wgs84
    tiles = tiles_covering_bbox(west, south, east, north, zoom)
    if not tiles:
        raise ValueError("no XYZ tiles cover the requested bounding box")

    tiles_x = sorted({t[0] for t in tiles})
    tiles_y = sorted({t[1] for t in tiles})
    LOGGER.info("downloading %d basemap tiles from %s at zoom %d", len(tiles), source, zoom)

    tile_images: dict[tuple[int, int], np.ndarray] = {}
    for x, y, z in tiles:
        content = _fetch_tile(_tile_url(source, x, y, z))
        if content is None:
            LOGGER.warning("skipping tile (%d, %d, %d): download failed", x, y, z)
            continue
        image = Image.open(io.BytesIO(content)).convert("RGB")
        tile_images[(x, y)] = np.moveaxis(np.array(image, dtype=np.uint8), -1, 0)

    if not tile_images:
        raise RuntimeError("all basemap tile downloads failed")

    mosaic, transform = mosaic_tiles(tile_images, tiles_x, tiles_y, zoom)
    path = write_geotiff(
        output_path, mosaic, transform, WEB_MERCATOR_CRS,
        band_names=["red", "green", "blue"],
    )
    LOGGER.info("wrote basemap mosaic to %s (%d x %d px)", path, mosaic.shape[2], mosaic.shape[1])
    return path
