"""XYZ tile math helpers built on top of ``mercantile``."""

from __future__ import annotations

import math

import mercantile


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    """Convert a longitude/latitude pair to XYZ tile coordinates.

    Args:
        lon: Longitude in degrees.
        lat: Latitude in degrees.
        zoom: Zoom level.

    Returns:
        Tuple (x, y) tile indices.
    """
    tile = mercantile.tile(lon, lat, zoom)
    return tile.x, tile.y


def tile_bounds(x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
    """Return the lon/lat bounding box of an XYZ tile.

    Args:
        x: Tile column.
        y: Tile row.
        zoom: Zoom level.

    Returns:
        Tuple (west, south, east, north) in degrees.
    """
    bounds = mercantile.bounds(x, y, zoom)
    return bounds.west, bounds.south, bounds.east, bounds.north


def tiles_covering_bbox(
    west: float, south: float, east: float, north: float, zoom: int
) -> list[tuple[int, int, int]]:
    """List the XYZ tiles covering a lon/lat bounding box at a given zoom.

    Args:
        west: Western longitude.
        south: Southern latitude.
        east: Eastern longitude.
        north: Northern latitude.
        zoom: Zoom level.

    Returns:
        List of (x, y, zoom) tuples, ordered row-major.
    """
    tiles = mercantile.tiles(west, south, east, north, [zoom])
    return sorted((t.x, t.y, t.z) for t in tiles)


def zoom_for_resolution(target_resolution_m: float, latitude: float) -> int:
    """Estimate the XYZ zoom level whose pixel size is closest to a target.

    Web Mercator ground resolution at zoom ``z`` and latitude ``lat`` is
    ``156543.03 * cos(lat) / 2**z`` metres/pixel.

    Args:
        target_resolution_m: Desired pixel size in metres.
        latitude: Latitude in degrees where the resolution should hold.

    Returns:
        The zoom level (clamped to [0, 20]) giving the closest resolution.
    """
    base = 156543.03392804097
    cos_lat = math.cos(math.radians(latitude))
    best_zoom = 0
    best_diff = float("inf")
    for zoom in range(0, 21):
        resolution = base * cos_lat / (2**zoom)
        diff = abs(resolution - target_resolution_m)
        if diff < best_diff:
            best_diff = diff
            best_zoom = zoom
    return best_zoom


# Highest zoom level each provider actually serves; requests above this are
# clamped rather than producing missing/blank tiles.
MAX_PROVIDER_ZOOM: dict[str, int] = {
    "google_satellite": 21,
    "esri": 20,
    "bing": 21,
}

USER_ZOOM_LEVEL_RANGE = (0, 25)


def resolve_basemap_zoom(source: str, requested_level: int | None) -> int:
    """Resolve the XYZ zoom level to download for a basemap provider.

    Args:
        source: Basemap provider identifier, used to look up its real max
            zoom in :data:`MAX_PROVIDER_ZOOM`.
        requested_level: User-requested level in the ``[0, 25]`` UI range,
            or ``None``. ``None`` means "use the highest resolution
            available". A value above the provider's real max is clamped
            down to that max rather than failing.

    Returns:
        The zoom level to actually request from the provider.
    """
    max_zoom = MAX_PROVIDER_ZOOM.get(source, 20)
    if requested_level is None:
        return max_zoom
    low, high = USER_ZOOM_LEVEL_RANGE
    clamped = max(low, min(requested_level, high))
    return min(clamped, max_zoom)


DEFAULT_MAX_BASEMAP_TILES = 4000


def clamp_zoom_to_tile_budget(
    bbox_wgs84: tuple[float, float, float, float],
    zoom: int,
    max_tiles: int = DEFAULT_MAX_BASEMAP_TILES,
) -> int:
    """Step a zoom level down until its tile count fits a budget.

    Downloading the highest available zoom over a large AOI (city-sized
    bounding boxes, not just a single block) can require an infeasible
    number of tiles/pixels -- e.g. millions of tiles and tens of gigabytes
    for a mosaic. This keeps the "highest resolution available" default
    from silently trying to do that: it lowers the zoom (coarsens the
    resolution) just enough to keep the tile count under ``max_tiles``.

    Args:
        bbox_wgs84: (west, south, east, north) in EPSG:4326.
        zoom: Zoom level requested (e.g. from :func:`resolve_basemap_zoom`).
        max_tiles: Maximum number of tiles to allow at the returned zoom.

    Returns:
        ``zoom``, or a lower zoom level whose tile count is within budget.
        Never goes below 0.
    """
    west, south, east, north = bbox_wgs84
    current = zoom
    while current > 0:
        count = len(tiles_covering_bbox(west, south, east, north, current))
        if count <= max_tiles:
            return current
        current -= 1
    return current


def quadkey(x: int, y: int, zoom: int) -> str:
    """Convert XYZ tile coordinates to a Bing Maps quadkey.

    Args:
        x: Tile column.
        y: Tile row.
        zoom: Zoom level.

    Returns:
        The quadkey string.
    """
    return mercantile.quadkey(x, y, zoom)
