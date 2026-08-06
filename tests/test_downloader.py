"""Tests for the offline (non-network) parts of the imagery downloaders."""

from __future__ import annotations

import numpy as np

from roof_material.downloader.basemap_source import TILE_SIZE, mosaic_tiles
from roof_material.downloader.sentinel_source import (
    NATIVE_RESOLUTION_M,
    _highest_resolution_band,
)
from roof_material.downloader.tile_utils import (
    clamp_zoom_to_tile_budget,
    resolve_basemap_zoom,
    tile_bounds,
    tiles_covering_bbox,
    zoom_for_resolution,
)


def test_tiles_covering_bbox_returns_a_grid() -> None:
    """A small bbox at a moderate zoom covers a handful of contiguous tiles."""
    tiles = tiles_covering_bbox(-84.10, 9.90, -84.09, 9.91, zoom=15)
    assert len(tiles) >= 1
    xs = {t[0] for t in tiles}
    ys = {t[1] for t in tiles}
    assert len(xs) * len(ys) == len(tiles)


def test_zoom_for_resolution_finer_target_gives_higher_zoom() -> None:
    """A smaller target pixel size should resolve to a higher zoom level."""
    coarse_zoom = zoom_for_resolution(target_resolution_m=20.0, latitude=9.9)
    fine_zoom = zoom_for_resolution(target_resolution_m=0.5, latitude=9.9)
    assert fine_zoom > coarse_zoom


def test_resolve_basemap_zoom_defaults_to_provider_max() -> None:
    """None means highest resolution available, i.e. the provider's max zoom."""
    assert resolve_basemap_zoom("google_satellite", None) == resolve_basemap_zoom(
        "google_satellite", 999
    )


def test_resolve_basemap_zoom_clamps_to_requested_range() -> None:
    """A valid in-range request is honoured as-is (not silently bumped to max)."""
    assert resolve_basemap_zoom("esri", 10) == 10


def test_resolve_basemap_zoom_never_exceeds_provider_max() -> None:
    """An out-of-range request is clamped down, never up."""
    zoom = resolve_basemap_zoom("esri", 25)
    assert zoom <= resolve_basemap_zoom("esri", None)


def test_clamp_zoom_to_tile_budget_lowers_zoom_for_large_aoi() -> None:
    """A city-sized bbox at a high zoom must be stepped down to fit a small budget."""
    bbox = (-84.20, 9.85, -84.00, 10.00)  # ~22 km x ~17 km
    clamped = clamp_zoom_to_tile_budget(bbox, zoom=21, max_tiles=100)
    assert clamped < 21
    assert len(tiles_covering_bbox(*bbox, clamped)) <= 100


def test_clamp_zoom_to_tile_budget_leaves_small_aoi_unchanged() -> None:
    """A small bbox within budget at the requested zoom is not coarsened."""
    bbox = (-84.001, 9.999, -84.000, 10.000)
    zoom = 18
    assert len(tiles_covering_bbox(*bbox, zoom)) < 4000
    assert clamp_zoom_to_tile_budget(bbox, zoom) == zoom


def test_highest_resolution_band_prefers_10m_over_20m() -> None:
    """B02 (10 m) must be picked over B11 (20 m) regardless of input order."""
    assert _highest_resolution_band(["B11", "B02", "B12"]) == "B02"
    assert NATIVE_RESOLUTION_M["B02"] < NATIVE_RESOLUTION_M["B11"]


def test_mosaic_tiles_pixel_size_matches_a_single_tile_not_the_whole_mosaic() -> None:
    """Regression test for the georeferencing bug: pixel_size must come from
    one tile's own width, not the multi-tile mosaic's total width divided by
    a single TILE_SIZE (which previously inflated it by ~n_cols and silently
    corrupted every downstream crop/reproject using this mosaic).
    """
    zoom = 18
    x0, y0 = 1000, 2000
    tiles_x = [x0, x0 + 1, x0 + 2, x0 + 3]  # 4 columns
    tiles_y = [y0, y0 + 1]  # 2 rows
    tile_images = {
        (x, y): np.zeros((3, TILE_SIZE, TILE_SIZE), dtype=np.uint8)
        for x in tiles_x for y in tiles_y
    }

    mosaic, transform = mosaic_tiles(tile_images, tiles_x, tiles_y, zoom)

    assert mosaic.shape == (3, 2 * TILE_SIZE, 4 * TILE_SIZE)

    # Independently compute one tile's true ground width in Web Mercator
    # metres from its lon/lat bounds and compare to the transform's pixel
    # size -- they must match regardless of how many tiles were mosaicked.
    west, south, east, north = tile_bounds(x0, y0, zoom)
    from roof_material.downloader.basemap_source import _lonlat_to_webmercator

    origin_x, _ = _lonlat_to_webmercator(west, north)
    east_x, _ = _lonlat_to_webmercator(east, north)
    expected_pixel_size = (east_x - origin_x) / TILE_SIZE

    assert transform.a == expected_pixel_size
    # The whole mosaic's real-world width must equal n_cols tiles' width,
    # not n_cols^2 (the bug's symptom: bounds inflated by ~n_cols).
    mosaic_width_m = transform.a * mosaic.shape[2]
    assert abs(mosaic_width_m - 4 * expected_pixel_size * TILE_SIZE) < 1e-6
