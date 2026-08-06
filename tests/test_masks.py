"""Tests for building-footprint mask rasterization."""

from __future__ import annotations

import geopandas as gpd
from rasterio.crs import CRS
from rasterio.transform import Affine
from shapely.geometry import box

from roof_material.unsupervised_classification.masks import rasterize_building_mask
from roof_material.unsupervised_classification.sentinel.resample import TargetGrid


def _grid() -> TargetGrid:
    transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 20.0)
    return TargetGrid(crs=CRS.from_epsg(32616), transform=transform, width=20, height=20)


def _buildings() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[box(2, 2, 8, 8), box(12, 12, 18, 18)],
        crs="EPSG:32616",
    )


def test_mask_true_only_inside_footprints():
    grid = _grid()
    result = rasterize_building_mask(_buildings(), grid, "id")
    assert result.classification_mask.sum() > 0
    assert result.classification_mask[0, 0] == False  # noqa: E712 outside any building
    assert (result.id_raster[result.classification_mask] >= 0).all()


def test_interior_buffer_shrinks_mask():
    grid = _grid()
    unbuffered = rasterize_building_mask(_buildings(), grid, "id", interior_buffer_m=0.0)
    buffered = rasterize_building_mask(_buildings(), grid, "id", interior_buffer_m=1.0)
    assert buffered.classification_mask.sum() < unbuffered.classification_mask.sum()


def test_id_raster_matches_building_ids():
    grid = _grid()
    result = rasterize_building_mask(_buildings(), grid, "id")
    ids_present = set(result.id_raster[result.id_raster >= 0].tolist())
    assert ids_present == {1, 2}
