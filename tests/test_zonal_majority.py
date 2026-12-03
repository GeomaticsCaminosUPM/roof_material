"""Tests for per-building zonal majority statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from roof_material.config import PipelineConfig
from roof_material.unsupervised_classification.zonal_assignment import (
    STATUS_CLASSIFIED,
    STATUS_INSUFFICIENT_DATA,
    STATUS_LOW_DOMINANCE,
    compute_building_statistics,
)


def _config(tmp_path, min_pixels=3, min_fraction=0.5) -> PipelineConfig:
    config = PipelineConfig(
        buildings_path="x.gpkg", output_directory=str(tmp_path),
    )
    config.zonal_assignment.minimum_valid_pixels = min_pixels
    config.zonal_assignment.minimum_majority_fraction = min_fraction
    return config


def test_majority_and_fraction_computed_correctly(tmp_path):
    id_raster = np.array([[1, 1, 1, 1], [1, 1, 2, 2], [2, 2, -1, -1], [-1, -1, -1, -1]])
    cluster_raster = np.array([[0, 0, 0, 1], [0, 0, 2, 2], [3, 2, -1, -1], [-1, -1, -1, -1]])
    fused = np.zeros((2, 4, 4), dtype=np.float32)
    centroids = pd.DataFrame(
        [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9], [0.3, 0.9]], columns=["b1", "b2"]
    )
    mapping = {0: "metalic", 1: "asphalt", 2: "light_concrete", 3: "dark_shadow"}
    config = _config(tmp_path, min_pixels=3, min_fraction=0.5)

    stats = compute_building_statistics(
        id_raster, cluster_raster, fused, centroids, mapping, [1, 2], config
    )
    stats = stats.set_index("building_id")

    assert stats.loc[1, "roof_majority_cluster"] == 0
    assert stats.loc[1, "roof_valid_pixel_count"] == 6
    assert stats.loc[1, "roof_majority_pixel_count"] == 5
    assert stats.loc[1, "roof_majority_fraction"] == pytest_approx(5 / 6)
    assert stats.loc[1, "roof_classification_status"] == STATUS_CLASSIFIED
    assert stats.loc[1, "roof_material"] == "metalic"


def pytest_approx(value):
    import pytest

    return pytest.approx(value)


def test_low_dominance_flag_triggers(tmp_path):
    id_raster = np.full((4, 4), 1)
    cluster_raster = np.array([[0, 1, 1, 1], [0, 0, 1, 1], [-1, -1, -1, -1], [-1, -1, -1, -1]])
    fused = np.zeros((1, 4, 4), dtype=np.float32)
    centroids = pd.DataFrame([[0.1], [0.9], [0.5], [0.3]], columns=["b1"])
    mapping = {0: "metalic", 1: "asphalt", 2: "light_concrete", 3: "dark_shadow"}
    config = _config(tmp_path, min_pixels=3, min_fraction=0.7)

    stats = compute_building_statistics(
        id_raster, cluster_raster, fused, centroids, mapping, [1], config
    ).set_index("building_id")
    assert stats.loc[1, "roof_classification_status"] == STATUS_LOW_DOMINANCE
    assert stats.loc[1, "roof_material"] is not None  # majority class kept, not hidden


def test_insufficient_data_flag_triggers(tmp_path):
    id_raster = np.full((3, 3), 1)
    cluster_raster = np.array([[0, -1, -1], [-1, -1, -1], [-1, -1, -1]])
    fused = np.zeros((1, 3, 3), dtype=np.float32)
    centroids = pd.DataFrame([[0.1], [0.9], [0.5], [0.3]], columns=["b1"])
    mapping = {0: "metalic", 1: "asphalt", 2: "light_concrete", 3: "dark_shadow"}
    config = _config(tmp_path, min_pixels=3, min_fraction=0.5)

    stats = compute_building_statistics(
        id_raster, cluster_raster, fused, centroids, mapping, [1], config
    ).set_index("building_id")
    assert stats.loc[1, "roof_classification_status"] == STATUS_INSUFFICIENT_DATA
    assert stats.loc[1, "roof_material"] is None


def test_scales_to_many_buildings_without_full_raster_rescans(tmp_path):
    """Regression test for a real performance bug: the old implementation
    rescanned the *entire* raster with ``id_raster == building_id`` once per
    building, which took over 20 minutes on a real ~93,000-building AOI.
    This checks correctness on a larger synthetic grid and asserts it stays
    fast -- a rescan-per-building implementation would take vastly longer
    than this timeout at even a few hundred buildings on a raster this size.
    """
    import time

    rng = np.random.default_rng(0)
    size = 400
    n_buildings = 500
    id_raster = rng.integers(-1, n_buildings, size=(size, size))  # mostly background (-1)
    cluster_raster = rng.integers(0, 4, size=(size, size))
    fused = rng.random((3, size, size)).astype(np.float32)
    centroids = pd.DataFrame(rng.random((4, 3)), columns=["b1", "b2", "b3"])
    mapping = {0: "metalic", 1: "asphalt", 2: "light_concrete", 3: "dark_shadow"}
    config = _config(tmp_path, min_pixels=1, min_fraction=0.5)
    building_ids = list(range(n_buildings))

    started = time.monotonic()
    stats = compute_building_statistics(
        id_raster, cluster_raster, fused, centroids, mapping, building_ids, config
    )
    elapsed = time.monotonic() - started

    assert len(stats) == n_buildings
    assert elapsed < 5.0, f"took {elapsed:.2f}s -- looks like the per-building full-raster scan regressed"

    # Cross-check one building's total_pixel_count against a direct scan.
    sample_id = building_ids[0]
    expected_total = int((id_raster == sample_id).sum())
    actual_total = stats.set_index("building_id").loc[sample_id, "roof_total_pixel_count"]
    assert actual_total == expected_total
