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

    assert stats.loc[1, "rs_roofMajorityCluster"] == 0
    assert stats.loc[1, "rs_roofValidPixelCount"] == 6
    assert stats.loc[1, "rs_roofMajorityPixelCount"] == 5
    assert stats.loc[1, "rs_roofShare"] == pytest_approx(5 / 6)
    assert stats.loc[1, "rs_roofClassificationStatus"] == STATUS_CLASSIFIED
    assert stats.loc[1, "rs_roof"] == "metalic"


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
    assert stats.loc[1, "rs_roofClassificationStatus"] == STATUS_LOW_DOMINANCE
    assert stats.loc[1, "rs_roof"] is not None  # majority class kept, not hidden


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
    assert stats.loc[1, "rs_roofClassificationStatus"] == STATUS_INSUFFICIENT_DATA
    assert stats.loc[1, "rs_roof"] is None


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
    actual_total = stats.set_index("building_id").loc[sample_id, "rs_roofTotalPixelCount"]
    assert actual_total == expected_total


def test_default_columns_and_rasters():
    import numpy as np

    from roof_material.unsupervised_classification.spectra import (
        compute_roof_spectra,
        spectral_index_rasters,
    )

    names = ["B02", "B03", "B04", "B08", "B11", "B12"]
    fused = np.stack([np.full((2, 2), v) for v in (0.1, 0.1, 0.1, 0.2, 0.4, 0.2)])
    fused[5, 1, 1] = 0.01  # too dark for a stable clay ratio
    r = spectral_index_rasters(fused, names)
    assert list(r) == ["rs_clayRatio", "rs_ndbi", "rs_spectralFlatness"]
    assert np.allclose(r["rs_clayRatio"][0], 2.0) and np.isnan(r["rs_clayRatio"][1, 1])
    assert np.allclose(r["rs_ndbi"][0], (0.4 - 0.2) / (0.4 + 0.2))  # (SWIR1 - NIR) / (SWIR1 + NIR)
    v = np.array([0.1, 0.1, 0.1, 0.2, 0.4, 0.2])
    assert np.allclose(r["rs_spectralFlatness"][0, 0], v.std() / v.mean())
    # a common brightness factor (shade) changes none of the three
    half = spectral_index_rasters(fused * 0.5, names)
    assert np.allclose(half["rs_ndbi"][0], r["rs_ndbi"][0]) and np.allclose(half["rs_clayRatio"][0], 2.0)
    assert np.allclose(half["rs_spectralFlatness"][0], r["rs_spectralFlatness"][0])
    ids = np.array([[1, 1], [2, 2]])
    df = compute_roof_spectra(ids, fused, [1, 2, 3], names)
    assert list(df.columns) == ["building_id", "rs_clayRatio", "rs_ndbi", "rs_spectralFlatness"]
    assert df["rs_clayRatio"].iloc[0] == 2.0 and np.isnan(df["rs_clayRatio"].iloc[2])


def test_opt_in_columns():
    import numpy as np
    import pytest

    from roof_material.unsupervised_classification.spectra import (
        compute_roof_spectra,
        resolve_columns,
    )

    names = ["B02", "B03", "B04", "B08", "B11", "B12"]
    fused = np.stack([np.full((2, 2), v) for v in (0.1, 0.1, 0.1, 0.2, 0.4, 0.2)])
    ids = np.array([[1, 1], [1, 1]])
    df = compute_roof_spectra(ids, fused, [1], names, columns="all")
    for col in ("rs_swirAlbedo", "rs_ndvi", "rs_brightness", "rs_B11", "rs_clayRatio"):
        assert col in df.columns
    assert np.isclose(df["rs_swirAlbedo"].iloc[0], 0.3) and np.isclose(df["rs_ndvi"].iloc[0], 1 / 3)
    assert np.isclose(df["rs_brightness"].iloc[0], 0.1) and np.isclose(df["rs_B11"].iloc[0], 0.4)
    only = compute_roof_spectra(ids, fused, [1], names, columns=["rs_ndvi"])
    assert list(only.columns) == ["building_id", "rs_ndvi"]
    assert resolve_columns(None) == ["rs_clayRatio", "rs_ndbi", "rs_spectralFlatness"]
    with pytest.raises(ValueError):
        resolve_columns(["rs_nope"])


def test_n_classes_and_columns_validation(tmp_path):
    import pytest

    cfg = PipelineConfig(buildings_path="x.gpkg", output_directory=str(tmp_path))
    assert cfg.n_classes is None and cfg.columns is None
    with pytest.raises(ValueError):
        PipelineConfig(buildings_path="x.gpkg", output_directory=str(tmp_path), n_classes=1)
    with pytest.raises(ValueError):
        PipelineConfig(buildings_path="x.gpkg", output_directory=str(tmp_path), columns=["bogus"])
