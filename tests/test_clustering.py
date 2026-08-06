"""Tests for the K-means clustering step."""

from __future__ import annotations

import numpy as np

import pandas as pd

from roof_material.unsupervised_classification.clustering import (
    extract_training_pixels,
    fit_kmeans,
    select_optimal_cluster_count,
)
from roof_material.config import ClassificationConfig


def _synthetic_fused(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_bands, size = 5, 30
    fused = np.zeros((n_bands, size, size), dtype=np.float32)
    centers = [0.1, 0.3, 0.5, 0.7]
    for i in range(size):
        for j in range(size):
            center = centers[(i * size + j) % 4]
            fused[:, i, j] = center + rng.normal(0, 0.01, n_bands)
    mask = np.ones((size, size), dtype=bool)
    return fused, mask


def test_fit_kmeans_produces_exactly_4_clusters():
    fused, mask = _synthetic_fused()
    config = ClassificationConfig(random_seed=1, maximum_training_pixels=10_000)
    result = fit_kmeans(fused, mask, [f"b{i}" for i in range(fused.shape[0])], config,
                        run_diagnostics_flag=False)
    labels_present = set(result.cluster_raster[mask].tolist())
    assert labels_present == {0, 1, 2, 3}
    assert result.centroids.shape[0] == 4


def test_centroids_saved_with_band_names():
    fused, mask = _synthetic_fused()
    config = ClassificationConfig(random_seed=1)
    result = fit_kmeans(fused, mask, [f"b{i}" for i in range(fused.shape[0])], config,
                        run_diagnostics_flag=False)
    assert list(result.centroids.columns) == [f"b{i}" for i in range(fused.shape[0])]


def test_reproducible_with_fixed_seed():
    fused, mask = _synthetic_fused()
    config = ClassificationConfig(random_seed=7)
    band_names = [f"b{i}" for i in range(fused.shape[0])]
    result_a = fit_kmeans(fused, mask, band_names, config, run_diagnostics_flag=False)
    result_b = fit_kmeans(fused, mask, band_names, config, run_diagnostics_flag=False)
    np.testing.assert_array_equal(result_a.cluster_raster, result_b.cluster_raster)


def test_extract_training_pixels_drops_nonfinite():
    fused, mask = _synthetic_fused()
    fused[0, 0, 0] = np.nan
    pixels = extract_training_pixels(fused, mask)
    assert np.all(np.isfinite(pixels))
    assert pixels.shape[0] == mask.sum() - 1


def test_select_optimal_cluster_count_picks_highest_silhouette():
    diagnostics = pd.DataFrame({
        "n_clusters": [3, 4, 5],
        "silhouette_score": [0.2, 0.55, 0.4],
    })
    assert select_optimal_cluster_count(diagnostics) == 4


def test_select_optimal_cluster_count_rejects_empty_diagnostics():
    import pytest

    with pytest.raises(ValueError, match="empty"):
        select_optimal_cluster_count(pd.DataFrame())


def test_fit_kmeans_auto_selects_cluster_count_when_final_count_is_none():
    fused, mask = _synthetic_fused()
    config = ClassificationConfig(
        random_seed=1, maximum_training_pixels=10_000,
        final_cluster_count=None, diagnostic_cluster_counts=[3, 4, 5],
    )
    result = fit_kmeans(fused, mask, [f"b{i}" for i in range(fused.shape[0])], config)
    # The synthetic data has exactly 4 well-separated clusters, so silhouette
    # should favour k=4 over 3 or 5.
    assert result.n_clusters == 4
    assert result.centroids.shape[0] == 4
    assert not result.diagnostics.empty
