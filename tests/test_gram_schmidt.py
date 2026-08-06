"""Tests for the Gram-Schmidt spectral sharpening implementation."""

from __future__ import annotations

import numpy as np

from roof_material.unsupervised_classification.gram_schmidt import build_synthetic_pan, gram_schmidt_spectral_sharpening


def _synthetic_inputs(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_bands, size = 4, 20
    ms = rng.uniform(0.1, 0.4, (n_bands, size, size)).astype(np.float32)
    hr = rng.uniform(0.1, 0.5, (size, size)).astype(np.float32)
    mask = np.ones((size, size), dtype=bool)
    mask[0, 0] = False
    return ms, hr, mask


def test_output_shape_matches_input():
    ms, hr, mask = _synthetic_inputs()
    result = gram_schmidt_spectral_sharpening(ms, hr, mask)
    assert result.fused.shape == ms.shape


def test_not_simple_concatenation():
    ms, hr, mask = _synthetic_inputs()
    result = gram_schmidt_spectral_sharpening(ms, hr, mask)
    naive_first_band = ms[0]
    fused_first_band = result.fused[0]
    valid = mask & np.isfinite(fused_first_band)
    diff = np.abs(fused_first_band[valid] - naive_first_band[valid])
    assert np.mean(diff) > 1e-4


def test_nodata_mask_restored():
    ms, hr, mask = _synthetic_inputs()
    result = gram_schmidt_spectral_sharpening(ms, hr, mask)
    assert np.all(np.isnan(result.fused[:, ~mask]))


def test_deterministic():
    ms, hr, mask = _synthetic_inputs()
    result_a = gram_schmidt_spectral_sharpening(ms, hr, mask)
    result_b = gram_schmidt_spectral_sharpening(ms, hr, mask)
    np.testing.assert_allclose(
        np.nan_to_num(result_a.fused), np.nan_to_num(result_b.fused)
    )


def test_synthetic_pan_is_weighted_mean():
    ms = np.ones((3, 2, 2), dtype=np.float32)
    ms[0] *= 1.0
    ms[1] *= 2.0
    ms[2] *= 3.0
    pan = build_synthetic_pan(ms)
    np.testing.assert_allclose(pan, np.full((2, 2), 2.0))
