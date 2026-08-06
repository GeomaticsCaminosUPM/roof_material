"""Tests for Sentinel-2 band discovery and selection."""

from __future__ import annotations

import pytest

from roof_material.config import DEFAULT_SENTINEL_BANDS, EXCLUDED_SENTINEL_BANDS
from roof_material.unsupervised_classification.sentinel.band_reader import discover_bands, select_bands


def test_discover_bands_from_multiband_geotiff(synthetic_data):
    available = discover_bands(synthetic_data["sentinel"])
    for band in DEFAULT_SENTINEL_BANDS:
        assert band in available


def test_select_bands_returns_requested_order(synthetic_data):
    available = discover_bands(synthetic_data["sentinel"])
    selected = select_bands(available, list(DEFAULT_SENTINEL_BANDS), list(EXCLUDED_SENTINEL_BANDS))
    assert [s.name for s in selected] == list(DEFAULT_SENTINEL_BANDS)


def test_select_bands_excludes_b01_b10(synthetic_data):
    available = discover_bands(synthetic_data["sentinel"])
    with pytest.raises(ValueError):
        select_bands(available, ["B01"], list(EXCLUDED_SENTINEL_BANDS))
    with pytest.raises(ValueError):
        select_bands(available, ["B10"], list(EXCLUDED_SENTINEL_BANDS))


def test_select_bands_missing_band_raises(synthetic_data):
    available = discover_bands(synthetic_data["sentinel"])
    with pytest.raises(ValueError):
        select_bands(available, ["B99"], [])
