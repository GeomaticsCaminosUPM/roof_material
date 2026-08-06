"""Tests for CRS handling and grid helpers."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from roof_material.config import PipelineConfig
from roof_material.unsupervised_classification.sentinel.resample import grid_from_bounds


def test_grid_from_bounds_round_trips_bounds():
    bounds = (500_000.0, 1_000_000.0, 500_500.0, 1_000_500.0)
    grid = grid_from_bounds(bounds, "EPSG:32616", 10.0)
    assert grid.width == 50
    assert grid.height == 50
    left, bottom, right, top = grid.bounds
    assert left == pytest.approx(bounds[0])
    assert bottom == pytest.approx(bounds[1])
    assert right == pytest.approx(bounds[2])
    assert top == pytest.approx(bounds[3])


def test_grid_from_bounds_snaps_to_resolution():
    bounds = (0.3, 0.3, 10.7, 10.7)
    grid = grid_from_bounds(bounds, "EPSG:32616", 1.0)
    left, bottom, right, top = grid.bounds
    assert left <= bounds[0]
    assert right >= bounds[2]


def test_orthophoto_resolution_validator_rejects_out_of_range(tmp_path):
    with pytest.raises(ValidationError):
        PipelineConfig(
            buildings_path="x.gpkg",
            output_directory=str(tmp_path),
            orthophoto_target_resolution_m=10.0,
        )


def test_orthophoto_resolution_validator_accepts_in_range(tmp_path):
    config = PipelineConfig(
        buildings_path="x.gpkg",
        output_directory=str(tmp_path),
        orthophoto_target_resolution_m=4.0,
    )
    assert config.orthophoto_target_resolution_m == 4.0
