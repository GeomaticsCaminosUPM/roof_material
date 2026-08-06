"""Tests for grid alignment checks."""

from __future__ import annotations

from rasterio.crs import CRS
from rasterio.transform import Affine

from roof_material.unsupervised_classification.alignment import check_alignment
from roof_material.unsupervised_classification.sentinel.resample import TargetGrid


def _grid(origin_x: float, origin_y: float, resolution: float, size: int) -> TargetGrid:
    transform = Affine(resolution, 0.0, origin_x, 0.0, -resolution, origin_y)
    return TargetGrid(crs=CRS.from_epsg(32616), transform=transform, width=size, height=size)


def test_check_alignment_nested_grids_no_offset_warning():
    coarse = _grid(0.0, 100.0, 10.0, 10)
    fine = _grid(0.0, 100.0, 4.0, 25)
    report = check_alignment(coarse, fine)
    assert not report.exceeds_half_pixel
    assert report.same_crs


def test_check_alignment_offset_grid_triggers_warning():
    coarse = _grid(0.0, 100.0, 10.0, 10)
    fine = _grid(6.0, 100.0, 4.0, 25)
    report = check_alignment(coarse, fine)
    assert report.exceeds_half_pixel
    assert any("offset" in message for message in report.messages)


def test_check_alignment_detects_crs_mismatch():
    coarse = _grid(0.0, 100.0, 10.0, 10)
    fine = TargetGrid(
        crs=CRS.from_epsg(4326),
        transform=Affine(4.0, 0.0, 0.0, 0.0, -4.0, 100.0),
        width=25, height=25,
    )
    report = check_alignment(coarse, fine)
    assert not report.same_crs
