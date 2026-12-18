"""Shared pytest fixtures: synthetic dataset and pipeline configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from create_synthetic_test_data import create_synthetic_dataset  # noqa: E402

from roof_material.config import PipelineConfig  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Generate the synthetic dataset once per test session."""
    output_dir = tmp_path_factory.mktemp("synthetic_data")
    return create_synthetic_dataset(output_dir)


@pytest.fixture
def synthetic_config(synthetic_data: dict[str, Path], tmp_path: Path) -> PipelineConfig:
    """Build a PipelineConfig pointing at the synthetic dataset."""
    return PipelineConfig(
        sentinel_path=str(synthetic_data["sentinel"]),
        orthophoto_path=str(synthetic_data["orthophoto"]),
        buildings_path=str(synthetic_data["buildings"]),
        reference_buildings_path=str(synthetic_data["buildings"]),
        output_directory=str(tmp_path / "output"),
        building_id_field="id",
        reference_label_field="rs_roof",
        input_crs="EPSG:32616",
        processing_crs="EPSG:32616",
        output_crs="EPSG:4326",
        orthophoto_target_resolution_m=2.5,
        n_classes=4,
    )
