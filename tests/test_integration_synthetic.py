"""End-to-end integration test running the full run-all CLI on synthetic data."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from roof_material.cli import main
from roof_material.config import ROOF_MATERIAL_CLASSES, dump_config


def test_run_all_end_to_end(synthetic_config, tmp_path):
    config_path = tmp_path / "config.yaml"
    dump_config(synthetic_config, config_path)

    exit_code = main(["run-all", "--config", str(config_path)])
    assert exit_code == 0

    output_dir = Path(synthetic_config.output_directory)
    expected_files = [
        "buildings_roof_material.gpkg",
        "cluster_mapping.yaml",
        "building_cluster_statistics.csv",
        "processing_metadata.json",
        "cluster_assignment_map.html",
    ]
    for name in expected_files:
        assert (output_dir / name).exists(), f"missing output: {name}"

    vector = gpd.read_file(output_dir / "buildings_roof_material.gpkg")
    assert len(vector) == 18
    classified = vector[vector["roof_material"].notna()]
    assert classified["roof_material"].isin(ROOF_MATERIAL_CLASSES).all()
