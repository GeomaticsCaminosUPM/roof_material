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
    classified = vector[vector["rs_roof"].notna()]
    assert classified["rs_roof"].isin(ROOF_MATERIAL_CLASSES).all()


def test_run_all_default_has_no_classification(synthetic_config, tmp_path):
    cfg = synthetic_config.model_copy(update={
        "n_classes": None, "output_directory": str(tmp_path / "out_default"), "reference_buildings_path": None})
    config_path = tmp_path / "config_default.yaml"
    dump_config(cfg, config_path)
    assert main(["run-all", "--config", str(config_path)]) == 0
    import geopandas as gpd

    gdf = gpd.read_file(Path(cfg.output_directory) / "buildings_roof_material.gpkg")
    cols = [c for c in gdf.columns if c.startswith("rs_")]
    assert cols == ["rs_clayRatio", "rs_ndbi", "rs_spectralFlatness"]


def test_run_all_three_classes(synthetic_config, tmp_path):
    cfg = synthetic_config.model_copy(update={
        "n_classes": 3, "output_directory": str(tmp_path / "out_three"), "reference_buildings_path": None})
    config_path = tmp_path / "config_three.yaml"
    dump_config(cfg, config_path)
    assert main(["run-all", "--config", str(config_path)]) == 0
    gdf = gpd.read_file(Path(cfg.output_directory) / "buildings_roof_material.gpkg")
    assert gdf["rs_roofMajorityCluster"].dropna().isin([0, 1, 2]).all()
    assert {"rs_clayRatio", "rs_ndbi", "rs_spectralFlatness"} <= set(gdf.columns)
