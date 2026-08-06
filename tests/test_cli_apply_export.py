"""Integration test for the `apply-export` CLI subcommand."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from roof_material.cli import main
from roof_material.config import dump_config


def test_apply_export_cli_overwrites_gpkg_from_map_export(synthetic_config, tmp_path):
    config_path = tmp_path / "config.yaml"
    dump_config(synthetic_config, config_path)
    exit_code = main(["run-all", "--config", str(config_path)])
    assert exit_code == 0

    output_dir = Path(synthetic_config.output_directory)
    gpkg_path = output_dir / "buildings_roof_material.gpkg"
    original = gpd.read_file(gpkg_path)
    assert len(original) > 0

    # Simulate what the interactive map's "Export buildings" button downloads:
    # every original column plus geometry, with roof_material overwritten.
    exported = original.copy()
    exported["roof_material"] = "metallic"
    exported_path = tmp_path / "buildings_roof_material.geojson"
    exported.to_file(exported_path, driver="GeoJSON")

    exit_code = main([
        "apply-export", "--config", str(config_path), "--geojson", str(exported_path),
    ])
    assert exit_code == 0

    reapplied = gpd.read_file(gpkg_path)
    assert len(reapplied) == len(original)
    assert set(reapplied["roof_material"]) == {"metallic"}
    assert set(original.columns) <= set(reapplied.columns)


def test_apply_export_cli_fails_without_roof_material_column(tmp_path):
    from roof_material.config import PipelineConfig

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    config = PipelineConfig(buildings_path="unused.gpkg", output_directory=str(output_dir))
    config_path = tmp_path / "config.yaml"
    dump_config(config, config_path)

    bad_export = tmp_path / "bad.geojson"
    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    gdf.to_file(bad_export, driver="GeoJSON")

    exit_code = main([
        "apply-export", "--config", str(config_path), "--geojson", str(bad_export),
    ])
    assert exit_code == 1
