"""Tests for turning the interactive map's exported GeoJSON into a GeoPackage."""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import box

from roof_material.outputs.apply_export import apply_exported_buildings


def _exported_geojson(path, roof_material=("metalic", "asphalt")) -> None:
    gdf = gpd.GeoDataFrame(
        {
            "building_id": [1, 2],
            "roof_majority_cluster": [0, 1],
            "roof_material": list(roof_material),
            "n_floors": [3, 5],  # an arbitrary original attribute column
        },
        geometry=[box(0, 0, 1, 1), box(1, 1, 2, 2)],
        crs="EPSG:4326",
    )
    gdf.to_file(path, driver="GeoJSON")


def test_apply_exported_buildings_overwrites_gpkg(tmp_path):
    geojson_path = tmp_path / "buildings_roof_material.geojson"
    _exported_geojson(geojson_path)
    gpkg_path = tmp_path / "buildings_roof_material.gpkg"

    result = apply_exported_buildings(geojson_path, gpkg_path)

    assert result == gpkg_path
    assert gpkg_path.exists()
    gdf = gpd.read_file(gpkg_path)
    assert len(gdf) == 2
    assert set(gdf["roof_material"]) == {"metalic", "asphalt"}
    assert "n_floors" in gdf.columns  # original attribute columns preserved


def test_apply_exported_buildings_actually_overwrites_existing_file(tmp_path):
    geojson_path = tmp_path / "export.geojson"
    gpkg_path = tmp_path / "buildings_roof_material.gpkg"

    _exported_geojson(geojson_path, roof_material=("cluster_0", "cluster_1"))
    apply_exported_buildings(geojson_path, gpkg_path)
    assert set(gpd.read_file(gpkg_path)["roof_material"]) == {"cluster_0", "cluster_1"}

    _exported_geojson(geojson_path, roof_material=("metalic", "asphalt"))
    apply_exported_buildings(geojson_path, gpkg_path)
    assert set(gpd.read_file(gpkg_path)["roof_material"]) == {"metalic", "asphalt"}


def test_apply_exported_buildings_requires_roof_material_column(tmp_path):
    geojson_path = tmp_path / "no_roof_material.geojson"
    gdf = gpd.GeoDataFrame({"building_id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    gdf.to_file(geojson_path, driver="GeoJSON")

    with pytest.raises(ValueError, match="roof_material"):
        apply_exported_buildings(geojson_path, tmp_path / "out.gpkg")
