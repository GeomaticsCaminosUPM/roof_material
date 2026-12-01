import geopandas as gpd
from shapely.geometry import box

from roof_material.api import _make_config


def test_string_ids_become_integer_ids(tmp_path):
    gdf = gpd.GeoDataFrame({"id": ["overture/a", "osm/b"]}, geometry=[box(0, 0, 1e-4, 1e-4), box(1e-3, 0, 1.1e-3, 1e-4)], crs=4326)
    cfg = _make_config((0, 0, 0.01, 0.01), gdf, tmp_path, {})
    out = gpd.read_file(cfg.buildings_path)
    assert list(out["id"]) == [1, 2]
    assert list(out["source_id"]) == ["overture/a", "osm/b"]
