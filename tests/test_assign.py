import numpy as np
import pandas as pd
import pytest
import yaml

from roof_material.assign import suggest_labels, validate_labels
from roof_material.config import normalize_class
from roof_material.footprints import ensure_buildings_path
from roof_material.config import PipelineConfig


def test_validate_labels_ok_and_aliases():
    out = validate_labels({0: "metallic", 1: "bright_concrete", 2: "dark_shadow", 3: "asphalt"}, 4)
    assert out == {0: "metalic", 1: "light_concrete", 2: "dark_shadow", 3: "asphalt"}


@pytest.mark.parametrize(
    "labels",
    [
        {0: "asphalt", 1: "asphalt", 2: "dark_shadow", 3: "metalic"},  # repeated
        {0: "asphalt", 1: "grass", 2: "dark_shadow", 3: "metalic"},  # unknown
        {0: "asphalt", 1: "metalic"},  # incomplete
    ],
)
def test_validate_labels_rejects(labels):
    with pytest.raises(ValueError):
        validate_labels(labels, 4)


def test_suggest_labels_orders_by_brightness():
    ev = pd.DataFrame({"brightness": [200.0, 50.0, 120.0, 90.0]})
    s = suggest_labels(ev)
    assert s[1] == "dark_shadow" and s[0] == "metalic"


def test_normalize_class():
    assert normalize_class("metallic") == "metalic"
    assert normalize_class("asphalt") == "asphalt"


def test_ensure_buildings_needs_aoi(tmp_path):
    cfg = PipelineConfig(output_directory=str(tmp_path))
    with pytest.raises(ValueError):
        ensure_buildings_path(cfg)


def test_ensure_buildings_downloads(tmp_path, monkeypatch):
    import geopandas as gpd
    import shapely

    def fake(aoi, sources=None, **kw):
        return gpd.GeoDataFrame({"id": ["overture/a", "osm/b"]}, geometry=[shapely.box(0, 0, 1e-4, 1e-4), shapely.box(1e-3, 0, 1.1e-3, 1e-4)], crs=4326)

    monkeypatch.setattr("footprint_downloaders.download_footprints", fake)
    cfg = PipelineConfig(output_directory=str(tmp_path), aoi_bbox=[0, 0, 1, 1])
    path = ensure_buildings_path(cfg)
    gdf = gpd.read_file(path)
    assert gdf["id"].tolist() == [1, 2] and "source_id" in gdf
