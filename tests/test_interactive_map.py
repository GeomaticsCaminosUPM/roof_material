"""Tests for the self-contained interactive Folium cluster-assignment map."""

from __future__ import annotations

import re

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from roof_material.outputs.interactive_map import build_cluster_assignment_map


def _buildings_gdf() -> gpd.GeoDataFrame:
    geometries = [
        box(-84.101, 9.901, -84.1005, 9.9015),
        box(-84.100, 9.900, -84.0995, 9.9005),
        box(-84.099, 9.899, -84.0985, 9.8995),
    ]
    return gpd.GeoDataFrame(
        {
            "building_id": [1, 2, 3],
            "roof_majority_cluster": [0, 1, 2],
            "roof_material": ["cluster_0", "cluster_1", "cluster_2"],
            "roof_majority_fraction": [0.123456789, 0.5, 0.999999],
            "roof_classification_status": ["mapping_required"] * 3,
        },
        geometry=geometries,
        crs="EPSG:4326",
    )


def test_map_html_contains_one_row_per_cluster_and_basemap_options(tmp_path):
    output_path = tmp_path / "map.html"
    build_cluster_assignment_map(_buildings_gdf(), "roof_majority_cluster", output_path)

    html = output_path.read_text(encoding="utf-8")
    assert output_path.exists()
    # Per-cluster input ids are built at runtime as 'cluster-input-' + cid,
    # so the literal HTML only has the prefix plus the embedded id list.
    assert "cluster-input-" in html
    assert re.search(r"clusterIds\s*=\s*\[\s*0\s*,\s*1\s*,\s*2\s*]", html)
    assert "basemap-select" in html
    assert "Google Satellite" in html
    assert "OpenStreetMap" in html
    assert 'id="basemap-opacity"' in html


def test_buildings_embedded_exactly_once(tmp_path):
    """Regression test: building data must not be embedded twice.

    The export button used to bake a second full copy of the buildings
    GeoJSON into the panel; it must instead read the already-rendered
    Leaflet layer back via .toGeoJSON(), so each building_id value appears
    only once in the file.
    """
    output_path = tmp_path / "map.html"
    build_cluster_assignment_map(_buildings_gdf(), "roof_majority_cluster", output_path)
    html = output_path.read_text(encoding="utf-8")
    assert html.count('"building_id"') == 1


def test_majority_fraction_rounded_to_two_decimals(tmp_path):
    output_path = tmp_path / "map.html"
    build_cluster_assignment_map(_buildings_gdf(), "roof_majority_cluster", output_path)
    html = output_path.read_text(encoding="utf-8")
    assert "0.123456789" not in html
    assert "0.12" in html


def test_coordinate_precision_rounding_reduces_digit_count():
    from roof_material.outputs.interactive_map import _round_geometry_precision

    gdf = _buildings_gdf()
    gdf.loc[0, "geometry"] = box(-84.10123456789, 9.90123456789, -84.10023456789, 9.90223456789)

    high_precision = _round_geometry_precision(gdf, decimals=9)
    low_precision = _round_geometry_precision(gdf, decimals=4)
    assert len(low_precision.geometry.iloc[0].wkt) < len(high_precision.geometry.iloc[0].wkt)


def test_coordinate_precision_too_coarse_falls_back_instead_of_vanishing(tmp_path):
    """A grid coarser than the features (e.g. ~1 km for ~50 m buildings)
    would otherwise collapse every polygon to empty and crash Folium's
    centroid computation with NaNs -- the affected features must instead
    keep their original geometry."""
    output_path = tmp_path / "map.html"
    build_cluster_assignment_map(
        _buildings_gdf(), "roof_majority_cluster", output_path, coordinate_precision=2
    )
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_class_names_can_be_empty(tmp_path):
    """An empty candidate list must not crash -- every cluster input starts blank."""
    output_path = tmp_path / "map.html"
    build_cluster_assignment_map(
        _buildings_gdf(), "roof_majority_cluster", output_path, class_names=()
    )
    assert output_path.exists()


def test_class_names_never_prefill_the_inputs(tmp_path):
    """Regression test: class_names must only power the autocomplete
    <datalist>, never pre-fill a cluster's input value. K-means clusters
    have no known meaning until a human (or an upstream reference/manual
    mapping) actually assigns one -- a pre-filled real material name would
    make an unmapped cluster look already assigned on open.
    """
    output_path = tmp_path / "map.html"
    build_cluster_assignment_map(
        _buildings_gdf(), "roof_majority_cluster", output_path,
        class_names=("metalic", "light_concrete", "dark_shadow", "asphalt"),
    )
    html = output_path.read_text(encoding="utf-8")
    assert "input.value = classNames" not in html
    assert "input.placeholder" in html


def test_cluster_overlay_layer_added_when_path_given(tmp_path):
    from PIL import Image

    overlay_path = tmp_path / "overlay.png"
    Image.new("RGBA", (4, 4)).save(overlay_path)

    output_path = tmp_path / "map.html"
    build_cluster_assignment_map(
        _buildings_gdf(), "roof_majority_cluster", output_path,
        cluster_overlay_path=overlay_path,
        cluster_overlay_bounds=[[9.899, -84.101], [9.902, -84.098]],
    )
    html = output_path.read_text(encoding="utf-8")
    assert "Cluster raster (per pixel)" in html


def test_panel_references_a_layer_variable_that_is_actually_defined(tmp_path):
    """The export button's window[varName] must point at a real defined layer."""
    output_path = tmp_path / "map.html"
    build_cluster_assignment_map(_buildings_gdf(), "roof_majority_cluster", output_path)
    html = output_path.read_text(encoding="utf-8")

    match = re.search(r"buildingsLayerVarName\s*=\s*\"([a-zA-Z0-9_]+)\"", html)
    assert match is not None
    var_name = match.group(1)
    assert f"var {var_name} =" in html or f"{var_name} =" in html
