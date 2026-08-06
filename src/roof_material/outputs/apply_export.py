"""Turn the interactive map's exported GeoJSON into the final GeoPackage.

Browsers cannot write a real GeoPackage (SQLite binary) from JavaScript
without embedding a heavy database engine, so the map's "Export buildings"
button downloads a GeoJSON carrying every original attribute column plus the
resolved ``roof_material``. This module reads that file back and overwrites
the pipeline's ``buildings_roof_material.gpkg`` with it.

Note: to keep the map's file size manageable for large building counts, its
geometries are coordinate-rounded to ~1.1 cm precision (see
``interactive_map._round_geometry_precision``) before being shown/exported,
so a re-imported export carries that same (practically insignificant)
rounding -- attribute values, including ``roof_material``, are unaffected.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from ..logging_utils import get_logger

LOGGER = get_logger(__name__)


def apply_exported_buildings(exported_geojson_path: str | Path, gpkg_path: str | Path) -> Path:
    """Overwrite a buildings GeoPackage with an exported GeoJSON's contents.

    Args:
        exported_geojson_path: Path to the GeoJSON downloaded from the
            interactive map's "Export buildings" button.
        gpkg_path: Destination GeoPackage to create or overwrite, typically
            the pipeline's ``buildings_roof_material.gpkg``.

    Returns:
        The path written.

    Raises:
        ValueError: If the exported file has no ``roof_material`` column.
    """
    exported = gpd.read_file(exported_geojson_path)
    if "roof_material" not in exported.columns:
        raise ValueError(
            f"{exported_geojson_path} has no 'roof_material' column; "
            "export it from the interactive map first"
        )
    destination = Path(gpkg_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    exported.to_file(destination, driver="GPKG")
    LOGGER.info(
        "overwrote %s with %d buildings from %s", destination, len(exported), exported_geojson_path
    )
    return destination
