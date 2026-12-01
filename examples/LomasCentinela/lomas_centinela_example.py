"""Roof material classification for Lomas del Centinela, Zapopan (Mexico).

No reference roof_material layer exists for this neighborhood (unlike
San Jose's example, which has real labels to drive automatic cluster
mapping), so this run leaves every building's roof_material as its
cluster_N placeholder after run-all. The interactive map
(cluster_assignment_map.html) is reviewed separately to assign real
material names per cluster.

Small AOI (~2.2 km x 1.9 km, 2,215 buildings), so this should run much
faster than the full San Jose esquivel example.

Requires network access for the Sentinel-2 / basemap download step.
"""

from __future__ import annotations

import sys
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent
SRC_DIR = EXAMPLE_DIR.parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import geopandas as gpd  # noqa: E402

from roof_material import cli  # noqa: E402
from roof_material.config import PipelineConfig, dump_config  # noqa: E402
from roof_material.logging_utils import configure_logging  # noqa: E402
from roof_material.validation import validate_pipeline_inputs  # noqa: E402

SOURCE_GPKG = EXAMPLE_DIR / "lomas_centinela_footprints.gpkg"
BUILDINGS_PATH = EXAMPLE_DIR / "lomas_centinela_footprints_intid.gpkg"
OUTPUT_DIR = EXAMPLE_DIR / "output"

NUMBER_OF_CLUSTERS: int | None = 4
CANDIDATE_CLUSTER_COUNTS = [3, 4, 5]


def prepare_buildings() -> Path:
    """rasterize_building_mask requires an integer building_id_field; this
    project's own ids are strings like "lomas_centinela_0" (see
    masks.py's `int(building_id)` call). Mirrors the San Jose example's
    own id-renumbering fix: sequential integer id, original kept as
    source_id."""
    buildings = gpd.read_file(SOURCE_GPKG)
    buildings["source_id"] = buildings["id"]
    buildings["id"] = range(1, len(buildings) + 1)
    buildings.to_file(BUILDINGS_PATH, driver="GPKG")
    return BUILDINGS_PATH


def build_config() -> PipelineConfig:
    config = PipelineConfig(
        sentinel_path=None,
        orthophoto_path=None,
        buildings_path=str(BUILDINGS_PATH),
        reference_buildings_path=None,
        manual_cluster_mapping_path=str(EXAMPLE_DIR / "manual_cluster_mapping.yaml"),
        output_directory=str(OUTPUT_DIR),
        building_id_field="id",
        reference_label_field="roof_material",
        input_crs="EPSG:4326",
        processing_crs="EPSG:32613",  # UTM 13N, matches this AOI (Zapopan, Jalisco)
        output_crs="EPSG:4326",
        orthophoto_source="google_satellite",
        overwrite=False,
    )
    return config.model_copy(update={
        "classification": config.classification.model_copy(update={
            "final_cluster_count": NUMBER_OF_CLUSTERS,
            "diagnostic_cluster_counts": CANDIDATE_CLUSTER_COUNTS,
        })
    })


def main() -> int:
    prepare_buildings()
    config = build_config()
    dump_config(config, OUTPUT_DIR / "config.yaml")

    configure_logging(config.output_directory)
    report = validate_pipeline_inputs(config)
    if not report.is_valid:
        print("validation failed:", report.errors)
        return 1

    cli.run_run_all(config)
    print(f"done -- see {OUTPUT_DIR / 'buildings_roof_material.gpkg'}")
    print(f"open {OUTPUT_DIR / 'cluster_assignment_map.html'} in a browser to review clusters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
