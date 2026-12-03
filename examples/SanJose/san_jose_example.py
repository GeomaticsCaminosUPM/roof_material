"""End-to-end example: roof material classification for a San Jose (CR) AOI.

Runs the full pipeline over the *entire* ~93k-building San Jose Esquivel
dataset -- the AOI is that dataset's own bounding box (its buildings'
convex hull sits inside it; the building mask still only rasterizes the
real footprints, so a rectangular bounding box vs. the exact convex hull
polygon makes no difference to what gets classified, only to how much
extra sky/ground the downloaded imagery covers around the edges).

sentinel_path and orthophoto_path are left unset so the pipeline
auto-downloads the minimal Sentinel-2 window (Planetary Computer) and
Google Satellite basemap tiles for that AOI; the real roof_material column
doubles as the reference layer to demonstrate mechanism A (reference-based
cluster mapping) end to end. This is a ~14.5 km x 7.6 km AOI, so the
basemap download automatically falls back from "highest resolution
available" to a coarser zoom level that keeps the tile count tractable
(see ``clamp_zoom_to_tile_budget`` in the package) -- expect this run to
take substantially longer than a small single-block AOI would.

Requires network access for the Sentinel-2 / basemap download step.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import geopandas as gpd

EXAMPLE_DIR = Path(__file__).resolve().parent
SRC_DIR = EXAMPLE_DIR.parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from roof_material import cli  # noqa: E402
from roof_material.config import PipelineConfig, dump_config  # noqa: E402
from roof_material.logging_utils import configure_logging  # noqa: E402
from roof_material.outputs import build_cluster_assignment_map  # noqa: E402
from roof_material.validation import validate_pipeline_inputs  # noqa: E402

SOURCE_GPKG = EXAMPLE_DIR.parents[1] / "examples" / "data" / "SanJose" / "san_jose_esquivel.gpkg"
OUTPUT_DIR = EXAMPLE_DIR / "output"

# Number of K-means clusters to fit. Set to None to auto-select the count
# (from CANDIDATE_CLUSTER_COUNTS below) with the best silhouette score
# instead of a fixed value.
NUMBER_OF_CLUSTERS: int | None = 4
CANDIDATE_CLUSTER_COUNTS = [3, 4, 5]

# Suggested cluster -> class names shown as initial values on the interactive
# map's free-text inputs; the user can still overwrite each one by hand, or
# leave this list empty ([]) to start every cluster blank.
CANDIDATE_CLASS_NAMES: list[str] = ["metallic", "bright_concrete", "dark_shadow", "asphalt"]


def _warn_on_class_count_mismatch() -> None:
    """Warn when CANDIDATE_CLASS_NAMES doesn't match NUMBER_OF_CLUSTERS.

    A mismatch is not an error -- the interactive map's inputs are free text
    regardless -- but it usually means the two lists were edited separately
    and one of them was forgotten.
    """
    if not CANDIDATE_CLASS_NAMES or NUMBER_OF_CLUSTERS is None:
        return
    if len(CANDIDATE_CLASS_NAMES) != NUMBER_OF_CLUSTERS:
        warnings.warn(
            f"CANDIDATE_CLASS_NAMES has {len(CANDIDATE_CLASS_NAMES)} name(s) but "
            f"NUMBER_OF_CLUSTERS is {NUMBER_OF_CLUSTERS}; the map still lets you "
            "type any name per cluster, but check this mismatch is intentional.",
            stacklevel=2,
        )


def prepare_full_buildings() -> Path:
    """Write a working copy of the full San Jose buildings dataset.

    The source layer has 93,044 building polygons in EPSG:5367 (CR05/CRTM05)
    and a handful of duplicated ``id`` values (a data quality issue in the
    upstream dataset); ``building_id_field`` must be unique for the
    pipeline, so this renumbers ids in the working copy while keeping the
    original id in ``source_id`` for traceability. No spatial clipping is
    applied -- every building in the dataset is processed.

    Returns:
        Path to the working buildings GeoPackage.
    """
    buildings = gpd.read_file(SOURCE_GPKG)
    buildings = buildings[buildings.geometry.notna() & ~buildings.geometry.is_empty]
    buildings = buildings.reset_index(drop=True)
    buildings["source_id"] = buildings["id"]
    buildings["id"] = range(1, len(buildings) + 1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT_DIR / "buildings_full.gpkg"
    buildings.to_file(destination, driver="GPKG")
    bounds = buildings.total_bounds
    print(
        f"prepared {len(buildings)} buildings to {destination} "
        f"(AOI {bounds[2] - bounds[0]:.0f} m x {bounds[3] - bounds[1]:.0f} m)"
    )
    return destination


def build_config(buildings_path: Path) -> PipelineConfig:
    """Build the pipeline configuration for this example.

    ``sentinel_path`` and ``orthophoto_path`` are left ``None`` so the
    pipeline downloads the minimal imagery window for the AOI.
    ``reference_buildings_path`` and ``manual_cluster_mapping_path`` are
    both left unset deliberately: no cluster<->material assignment happens
    automatically, even though the source dataset happens to carry a real
    ``roof_material`` column that could technically drive mechanism A. The
    first run therefore leaves every building's ``roof_material`` as its
    ``cluster_N`` placeholder (``classification_status = mapping_required``)
    -- the user assigns real class names themselves via the interactive
    map's per-cluster inputs, per this project's design intent that K-means
    clusters never get a semantic label without an explicit human decision.

    Args:
        buildings_path: Path to the working buildings GeoPackage.

    Returns:
        A validated :class:`PipelineConfig`.
    """
    config = PipelineConfig(
        sentinel_path=None,
        orthophoto_path=None,
        buildings_path=str(buildings_path),
        reference_buildings_path=None,
        manual_cluster_mapping_path=None,
        output_directory=str(OUTPUT_DIR),
        building_id_field="id",
        reference_label_field="roof_material",
        input_crs="EPSG:5367",
        processing_crs="EPSG:32616",
        output_crs="EPSG:4326",
        orthophoto_source="google_satellite",
        overwrite=False,  # reuse a previously downloaded Sentinel-2/basemap if present
    )
    return config.model_copy(update={
        "classification": config.classification.model_copy(update={
            "final_cluster_count": NUMBER_OF_CLUSTERS,
            "diagnostic_cluster_counts": CANDIDATE_CLUSTER_COUNTS,
        })
    })


def main() -> int:
    """Run the San Jose example end to end."""
    _warn_on_class_count_mismatch()
    buildings_path = prepare_full_buildings()
    config = build_config(buildings_path)
    dump_config(config, OUTPUT_DIR / "config.yaml")

    configure_logging(config.output_directory)
    report = validate_pipeline_inputs(config)
    if not report.is_valid:
        print("validation failed:", report.errors)
        return 1

    cli.run_run_all(config)

    # Rebuild the interactive map with this example's own candidate class
    # names (CANDIDATE_CLASS_NAMES may be empty, unlike the CLI's default of
    # the four fixed roof_material_classes) as initial per-cluster values.
    gpkg_path = OUTPUT_DIR / "buildings_roof_material.gpkg"
    vector = gpd.read_file(gpkg_path)
    col = "roof_material" if vector["roof_material"].notna().any() else "roof_majority_cluster"

    from roof_material.raster_io import read_stack  # noqa: E402
    from roof_material.outputs import write_cluster_overlay  # noqa: E402

    cluster_raster, cluster_transform, cluster_crs, _ = read_stack(OUTPUT_DIR / "kmeans_clusters_4.tif")
    overlay_path, overlay_bounds = write_cluster_overlay(
        cluster_raster[0], cluster_transform, cluster_crs, OUTPUT_DIR / "cluster_overlay.png"
    )

    build_cluster_assignment_map(
        vector, col, OUTPUT_DIR / "cluster_assignment_map.html",
        class_names=tuple(CANDIDATE_CLASS_NAMES),
        source_gpkg_name=gpkg_path.name,
        cluster_overlay_path=overlay_path, cluster_overlay_bounds=overlay_bounds,
    )

    print(f"done -- see {gpkg_path}")
    print(f"open {OUTPUT_DIR / 'cluster_assignment_map.html'} in a browser to review clusters")
    print(
        "after exporting a mapping from the map, apply it with:\n"
        f"  python -m roof_material.cli apply-export --config {OUTPUT_DIR / 'config.yaml'} "
        "--geojson <path/to/downloaded/buildings_roof_material.geojson>"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
