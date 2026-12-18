"""Command line interface for the roof material pipeline.

Subcommands: validate, preprocess, fuse, cluster, map-clusters,
assign-buildings, run-all, apply-export.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.warp import transform_bounds

from .downloader import (
    clamp_zoom_to_tile_budget,
    download_basemap,
    download_sentinel,
    resolve_basemap_zoom,
)
from .unsupervised_classification.alignment import check_alignment, resample_stack_to_grid
from .unsupervised_classification.cluster_mapping import (
    majority_cluster_per_building,
    remap_clusters_to_classes,
    resolve_cluster_mapping,
)
from .unsupervised_classification.clustering import (
    extract_training_pixels,
    fit_kmeans,
    predict_full_extent,
    save_clustering_artifacts,
)
from .config import PipelineConfig, load_config
from .footprints import aoi_geometry_4326, ensure_buildings_path
from .unsupervised_classification.gram_schmidt import gram_schmidt_spectral_sharpening
from .logging_utils import configure_logging, get_logger, log_step
from .unsupervised_classification.masks import combine_with_validity, rasterize_building_mask
from .unsupervised_classification.orthophoto.preprocess import preprocess_orthophoto
from .unsupervised_classification.orthophoto.rgb_reader import panchromatic_from_rgb, read_rgb
from .outputs import (
    apply_exported_buildings,
    build_cluster_assignment_map,
    build_processing_metadata,
    build_quality_report_markdown,
    render_markdown_to_pdf,
    write_cluster_overlay,
    write_processing_metadata,
    utcnow,
)
from .unsupervised_classification.quality import (
    build_fusion_quality_report,
    center_crop,
    plot_cluster_histogram,
    plot_cluster_map,
    plot_rgb_composite,
    plot_spectral_centroids,
)
from .raster_io import read_stack, write_geotiff
from .unsupervised_classification.sentinel.preprocess import preprocess_sentinel
from .unsupervised_classification.sentinel.resample import grid_from_bounds
from .validation import validate_pipeline_inputs
from .unsupervised_classification.zonal_assignment import (
    build_output_vector,
    compute_building_statistics,
    write_outputs,
)

LOGGER = get_logger(__name__)

FUSED_RASTER_NAME = "fused_bands.tif"
CLUSTER_RASTER_NAME = "kmeans_clusters_4.tif"
CLUSTER_RASTER_FULL_EXTENT_NAME = "kmeans_clusters_4_full_extent.tif"
CLASS_RASTER_NAME = "roof_material_classes.tif"
CLASS_RASTER_FULL_EXTENT_NAME = "roof_material_classes_full_extent.tif"
BUILDING_MASK_NAME = "building_mask.tif"
BUILDING_ID_RASTER_NAME = "building_id_raster.tif"


def _load_buildings(config: PipelineConfig) -> gpd.GeoDataFrame:
    """Load and reproject the buildings layer to the processing CRS."""
    buildings = gpd.read_file(ensure_buildings_path(config))
    if buildings.crs is None:
        buildings = buildings.set_crs(config.input_crs)
    return buildings.to_crs(config.processing_crs)


def _aoi_bounds_processing_crs(config: PipelineConfig, buildings: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    """Compute the AOI working bounds in the processing CRS."""
    aoi_4326 = aoi_geometry_4326(config)
    if aoi_4326 is not None:
        aoi = gpd.GeoSeries([aoi_4326], crs=4326).to_crs(config.processing_crs)
        return tuple(aoi.total_bounds)
    return tuple(buildings.total_bounds)


def _cached_download_path(path: Path, overwrite: bool, kind: str) -> Path | None:
    """Return ``path`` if it already exists and should be reused, else None.

    Args:
        path: Destination the downloader would write to.
        overwrite: When True, always re-download even if the file exists.
        kind: Human-readable label used in the log message.

    Returns:
        The existing path to reuse, or None when a fresh download is needed.
    """
    if path.exists() and not overwrite:
        LOGGER.info("reusing existing %s at %s (overwrite=False)", kind, path)
        return path
    return None


def _ensure_sentinel_path(config: PipelineConfig, buildings: gpd.GeoDataFrame) -> Path:
    """Return the Sentinel-2 source path, downloading it if unset."""
    if config.sentinel_path:
        return Path(config.sentinel_path)
    destination = Path(config.output_directory) / "downloaded_sentinel.tif"
    cached = _cached_download_path(destination, config.overwrite, "downloaded Sentinel-2 imagery")
    if cached is not None:
        return cached
    bounds_4326 = transform_bounds(config.processing_crs, "EPSG:4326", *buildings.total_bounds)
    with log_step(LOGGER, "download Sentinel-2 imagery"):
        path = download_sentinel(
            bbox_wgs84=bounds_4326,
            start_date=config.sentinel_search.start_date,
            end_date=config.sentinel_search.end_date,
            max_cloud_cover=config.sentinel_search.max_cloud_cover,
            bands=config.sentinel_bands,
            output_dir=config.output_directory,
        )
    return path


def _ensure_orthophoto_path(config: PipelineConfig, buildings: gpd.GeoDataFrame) -> Path:
    """Return the orthophoto source path, downloading it if unset."""
    if config.orthophoto_path:
        return Path(config.orthophoto_path)
    destination = Path(config.output_directory) / "downloaded_basemap.tif"
    cached = _cached_download_path(destination, config.overwrite, "downloaded basemap imagery")
    if cached is not None:
        return cached
    bounds_4326 = transform_bounds(config.processing_crs, "EPSG:4326", *buildings.total_bounds)
    zoom = resolve_basemap_zoom(config.orthophoto_source, config.orthophoto_zoom_level)
    clamped_zoom = clamp_zoom_to_tile_budget(bounds_4326, zoom)
    if clamped_zoom != zoom:
        LOGGER.warning(
            "AOI too large for zoom %d (would need too many tiles); "
            "using zoom %d instead to keep the download tractable",
            zoom, clamped_zoom,
        )
    zoom = clamped_zoom
    with log_step(LOGGER, "download basemap imagery"):
        path = download_basemap(
            bbox_wgs84=bounds_4326,
            source=config.orthophoto_source,
            zoom=zoom,
            output_path=destination,
        )
    return path


def run_preprocess(config: PipelineConfig) -> None:
    """Run Sentinel-2 and orthophoto preprocessing."""
    buildings = _load_buildings(config)
    aoi_bounds = _aoi_bounds_processing_crs(config, buildings)
    sentinel_path = _ensure_sentinel_path(config, buildings)
    orthophoto_path = _ensure_orthophoto_path(config, buildings)

    with log_step(LOGGER, "preprocess Sentinel-2"):
        preprocess_sentinel(config, sentinel_path, aoi_bounds, config.output_directory)
    with log_step(LOGGER, "preprocess orthophoto"):
        preprocess_orthophoto(config, orthophoto_path, aoi_bounds, config.output_directory)


def run_fuse(config: PipelineConfig) -> None:
    """Run alignment checks and Gram-Schmidt fusion."""
    output_dir = Path(config.output_directory)
    sentinel_array, sentinel_transform, sentinel_crs, sentinel_nodata = read_stack(
        output_dir / "sentinel_preprocessed_10m.tif"
    )
    ortho_array, ortho_transform, ortho_crs, ortho_nodata = read_stack(
        output_dir / "orthophoto_preprocessed_4m.tif"
    )
    from .unsupervised_classification.sentinel.resample import TargetGrid

    sentinel_grid = TargetGrid(crs=sentinel_crs, transform=sentinel_transform,
                                width=sentinel_array.shape[2], height=sentinel_array.shape[1])
    ortho_grid = TargetGrid(crs=ortho_crs, transform=ortho_transform,
                             width=ortho_array.shape[2], height=ortho_array.shape[1])

    with log_step(LOGGER, "check grid alignment"):
        report = check_alignment(sentinel_grid, ortho_grid)
        for message in report.messages:
            LOGGER.warning(message)

    with log_step(LOGGER, "resample Sentinel-2 to orthophoto grid"):
        resampled = resample_stack_to_grid(sentinel_array, sentinel_grid, ortho_grid)

    rgb = ortho_array[:3]
    pan_band = panchromatic_from_rgb(rgb, config.fusion.pan_band)
    valid = np.all(np.isfinite(resampled), axis=0) & np.isfinite(pan_band)

    with log_step(LOGGER, "Gram-Schmidt fusion"):
        result = gram_schmidt_spectral_sharpening(resampled, pan_band, valid)

    from .raster_io import read_band_names

    band_names = read_band_names(output_dir / "sentinel_preprocessed_10m.tif")
    write_geotiff(
        output_dir / FUSED_RASTER_NAME, result.fused, ortho_transform, ortho_crs,
        nodata=float("nan"), band_names=band_names,
    )

    with log_step(LOGGER, "fusion quality report"):
        report_df = build_fusion_quality_report(
            sentinel_array, result.fused, ortho_grid, sentinel_grid,
            result.valid_mask, band_names, output_dir,
        )
        LOGGER.info("fusion quality summary:\n%s", report_df.to_string())


def _classification_config(config: PipelineConfig):
    """Classification settings with the cluster count taken from ``n_classes``."""
    return config.classification.model_copy(update={"final_cluster_count": config.n_classes})


def run_cluster(config: PipelineConfig) -> None:
    """Run building-mask rasterization and unsupervised K-means clustering."""
    output_dir = Path(config.output_directory)
    fused, fused_transform, fused_crs, _ = read_stack(output_dir / FUSED_RASTER_NAME)
    valid = np.all(np.isfinite(fused), axis=0)

    from .unsupervised_classification.sentinel.resample import TargetGrid

    grid = TargetGrid(crs=fused_crs, transform=fused_transform,
                       width=fused.shape[2], height=fused.shape[1])
    buildings = _load_buildings(config)

    with log_step(LOGGER, "rasterize building mask"):
        masks = rasterize_building_mask(
            buildings, grid, config.building_id_field,
            config.building_mask.interior_buffer_m, config.building_mask.all_touched,
        )
        classification_mask = combine_with_validity(masks.classification_mask, valid)
        write_geotiff(output_dir / BUILDING_MASK_NAME, classification_mask.astype("uint8"),
                      grid.transform, grid.crs, nodata=0)
        write_geotiff(output_dir / BUILDING_ID_RASTER_NAME, masks.id_raster.astype("int32"),
                      grid.transform, grid.crs, nodata=-1)

    from .raster_io import read_band_names

    band_names = read_band_names(output_dir / FUSED_RASTER_NAME)
    if config.export_index_rasters:
        from .unsupervised_classification.spectra import spectral_index_rasters

        with log_step(LOGGER, "spectral index rasters over the whole AOI"):
            for name, arr in spectral_index_rasters(fused, band_names, columns=config.columns).items():
                write_geotiff(output_dir / f"{name}.tif", np.where(valid, arr, np.nan).astype("float32"),
                              grid.transform, grid.crs, nodata=float("nan"))

    if config.n_classes is None:
        LOGGER.info("n_classes not set: skipping the unsupervised classification")
        return

    with log_step(LOGGER, f"fit K-means ({config.n_classes} clusters)"):
        result = fit_kmeans(fused, classification_mask, band_names, _classification_config(config))
        save_clustering_artifacts(result, output_dir)
        write_geotiff(output_dir / CLUSTER_RASTER_NAME, result.cluster_raster,
                      grid.transform, grid.crs, nodata=-1)

    if config.export_full_extent_cluster_raster:
        with log_step(LOGGER, "predict full-extent cluster raster (visualization only)"):
            full_extent_raster = predict_full_extent(fused, valid, result)
            write_geotiff(output_dir / CLUSTER_RASTER_FULL_EXTENT_NAME, full_extent_raster,
                          grid.transform, grid.crs, nodata=-1)


def run_map_clusters(config: PipelineConfig, interactive: bool = False) -> None:
    """Resolve the cluster<->material correspondence.

    With ``interactive`` and no reference/manual mapping, asks the user in the terminal.
    """
    output_dir = Path(config.output_directory)
    if config.n_classes is None:
        return
    if interactive and not (config.manual_cluster_mapping_path or config.reference_buildings_path):
        from .assign import MAPPING_FILE, assign_clusters

        if assign_clusters(config, interactive=True) is not None:
            config = config.model_copy(update={"manual_cluster_mapping_path": str(output_dir / MAPPING_FILE)})
    cluster_raster, cluster_transform, cluster_crs, _ = read_stack(output_dir / CLUSTER_RASTER_NAME)
    cluster_raster = cluster_raster[0].astype(int)
    id_raster, _, _, _ = read_stack(output_dir / BUILDING_ID_RASTER_NAME)
    id_raster = id_raster[0].astype(int)

    n_clusters = len(pd.read_csv(output_dir / "cluster_centroids.csv", index_col=0))
    with log_step(LOGGER, "resolve cluster mapping"):
        mapping_result = resolve_cluster_mapping(
            config.reference_buildings_path, config.manual_cluster_mapping_path,
            id_raster, cluster_raster, n_clusters,
            config.building_id_field, config.reference_label_field, output_dir,
        )

    if mapping_result.mapping:
        class_raster = remap_clusters_to_classes(cluster_raster, mapping_result.mapping)
        write_geotiff(output_dir / CLASS_RASTER_NAME, class_raster,
                      cluster_transform, cluster_crs, nodata=-1)

        full_extent_path = output_dir / CLUSTER_RASTER_FULL_EXTENT_NAME
        if config.export_full_extent_cluster_raster and full_extent_path.exists():
            full_extent_cluster_raster, full_extent_transform, full_extent_crs, _ = read_stack(full_extent_path)
            full_extent_class_raster = remap_clusters_to_classes(
                full_extent_cluster_raster[0].astype(int), mapping_result.mapping
            )
            write_geotiff(output_dir / CLASS_RASTER_FULL_EXTENT_NAME, full_extent_class_raster,
                          full_extent_transform, full_extent_crs, nodata=-1)
    LOGGER.info("cluster mapping status: %s", mapping_result.source)


def run_assign_buildings(config: PipelineConfig) -> gpd.GeoDataFrame:
    """Compute per-building majority statistics and write final outputs."""
    output_dir = Path(config.output_directory)
    id_raster, _, _, _ = read_stack(output_dir / BUILDING_ID_RASTER_NAME)
    id_raster = id_raster[0].astype(int)
    fused, _, _, _ = read_stack(output_dir / FUSED_RASTER_NAME)

    buildings = _load_buildings(config)
    building_ids = buildings[config.building_id_field].astype(int).tolist()

    if config.n_classes is None:
        statistics = pd.DataFrame({"building_id": sorted(set(building_ids))})
    else:
        cluster_raster, _, _, _ = read_stack(output_dir / CLUSTER_RASTER_NAME)
        cluster_raster = cluster_raster[0].astype(int)
        centroids = pd.read_csv(output_dir / "cluster_centroids.csv", index_col=0)

        mapping = {}
        mapping_path = output_dir / "cluster_mapping.yaml"
        if mapping_path.exists():
            from .unsupervised_classification.cluster_mapping import load_manual_mapping

            mapping = load_manual_mapping(mapping_path, len(centroids))

        with log_step(LOGGER, "compute per-building statistics"):
            statistics = compute_building_statistics(
                id_raster, cluster_raster, fused, centroids, mapping, building_ids, config,
            )

    with log_step(LOGGER, "compute the roof material index"):
        from .unsupervised_classification.spectra import compute_roof_spectra

        from .raster_io import read_band_names

        spectra = compute_roof_spectra(id_raster, fused, building_ids, read_band_names(output_dir / FUSED_RASTER_NAME),
                                       columns=config.columns)
        statistics = statistics.merge(spectra, on="building_id", how="left")

    with log_step(LOGGER, "write final vector layer"):
        buildings_with_ids = buildings.copy()
        buildings_with_ids[config.building_id_field] = buildings_with_ids[config.building_id_field].astype(int)
        vector = build_output_vector(buildings_with_ids, statistics, config.building_id_field, config.output_crs)
        write_outputs(vector, statistics, output_dir)
    return vector


def _run_quality_report(config: PipelineConfig) -> None:
    """Build the HTML quality report with QC visualisations."""
    output_dir = Path(config.output_directory)
    figures: dict[str, str] = {}
    tables: dict[str, pd.DataFrame] = {}

    ortho_array, _, _, _ = read_stack(output_dir / "orthophoto_preprocessed_4m.tif")
    ortho_rgb = ortho_array[:3]

    fused, _, _, _ = read_stack(output_dir / FUSED_RASTER_NAME)
    fused_rgb = fused[[2, 1, 0]] if fused.shape[0] >= 3 else None

    cluster_raster, _, _, _ = read_stack(output_dir / CLUSTER_RASTER_NAME)
    cluster_band = cluster_raster[0]
    cluster_detail = center_crop(cluster_raster)[0]

    full_row = [("Orthophoto RGB", plot_rgb_composite(ortho_rgb, "Orthophoto (full extent)"))]
    detail_row = [
        ("Orthophoto RGB (detail)", plot_rgb_composite(center_crop(ortho_rgb), "Orthophoto (detail crop)"))
    ]
    if fused_rgb is not None:
        full_row.append(("Fused RGB (bands 3,2,1)", plot_rgb_composite(fused_rgb, "Fused (full extent)")))
        detail_row.append((
            "Fused RGB (bands 3,2,1) (detail)",
            plot_rgb_composite(center_crop(fused_rgb), "Fused (detail crop)"),
        ))
    full_row.append(("Cluster map", plot_cluster_map(cluster_band, "Cluster map (full extent)")))
    detail_row.append(("Cluster map (detail)", plot_cluster_map(cluster_detail, "Cluster map (detail crop)")))
    grid_figures = [full_row, detail_row]

    diagnostics_row = [("Pixels per cluster", plot_cluster_histogram(cluster_band))]

    # Same numbers behind the two diagnostics plots above, as plain JSON --
    # for re-plotting with a different style later without re-running the
    # pipeline (the PNGs/JPGs only ever have this project's own look).
    valid_values = cluster_band[cluster_band >= 0].astype(np.int64)
    pixel_counts = np.bincount(valid_values) if valid_values.size else np.array([], dtype=np.int64)
    (output_dir / "pixels_per_cluster.json").write_text(
        json.dumps({int(cluster_id): int(count) for cluster_id, count in enumerate(pixel_counts)}, indent=2)
    )

    centroids_path = output_dir / "cluster_centroids.csv"
    if centroids_path.exists():
        centroids = pd.read_csv(centroids_path, index_col=0)
        diagnostics_row.append(("Cluster spectral centroids", plot_spectral_centroids(centroids)))
        tables["Cluster centroids"] = centroids
        (output_dir / "cluster_spectral_centroids.json").write_text(
            json.dumps(
                {
                    "bands": centroids.columns.tolist(),
                    "clusters": {
                        str(cluster_id): row.tolist() for cluster_id, row in centroids.iterrows()
                    },
                },
                indent=2,
            )
        )

    quality_path = output_dir / "fusion_quality_report.csv"
    if quality_path.exists():
        tables["Fusion quality metrics"] = pd.read_csv(quality_path)

    md_path = build_quality_report_markdown(
        figures, tables, output_dir / "quality_report.md",
        grid_figures=grid_figures, extra_grid_sections=[[diagnostics_row]],
    )
    render_markdown_to_pdf(md_path, output_dir / "quality_report.pdf")


def _run_interactive_map(config: PipelineConfig, vector: gpd.GeoDataFrame) -> None:
    """Build the interactive cluster-assignment review map."""
    output_dir = Path(config.output_directory)
    col = "rs_roof" if vector["rs_roof"].notna().any() else "rs_roofMajorityCluster"

    cluster_raster, cluster_transform, cluster_crs, _ = read_stack(output_dir / CLUSTER_RASTER_NAME)
    overlay_path, overlay_bounds = write_cluster_overlay(
        cluster_raster[0], cluster_transform, cluster_crs, output_dir / "cluster_overlay.png"
    )

    build_cluster_assignment_map(
        vector, col, output_dir / "cluster_assignment_map.html",
        cluster_overlay_path=overlay_path, cluster_overlay_bounds=overlay_bounds,
    )


def _run_metadata(config: PipelineConfig, started_at) -> None:
    """Write processing_metadata.json."""
    output_dir = Path(config.output_directory)
    mapping = {}
    mapping_path = output_dir / "cluster_mapping.yaml"
    if mapping_path.exists():
        from .unsupervised_classification.cluster_mapping import load_manual_mapping

        n_clusters = len(pd.read_csv(output_dir / "cluster_centroids.csv", index_col=0))
        mapping = {
            str(k): v for k, v in load_manual_mapping(mapping_path, n_clusters).items()
        }
    metadata = build_processing_metadata(
        input_crs=config.input_crs, processing_crs=config.processing_crs,
        output_crs=config.output_crs,
        native_resolutions={"sentinel_m": config.sentinel_target_resolution_m,
                             "orthophoto_m": config.orthophoto_target_resolution_m},
        processing_resolutions={"sentinel_m": config.sentinel_target_resolution_m,
                                 "fused_m": config.fusion.output_resolution_m},
        resampling_method="bilinear",
        fusion_method=config.fusion.method,
        orthophoto_band_used=config.fusion.pan_band,
        included_bands=config.sentinel_bands,
        excluded_bands=config.excluded_sentinel_bands,
        kmeans_params=_classification_config(config).model_dump(),
        cluster_material_mapping=mapping,
        started_at=started_at, finished_at=utcnow(),
    )
    write_processing_metadata(metadata, output_dir / "processing_metadata.json")


def run_run_all(config: PipelineConfig, interactive: bool = False) -> None:
    """Run the full pipeline end to end and generate every final artifact."""
    started_at = utcnow()
    run_preprocess(config)
    run_fuse(config)
    run_cluster(config)
    run_map_clusters(config, interactive)
    vector = run_assign_buildings(config)
    if config.n_classes is not None:
        with log_step(LOGGER, "quality report"):
            _run_quality_report(config)
        with log_step(LOGGER, "interactive map"):
            _run_interactive_map(config, vector)
    with log_step(LOGGER, "processing metadata"):
        _run_metadata(config, started_at)


def _load_config_with_overwrite(args: argparse.Namespace) -> PipelineConfig:
    """Load the config and apply the --overwrite CLI flag."""
    config = load_config(args.config)
    if args.overwrite:
        config = config.model_copy(update={"overwrite": True})
    return config


def _cmd_validate(args: argparse.Namespace) -> int:
    config = _load_config_with_overwrite(args)
    configure_logging(config.output_directory)
    with log_step(LOGGER, "validate inputs"):
        report = validate_pipeline_inputs(config)
    return 0 if report.is_valid else 1


def _cmd_preprocess(args: argparse.Namespace) -> int:
    config = _load_config_with_overwrite(args)
    configure_logging(config.output_directory)
    run_preprocess(config)
    return 0


def _cmd_fuse(args: argparse.Namespace) -> int:
    config = _load_config_with_overwrite(args)
    configure_logging(config.output_directory)
    run_fuse(config)
    return 0


def _cmd_cluster(args: argparse.Namespace) -> int:
    config = _load_config_with_overwrite(args)
    configure_logging(config.output_directory)
    run_cluster(config)
    return 0


def _cmd_map_clusters(args: argparse.Namespace) -> int:
    config = _load_config_with_overwrite(args)
    configure_logging(config.output_directory)
    run_map_clusters(config, getattr(args, "interactive", False))
    return 0


def _cmd_assign_buildings(args: argparse.Namespace) -> int:
    config = _load_config_with_overwrite(args)
    configure_logging(config.output_directory)
    run_assign_buildings(config)
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    config = _load_config_with_overwrite(args)
    configure_logging(config.output_directory)
    with log_step(LOGGER, "validate inputs"):
        report = validate_pipeline_inputs(config)
    if not report.is_valid:
        LOGGER.error("validation failed, aborting run-all: %s", report.errors)
        return 1
    try:
        run_run_all(config, getattr(args, "interactive", False))
    except Exception:  # noqa: BLE001
        LOGGER.exception("run-all failed")
        return 1
    return 0


def _cmd_apply_export(args: argparse.Namespace) -> int:
    config = _load_config_with_overwrite(args)
    output_dir = Path(config.output_directory)
    apply_exported_buildings(args.geojson, output_dir / "buildings_roof_material.gpkg")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top level argument parser with every subcommand."""
    parser = argparse.ArgumentParser(prog="roof_material.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    commands = {
        "validate": _cmd_validate,
        "preprocess": _cmd_preprocess,
        "fuse": _cmd_fuse,
        "cluster": _cmd_cluster,
        "map-clusters": _cmd_map_clusters,
        "assign-buildings": _cmd_assign_buildings,
        "run-all": _cmd_run_all,
    }
    for name, handler in commands.items():
        sub = subparsers.add_parser(name)
        sub.add_argument("--config", required=True, help="Path to the YAML configuration file")
        sub.add_argument("--overwrite", action="store_true", help="Force overwrite of existing outputs")
        if name in ("map-clusters", "run-all"):
            sub.add_argument("--interactive", action="store_true",
                             help="Ask in the terminal which material each cluster is")
        sub.set_defaults(func=handler)

    apply_export = subparsers.add_parser(
        "apply-export",
        help="Overwrite buildings_roof_material.gpkg with the map's exported GeoJSON",
    )
    apply_export.add_argument("--config", required=True, help="Path to the YAML configuration file")
    apply_export.add_argument("--overwrite", action="store_true", help="Unused, kept for CLI consistency")
    apply_export.add_argument(
        "--geojson", required=True,
        help="Path to the GeoJSON downloaded from the interactive map's Export buildings button",
    )
    apply_export.set_defaults(func=_cmd_apply_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional argument list (defaults to sys.argv[1:]).

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception:  # noqa: BLE001
        get_logger(__name__).exception("command failed: %s", args.command)
        return 1


if __name__ == "__main__":
    sys.exit(main())
