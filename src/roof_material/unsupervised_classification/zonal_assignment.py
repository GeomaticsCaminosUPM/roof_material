"""Per-building majority assignment of roof material class."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from ..config import ROOF_MATERIAL_CLASSES, PipelineConfig
from ..logging_utils import get_logger

LOGGER = get_logger(__name__)

STATUS_CLASSIFIED = "classified"
STATUS_MAPPING_REQUIRED = "mapping_required"
STATUS_INSUFFICIENT_DATA = "insufficient_data"
STATUS_LOW_DOMINANCE = "low_dominance"


def _group_pixel_positions_by_building(id_raster: np.ndarray) -> dict[int, np.ndarray]:
    """Precompute each building's flat pixel positions in one pass.

    ``compute_building_statistics`` used to rescan the *entire* raster with
    ``id_raster == building_id`` once per building -- O(n_buildings x
    raster_size), which took over 20 minutes on a ~93,000-building AOI.
    Sorting the (already small) set of in-footprint pixels by building id
    once and slicing it per group is O(n_footprint_pixels log
    n_footprint_pixels) total, regardless of building count.

    Args:
        id_raster: Building id raster (-1 outside every footprint).

    Returns:
        Mapping building_id -> array of flat indices into the raster.
    """
    flat_ids = id_raster.reshape(-1)
    in_footprint = np.nonzero(flat_ids >= 0)[0]
    order = np.argsort(flat_ids[in_footprint], kind="stable")
    sorted_positions = in_footprint[order]
    sorted_ids = flat_ids[sorted_positions]

    unique_ids, start_indices, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
    return {
        int(building_id): sorted_positions[start:start + count]
        for building_id, start, count in zip(unique_ids, start_indices, counts)
    }


def _cluster_distances(
    pixel_values: np.ndarray, centroids: np.ndarray
) -> np.ndarray:
    """Compute Euclidean distance of each pixel to every cluster centroid.

    Args:
        pixel_values: Array shaped (n_pixels, n_bands).
        centroids: Array shaped (n_clusters, n_bands).

    Returns:
        Array shaped (n_pixels, n_clusters).
    """
    diff = pixel_values[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    return np.sqrt(np.sum(diff**2, axis=2))


def compute_building_statistics(
    id_raster: np.ndarray,
    cluster_raster: np.ndarray,
    fused: np.ndarray,
    centroids: pd.DataFrame,
    mapping: dict[int, str],
    building_ids: list[int],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Compute the per-building majority statistics table.

    Args:
        id_raster: Building id raster (-1 outside footprints).
        cluster_raster: Cluster id raster (-1 = unclassified pixel).
        fused: Fused bands array shaped (n_bands, rows, cols), used to compute
            cluster-distance diagnostics.
        centroids: Cluster centroids, indexed by cluster id.
        mapping: Cluster id -> class name (may be empty when unmapped).
        building_ids: All building ids expected in the output (including ones
            with no valid classified pixel).
        config: Pipeline configuration (thresholds).

    Returns:
        DataFrame with one row per building id.
    """
    n_clusters = centroids.shape[0]
    centroid_matrix = centroids.to_numpy()
    flat_cluster = cluster_raster.reshape(-1)
    flat_fused = fused.reshape(fused.shape[0], -1)
    positions_by_building = _group_pixel_positions_by_building(id_raster)

    rows = []
    for building_id in building_ids:
        positions = positions_by_building.get(building_id, np.empty(0, dtype=np.int64))
        total_pixel_count = positions.shape[0]
        building_clusters = flat_cluster[positions]
        classified_local_mask = building_clusters >= 0
        valid_pixel_count = int(classified_local_mask.sum())
        nodata_fraction = (
            1.0 - valid_pixel_count / total_pixel_count if total_pixel_count else 1.0
        )

        if valid_pixel_count < config.zonal_assignment.minimum_valid_pixels:
            rows.append({
                "building_id": building_id, "roof_majority_cluster": None,
                "roof_material": None, "roof_majority_pixel_count": 0,
                "roof_majority_fraction": 0.0, "roof_second_cluster": None,
                "roof_second_fraction": 0.0, "roof_valid_pixel_count": valid_pixel_count,
                "roof_total_pixel_count": total_pixel_count,
                "roof_nodata_fraction": nodata_fraction,
                "roof_cluster_distance_mean": None, "roof_cluster_distance_margin": None,
                "roof_shadow_dominated_flag": False,
                "roof_classification_status": STATUS_INSUFFICIENT_DATA,
            })
            continue

        clusters_here = building_clusters[classified_local_mask]
        counts = np.bincount(clusters_here, minlength=n_clusters)
        order = np.argsort(counts)[::-1]
        majority_cluster = int(order[0])
        majority_count = int(counts[majority_cluster])
        majority_fraction = majority_count / valid_pixel_count
        second_cluster = int(order[1]) if n_clusters > 1 and counts[order[1]] > 0 else None
        second_fraction = (
            float(counts[order[1]]) / valid_pixel_count if second_cluster is not None else 0.0
        )

        pixel_values = flat_fused[:, positions[classified_local_mask]].T
        distances = _cluster_distances(pixel_values, centroid_matrix)
        assigned_distances = distances[:, majority_cluster]
        cluster_distance_mean = float(np.mean(assigned_distances))
        sorted_distances = np.sort(distances, axis=1)
        margin = float(np.mean(sorted_distances[:, 1] - sorted_distances[:, 0]))

        roof_material = mapping.get(majority_cluster, f"cluster_{majority_cluster}")
        shadow_dominated = roof_material == "dark_shadow"

        if not mapping:
            status = STATUS_MAPPING_REQUIRED
        elif majority_fraction < config.zonal_assignment.minimum_majority_fraction:
            status = STATUS_LOW_DOMINANCE
        else:
            status = STATUS_CLASSIFIED

        rows.append({
            "building_id": building_id,
            "roof_majority_cluster": majority_cluster,
            "roof_material": roof_material,
            "roof_majority_pixel_count": majority_count,
            "roof_majority_fraction": majority_fraction,
            "roof_second_cluster": second_cluster,
            "roof_second_fraction": second_fraction,
            "roof_valid_pixel_count": valid_pixel_count,
            "roof_total_pixel_count": total_pixel_count,
            "roof_nodata_fraction": nodata_fraction,
            "roof_cluster_distance_mean": cluster_distance_mean,
            "roof_cluster_distance_margin": margin,
            "roof_shadow_dominated_flag": shadow_dominated,
            "roof_classification_status": status,
        })
    frame = pd.DataFrame(rows)
    LOGGER.info(
        "computed zonal statistics for %d buildings (%d classified)",
        len(frame), int((frame["roof_classification_status"] == STATUS_CLASSIFIED).sum()),
    )
    return frame


def build_output_vector(
    buildings: gpd.GeoDataFrame,
    statistics: pd.DataFrame,
    building_id_field: str,
    output_crs: str,
) -> gpd.GeoDataFrame:
    """Join building geometries with their statistics and reproject to output CRS.

    Args:
        buildings: Building footprints (any CRS).
        statistics: Output of :func:`compute_building_statistics`.
        building_id_field: Building id column in ``buildings``.
        output_crs: Destination CRS, typically EPSG:4326.

    Returns:
        A GeoDataFrame in ``output_crs`` with one row per building.
    """
    merged = buildings[[building_id_field, "geometry"]].merge(
        statistics, left_on=building_id_field, right_on="building_id", how="left"
    )
    return merged.to_crs(output_crs)


def write_outputs(
    vector: gpd.GeoDataFrame, statistics: pd.DataFrame, output_directory: str | Path
) -> dict[str, Path]:
    """Write the final vector layer and the statistics table.

    Args:
        vector: Final building vector layer.
        statistics: Statistics table.
        output_directory: Destination directory.

    Returns:
        Mapping of output name to written path.
    """
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    vector_path = directory / "buildings_roof_material.gpkg"
    stats_path = directory / "building_cluster_statistics.csv"
    vector.to_file(vector_path, driver="GPKG")
    statistics.to_csv(stats_path, index=False)
    return {"vector": vector_path, "statistics": stats_path}
