"""Correspondence between numeric K-means clusters and semantic roof classes.

Three mechanisms are supported, in priority order: (A) a reference-buildings
layer with known ``roof_material`` labels, resolved via a contingency table
and the Hungarian algorithm; (B) a manual YAML mapping; (C) neither, in which
case a template is exported and clusters are left unmapped. The reference
layer is only ever used to *interpret* clusters -- it never replaces K-means
with a supervised classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

from ..config import ROOF_MATERIAL_CLASSES, normalize_class
from ..logging_utils import get_logger

LOGGER = get_logger(__name__)

MAPPING_REQUIRED = "mapping_required"


@dataclass(frozen=True)
class ClusterMappingResult:
    """Outcome of resolving the cluster-to-material correspondence.

    Attributes:
        mapping: Cluster id -> class name, or empty when unresolved.
        source: One of "reference", "manual", "unmapped".
        agreement_percent: Reference-agreement percentage (reference only).
        contingency: Contingency table (reference only), else empty.
        ambiguous: Whether the Hungarian assignment was ambiguous.
    """

    mapping: dict[int, str]
    source: str
    agreement_percent: float | None
    contingency: pd.DataFrame
    ambiguous: bool


def majority_cluster_per_building(
    id_raster: np.ndarray, cluster_raster: np.ndarray
) -> dict[int, int]:
    """Compute the majority cluster id for each building id in the raster.

    Args:
        id_raster: Integer raster of building ids (-1 outside footprints).
        cluster_raster: Integer raster of cluster ids (-1 = unclassified).

    Returns:
        Mapping building_id -> majority cluster id (buildings with no valid
        classified pixel are omitted).
    """
    valid = (id_raster >= 0) & (cluster_raster >= 0)
    ids = id_raster[valid]
    clusters = cluster_raster[valid]
    result: dict[int, int] = {}
    for building_id in np.unique(ids):
        building_clusters = clusters[ids == building_id]
        counts = np.bincount(building_clusters)
        result[int(building_id)] = int(np.argmax(counts))
    return result


def build_contingency_table(
    reference: gpd.GeoDataFrame,
    building_id_field: str,
    reference_label_field: str,
    majority_by_building: dict[int, int],
    n_clusters: int,
) -> pd.DataFrame:
    """Build a cluster x material contingency table from reference buildings.

    Args:
        reference: Reference buildings with known roof material.
        building_id_field: Column with the building id.
        reference_label_field: Column with the known material label.
        majority_by_building: Mapping building_id -> majority cluster id.
        n_clusters: Number of clusters (columns become 0..n_clusters-1).

    Returns:
        DataFrame indexed by material class, columns are cluster ids.
    """
    table = pd.DataFrame(
        0, index=list(ROOF_MATERIAL_CLASSES), columns=list(range(n_clusters))
    )
    for _, row in reference.iterrows():
        building_id = row[building_id_field]
        label = normalize_class(row[reference_label_field])
        cluster = majority_by_building.get(int(building_id))
        if cluster is None or label not in ROOF_MATERIAL_CLASSES:
            continue
        table.loc[label, cluster] += 1
    return table


def resolve_mapping_from_contingency(
    contingency: pd.DataFrame,
) -> tuple[dict[int, str], bool]:
    """Solve the one-to-one cluster<->material assignment with the Hungarian algorithm.

    Args:
        contingency: DataFrame indexed by material, columns are cluster ids.

    Returns:
        Tuple of (mapping cluster_id -> class name, ambiguous flag). The
        assignment is flagged ambiguous when two candidate solutions would
        yield the same total agreement (a near tie), which is checked by
        perturbing the cost matrix slightly is unnecessary here: we detect a
        tie by comparing the top-2 clusters for a class.
    """
    cost = -contingency.to_numpy()
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping: dict[int, str] = {}
    for row, col in zip(row_ind, col_ind):
        cluster_id = int(contingency.columns[col])
        mapping[cluster_id] = contingency.index[row]

    ambiguous = False
    for row in range(contingency.shape[0]):
        values = np.sort(contingency.to_numpy()[row])[::-1]
        if values.size > 1 and values[0] > 0 and values[0] == values[1]:
            ambiguous = True
    return mapping, ambiguous


def compute_agreement_percent(
    reference: gpd.GeoDataFrame,
    building_id_field: str,
    reference_label_field: str,
    majority_by_building: dict[int, int],
    mapping: dict[int, str],
) -> float:
    """Compute the percentage of reference buildings correctly interpreted.

    Args:
        reference: Reference buildings layer.
        building_id_field: Building id column.
        reference_label_field: Known-material column.
        majority_by_building: Mapping building_id -> majority cluster id.
        mapping: Resolved cluster_id -> class mapping.

    Returns:
        Agreement percentage in [0, 100].
    """
    correct = 0
    total = 0
    for _, row in reference.iterrows():
        label = normalize_class(row[reference_label_field])
        if label not in ROOF_MATERIAL_CLASSES:
            continue
        cluster = majority_by_building.get(int(row[building_id_field]))
        if cluster is None:
            continue
        total += 1
        if mapping.get(cluster) == label:
            correct += 1
    return 100.0 * correct / total if total else 0.0


def resolve_mapping_from_reference(
    reference: gpd.GeoDataFrame,
    building_id_field: str,
    reference_label_field: str,
    id_raster: np.ndarray,
    cluster_raster: np.ndarray,
    n_clusters: int,
) -> ClusterMappingResult:
    """Resolve the cluster mapping using a reference-buildings layer.

    Args:
        reference: Reference buildings with known roof material.
        building_id_field: Building id column.
        reference_label_field: Known-material column.
        id_raster: Building id raster on the fused grid.
        cluster_raster: Cluster id raster on the fused grid.
        n_clusters: Number of K-means clusters.

    Returns:
        The resolved :class:`ClusterMappingResult`.
    """
    majority_by_building = majority_cluster_per_building(id_raster, cluster_raster)
    contingency = build_contingency_table(
        reference, building_id_field, reference_label_field,
        majority_by_building, n_clusters,
    )
    mapping, ambiguous = resolve_mapping_from_contingency(contingency)
    agreement = compute_agreement_percent(
        reference, building_id_field, reference_label_field,
        majority_by_building, mapping,
    )
    if ambiguous:
        LOGGER.warning(
            "cluster-material assignment from reference buildings is ambiguous "
            "(a class has two equally likely clusters); inspect contingency table"
        )
    LOGGER.info("reference-derived cluster mapping agreement: %.1f%%", agreement)
    return ClusterMappingResult(
        mapping=mapping, source="reference", agreement_percent=agreement,
        contingency=contingency, ambiguous=ambiguous,
    )


def load_manual_mapping(path: str | Path, n_clusters: int) -> dict[int, str]:
    """Load and validate a manual cluster->material YAML mapping.

    Args:
        path: YAML file with a top-level ``cluster_mapping`` key.
        n_clusters: Expected number of clusters.

    Returns:
        Mapping cluster_id -> class name.

    Raises:
        ValueError: If the mapping is incomplete, has unknown classes, or is
            not one-to-one.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    entries = raw.get("cluster_mapping")
    if not isinstance(entries, dict):
        raise ValueError("manual mapping file must contain a 'cluster_mapping' key")

    mapping = {int(k): normalize_class(v) for k, v in entries.items()}
    expected_clusters = set(range(n_clusters))
    if set(mapping.keys()) != expected_clusters:
        raise ValueError(
            f"cluster_mapping must define exactly clusters {sorted(expected_clusters)}, "
            f"got {sorted(mapping.keys())}"
        )
    unknown = [v for v in mapping.values() if v not in ROOF_MATERIAL_CLASSES]
    if unknown:
        raise ValueError(f"unknown roof material classes in mapping: {unknown}")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("cluster_mapping must be one-to-one (no repeated classes)")
    if set(mapping.values()) != set(ROOF_MATERIAL_CLASSES):
        raise ValueError("cluster_mapping must cover all four roof material classes")
    return mapping


def write_mapping_yaml(mapping: dict[int, str], path: str | Path) -> Path:
    """Write a resolved cluster mapping to YAML in the manual-mapping schema.

    Args:
        mapping: Cluster id -> class name.
        path: Destination file.

    Returns:
        The path written.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cluster_mapping": {int(k): v for k, v in sorted(mapping.items())}}
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return destination


def write_mapping_template(n_clusters: int, path: str | Path) -> Path:
    """Write a fill-in-the-blank cluster mapping template.

    Args:
        n_clusters: Number of clusters to list.
        path: Destination file.

    Returns:
        The path written.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Fill in one of: " + ", ".join(ROOF_MATERIAL_CLASSES),
        "# Every cluster must be assigned to exactly one class (one-to-one).",
        "cluster_mapping:",
    ] + [f"  {i}: null  # TODO" for i in range(n_clusters)]
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.warning(
        "no reference layer or manual mapping supplied; wrote template to %s "
        "and left clusters unmapped (rs_roofClassificationStatus=mapping_required)",
        destination,
    )
    return destination


def resolve_cluster_mapping(
    reference_buildings_path: str | Path | None,
    manual_mapping_path: str | Path | None,
    id_raster: np.ndarray,
    cluster_raster: np.ndarray,
    n_clusters: int,
    building_id_field: str,
    reference_label_field: str,
    output_directory: str | Path,
) -> ClusterMappingResult:
    """Resolve the cluster<->material mapping using whichever mechanism applies.

    Priority: manual mapping file, then reference buildings, then template
    export with an unmapped result.

    Args:
        reference_buildings_path: Optional reference layer path.
        manual_mapping_path: Optional manual YAML mapping path.
        id_raster: Building id raster on the fused grid.
        cluster_raster: Cluster id raster on the fused grid.
        n_clusters: Number of K-means clusters.
        building_id_field: Building id column name.
        reference_label_field: Known-material column name.
        output_directory: Where mapping artifacts are written.

    Returns:
        The resolved :class:`ClusterMappingResult`.
    """
    if manual_mapping_path is not None:
        mapping = load_manual_mapping(manual_mapping_path, n_clusters)
        LOGGER.info("using manual cluster mapping from %s", manual_mapping_path)
        write_mapping_yaml(mapping, Path(output_directory) / "cluster_mapping.yaml")
        return ClusterMappingResult(
            mapping=mapping, source="manual", agreement_percent=None,
            contingency=pd.DataFrame(), ambiguous=False,
        )

    if reference_buildings_path is not None:
        reference = gpd.read_file(reference_buildings_path)
        result = resolve_mapping_from_reference(
            reference, building_id_field, reference_label_field,
            id_raster, cluster_raster, n_clusters,
        )
        write_mapping_yaml(result.mapping, Path(output_directory) / "cluster_mapping.yaml")
        result.contingency.to_csv(Path(output_directory) / "contingency_matrix.csv")
        return result

    write_mapping_template(n_clusters, Path(output_directory) / "cluster_mapping_template.yaml")
    return ClusterMappingResult(
        mapping={}, source="unmapped", agreement_percent=None,
        contingency=pd.DataFrame(), ambiguous=False,
    )


def remap_clusters_to_classes(
    cluster_raster: np.ndarray, mapping: dict[int, str]
) -> np.ndarray:
    """Translate a cluster-id raster into class-index raster using the mapping.

    Args:
        cluster_raster: Integer raster of cluster ids (-1 = unclassified).
        mapping: Cluster id -> class name.

    Returns:
        Integer raster where each valid pixel holds the index of its class in
        ``ROOF_MATERIAL_CLASSES`` (-1 elsewhere or when unmapped).
    """
    class_index = {name: i for i, name in enumerate(ROOF_MATERIAL_CLASSES)}
    out = np.full(cluster_raster.shape, -1, dtype=np.int32)
    for cluster_id, class_name in mapping.items():
        out[cluster_raster == cluster_id] = class_index[class_name]
    return out
