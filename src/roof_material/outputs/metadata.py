"""Assembly of processing_metadata.json."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ..logging_utils import get_logger

LOGGER = get_logger(__name__)

TRACKED_PACKAGES = (
    "rasterio", "geopandas", "shapely", "pyproj", "numpy", "pandas", "scipy",
    "scikit-learn", "scikit-image", "matplotlib", "PyYAML", "pydantic",
    "joblib", "Jinja2", "folium", "branca", "mercantile", "requests",
    "pystac-client", "planetary-computer",
)


def library_versions() -> dict[str, str]:
    """Collect installed versions of every tracked dependency.

    Returns:
        Mapping of package name to installed version, or "unknown".
    """
    versions: dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def build_processing_metadata(
    *,
    input_crs: str,
    processing_crs: str,
    output_crs: str,
    native_resolutions: dict[str, float],
    processing_resolutions: dict[str, float],
    resampling_method: str,
    fusion_method: str,
    orthophoto_band_used: str,
    included_bands: list[str],
    excluded_bands: list[str],
    kmeans_params: dict[str, Any],
    cluster_material_mapping: dict[str, str],
    started_at: datetime,
    finished_at: datetime,
) -> dict[str, Any]:
    """Assemble the full processing metadata dictionary.

    Args:
        input_crs: CRS of the raw inputs.
        processing_crs: Metric CRS used internally.
        output_crs: CRS of the final vector layer.
        native_resolutions: Native resolution per input band, in metres.
        processing_resolutions: Working resolution per stage, in metres.
        resampling_method: Resampling algorithm used for continuous rasters.
        fusion_method: Pan-sharpening method identifier.
        orthophoto_band_used: Orthophoto band driving the fusion.
        included_bands: Sentinel-2 bands used for classification.
        excluded_bands: Sentinel-2 bands explicitly excluded.
        kmeans_params: K-means hyperparameters used for the final model.
        cluster_material_mapping: Resolved cluster id (as str) -> class name.
        started_at: Pipeline start timestamp.
        finished_at: Pipeline end timestamp.

    Returns:
        JSON-serialisable metadata dictionary.
    """
    return {
        "crs": {
            "input_crs": input_crs,
            "processing_crs": processing_crs,
            "output_crs": output_crs,
        },
        "resolutions": {
            "native_resolutions_m": native_resolutions,
            "processing_resolutions_m": processing_resolutions,
            "resampling_method": resampling_method,
        },
        "fusion": {
            "method": fusion_method,
            "orthophoto_band_used": orthophoto_band_used,
        },
        "sentinel_bands": {
            "included": included_bands,
            "excluded": excluded_bands,
        },
        "kmeans_params": kmeans_params,
        "cluster_material_mapping": cluster_material_mapping,
        "execution": {
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "duration_seconds": (finished_at - started_at).total_seconds(),
        },
        "library_versions": library_versions(),
    }


def write_processing_metadata(metadata: dict[str, Any], output_path: str | Path) -> Path:
    """Write the processing metadata dictionary to JSON.

    Args:
        metadata: Metadata dictionary from :func:`build_processing_metadata`.
        output_path: Destination file.

    Returns:
        The path written.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)
    LOGGER.info("wrote processing metadata to %s", destination)
    return destination


def utcnow() -> datetime:
    """Return the current UTC time, used to timestamp pipeline runs."""
    return datetime.now(timezone.utc)
