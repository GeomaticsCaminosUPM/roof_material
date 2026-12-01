"""Pre-flight validation of pipeline inputs.

All checks run before any expensive raster processing so configuration or
data problems fail fast with a clear message.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import rasterio
from rasterio.warp import transform_bounds
from shapely.validation import make_valid

from .footprints import ensure_buildings_path
from .config import PipelineConfig, ROOF_MATERIAL_CLASSES, normalize_class
from .logging_utils import get_logger
from .unsupervised_classification.sentinel.band_reader import discover_bands

LOGGER = get_logger(__name__)


@dataclass
class ValidationReport:
    """Result of validating a pipeline configuration and its inputs.

    Attributes:
        errors: Fatal problems; the pipeline must not proceed.
        warnings: Non-fatal problems worth surfacing to the user.
        repaired_geometry_count: Number of building geometries repaired.
        excluded_geometry_count: Number of unrepairable geometries dropped.
    """

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    repaired_geometry_count: int = 0
    excluded_geometry_count: int = 0

    @property
    def is_valid(self) -> bool:
        """Return True when no fatal errors were found."""
        return not self.errors


def _check_file_exists(path: str | None, label: str, report: ValidationReport) -> None:
    """Record an error when a required path is missing.

    Args:
        path: File path, or None when optional/absent.
        label: Human readable name of the input.
        report: Report to append to.
    """
    if path is None:
        return
    if not Path(path).exists():
        report.errors.append(f"{label} not found: {path}")


def repair_building_geometries(buildings: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, int, int]:
    """Repair invalid geometries with shapely ``make_valid``, drop the rest.

    Args:
        buildings: Raw building footprints.

    Returns:
        Tuple of (repaired GeoDataFrame, repaired_count, excluded_count).
    """
    geoms = buildings.geometry
    invalid = ~geoms.is_valid
    repaired_count = int(invalid.sum())
    fixed = geoms.copy()
    fixed.loc[invalid] = geoms.loc[invalid].apply(make_valid)

    keep = fixed.notna() & ~fixed.is_empty
    excluded_count = int((~keep).sum())
    if excluded_count:
        LOGGER.warning("excluding %d unrepairable building geometries", excluded_count)

    result = buildings.copy()
    result.geometry = fixed
    result = result.loc[keep].reset_index(drop=True)
    return result, repaired_count, excluded_count


def validate_buildings(
    buildings_path: str,
    building_id_field: str,
    report: ValidationReport,
) -> gpd.GeoDataFrame | None:
    """Validate and repair the building footprints layer.

    Args:
        buildings_path: Vector file with building polygons.
        building_id_field: Column expected to hold a unique, non-null id.
        report: Report to append errors/warnings to.

    Returns:
        The repaired GeoDataFrame, or None if it could not be opened.
    """
    try:
        buildings = gpd.read_file(buildings_path)
    except Exception as exc:  # noqa: BLE001 - surfaced as a validation error
        report.errors.append(f"could not open buildings layer: {exc}")
        return None

    if buildings.crs is None:
        report.errors.append("buildings layer has no defined CRS")
    if not all(geom_type in {"Polygon", "MultiPolygon"} for geom_type in buildings.geom_type):
        report.errors.append("buildings layer must contain only polygon geometries")
    if building_id_field not in buildings.columns:
        report.errors.append(f"building_id_field '{building_id_field}' not found in buildings layer")
    else:
        ids = buildings[building_id_field]
        if ids.isna().any():
            report.errors.append(f"'{building_id_field}' contains null values")
        if ids.duplicated().any():
            report.errors.append(f"'{building_id_field}' is not unique")

    repaired, repaired_count, excluded_count = repair_building_geometries(buildings)
    report.repaired_geometry_count = repaired_count
    report.excluded_geometry_count = excluded_count
    if repaired_count:
        report.warnings.append(f"repaired {repaired_count} invalid building geometries")
    return repaired


def validate_reference_labels(
    reference_path: str | None,
    reference_label_field: str,
    report: ValidationReport,
) -> None:
    """Validate that reference labels only use the four valid classes.

    Args:
        reference_path: Vector file with reference roof material labels.
        reference_label_field: Column holding the reference label.
        report: Report to append to.
    """
    if reference_path is None:
        return
    try:
        reference = gpd.read_file(reference_path)
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"could not open reference labels: {exc}")
        return
    if reference_label_field not in reference.columns:
        report.errors.append(
            f"reference_label_field '{reference_label_field}' not found in reference layer"
        )
        return
    values = {normalize_class(v) for v in reference[reference_label_field].dropna().unique()}
    invalid = values - set(ROOF_MATERIAL_CLASSES)
    if invalid:
        report.errors.append(
            f"reference labels contain classes outside {ROOF_MATERIAL_CLASSES}: {invalid}"
        )


def _raster_bounds_4326(path: str) -> tuple[float, float, float, float] | None:
    """Read a raster's bounds reprojected to EPSG:4326.

    Args:
        path: Raster file.

    Returns:
        (west, south, east, north), or None if the file could not be opened.
    """
    try:
        with rasterio.open(path) as src:
            if src.crs is None:
                return None
            return transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    except Exception:  # noqa: BLE001
        return None


def _bounds_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    """Tell whether two (west, south, east, north) boxes overlap."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def validate_sentinel(
    sentinel_path: str | None,
    requested_bands: list[str],
    excluded_bands: list[str],
    report: ValidationReport,
) -> None:
    """Validate that the requested Sentinel-2 bands are available.

    Args:
        sentinel_path: SAFE directory, band directory or multiband GeoTIFF.
        requested_bands: Bands the configuration asks for.
        excluded_bands: Bands that must never be requested.
        report: Report to append to.
    """
    if sentinel_path is None:
        return
    try:
        available = discover_bands(sentinel_path)
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"could not read Sentinel-2 product: {exc}")
        return
    missing = [b for b in requested_bands if b not in available]
    if missing:
        report.errors.append(f"requested Sentinel-2 bands not available: {missing}")
    bad = [b for b in requested_bands if b in excluded_bands]
    if bad:
        report.errors.append(f"requested Sentinel-2 bands are excluded: {bad}")


def validate_orthophoto(orthophoto_path: str | None, report: ValidationReport) -> None:
    """Validate the orthophoto has a valid CRS, transform and >=3 bands.

    Args:
        orthophoto_path: Orthophoto raster.
        report: Report to append to.
    """
    if orthophoto_path is None:
        return
    try:
        with rasterio.open(orthophoto_path) as src:
            if src.crs is None:
                report.errors.append("orthophoto has no defined CRS")
            if src.count < 3:
                report.errors.append(f"orthophoto must have >=3 bands, found {src.count}")
            if src.transform.a == 0 or src.transform.e == 0:
                report.errors.append("orthophoto has an invalid (zero-size) pixel transform")
            if src.nodata is None:
                report.warnings.append(
                    "orthophoto declares no NoData value; only finite-value masking will apply"
                )
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"could not open orthophoto: {exc}")


def validate_spatial_overlap(
    sentinel_path: str | None,
    orthophoto_path: str | None,
    buildings: gpd.GeoDataFrame | None,
    report: ValidationReport,
) -> None:
    """Validate that Sentinel-2, orthophoto and buildings spatially overlap.

    Args:
        sentinel_path: Sentinel-2 product, if a multiband GeoTIFF or None.
        orthophoto_path: Orthophoto raster, or None.
        buildings: Building footprints, or None if unavailable.
        report: Report to append to.
    """
    if buildings is None or buildings.empty:
        return
    try:
        buildings_bounds = tuple(
            transform_bounds(buildings.crs, "EPSG:4326", *buildings.total_bounds)
        )
    except Exception:  # noqa: BLE001
        return

    for label, path in (("Sentinel-2", sentinel_path), ("orthophoto", orthophoto_path)):
        if path is None or Path(path).is_dir():
            continue
        raster_bounds = _raster_bounds_4326(path)
        if raster_bounds is None:
            continue
        if not _bounds_overlap(raster_bounds, buildings_bounds):
            report.errors.append(f"{label} does not spatially overlap the buildings layer")


def validate_pipeline_inputs(config: PipelineConfig) -> ValidationReport:
    """Run every validation check required before processing.

    Args:
        config: Pipeline configuration.

    Returns:
        A :class:`ValidationReport` summarising errors and warnings.
    """
    report = ValidationReport()
    buildings_path = str(ensure_buildings_path(config))
    _check_file_exists(config.sentinel_path, "sentinel_path", report)
    _check_file_exists(config.orthophoto_path, "orthophoto_path", report)
    _check_file_exists(buildings_path, "buildings_path", report)
    _check_file_exists(config.reference_buildings_path, "reference_buildings_path", report)
    _check_file_exists(config.manual_cluster_mapping_path, "manual_cluster_mapping_path", report)

    if not Path(buildings_path).exists():
        LOGGER.error("buildings_path does not exist, skipping remaining checks")
        return report

    buildings = validate_buildings(buildings_path, config.building_id_field, report)
    validate_reference_labels(
        config.reference_buildings_path, config.reference_label_field, report
    )
    validate_sentinel(
        config.sentinel_path, config.sentinel_bands, config.excluded_sentinel_bands, report
    )
    validate_orthophoto(config.orthophoto_path, report)
    validate_spatial_overlap(config.sentinel_path, config.orthophoto_path, buildings, report)

    try:
        from rasterio.crs import CRS

        CRS.from_user_input(config.processing_crs)
        CRS.from_user_input(config.output_crs)
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"invalid processing/output CRS: {exc}")

    if report.errors:
        LOGGER.error("validation found %d error(s): %s", len(report.errors), report.errors)
    if report.warnings:
        LOGGER.warning("validation found %d warning(s): %s", len(report.warnings), report.warnings)
    return report
