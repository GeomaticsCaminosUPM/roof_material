"""Configuration model and loader for the roof material pipeline.

The configuration is validated with pydantic v2 so that typos and out-of-range
values fail fast, before any raster is opened.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOF_MATERIAL_CLASSES: tuple[str, ...] = (
    "dark_shadow",
    "metalic",
    "light_concrete",
    "asphalt",
)

# Older spellings/names still accepted on input and normalised to the above.
CLASS_ALIASES: dict[str, str] = {
    "metallic": "metalic",
    "metal": "metalic",
    "bright_concrete": "light_concrete",
}


def normalize_class(name: Any) -> Any:
    """Map legacy class names (``metallic``, ``bright_concrete``) to canonical ones."""
    return CLASS_ALIASES.get(name, name) if isinstance(name, str) else name

# Deliberately avoids red, green, blue, black, brown and reddish-brown tones:
# those already dominate typical satellite basemap imagery (vegetation,
# water, shadow, bare soil/roads, roofs), so a cluster/class colour from any
# of those families is hard to tell apart from the imagery underneath it.
# Shared by the QC plots and the interactive map.
CLUSTER_COLORS: tuple[str, ...] = (
    "#FF8C00",  # dark orange
    "#9B59B6",  # purple
    "#FFD700",  # gold
    "#E91E63",  # magenta/pink
    "#FFC107",  # amber/mustard
    "#808080",  # neutral grey
)

DEFAULT_SENTINEL_BANDS: tuple[str, ...] = (
    "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12",
)

EXCLUDED_SENTINEL_BANDS: tuple[str, ...] = ("B01", "B10")

PLACEHOLDER_PREFIX = "["


def is_placeholder(value: Any) -> bool:
    """Tell whether a config value is still an unfilled ``[PLACEHOLDER]``.

    Args:
        value: Any configuration value.

    Returns:
        True when the value is a string that looks like a placeholder.
    """
    return isinstance(value, str) and value.startswith(PLACEHOLDER_PREFIX)


class FusionConfig(BaseModel):
    """Parameters of the Gram-Schmidt spectral sharpening step."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["gram_schmidt"] = "gram_schmidt"
    high_resolution_source: str = "orthophoto"
    pan_band: Literal["red", "green", "blue", "luminance"] = "red"
    allow_pan_band_values: list[str] = Field(
        default_factory=lambda: ["red", "green", "blue", "luminance"]
    )
    output_resolution_m: float = 4.0
    histogram_matching: bool = True


class ClassificationConfig(BaseModel):
    """Parameters of the unsupervised K-means classification."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["kmeans"] = "kmeans"
    diagnostic_cluster_counts: list[int] = Field(default_factory=lambda: [3, 4, 5])
    final_cluster_count: int | None = 4
    """Number of clusters for the final K-means solution. ``None`` runs
    diagnostics over ``diagnostic_cluster_counts`` and auto-selects the count
    with the highest silhouette score instead of a fixed value."""
    maximum_iterations: int = 15
    n_init: int = 20
    random_seed: int = 31415
    standardize_bands: bool = True
    maximum_training_pixels: int = 1_000_000
    use_minibatch_above_limit: bool = True


class BuildingMaskConfig(BaseModel):
    """Parameters controlling rasterization of the building footprints."""

    model_config = ConfigDict(extra="forbid")

    interior_buffer_m: float = 0.0
    all_touched: bool = False


class ZonalAssignmentConfig(BaseModel):
    """Parameters of the per-building majority assignment."""

    model_config = ConfigDict(extra="forbid")

    statistic: Literal["majority"] = "majority"
    minimum_valid_pixels: int = 3
    minimum_majority_fraction: float = 0.50


class NodataConfig(BaseModel):
    """NoData handling options."""

    model_config = ConfigDict(extra="forbid")

    detect_from_metadata: bool = True
    temporary_fusion_fill_value: float = 0
    exclude_fill_value_from_classification: bool = True


class SentinelSearchConfig(BaseModel):
    """Search window used when Sentinel-2 imagery must be downloaded."""

    model_config = ConfigDict(extra="forbid")

    start_date: str = "2023-01-01"
    end_date: str = "2023-12-31"
    max_cloud_cover: float = 20.0


class PipelineConfig(BaseModel):
    """Top level configuration of the pipeline."""

    model_config = ConfigDict(extra="forbid")

    sentinel_path: str | None = None
    orthophoto_path: str | None = None
    buildings_path: str | None = None
    """Footprints file. When ``None`` they are downloaded for the AOI with
    ``footprint_downloaders`` and saved to ``<output>/downloaded_footprints.gpkg``."""
    aoi_path: str | None = None
    aoi_bbox: list[float] | None = None
    """``[minx, miny, maxx, maxy]`` in EPSG:4326, alternative to ``aoi_path``."""
    footprint_sources: list[str] | None = None
    """Sources for the automatic footprint download (default: best available)."""

    reference_buildings_path: str | None = None
    manual_cluster_mapping_path: str | None = None

    output_directory: str

    building_id_field: str = "id"
    reference_label_field: str = "rs_roof"

    input_crs: str = "EPSG:4326"
    processing_crs: str = "EPSG:32616"
    output_crs: str = "EPSG:4326"

    sentinel_target_resolution_m: float = 10.0
    orthophoto_target_resolution_m: float = 4.0

    sentinel_bands: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SENTINEL_BANDS)
    )
    excluded_sentinel_bands: list[str] = Field(
        default_factory=lambda: list(EXCLUDED_SENTINEL_BANDS)
    )

    fusion: FusionConfig = Field(default_factory=FusionConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    building_mask: BuildingMaskConfig = Field(default_factory=BuildingMaskConfig)
    zonal_assignment: ZonalAssignmentConfig = Field(
        default_factory=ZonalAssignmentConfig
    )

    roof_material_classes: list[str] = Field(
        default_factory=lambda: list(ROOF_MATERIAL_CLASSES)
    )
    nodata: NodataConfig = Field(default_factory=NodataConfig)

    overwrite: bool = False
    processing_tile_size: int = 2048

    sentinel_search: SentinelSearchConfig = Field(default_factory=SentinelSearchConfig)
    orthophoto_source: Literal["google_satellite", "esri", "bing", "local"] = (
        "google_satellite"
    )
    orthophoto_zoom_level: int | None = None
    """User-requested basemap resolution level in [0, 25]. ``None`` (the
    default) downloads the highest resolution the provider offers; a value
    higher than the provider's real maximum is clamped down to that maximum
    rather than failing. See ``downloader.resolve_basemap_zoom``."""

    export_full_extent_cluster_raster: bool = True
    """When True, also predict and write a cluster raster (and, once the
    cluster->material mapping is resolved, a class raster) over every
    valid pixel of the fused image -- not just pixels inside the building
    mask. Purely a visualization convenience (a full-AOI cluster map looks
    much better than one full of holes between buildings): the K-means
    model is still *fit* only on masked pixels, and every statistic/
    per-building classification still uses the masked raster exactly as
    before -- this only widens what gets *predicted and written to disk*
    afterward, via the same already-fitted model. On by default (it is one
    nearest-centroid pass over the fused image); set False to skip."""

    export_index_rasters: bool = True
    """When True, write one raster per index column (for example ``rs_clayRatio.tif``, per-pixel
    B11 / B12) over every valid pixel of the fused image: the quantity whose roof median is the
    per-building column, as a continuous map of the whole AOI."""

    columns: list[str] | Literal["all"] | None = None
    """Spectral columns written per building. ``None`` writes only ``rs_clayRatio``, ``rs_ndbi`` and
    ``rs_spectralFlatness``. ``"all"`` or a list adds ``rs_swirAlbedo``, ``rs_ndvi``, ``rs_brightness``
    and ``rs_<band>`` (for example ``rs_B11``). A list replaces the defaults, so name them too."""

    n_classes: int | None = None
    """Opt-in unsupervised classification. ``None`` (default) skips K-means, the cluster mapping and the
    ``rs_roof*`` columns. An integer (2 or more) runs K-means with that many classes. Labelling the
    clusters with roof materials needs 4 or fewer classes, since each label is used once."""

    @field_validator("columns")
    @classmethod
    def _check_columns(cls, value):
        """Reject unknown column names early."""
        from .unsupervised_classification.spectra import resolve_columns

        resolve_columns(value)
        return value

    @field_validator("n_classes")
    @classmethod
    def _check_n_classes(cls, value: int | None) -> int | None:
        """Ensure at least two classes."""
        if value is not None and value < 2:
            raise ValueError("n_classes must be 2 or more, or None to skip the classification")
        return value

    @field_validator("orthophoto_target_resolution_m")
    @classmethod
    def _check_ortho_resolution(cls, value: float) -> float:
        """Ensure the orthophoto resolution stays within the supported range."""
        if not 2.5 <= value <= 5.0:
            raise ValueError(
                "orthophoto_target_resolution_m must be between 2.5 and 5.0 metres"
            )
        return value

    @field_validator("orthophoto_zoom_level")
    @classmethod
    def _check_zoom_level(cls, value: int | None) -> int | None:
        """Ensure the requested basemap zoom level stays within [0, 25]."""
        if value is not None and not 0 <= value <= 25:
            raise ValueError("orthophoto_zoom_level must be between 0 and 25")
        return value

    @field_validator("roof_material_classes")
    @classmethod
    def _check_classes(cls, value: list[str]) -> list[str]:
        """Ensure the semantic classes are exactly the four supported ones."""
        value = [normalize_class(v) for v in value]
        if sorted(value) != sorted(ROOF_MATERIAL_CLASSES):
            raise ValueError(
                f"roof_material_classes must be exactly {list(ROOF_MATERIAL_CLASSES)}"
            )
        return value

    @field_validator("sentinel_bands")
    @classmethod
    def _check_bands(cls, value: list[str]) -> list[str]:
        """Reject the atmospheric bands B01 and B10 in the working band list."""
        bad = [b for b in value if b in EXCLUDED_SENTINEL_BANDS]
        if bad:
            raise ValueError(f"bands {bad} must not be used for classification")
        return value

    @property
    def output_path(self) -> Path:
        """Return the output directory as a :class:`Path`."""
        return Path(self.output_directory)

    def resolve_optional(self, value: str | None) -> Path | None:
        """Resolve an optional path, treating placeholders as absent.

        Args:
            value: Raw configuration value.

        Returns:
            A path, or None when unset or still a placeholder.
        """
        if value is None or is_placeholder(value):
            return None
        return Path(value)


def _clean_placeholders(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert unfilled optional placeholders into ``None``.

    Args:
        raw: Raw YAML mapping.

    Returns:
        The same mapping with placeholder values of optional keys set to None.
    """
    optional_keys = (
        "sentinel_path",
        "orthophoto_path",
        "aoi_path",
        "buildings_path",
        "reference_buildings_path",
        "manual_cluster_mapping_path",
    )
    cleaned = dict(raw)
    for key in optional_keys:
        if is_placeholder(cleaned.get(key)):
            cleaned[key] = None
    return cleaned


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML configuration file.

    Args:
        path: Path to the YAML configuration.

    Returns:
        The validated :class:`PipelineConfig`.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return PipelineConfig(**_clean_placeholders(raw))


def dump_config(config: PipelineConfig, path: str | Path) -> Path:
    """Write a configuration back to YAML.

    Args:
        config: Configuration to serialise.
        path: Destination file.

    Returns:
        The path written.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.model_dump(), handle, sort_keys=False)
    return destination
