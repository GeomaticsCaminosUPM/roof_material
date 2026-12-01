"""Automatic building-footprint download when the user supplies none."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from .config import PipelineConfig
from .logging_utils import get_logger

LOGGER = get_logger(__name__)

DOWNLOADED_NAME = "downloaded_footprints.gpkg"


def aoi_geometry_4326(config: PipelineConfig):
    """Return the AOI (``aoi_bbox`` or ``aoi_path``) as a shapely geometry in EPSG:4326, or None."""
    import shapely

    if config.aoi_bbox:
        return shapely.box(*config.aoi_bbox)
    if config.aoi_path:
        return gpd.read_file(config.aoi_path).to_crs(4326).union_all()
    return None


def ensure_buildings_path(config: PipelineConfig) -> Path:
    """Return the footprints file, downloading it for the AOI if ``buildings_path`` is unset.

    The download uses ``footprint_downloaders`` (best source first, gaps filled)
    and writes an integer ``building_id_field`` column plus ``source_id``.

    Raises:
        ValueError: If neither footprints nor an AOI are configured.
    """
    if config.buildings_path:
        return Path(config.buildings_path)
    destination = Path(config.output_directory) / DOWNLOADED_NAME
    if destination.exists() and not config.overwrite:
        LOGGER.info("reusing downloaded footprints at %s", destination)
        return destination
    aoi = aoi_geometry_4326(config)
    if aoi is None:
        raise ValueError("set buildings_path, or aoi_bbox/aoi_path to download footprints automatically")
    from footprint_downloaders import download_footprints

    gdf = download_footprints(aoi, config.footprint_sources, clip=False)
    if gdf.empty:
        raise RuntimeError("no footprints found in the AOI")
    gdf = gdf.rename(columns={"id": "source_id"})
    gdf[config.building_id_field] = range(1, len(gdf) + 1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(destination)
    LOGGER.info("downloaded %d footprints -> %s", len(gdf), destination)
    return destination
