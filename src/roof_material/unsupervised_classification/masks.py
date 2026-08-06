"""Building-footprint mask construction on the fused raster grid."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize

from ..logging_utils import get_logger
from .sentinel.resample import TargetGrid

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class BuildingMasks:
    """Rasterized building information on the fused grid.

    Attributes:
        classification_mask: Boolean union mask of pixels usable for K-means.
        id_raster: Integer raster with each pixel's building id (-1 outside).
    """

    classification_mask: np.ndarray
    id_raster: np.ndarray


def rasterize_building_mask(
    buildings: gpd.GeoDataFrame,
    grid: TargetGrid,
    building_id_field: str,
    interior_buffer_m: float = 0.0,
    all_touched: bool = False,
) -> BuildingMasks:
    """Rasterize footprints onto the working grid and build an id raster.

    Args:
        buildings: Footprints already reprojected to the processing CRS.
        grid: Destination raster grid.
        building_id_field: Column holding the unique building id.
        interior_buffer_m: Negative buffer applied before rasterizing.
        all_touched: Rasterize option; when False only pixels whose centre
            falls inside the polygon are burned.

    Returns:
        A :class:`BuildingMasks` instance.
    """
    geoms = buildings.geometry
    if interior_buffer_m:
        geoms = geoms.buffer(-abs(interior_buffer_m))
    ids = buildings[building_id_field].to_numpy()

    shapes = [
        (geom, int(building_id))
        for geom, building_id in zip(geoms, ids)
        if geom is not None and not geom.is_empty
    ]
    if not shapes:
        LOGGER.warning("no valid building geometries to rasterize")
        empty = np.full((grid.height, grid.width), -1, dtype=np.int64)
        return BuildingMasks(classification_mask=np.zeros_like(empty, dtype=bool),
                             id_raster=empty)

    id_raster = rasterize(
        shapes,
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=-1,
        all_touched=all_touched,
        dtype="int64",
    )
    classification_mask = id_raster >= 0
    LOGGER.info(
        "rasterized %d buildings, %.1f%% of grid covered",
        len(shapes), 100.0 * float(classification_mask.mean()),
    )
    return BuildingMasks(classification_mask=classification_mask, id_raster=id_raster)


def combine_with_validity(
    building_mask: np.ndarray, *validity_masks: np.ndarray
) -> np.ndarray:
    """Intersect the building mask with any number of validity masks.

    Args:
        building_mask: Boolean mask of pixels inside footprints.
        *validity_masks: Additional boolean masks (orthophoto/Sentinel valid,
            not NoData, etc.).

    Returns:
        The combined boolean mask usable for classification.
    """
    combined = building_mask.copy()
    for mask in validity_masks:
        combined &= mask
    return combined
