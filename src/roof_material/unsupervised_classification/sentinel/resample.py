"""Reprojection and resampling of Sentinel-2 bands onto a common grid.

Bilinear interpolation is used for continuous reflectance, nearest neighbour
for categorical layers and masks. Resampling a 20 m or 60 m band onto a 10 m
grid does **not** create new spatial information; the native resolution of each
band is preserved in the pipeline metadata.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject


@dataclass(frozen=True)
class TargetGrid:
    """A regular raster grid to reproject onto.

    Attributes:
        crs: Coordinate reference system.
        transform: Affine geotransform.
        width: Number of columns.
        height: Number of rows.
    """

    crs: CRS
    transform: Affine
    width: int
    height: int

    @property
    def resolution(self) -> tuple[float, float]:
        """Return the (x, y) pixel size in CRS units."""
        return abs(self.transform.a), abs(self.transform.e)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return the grid bounds as (left, bottom, right, top)."""
        left = self.transform.c
        top = self.transform.f
        right = left + self.width * self.transform.a
        bottom = top + self.height * self.transform.e
        return left, bottom, right, top


def grid_from_bounds(
    bounds: tuple[float, float, float, float], crs: CRS | str, resolution: float
) -> TargetGrid:
    """Build a target grid snapped to a resolution from map bounds.

    Args:
        bounds: (left, bottom, right, top) in the target CRS.
        crs: Target CRS.
        resolution: Pixel size in CRS units.

    Returns:
        The corresponding :class:`TargetGrid`.
    """
    left, bottom, right, top = bounds
    left = np.floor(left / resolution) * resolution
    bottom = np.floor(bottom / resolution) * resolution
    right = np.ceil(right / resolution) * resolution
    top = np.ceil(top / resolution) * resolution
    width = max(int(round((right - left) / resolution)), 1)
    height = max(int(round((top - bottom) / resolution)), 1)
    transform = Affine(resolution, 0.0, left, 0.0, -resolution, top)
    return TargetGrid(crs=CRS.from_user_input(crs), transform=transform,
                      width=width, height=height)


def default_grid_for(
    source_crs: CRS,
    source_transform: Affine,
    width: int,
    height: int,
    target_crs: CRS | str,
    resolution: float,
) -> TargetGrid:
    """Compute a target grid covering a source raster after reprojection.

    Args:
        source_crs: CRS of the source raster.
        source_transform: Geotransform of the source raster.
        width: Source width in pixels.
        height: Source height in pixels.
        target_crs: Destination CRS.
        resolution: Destination pixel size.

    Returns:
        The destination :class:`TargetGrid`.
    """
    left = source_transform.c
    top = source_transform.f
    right = left + width * source_transform.a
    bottom = top + height * source_transform.e
    transform, out_width, out_height = calculate_default_transform(
        source_crs,
        CRS.from_user_input(target_crs),
        width,
        height,
        left=min(left, right),
        bottom=min(bottom, top),
        right=max(left, right),
        top=max(bottom, top),
        resolution=resolution,
    )
    return TargetGrid(
        crs=CRS.from_user_input(target_crs),
        transform=transform,
        width=int(out_width),
        height=int(out_height),
    )


def reproject_array(
    array: np.ndarray,
    source_transform: Affine,
    source_crs: CRS,
    grid: TargetGrid,
    resampling: Resampling = Resampling.bilinear,
    src_nodata: float | None = None,
    dst_nodata: float = np.nan,
) -> np.ndarray:
    """Reproject a single 2D array onto a target grid.

    Args:
        array: Source array (rows, cols).
        source_transform: Source geotransform.
        source_crs: Source CRS.
        grid: Destination grid.
        resampling: Resampling algorithm.
        src_nodata: Source NoData value.
        dst_nodata: Value written where no source data exists.

    Returns:
        The reprojected float32 array shaped (grid.height, grid.width).
    """
    destination = np.full((grid.height, grid.width), dst_nodata, dtype=np.float32)
    reproject(
        source=array.astype(np.float32),
        destination=destination,
        src_transform=source_transform,
        src_crs=source_crs,
        dst_transform=grid.transform,
        dst_crs=grid.crs,
        src_nodata=src_nodata,
        dst_nodata=dst_nodata,
        resampling=resampling,
    )
    return destination


def reproject_mask(
    mask: np.ndarray,
    source_transform: Affine,
    source_crs: CRS,
    grid: TargetGrid,
) -> np.ndarray:
    """Reproject a boolean mask using nearest-neighbour resampling.

    Args:
        mask: Boolean source mask.
        source_transform: Source geotransform.
        source_crs: Source CRS.
        grid: Destination grid.

    Returns:
        Boolean mask on the destination grid.
    """
    reprojected = reproject_array(
        mask.astype(np.float32),
        source_transform,
        source_crs,
        grid,
        resampling=Resampling.nearest,
        dst_nodata=0.0,
    )
    return reprojected > 0.5
