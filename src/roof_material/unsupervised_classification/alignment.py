"""Spatial alignment checks between the Sentinel-2 and orthophoto grids.

Before fusion both products must share the processing CRS, cover the same
working extent and have compatible affine transforms. The orthophoto defines
the high-resolution grid; the Sentinel stack is resampled onto it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rasterio.enums import Resampling

from ..logging_utils import get_logger
from .sentinel.resample import TargetGrid, reproject_array

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class AlignmentReport:
    """Result of comparing two raster grids.

    Attributes:
        same_crs: Whether both grids share a CRS.
        offset_x_m: Origin offset along X, in metres.
        offset_y_m: Origin offset along Y, in metres.
        high_resolution_pixel_m: Pixel size of the high-resolution grid.
        exceeds_half_pixel: Whether the offset exceeds half a high-res pixel.
        messages: Human readable diagnostics.
    """

    same_crs: bool
    offset_x_m: float
    offset_y_m: float
    high_resolution_pixel_m: float
    exceeds_half_pixel: bool
    messages: tuple[str, ...]


def grid_origin_offset(
    coarse: TargetGrid, fine: TargetGrid
) -> tuple[float, float]:
    """Compute the residual origin offset between two grids.

    The offset is the distance between the fine grid origin and the nearest
    coarse-grid pixel boundary; a perfectly nested pair returns (0, 0).

    Args:
        coarse: Low-resolution grid (Sentinel-2).
        fine: High-resolution grid (orthophoto).

    Returns:
        Tuple ``(offset_x_m, offset_y_m)``.
    """
    pixel_x = abs(coarse.transform.a)
    pixel_y = abs(coarse.transform.e)
    delta_x = (fine.transform.c - coarse.transform.c) % pixel_x
    delta_y = (fine.transform.f - coarse.transform.f) % pixel_y
    offset_x = min(delta_x, pixel_x - delta_x)
    offset_y = min(delta_y, pixel_y - delta_y)
    return float(offset_x), float(offset_y)


def check_alignment(coarse: TargetGrid, fine: TargetGrid) -> AlignmentReport:
    """Verify that two grids can be fused together.

    Args:
        coarse: Sentinel-2 working grid.
        fine: Orthophoto working grid, which drives the fusion.

    Returns:
        An :class:`AlignmentReport`; a warning is logged when the estimated
        offset exceeds half an orthophoto pixel.
    """
    messages: list[str] = []
    same_crs = coarse.crs == fine.crs
    if not same_crs:
        messages.append(f"CRS mismatch: {coarse.crs} vs {fine.crs}")

    offset_x, offset_y = grid_origin_offset(coarse, fine)
    fine_pixel = abs(fine.transform.a)
    exceeds = max(offset_x, offset_y) > 0.5 * fine_pixel
    if exceeds:
        message = (
            f"estimated grid offset ({offset_x:.2f} m, {offset_y:.2f} m) exceeds "
            f"half an orthophoto pixel ({0.5 * fine_pixel:.2f} m)"
        )
        messages.append(message)
        LOGGER.warning(message)

    coarse_bounds = coarse.bounds
    fine_bounds = fine.bounds
    overlap = (
        min(coarse_bounds[2], fine_bounds[2]) > max(coarse_bounds[0], fine_bounds[0])
        and min(coarse_bounds[3], fine_bounds[3]) > max(coarse_bounds[1], fine_bounds[1])
    )
    if not overlap:
        messages.append("Sentinel-2 and orthophoto extents do not overlap")

    return AlignmentReport(
        same_crs=same_crs,
        offset_x_m=offset_x,
        offset_y_m=offset_y,
        high_resolution_pixel_m=fine_pixel,
        exceeds_half_pixel=exceeds,
        messages=tuple(messages),
    )


def resample_stack_to_grid(
    stack: np.ndarray,
    source_grid: TargetGrid,
    target_grid: TargetGrid,
) -> np.ndarray:
    """Resample a multiband stack onto another grid with bilinear interpolation.

    This upsampling does not create new spatial information; it only puts the
    spectral bands on the grid where the fusion happens.

    Args:
        stack: Array shaped (bands, rows, cols) on ``source_grid``.
        source_grid: Grid of the input stack.
        target_grid: Destination grid.

    Returns:
        Array shaped (bands, target_grid.height, target_grid.width).
    """
    return np.stack(
        [
            reproject_array(
                band,
                source_grid.transform,
                source_grid.crs,
                target_grid,
                resampling=Resampling.bilinear,
            )
            for band in stack
        ]
    )
