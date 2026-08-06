"""Orthophoto preprocessing: crop, reproject, resample, validity mask.

The original file is never modified; an intermediate GeoTIFF is written to the
output directory instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from ...config import PipelineConfig
from ...logging_utils import get_logger
from ...raster_io import write_geotiff
from ..sentinel.resample import TargetGrid, grid_from_bounds, reproject_array
from .rgb_reader import identify_rgb_bands

LOGGER = get_logger(__name__)

ORTHOPHOTO_OUTPUT_NAME = "orthophoto_preprocessed_4m.tif"


@dataclass
class OrthophotoProduct:
    """Preprocessed orthophoto on the high-resolution working grid.

    Attributes:
        path: GeoTIFF written to disk.
        grid: High-resolution grid; it defines the fusion grid.
        valid_mask: Boolean mask of usable pixels.
        band_indices: Source band indices used for R, G and B.
    """

    path: Path
    grid: TargetGrid
    valid_mask: np.ndarray
    band_indices: dict[str, int]


def _read_windowed_rgb(
    path: str | Path, bounds_native: tuple[float, float, float, float],
    band_indices: dict[str, int],
) -> tuple[np.ndarray, object, CRS, float | None]:
    """Read only the RGB window covering the requested bounds.

    Reading through a window keeps a large orthophoto out of memory.

    Args:
        path: Orthophoto file.
        bounds_native: Crop bounds expressed in the orthophoto CRS.
        band_indices: Mapping of colour name to 1-based band index.

    Returns:
        Tuple of (array (3, rows, cols), window transform, crs, nodata).
    """
    order = [band_indices["red"], band_indices["green"], band_indices["blue"]]
    with rasterio.open(path) as src:
        window = from_bounds(*bounds_native, transform=src.transform)
        window = window.round_offsets().round_lengths()
        window = window.intersection(
            rasterio.windows.Window(0, 0, src.width, src.height)
        )
        array = src.read(order, window=window).astype(np.float32)
        transform = src.window_transform(window)
        return array, transform, src.crs, src.nodata


def _bounds_in_source_crs(
    bounds: tuple[float, float, float, float],
    from_crs: str,
    to_crs: CRS,
) -> tuple[float, float, float, float]:
    """Transform bounds between CRSs.

    Args:
        bounds: (left, bottom, right, top).
        from_crs: Source CRS of the bounds.
        to_crs: Destination CRS.

    Returns:
        The transformed bounds.
    """
    from rasterio.warp import transform_bounds

    return transform_bounds(CRS.from_user_input(from_crs), to_crs, *bounds)


def preprocess_orthophoto(
    config: PipelineConfig,
    orthophoto_path: str | Path,
    aoi_bounds_processing_crs: tuple[float, float, float, float],
    output_directory: str | Path,
) -> OrthophotoProduct:
    """Crop, reproject and resample an orthophoto to the working resolution.

    Args:
        config: Pipeline configuration.
        orthophoto_path: Source orthophoto (never modified).
        aoi_bounds_processing_crs: Study-area bounds in the processing CRS.
        output_directory: Destination of the intermediate GeoTIFF.

    Returns:
        The :class:`OrthophotoProduct` describing the written raster.
    """
    resolution = config.orthophoto_target_resolution_m
    band_indices = identify_rgb_bands(orthophoto_path)

    with rasterio.open(orthophoto_path) as src:
        source_crs = src.crs
    margin = 4.0 * resolution
    left, bottom, right, top = aoi_bounds_processing_crs
    padded = (left - margin, bottom - margin, right + margin, top + margin)
    native_bounds = _bounds_in_source_crs(padded, config.processing_crs, source_crs)

    array, transform, crs, nodata = _read_windowed_rgb(
        orthophoto_path, native_bounds, band_indices
    )
    LOGGER.info("orthophoto window read: %s", array.shape)

    grid = grid_from_bounds(padded, config.processing_crs, resolution)
    warped = np.stack(
        [
            reproject_array(
                band, transform, crs, grid,
                resampling=Resampling.bilinear, src_nodata=nodata,
            )
            for band in array
        ]
    )

    valid = np.all(np.isfinite(warped), axis=0)
    if nodata is not None:
        valid &= np.all(warped != nodata, axis=0)
    warped[:, ~valid] = np.nan

    path = write_geotiff(
        Path(output_directory) / ORTHOPHOTO_OUTPUT_NAME,
        warped,
        grid.transform,
        grid.crs,
        nodata=float("nan"),
        band_names=["red", "green", "blue"],
    )
    LOGGER.info("wrote %s (%d x %d px at %.1f m, %.1f%% valid)",
                path.name, grid.height, grid.width, resolution,
                100.0 * float(valid.mean()))
    return OrthophotoProduct(
        path=path, grid=grid, valid_mask=valid, band_indices=band_indices
    )
