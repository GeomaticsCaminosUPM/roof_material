"""End-to-end Sentinel-2 preprocessing onto the 10 m working grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from rasterio.crs import CRS

from ...config import PipelineConfig
from ...logging_utils import get_logger
from ...raster_io import write_geotiff
from .band_reader import BandSource, discover_bands, read_band, select_bands
from .cloud_mask import combine_masks, find_scl_file, read_scl, scl_valid_mask
from .reflectance import detect_scale_factor, to_reflectance
from .resample import TargetGrid, grid_from_bounds, reproject_array, reproject_mask

LOGGER = get_logger(__name__)

SENTINEL_OUTPUT_NAME = "sentinel_preprocessed_10m.tif"


@dataclass
class SentinelProduct:
    """Preprocessed Sentinel-2 stack on the working grid.

    Attributes:
        path: GeoTIFF written to disk.
        band_names: Band order of the stack.
        native_resolutions_m: Native resolution of each band before resampling.
        grid: Working grid of the stack.
        valid_mask: Boolean mask of usable pixels.
    """

    path: Path
    band_names: list[str]
    native_resolutions_m: dict[str, float]
    grid: TargetGrid
    valid_mask: np.ndarray


def _band_to_grid(
    source: BandSource, grid: TargetGrid
) -> tuple[np.ndarray, np.ndarray]:
    """Read one band, convert to reflectance and warp it onto the grid.

    Args:
        source: Band to process.
        grid: Destination working grid.

    Returns:
        Tuple of (reflectance array on grid, boolean valid mask on grid).
    """
    array, transform, crs, nodata = read_band(source)
    reflectance = to_reflectance(array, detect_scale_factor(source.path))
    source_valid = np.isfinite(array)
    if nodata is not None:
        source_valid &= array != nodata
    warped = reproject_array(reflectance, transform, crs, grid,
                             src_nodata=nodata)
    warped_valid = reproject_mask(source_valid, transform, crs, grid)
    return warped, warped_valid & np.isfinite(warped)


def target_grid_for_aoi(
    aoi_bounds_processing_crs: tuple[float, float, float, float],
    processing_crs: str,
    resolution_m: float,
    margin_m: float = 60.0,
) -> TargetGrid:
    """Build the Sentinel working grid from the study area bounds.

    A rectangular margin is added so that the later crop is clean; this is the
    memory-saving rectangular pre-crop required by the methodology.

    Args:
        aoi_bounds_processing_crs: (left, bottom, right, top) in processing CRS.
        processing_crs: Metric CRS used for processing.
        resolution_m: Target pixel size.
        margin_m: Extra margin around the AOI.

    Returns:
        The Sentinel :class:`TargetGrid`.
    """
    left, bottom, right, top = aoi_bounds_processing_crs
    padded = (left - margin_m, bottom - margin_m, right + margin_m, top + margin_m)
    return grid_from_bounds(padded, processing_crs, resolution_m)


def preprocess_sentinel(
    config: PipelineConfig,
    sentinel_path: str | Path,
    aoi_bounds_processing_crs: tuple[float, float, float, float],
    output_directory: str | Path,
) -> SentinelProduct:
    """Preprocess a Sentinel-2 product onto the 10 m working grid.

    Steps: band discovery by name, reflectance conversion, SCL-based cloud and
    shadow masking, reprojection to the processing CRS and resampling to a
    common 10 m grid restricted to the study area.

    Args:
        config: Pipeline configuration.
        sentinel_path: SAFE directory, band directory or multiband GeoTIFF.
        aoi_bounds_processing_crs: Study-area bounds in the processing CRS.
        output_directory: Where the intermediate GeoTIFF is written.

    Returns:
        The :class:`SentinelProduct` describing the written stack.
    """
    available = discover_bands(sentinel_path)
    sources = select_bands(available, config.sentinel_bands,
                           config.excluded_sentinel_bands)
    LOGGER.info("Sentinel-2 bands selected: %s",
                [source.name for source in sources])

    grid = target_grid_for_aoi(
        aoi_bounds_processing_crs,
        config.processing_crs,
        config.sentinel_target_resolution_m,
    )

    stack: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for source in sources:
        warped, valid = _band_to_grid(source, grid)
        stack.append(warped)
        masks.append(valid)
        LOGGER.debug("band %s warped to %sx%s", source.name, grid.height, grid.width)

    valid_mask = combine_masks(*masks)

    scl_file = find_scl_file(sentinel_path)
    if scl_file is not None:
        LOGGER.info("applying scene classification mask from %s", scl_file.name)
        scl, scl_transform = read_scl(scl_file)
        scl_mask = scl_valid_mask(scl)
        import rasterio  # local import keeps module import cost low

        with rasterio.open(scl_file) as src:
            scl_crs = src.crs
        valid_mask &= reproject_mask(scl_mask, scl_transform,
                                     CRS.from_user_input(scl_crs), grid)
    else:
        LOGGER.warning("no SCL band found; only NoData masking is applied")

    array = np.stack(stack).astype(np.float32)
    array[:, ~valid_mask] = np.nan

    band_names = [source.name for source in sources]
    path = write_geotiff(
        Path(output_directory) / SENTINEL_OUTPUT_NAME,
        array,
        grid.transform,
        grid.crs,
        nodata=float("nan"),
        band_names=band_names,
    )
    LOGGER.info("wrote %s (%d bands, %d x %d px, %.1f%% valid)",
                path.name, len(band_names), grid.height, grid.width,
                100.0 * float(valid_mask.mean()))
    return SentinelProduct(
        path=path,
        band_names=band_names,
        native_resolutions_m={s.name: s.native_resolution_m for s in sources},
        grid=grid,
        valid_mask=valid_mask,
    )


def band_native_resolutions(sources: Sequence[BandSource]) -> dict[str, float]:
    """Map band names to their documented native resolution.

    Args:
        sources: Band sources.

    Returns:
        Mapping band name to native resolution in metres.
    """
    return {source.name: source.native_resolution_m for source in sources}
