"""Small, reusable raster reading and writing helpers built on rasterio."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.windows import Window


def write_geotiff(
    path: str | Path,
    array: np.ndarray,
    transform: Affine,
    crs: CRS | str,
    nodata: float | None = None,
    band_names: Sequence[str] | None = None,
    dtype: str | None = None,
) -> Path:
    """Write a 2D or 3D array as a tiled, compressed GeoTIFF.

    Args:
        path: Destination file.
        array: Array shaped (bands, rows, cols) or (rows, cols).
        transform: Affine geotransform.
        crs: Coordinate reference system.
        nodata: NoData value stored in the file metadata.
        band_names: Optional band descriptions.
        dtype: Optional output dtype; defaults to the array dtype.

    Returns:
        The path written.
    """
    data = array if array.ndim == 3 else array[np.newaxis, :, :]
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": data.shape[1],
        "width": data.shape[2],
        "count": data.shape[0],
        "dtype": dtype or data.dtype.name,
        "crs": crs,
        "transform": transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(destination, "w", **profile) as dst:
        dst.write(data.astype(profile["dtype"]))
        if band_names is not None:
            for index, name in enumerate(band_names, start=1):
                dst.set_band_description(index, name)
    return destination


def read_band_names(path: str | Path) -> list[str]:
    """Read band descriptions of a raster, falling back to ``band_N``.

    Args:
        path: Raster file.

    Returns:
        One name per band.
    """
    with rasterio.open(path) as src:
        return [
            description or f"band_{index}"
            for index, description in enumerate(src.descriptions, start=1)
        ]


def iter_windows(
    path: str | Path, tile_size: int = 2048
) -> Iterator[Window]:
    """Yield square windows covering a raster, for block-wise processing.

    Args:
        path: Raster file.
        tile_size: Side of the square window in pixels.

    Yields:
        Windows covering the whole raster.
    """
    with rasterio.open(path) as src:
        height, width = src.height, src.width
    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            yield Window(
                col_off=col,
                row_off=row,
                width=min(tile_size, width - col),
                height=min(tile_size, height - row),
            )


def read_stack(path: str | Path) -> tuple[np.ndarray, Affine, CRS, float | None]:
    """Read all bands of a raster as float32.

    Args:
        path: Raster file.

    Returns:
        Tuple of (array, transform, crs, nodata).
    """
    with rasterio.open(path) as src:
        array = src.read().astype(np.float32)
        return array, src.transform, src.crs, src.nodata


def valid_mask_from_nodata(
    array: np.ndarray, nodata: float | None
) -> np.ndarray:
    """Build a boolean valid-pixel mask from data and a NoData value.

    A pixel is valid when it is finite in every band and different from the
    NoData value in every band.

    Args:
        array: Array shaped (bands, rows, cols).
        nodata: NoData value, or None when the raster declares none.

    Returns:
        Boolean array shaped (rows, cols); True means usable.
    """
    finite = np.all(np.isfinite(array), axis=0)
    if nodata is None:
        return finite
    return finite & np.all(array != nodata, axis=0)
