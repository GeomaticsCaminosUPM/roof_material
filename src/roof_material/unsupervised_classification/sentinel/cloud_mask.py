"""Cloud, shadow and defective-pixel masking from the Sentinel-2 SCL band."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

#: Scene classification values that must be discarded (L2A SCL definition).
INVALID_SCL_VALUES: tuple[int, ...] = (
    0,   # NO_DATA
    1,   # SATURATED_OR_DEFECTIVE
    3,   # CLOUD_SHADOW
    8,   # CLOUD_MEDIUM_PROBABILITY
    9,   # CLOUD_HIGH_PROBABILITY
    10,  # THIN_CIRRUS
)


def find_scl_file(sentinel_path: str | Path) -> Path | None:
    """Locate the scene classification layer inside a product directory.

    Args:
        sentinel_path: SAFE directory or flat band directory.

    Returns:
        Path of the SCL file, or None when absent.
    """
    path = Path(sentinel_path)
    if not path.is_dir():
        return None
    for candidate in sorted(path.rglob("*")):
        if candidate.suffix.lower() not in {".jp2", ".tif", ".tiff"}:
            continue
        if "SCL" in candidate.stem.upper():
            return candidate
    return None


def read_scl(path: str | Path) -> tuple[np.ndarray, object]:
    """Read a scene classification layer.

    Args:
        path: SCL raster file.

    Returns:
        Tuple of (integer SCL array, affine transform).
    """
    with rasterio.open(path) as src:
        return src.read(1).astype(np.int16), src.transform


def scl_valid_mask(
    scl: np.ndarray, invalid_values: tuple[int, ...] = INVALID_SCL_VALUES
) -> np.ndarray:
    """Turn an SCL array into a boolean valid-pixel mask.

    Args:
        scl: Scene classification values.
        invalid_values: SCL codes considered unusable.

    Returns:
        Boolean array; True means the pixel is usable.
    """
    return ~np.isin(scl, np.asarray(invalid_values, dtype=scl.dtype))


def combine_masks(*masks: np.ndarray) -> np.ndarray:
    """Combine several boolean validity masks with a logical AND.

    Args:
        *masks: Boolean arrays of identical shape.

    Returns:
        The element-wise conjunction of all masks.

    Raises:
        ValueError: If no mask is supplied.
    """
    if not masks:
        raise ValueError("at least one mask is required")
    result = np.ones_like(masks[0], dtype=bool)
    for mask in masks:
        result &= mask.astype(bool)
    return result
