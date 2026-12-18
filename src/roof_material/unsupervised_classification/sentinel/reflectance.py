"""Conversion of Sentinel-2 digital numbers to surface reflectance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

#: Standard L2A quantification value (DN -> reflectance) for baseline < 04.00.
DEFAULT_QUANTIFICATION_VALUE = 10000.0

#: Baseline >= 04.00 introduces an additive offset of -1000 DN. The downloader
#: applies it per scene, so the default here stays 0 for already corrected input.
DEFAULT_BOA_OFFSET = 0.0


def detect_scale_factor(path: str | Path) -> float | None:
    """Read a per-file scale factor from raster metadata when present.

    Args:
        path: Raster file.

    Returns:
        The scale factor, or None when the file declares none.
    """
    with rasterio.open(path) as src:
        scales = src.scales
        tags = src.tags()
    if scales and scales[0] not in (0.0, 1.0):
        return float(scales[0])
    for key in ("QUANTIFICATION_VALUE", "BOA_QUANTIFICATION_VALUE", "scale_factor"):
        if key in tags:
            try:
                value = float(tags[key])
            except ValueError:
                continue
            if value not in (0.0, 1.0):
                return 1.0 / value if value > 1.0 else value
    return None


def looks_like_digital_numbers(array: np.ndarray) -> bool:
    """Heuristically decide whether an array still holds raw DN values.

    Reflectance is bounded roughly to [0, 1.6]; DN values reach thousands.

    Args:
        array: Band array.

    Returns:
        True when the value range suggests unscaled digital numbers.
    """
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return False
    return float(np.nanmax(finite)) > 10.0


def to_reflectance(
    array: np.ndarray,
    scale_factor: float | None = None,
    offset: float = DEFAULT_BOA_OFFSET,
) -> np.ndarray:
    """Convert a band to reflectance when a scale factor is available.

    Args:
        array: Band array in digital numbers or already in reflectance.
        scale_factor: Multiplicative factor; when None, the standard L2A
            quantification value is used if the data look like raw DN.
        offset: Additive offset applied before scaling (processing baseline).

    Returns:
        Float32 reflectance array; unchanged when no conversion applies.
    """
    data = array.astype(np.float32)
    if scale_factor is None:
        if not looks_like_digital_numbers(data):
            return data
        scale_factor = 1.0 / DEFAULT_QUANTIFICATION_VALUE
    return (data + offset) * np.float32(scale_factor)
