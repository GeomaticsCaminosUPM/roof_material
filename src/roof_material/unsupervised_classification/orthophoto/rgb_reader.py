"""Identification of the R, G and B bands of an orthophoto."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import ColorInterp

RGB_NAME_HINTS: dict[str, tuple[str, ...]] = {
    "red": ("red", "r", "band_1", "b1"),
    "green": ("green", "g", "band_2", "b2"),
    "blue": ("blue", "b", "band_3", "b3"),
}


def identify_rgb_bands(path: str | Path) -> dict[str, int]:
    """Determine the 1-based indices of the red, green and blue bands.

    Colour interpretation metadata is preferred; band descriptions are used as
    a fallback; only as a last resort are the first three bands assumed to be
    R, G, B (and that assumption is reported by the caller).

    Args:
        path: Orthophoto file.

    Returns:
        Mapping ``{"red": i, "green": j, "blue": k}`` with 1-based indices.

    Raises:
        ValueError: If the file has fewer than three bands.
    """
    with rasterio.open(path) as src:
        if src.count < 3:
            raise ValueError(
                f"orthophoto must have at least 3 RGB bands, found {src.count}"
            )
        interpretations = list(src.colorinterp)
        descriptions = [(d or "").lower() for d in src.descriptions]

    by_interp = {
        "red": ColorInterp.red,
        "green": ColorInterp.green,
        "blue": ColorInterp.blue,
    }
    mapping: dict[str, int] = {}
    for name, interp in by_interp.items():
        if interp in interpretations:
            mapping[name] = interpretations.index(interp) + 1
    if len(mapping) == 3:
        return mapping

    mapping = {}
    for name, hints in RGB_NAME_HINTS.items():
        for index, description in enumerate(descriptions, start=1):
            if description in hints:
                mapping[name] = index
                break
    if len(mapping) == 3:
        return mapping

    return {"red": 1, "green": 2, "blue": 3}


def read_rgb(path: str | Path) -> tuple[np.ndarray, dict[str, int]]:
    """Read the three RGB bands of an orthophoto as float32.

    Args:
        path: Orthophoto file.

    Returns:
        Tuple of (array shaped (3, rows, cols) ordered R,G,B; index mapping).
    """
    mapping = identify_rgb_bands(path)
    order = [mapping["red"], mapping["green"], mapping["blue"]]
    with rasterio.open(path) as src:
        array = src.read(order).astype(np.float32)
    return array, mapping


def panchromatic_from_rgb(rgb: np.ndarray, pan_band: str = "red") -> np.ndarray:
    """Extract the high-resolution band used to drive the fusion.

    Args:
        rgb: Array shaped (3, rows, cols) ordered R, G, B.
        pan_band: One of ``red``, ``green``, ``blue`` or ``luminance``.

    Returns:
        A 2D float32 array.

    Raises:
        ValueError: If ``pan_band`` is not supported.
    """
    if pan_band == "red":
        return rgb[0].astype(np.float32)
    if pan_band == "green":
        return rgb[1].astype(np.float32)
    if pan_band == "blue":
        return rgb[2].astype(np.float32)
    if pan_band == "luminance":
        weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        return np.tensordot(weights, rgb.astype(np.float32), axes=(0, 0))
    raise ValueError(f"unsupported pan_band: {pan_band}")
