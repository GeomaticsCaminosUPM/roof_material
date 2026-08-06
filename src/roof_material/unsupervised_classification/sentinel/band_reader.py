"""Locate and read Sentinel-2 bands by *name*, never by raw index alone.

Three input layouts are supported:

* a ``.SAFE`` product directory (JP2 files under ``GRANULE/*/IMG_DATA``),
* a plain directory of JP2/TIF files whose names contain the band token,
* a pre-built multiband GeoTIFF whose band descriptions carry the band names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

BAND_TOKEN = re.compile(r"(B0[1-9]|B1[0-2]|B8A)", re.IGNORECASE)

#: Native ground sampling distance of each Sentinel-2 band, in metres.
NATIVE_RESOLUTION_M: dict[str, float] = {
    "B01": 60.0, "B02": 10.0, "B03": 10.0, "B04": 10.0, "B05": 20.0,
    "B06": 20.0, "B07": 20.0, "B08": 10.0, "B8A": 20.0, "B09": 60.0,
    "B10": 60.0, "B11": 20.0, "B12": 20.0,
}


@dataclass(frozen=True)
class BandSource:
    """A single Sentinel-2 band located on disk.

    Attributes:
        name: Canonical band name, e.g. ``B04``.
        path: File containing the band.
        band_index: 1-based index of the band inside that file.
        native_resolution_m: Documented native resolution of the band.
    """

    name: str
    path: Path
    band_index: int
    native_resolution_m: float


def normalise_band_name(token: str) -> str:
    """Normalise a band token to its canonical upper-case form.

    Args:
        token: Raw token such as ``b8a`` or ``B04``.

    Returns:
        Canonical name, e.g. ``B8A``.
    """
    return token.upper()


def band_name_from_filename(path: Path) -> str | None:
    """Extract a Sentinel-2 band name from a file name.

    Args:
        path: Candidate file.

    Returns:
        Canonical band name, or None when no token is present.
    """
    match = BAND_TOKEN.search(path.stem)
    return normalise_band_name(match.group(1)) if match else None


def _scan_directory(directory: Path) -> dict[str, BandSource]:
    """Index every band file found recursively under a directory.

    Args:
        directory: Directory (SAFE product or flat folder).

    Returns:
        Mapping of band name to :class:`BandSource`.
    """
    found: dict[str, BandSource] = {}
    for candidate in sorted(directory.rglob("*")):
        if candidate.suffix.lower() not in {".jp2", ".tif", ".tiff"}:
            continue
        name = band_name_from_filename(candidate)
        if name is None or name in found:
            continue
        found[name] = BandSource(
            name=name,
            path=candidate,
            band_index=1,
            native_resolution_m=NATIVE_RESOLUTION_M.get(name, 10.0),
        )
    return found


def _scan_multiband(path: Path) -> dict[str, BandSource]:
    """Index the bands of a multiband GeoTIFF using its band descriptions.

    Args:
        path: GeoTIFF file.

    Returns:
        Mapping of band name to :class:`BandSource`.
    """
    found: dict[str, BandSource] = {}
    with rasterio.open(path) as src:
        for index, description in enumerate(src.descriptions, start=1):
            if not description:
                continue
            match = BAND_TOKEN.search(description)
            if match is None:
                continue
            name = normalise_band_name(match.group(1))
            found.setdefault(
                name,
                BandSource(
                    name=name,
                    path=path,
                    band_index=index,
                    native_resolution_m=NATIVE_RESOLUTION_M.get(name, 10.0),
                ),
            )
    return found


def discover_bands(sentinel_path: str | Path) -> dict[str, BandSource]:
    """Discover all available Sentinel-2 bands of a product.

    Args:
        sentinel_path: SAFE directory, band directory or multiband GeoTIFF.

    Returns:
        Mapping of canonical band name to :class:`BandSource`.

    Raises:
        FileNotFoundError: If the path does not exist.
    """
    path = Path(sentinel_path)
    if not path.exists():
        raise FileNotFoundError(f"Sentinel-2 product not found: {path}")
    if path.is_dir():
        return _scan_directory(path)
    return _scan_multiband(path)


def select_bands(
    available: dict[str, BandSource],
    requested: Sequence[str],
    excluded: Sequence[str],
) -> list[BandSource]:
    """Select the requested bands, in the requested order.

    Args:
        available: Bands found on disk.
        requested: Band names to keep, in output order.
        excluded: Band names that must never be kept (B01, B10).

    Returns:
        Selected band sources ordered like ``requested``.

    Raises:
        ValueError: If a requested band is excluded or missing.
    """
    excluded_upper = {normalise_band_name(name) for name in excluded}
    selected: list[BandSource] = []
    missing: list[str] = []
    for raw_name in requested:
        name = normalise_band_name(raw_name)
        if name in excluded_upper:
            raise ValueError(f"band {name} is explicitly excluded and cannot be used")
        if name not in available:
            missing.append(name)
            continue
        selected.append(available[name])
    if missing:
        raise ValueError(
            f"requested Sentinel-2 bands not available in product: {missing}"
        )
    return selected


def read_band(source: BandSource) -> tuple[np.ndarray, Affine, CRS, float | None]:
    """Read one band as float32 together with its georeferencing.

    Args:
        source: Band to read.

    Returns:
        Tuple of (array, transform, crs, nodata).
    """
    with rasterio.open(source.path) as src:
        array = src.read(source.band_index).astype(np.float32)
        return array, src.transform, src.crs, src.nodata
