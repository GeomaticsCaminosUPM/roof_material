"""Per-building material index of the roof (zonal median over the roof pixels).

Only indices that follow the material, not the paint, the light, the water content or the
vegetation nearby, are kept. With Sentinel-2 bands that is one: the SWIR1 / SWIR2 ratio
(``rs_clayRatio``). See the roof docs (naming page) for why the others were removed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Sentinel-2 bands of the fused raster, in order (see ``fused_bands.tif`` band descriptions).
SENTINEL_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]

#: Pixels with a SWIR reflectance below this are too dark (deep shade, water) for a stable ratio.
MIN_SWIR_REFLECTANCE = 0.03


def _pixel_clay_ratio(fused: np.ndarray, band_names: list[str] | None, min_reflectance: float) -> np.ndarray | None:
    """Per-pixel B11 / B12 (NaN where either band is below ``min_reflectance``); None without both bands."""
    names = band_names or SENTINEL_BANDS[: fused.shape[0]]
    bands = {n: b.astype("float32") for n, b in zip(names, fused)}
    if not {"B11", "B12"} <= bands.keys():
        return None
    b11, b12 = bands["B11"], bands["B12"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((b11 >= min_reflectance) & (b12 >= min_reflectance), b11 / b12, np.nan)


def compute_roof_spectra(
    id_raster: np.ndarray,
    fused: np.ndarray,
    building_ids: list[int],
    band_names: list[str] | None = None,
    min_reflectance: float = MIN_SWIR_REFLECTANCE,
) -> pd.DataFrame:
    """Material index of each building's roof.

    ``rs_clayRatio`` is the **median over the roof pixels of the per-pixel ratio B11 / B12**
    (about 1.61 and 2.19 micrometres, surface reflectance). A ratio of two bands cancels any common
    brightness factor (sun angle, shade, roof slope), the SWIR bands carry the substrate rather than
    the paint, and the median ignores mixed edge pixels. It is about 1 for flat spectra (metal, asphalt)
    and above about 1.15 where the 2.2 micrometre absorption of fired clay, cement or concrete shows.

    Args:
        id_raster: Building id raster (-1 outside footprints), same grid as the other rasters.
        fused: Gram-Schmidt fused Sentinel-2 bands, shape (n_bands, rows, cols), reflectance 0-1.
        building_ids: Ids expected in the output (buildings without valid pixels get NaN).
        band_names: Names of the ``fused`` bands (default: the 11 Sentinel-2 bands).
        min_reflectance: Pixels where B11 or B12 is below this are ignored.

    Returns:
        DataFrame with ``building_id`` and ``rs_clayRatio`` (the column is absent without B11 and B12).
    """
    ids_sorted = np.asarray(sorted(set(int(i) for i in building_ids)))
    index = np.full(int(max(id_raster.max(), ids_sorted.max(initial=0))) + 2, -1, dtype=np.int64)
    index[ids_sorted] = np.arange(len(ids_sorted))
    idx = np.where(id_raster >= 0, index[np.clip(id_raster, 0, None)], -1).ravel()
    out = {"building_id": ids_sorted}
    ratio = _pixel_clay_ratio(fused, band_names, min_reflectance)
    if ratio is not None:
        r = ratio.ravel()
        ok = (idx >= 0) & np.isfinite(r)
        med = pd.Series(r[ok]).groupby(idx[ok]).median()
        values = np.full(len(ids_sorted), np.nan)
        values[med.index.to_numpy()] = med.to_numpy()
        out["rs_clayRatio"] = values
    return pd.DataFrame(out)


def spectral_index_rasters(
    fused: np.ndarray, band_names: list[str] | None = None, min_reflectance: float = MIN_SWIR_REFLECTANCE
) -> dict[str, np.ndarray]:
    """Per-pixel ``rs_clayRatio`` of the fused bands (the quantity whose roof median is the column).

    Args:
        fused: Gram-Schmidt fused Sentinel-2 bands, shape (n_bands, rows, cols), reflectance 0-1.
        band_names: Names of the ``fused`` bands (default: the Sentinel-2 bands in order).
        min_reflectance: Pixels where B11 or B12 is below this are NaN.

    Returns:
        ``{"rs_clayRatio": (rows, cols)}``, empty when B11 or B12 is missing.
    """
    ratio = _pixel_clay_ratio(fused, band_names, min_reflectance)
    return {} if ratio is None else {"rs_clayRatio": ratio}
