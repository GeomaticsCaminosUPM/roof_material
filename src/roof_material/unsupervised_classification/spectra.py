"""Per-building roof colour, brightness and spectral values (zonal means over the roof pixels)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

#: Sentinel-2 bands of the fused raster, in order (see ``fused_bands.tif`` band descriptions).
SENTINEL_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]


def _zonal_mean(ids: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """Mean of ``values`` per id index (NaN pixels ignored; NaN result when no valid pixel)."""
    ok = (ids >= 0) & np.isfinite(values)
    sums = np.bincount(ids[ok], weights=values[ok], minlength=n)
    counts = np.bincount(ids[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def _norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalised difference (a - b) / (a + b), NaN where the sum is not positive."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((a + b) > 0, (a - b) / (a + b), np.nan)


def compute_roof_spectra(
    id_raster: np.ndarray,
    ortho_rgb: np.ndarray,
    fused: np.ndarray,
    building_ids: list[int],
    band_names: list[str] | None = None,
    include_bands: bool = False,
    include_visible: bool = False,
) -> pd.DataFrame:
    """Material-oriented spectral indices of each building's roof (zonal means of its pixels).

    The defaults use the near- and shortwave-infrared bands, which depend on the roofing material
    (mineralogy, moisture, metal) far more than on the paint colour that dominates the visible bands.

    Args:
        id_raster: Building id raster (-1 outside footprints), same grid as the other rasters.
        ortho_rgb: Orthophoto, shape (3, rows, cols) in red, green, blue order (0-1 or 0-255).
        fused: Gram-Schmidt fused Sentinel-2 bands, shape (n_bands, rows, cols), reflectance 0-1.
        building_ids: Ids expected in the output (buildings without valid pixels get NaN).
        band_names: Names of the ``fused`` bands (default: the 11 Sentinel-2 bands).
        include_bands: Also return the mean reflectance of every band as ``roof_<band>``.
        include_visible: Also return ``roof_brightness`` (mean of red, green and blue, 0-255) and
            ``roof_ndvi``; these depend on paint and shading, so they are off by default.

    Returns:
        DataFrame with ``building_id`` and

        - ``roof_swir_albedo``: mean reflectance of B11 and B12 (about 1.6 and 2.2 micrometres),
          0 to 1; low for dark asphalt and wet or bituminous surfaces, high for bright concrete and
          bare metal;
        - ``roof_ndbi``: (B11 - B08) / (B11 + B08), built-up / dry-mineral surfaces versus
          vegetation and dark bitumen, range -1 to 1;
        - ``roof_clay_ratio``: B11 / B12, the clay-mineral ratio; about 1 for flat spectra (metal,
          asphalt) and above about 1.15 where the 2.2 micrometre absorption of fired clay, cement
          and concrete shows;
        - ``roof_spectral_flatness``: standard deviation of the band means divided by their mean;
          near 0 for grey, flat spectra and larger for strongly sloped ones;
        - optional ``roof_brightness``, ``roof_ndvi`` and ``roof_<band>``.
    """
    ids_sorted = np.asarray(sorted(set(int(i) for i in building_ids)))
    index = np.full(int(max(id_raster.max(), ids_sorted.max(initial=0))) + 2, -1, dtype=np.int64)
    index[ids_sorted] = np.arange(len(ids_sorted))
    idx = np.where(id_raster >= 0, index[np.clip(id_raster, 0, None)], -1).ravel()
    n = len(ids_sorted)

    names = band_names or SENTINEL_BANDS[: fused.shape[0]]
    bands = {name: _zonal_mean(idx, band.ravel().astype(float), n) for name, band in zip(names, fused)}

    out = {"building_id": ids_sorted}
    if {"B11", "B12"} <= bands.keys():
        out["roof_swir_albedo"] = (bands["B11"] + bands["B12"]) / 2
        with np.errstate(invalid="ignore", divide="ignore"):
            out["roof_clay_ratio"] = np.where(bands["B12"] > 0, bands["B11"] / bands["B12"], np.nan)
    if {"B08", "B11"} <= bands.keys():
        out["roof_ndbi"] = _norm_diff(bands["B11"], bands["B08"])
    stack = np.array(list(bands.values()))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # buildings without valid pixels are all-NaN
        out["roof_spectral_flatness"] = np.nanstd(stack, axis=0) / np.nanmean(stack, axis=0)
    if include_visible:
        rgb = ortho_rgb.astype(float)
        if np.nanmax(rgb) <= 1.5:
            rgb = rgb * 255.0
        out["roof_brightness"] = np.nanmean([_zonal_mean(idx, b.ravel(), n) for b in rgb[:3]], axis=0)
        if {"B04", "B08"} <= bands.keys():
            out["roof_ndvi"] = _norm_diff(bands["B08"], bands["B04"])
    if include_bands:
        out.update({f"roof_{k}": v for k, v in bands.items()})
    return pd.DataFrame(out)
