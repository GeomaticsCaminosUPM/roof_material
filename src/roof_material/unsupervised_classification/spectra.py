"""Per-building spectral columns of the roof (zonal median over the roof pixels).

Default columns are the material related ones that do not follow brightness: ``rs_clayRatio``,
``rs_ndbi`` and ``rs_spectralFlatness``. Others (albedo, NDVI, brightness, single bands) are opt-in
through ``columns``. Inputs are surface reflectance, ``(DN + offset) / 10000`` with offset -1000 for
processing baseline 04.00 or later, applied by the downloader before the bands reach this module.

Sources:

- NDBI = (SWIR1 - NIR) / (SWIR1 + NIR), Zha, Gu and Wang (2003), Int. J. Remote Sensing 24(3), 583-594
  (Landsat TM band 5 and band 4). Here SWIR1 is Sentinel-2 B11 and NIR is B08.
- Clay ratio SWIR1 / SWIR2, the clay-mineral band ratio of Sabins (1999), Ore Geology Reviews 14, 157-183
  (Landsat TM band 5 / band 7). Here B11 / B12.
- NDVI = (NIR - Red) / (NIR + Red), Rouse et al. (1974), NASA/GSFC Type III Final Report. Here B08 and B04.
- Spectral flatness is defined here as the standard deviation of the band reflectances of a pixel divided
  by their mean (a coefficient of variation over the bands). It is 0 for a flat spectrum and grows with
  the slope of the spectrum. A common brightness factor cancels. It is not the Wiener entropy.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

#: Sentinel-2 bands of the fused raster, in order (see ``fused_bands.tif`` band descriptions).
SENTINEL_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]

#: Pixels with a SWIR reflectance below this are too dark (deep shade, water) for a stable ratio.
MIN_SWIR_REFLECTANCE = 0.03

#: Columns written when ``columns`` is not given.
DEFAULT_COLUMNS = ("rs_clayRatio", "rs_ndbi", "rs_spectralFlatness")

#: Opt-in columns besides ``rs_<band>`` (mean reflectance of one band, for example ``rs_B11``).
EXTRA_COLUMNS = ("rs_swirAlbedo", "rs_ndvi", "rs_brightness")

#: Columns that ``spectral_index_rasters`` can map over the whole AOI.
INDEX_COLUMNS = ("rs_clayRatio", "rs_ndbi", "rs_spectralFlatness", "rs_swirAlbedo", "rs_ndvi", "rs_brightness")


def _norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalised difference (a - b) / (a + b), NaN where the sum is not positive."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((a + b) > 0, (a - b) / (a + b), np.nan)


def resolve_columns(columns) -> list[str]:
    """Validate a ``columns`` request.

    Args:
        columns: None (the three defaults), ``"all"`` (defaults, extras and every ``rs_<band>``), or a
            list of column names.

    Returns:
        The column names, in order.

    Raises:
        ValueError: On an unknown name.
    """
    if columns is None:
        return list(DEFAULT_COLUMNS)
    if isinstance(columns, str):
        if columns != "all":
            raise ValueError("columns must be None, 'all' or a list of names")
        return [*DEFAULT_COLUMNS, *EXTRA_COLUMNS, *(f"rs_{b}" for b in SENTINEL_BANDS)]
    valid = {*DEFAULT_COLUMNS, *EXTRA_COLUMNS, *(f"rs_{b}" for b in SENTINEL_BANDS)}
    bad = [c for c in columns if c not in valid]
    if bad:
        raise ValueError(f"unknown columns {bad}; choose from {sorted(valid)}")
    return list(dict.fromkeys(columns))


def _pixel_columns(
    fused: np.ndarray, band_names: list[str] | None, wanted: list[str], min_reflectance: float
) -> dict[str, np.ndarray]:
    """Per-pixel value of every wanted column that the available bands allow."""
    names = band_names or SENTINEL_BANDS[: fused.shape[0]]
    bands = {n: b.astype("float32") for n, b in zip(names, fused)}
    out: dict[str, np.ndarray] = {}
    for col in wanted:
        if col == "rs_clayRatio" and {"B11", "B12"} <= bands.keys():
            b11, b12 = bands["B11"], bands["B12"]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[col] = np.where((b11 >= min_reflectance) & (b12 >= min_reflectance), b11 / b12, np.nan)
        elif col == "rs_ndbi" and {"B08", "B11"} <= bands.keys():
            out[col] = _norm_diff(bands["B11"], bands["B08"])
        elif col == "rs_spectralFlatness":
            stack = np.stack(list(bands.values()))
            with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(stack, axis=0)
                out[col] = np.where(mean > 0, np.nanstd(stack, axis=0) / mean, np.nan)
        elif col == "rs_swirAlbedo" and {"B11", "B12"} <= bands.keys():
            out[col] = (bands["B11"] + bands["B12"]) / 2
        elif col == "rs_ndvi" and {"B04", "B08"} <= bands.keys():
            out[col] = _norm_diff(bands["B08"], bands["B04"])
        elif col == "rs_brightness" and {"B02", "B03", "B04"} <= bands.keys():
            out[col] = (bands["B02"] + bands["B03"] + bands["B04"]) / 3
        elif col.startswith("rs_B") and col[3:] in bands:
            out[col] = bands[col[3:]]
    return out


def compute_roof_spectra(
    id_raster: np.ndarray,
    fused: np.ndarray,
    building_ids: list[int],
    band_names: list[str] | None = None,
    min_reflectance: float = MIN_SWIR_REFLECTANCE,
    columns=None,
) -> pd.DataFrame:
    """Spectral columns of each building's roof, as the median over its pixels.

    Each column is computed per pixel and then reduced by the median, which ignores mixed edge pixels.
    A ratio of bands cancels any common brightness factor (sun angle, shade, roof slope).

    - ``rs_clayRatio``: B11 / B12 (about 1.61 and 2.19 micrometres). About 1 for flat spectra (metal,
      asphalt), above about 1.15 where the 2.2 micrometre absorption of fired clay, cement or concrete shows.
      Pixels with B11 or B12 below ``min_reflectance`` are ignored.
    - ``rs_ndbi``: (B11 - B08) / (B11 + B08), range -1 to 1.
    - ``rs_spectralFlatness``: standard deviation over the bands divided by their mean, 0 for a flat spectrum.
    - Opt-in: ``rs_swirAlbedo`` (mean of B11 and B12), ``rs_ndvi`` ((B08 - B04) / (B08 + B04)),
      ``rs_brightness`` (mean of B02, B03 and B04) and ``rs_<band>`` (for example ``rs_B11``). These follow
      paint, shade or vegetation.

    Args:
        id_raster: Building id raster (-1 outside footprints), same grid as the other rasters.
        fused: Gram-Schmidt fused Sentinel-2 bands, shape (n_bands, rows, cols), reflectance 0-1.
        building_ids: Ids expected in the output (buildings without valid pixels get NaN).
        band_names: Names of the ``fused`` bands (default: the 11 Sentinel-2 bands).
        min_reflectance: Pixels where B11 or B12 is below this are ignored by ``rs_clayRatio``.
        columns: None for the three defaults, ``"all"``, or a list of column names (see :func:`resolve_columns`).

    Returns:
        DataFrame with ``building_id`` and the requested columns the bands allow.
    """
    wanted = resolve_columns(columns)
    ids_sorted = np.asarray(sorted(set(int(i) for i in building_ids)))
    index = np.full(int(max(id_raster.max(), ids_sorted.max(initial=0))) + 2, -1, dtype=np.int64)
    index[ids_sorted] = np.arange(len(ids_sorted))
    idx = np.where(id_raster >= 0, index[np.clip(id_raster, 0, None)], -1).ravel()
    out = {"building_id": ids_sorted}
    for name, arr in _pixel_columns(fused, band_names, wanted, min_reflectance).items():
        r = arr.ravel()
        ok = (idx >= 0) & np.isfinite(r)
        med = pd.Series(r[ok]).groupby(idx[ok]).median()
        values = np.full(len(ids_sorted), np.nan)
        values[med.index.to_numpy()] = med.to_numpy()
        out[name] = values
    return pd.DataFrame(out)


def spectral_index_rasters(
    fused: np.ndarray,
    band_names: list[str] | None = None,
    min_reflectance: float = MIN_SWIR_REFLECTANCE,
    columns=None,
) -> dict[str, np.ndarray]:
    """Per-pixel rasters of the index columns (the quantities whose roof median is the column).

    Args:
        fused: Gram-Schmidt fused Sentinel-2 bands, shape (n_bands, rows, cols), reflectance 0-1.
        band_names: Names of the ``fused`` bands (default: the Sentinel-2 bands in order).
        min_reflectance: Pixels where B11 or B12 is below this are NaN in ``rs_clayRatio``.
        columns: As in :func:`compute_roof_spectra`. Single band columns are not mapped.

    Returns:
        ``{column: (rows, cols)}`` for the columns the bands allow.
    """
    wanted = [c for c in resolve_columns(columns) if c in INDEX_COLUMNS]
    return _pixel_columns(fused, band_names, wanted, min_reflectance)
