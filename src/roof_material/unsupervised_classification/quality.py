"""Fusion quality metrics and QC visualisations."""

from __future__ import annotations

import base64
import io
from pathlib import Path

# No global ``matplotlib.use("Agg")``: it would break inline figures in notebooks. These figures are
# only encoded to PNG and closed, and matplotlib falls back to Agg by itself when there is no display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rasterio.enums import Resampling

from ..config import CLUSTER_COLORS
from ..logging_utils import get_logger
from .sentinel.resample import TargetGrid, reproject_array

LOGGER = get_logger(__name__)


def _valid_both(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean mask where both arrays are finite."""
    return np.isfinite(a) & np.isfinite(b)


def per_band_correlation(original: np.ndarray, fused_degraded: np.ndarray) -> pd.Series:
    """Pearson correlation per band between original and degraded-fused bands.

    Args:
        original: Array shaped (bands, rows, cols) at Sentinel resolution.
        fused_degraded: Fused bands degraded back to Sentinel resolution, same
            shape as ``original``.

    Returns:
        Series of correlation coefficients indexed by band position.
    """
    correlations = []
    for band in range(original.shape[0]):
        mask = _valid_both(original[band], fused_degraded[band])
        if mask.sum() < 2:
            correlations.append(np.nan)
            continue
        correlations.append(
            float(np.corrcoef(original[band][mask], fused_degraded[band][mask])[0, 1])
        )
    return pd.Series(correlations, name="correlation")


def mean_stddev_diff(original: np.ndarray, fused_degraded: np.ndarray) -> pd.DataFrame:
    """Per-band mean and standard deviation difference between two stacks.

    Args:
        original: Reference bands.
        fused_degraded: Comparable bands to evaluate.

    Returns:
        DataFrame with mean_diff and stddev_diff per band.
    """
    rows = []
    for band in range(original.shape[0]):
        mask = _valid_both(original[band], fused_degraded[band])
        if mask.sum() == 0:
            rows.append({"mean_diff": np.nan, "stddev_diff": np.nan})
            continue
        rows.append({
            "mean_diff": float(np.mean(fused_degraded[band][mask]) - np.mean(original[band][mask])),
            "stddev_diff": float(np.std(fused_degraded[band][mask]) - np.std(original[band][mask])),
        })
    return pd.DataFrame(rows)


def rmse_at_sentinel_resolution(original: np.ndarray, fused_degraded: np.ndarray) -> pd.Series:
    """Per-band RMSE between original and degraded-fused bands.

    Args:
        original: Reference bands at Sentinel resolution.
        fused_degraded: Fused bands degraded to Sentinel resolution.

    Returns:
        Series of RMSE values per band.
    """
    values = []
    for band in range(original.shape[0]):
        mask = _valid_both(original[band], fused_degraded[band])
        if mask.sum() == 0:
            values.append(np.nan)
            continue
        diff = original[band][mask] - fused_degraded[band][mask]
        values.append(float(np.sqrt(np.mean(diff**2))))
    return pd.Series(values, name="rmse")


def mean_spectral_angle(original: np.ndarray, fused_degraded: np.ndarray) -> float:
    """Mean spectral angle (radians) between original and fused spectra.

    Args:
        original: Array shaped (bands, rows, cols).
        fused_degraded: Same-shape array to compare against.

    Returns:
        Mean spectral angle in radians over pixels valid in both.
    """
    mask = np.all(np.isfinite(original), axis=0) & np.all(np.isfinite(fused_degraded), axis=0)
    if mask.sum() == 0:
        return float("nan")
    a = original[:, mask].T
    b = fused_degraded[:, mask].T
    numerator = np.sum(a * b, axis=1)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    denom = np.where(denom == 0, np.nan, denom)
    cos_angle = np.clip(numerator / denom, -1.0, 1.0)
    return float(np.nanmean(np.arccos(cos_angle)))


def percent_valid_pixels(mask: np.ndarray) -> float:
    """Percent of True pixels in a boolean mask."""
    return 100.0 * float(mask.mean()) if mask.size else 0.0


def degrade_to_grid(fused: np.ndarray, fine_grid: TargetGrid, coarse_grid: TargetGrid) -> np.ndarray:
    """Downsample the fused stack back to the Sentinel grid for quality checks.

    Args:
        fused: Fused bands shaped (bands, rows, cols) on ``fine_grid``.
        fine_grid: Grid of ``fused``.
        coarse_grid: Sentinel working grid to degrade onto.

    Returns:
        Array shaped (bands, coarse_grid.height, coarse_grid.width).
    """
    return np.stack([
        reproject_array(band, fine_grid.transform, fine_grid.crs, coarse_grid,
                        resampling=Resampling.average)
        for band in fused
    ])


def build_fusion_quality_report(
    sentinel_original: np.ndarray,
    fused: np.ndarray,
    fine_grid: TargetGrid,
    coarse_grid: TargetGrid,
    valid_mask: np.ndarray,
    band_names: list[str],
    output_directory: str | Path,
) -> pd.DataFrame:
    """Compute and save all fusion quality metrics as one CSV.

    Args:
        sentinel_original: Sentinel bands on ``coarse_grid`` before fusion.
        fused: Fused bands on ``fine_grid``.
        fine_grid: Fine (orthophoto) grid.
        coarse_grid: Sentinel grid.
        valid_mask: Boolean valid-pixel mask on ``fine_grid``.
        band_names: Names of the fused bands.
        output_directory: Destination directory.

    Returns:
        The quality metrics DataFrame, also written to
        ``fusion_quality_report.csv``.
    """
    degraded = degrade_to_grid(fused, fine_grid, coarse_grid)
    correlation = per_band_correlation(sentinel_original, degraded)
    diffs = mean_stddev_diff(sentinel_original, degraded)
    rmse = rmse_at_sentinel_resolution(sentinel_original, degraded)
    angle = mean_spectral_angle(sentinel_original, degraded)
    valid_pct = percent_valid_pixels(valid_mask)

    report = pd.DataFrame({
        "band": band_names,
        "correlation": correlation.to_numpy(),
        "mean_diff": diffs["mean_diff"].to_numpy(),
        "stddev_diff": diffs["stddev_diff"].to_numpy(),
        "rmse": rmse.to_numpy(),
    })
    report["mean_spectral_angle_rad"] = angle
    report["percent_valid_pixels"] = valid_pct

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "fusion_quality_report.csv"
    report.to_csv(path, index=False)
    LOGGER.info("wrote fusion quality report to %s", path)
    return report


def _fig_to_base64(fig: plt.Figure) -> str:
    """Encode a matplotlib figure as a base64 JPEG data URI."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="jpeg", bbox_inches="tight", dpi=110, facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _normalize_rgb(rgb: np.ndarray) -> np.ndarray:
    """Stretch an RGB stack to [0, 1] for display, ignoring NoData."""
    out = np.zeros_like(rgb, dtype=np.float32)
    for i in range(3):
        band = rgb[i]
        finite = np.isfinite(band)
        if not finite.any():
            continue
        low, high = np.nanpercentile(band[finite], [2, 98])
        if high <= low:
            high = low + 1.0
        out[i] = np.clip((band - low) / (high - low), 0, 1)
    return out


def center_crop(array: np.ndarray, fraction: float = 0.25) -> np.ndarray:
    """Crop a centred square detail window out of a (bands, rows, cols) array.

    Args:
        array: Array shaped (bands, rows, cols).
        fraction: Fraction of the shorter spatial dimension to keep as the
            crop's side length, e.g. 0.25 keeps a quarter-size centred crop.

    Returns:
        The cropped array, same number of bands.
    """
    _, rows, cols = array.shape
    side = max(int(round(min(rows, cols) * fraction)), 1)
    row0 = max((rows - side) // 2, 0)
    col0 = max((cols - side) // 2, 0)
    return array[:, row0:row0 + side, col0:col0 + side]


def plot_rgb_composite(rgb: np.ndarray, title: str) -> str:
    """Render an RGB composite (masking NoData) as a base64 PNG.

    Args:
        rgb: Array shaped (3, rows, cols).
        title: Plot title.

    Returns:
        Base64 PNG data URI.
    """
    display = np.transpose(_normalize_rgb(rgb), (1, 2, 0))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(display)
    ax.set_title(title)
    ax.axis("off")
    return _fig_to_base64(fig)


def plot_cluster_map(cluster_raster: np.ndarray, title: str = "Cluster map") -> str:
    """Render a cluster raster with a categorical colormap.

    Uses :data:`CLUSTER_COLORS` -- shades of orange, purple, gold, magenta,
    brown and amber -- instead of a default qualitative colormap, since
    those default palettes include red/green/blue/black tones that are hard
    to distinguish from satellite-imagery colours (vegetation, water,
    shadow, bare soil) when this map is viewed next to the basemap.

    Args:
        cluster_raster: Integer raster, -1 = nodata.
        title: Plot title.

    Returns:
        Base64 JPEG data URI.
    """
    from matplotlib.colors import BoundaryNorm, ListedColormap

    display = np.ma.masked_less(cluster_raster, 0)
    # Size the colormap/colorbar to the clusters actually present (e.g. 4),
    # not the full CLUSTER_COLORS palette (6) -- otherwise the colorbar gets
    # extra unused categories and non-integer tick labels (0.5, 1.5, ...)
    # for what are always integer cluster ids.
    n_clusters = int(display.max()) + 1 if display.count() > 0 else len(CLUSTER_COLORS)
    cmap = ListedColormap(CLUSTER_COLORS[:n_clusters])
    norm = BoundaryNorm(np.arange(-0.5, n_clusters + 0.5), cmap.N)
    fig, ax = plt.subplots(figsize=(5, 5))
    image = ax.imshow(display, cmap=cmap, norm=norm)
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(image, ax=ax, shrink=0.7, ticks=range(n_clusters))
    return _fig_to_base64(fig)


def plot_cluster_histogram(cluster_raster: np.ndarray) -> str:
    """Render a histogram of pixel counts per cluster.

    Args:
        cluster_raster: Integer cluster raster, -1 = nodata.

    Returns:
        Base64 PNG data URI.
    """
    values = cluster_raster[cluster_raster >= 0].astype(np.int64)
    fig, ax = plt.subplots(figsize=(5, 3))
    if values.size:
        counts = np.bincount(values)
        ax.bar(range(len(counts)), counts, color="#4C72B0")
    ax.set_xlabel("cluster id")
    ax.set_ylabel("pixel count")
    ax.set_title("Pixels per cluster")
    return _fig_to_base64(fig)


def plot_spectral_centroids(centroids: pd.DataFrame) -> str:
    """Render cluster centroid spectral signatures.

    Args:
        centroids: DataFrame indexed by cluster id, columns are band names.

    Returns:
        Base64 PNG data URI.
    """
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for cluster_id, row in centroids.iterrows():
        ax.plot(centroids.columns, row.to_numpy(), marker="o", label=f"cluster {cluster_id}")
    ax.set_xlabel("band")
    ax.set_ylabel("value")
    ax.set_title("Cluster spectral centroids")
    ax.legend(fontsize="x-small")
    ax.tick_params(axis="x", rotation=45)
    return _fig_to_base64(fig)
