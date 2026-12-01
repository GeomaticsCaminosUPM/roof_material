"""Unsupervised K-means classification restricted to the building mask."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ..config import ClassificationConfig
from ..logging_utils import get_logger

LOGGER = get_logger(__name__)

CLUSTER_NODATA = -1


@dataclass(frozen=True)
class ClusteringResult:
    """Fitted K-means model and derived products.

    Attributes:
        model: Fitted (MiniBatch)KMeans estimator.
        scaler: Fitted StandardScaler, or None when standardization is off.
        cluster_raster: Full-grid integer raster of cluster ids (-1 outside).
        centroids: DataFrame of cluster centroids in original band units.
        band_names: Order of bands used to fit the model.
        diagnostics: DataFrame with one row per tested cluster count.
        n_clusters: Number of clusters actually fit (equal to
            ``config.final_cluster_count``, or the auto-selected count when
            that was ``None``).
    """

    model: KMeans | MiniBatchKMeans
    scaler: StandardScaler | None
    cluster_raster: np.ndarray
    centroids: pd.DataFrame
    band_names: list[str]
    diagnostics: pd.DataFrame
    n_clusters: int


def extract_training_pixels(
    fused: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Extract the pixels used to fit K-means as a (n_samples, n_bands) matrix.

    Args:
        fused: Array shaped (n_bands, rows, cols).
        mask: Boolean mask of pixels to use.

    Returns:
        Array shaped (n_samples, n_bands), finite values only.
    """
    n_bands = fused.shape[0]
    pixels = fused.reshape(n_bands, -1).T
    flat_mask = mask.reshape(-1)
    pixels = pixels[flat_mask]
    finite = np.all(np.isfinite(pixels), axis=1)
    return pixels[finite]


def _sample_pixels(
    pixels: np.ndarray, max_pixels: int, seed: int
) -> np.ndarray:
    """Draw a reproducible sample of pixels when the volume is too large.

    Args:
        pixels: Array shaped (n_samples, n_bands).
        max_pixels: Maximum number of pixels to keep.
        seed: Random seed for reproducibility.

    Returns:
        Possibly-subsampled array.
    """
    if pixels.shape[0] <= max_pixels:
        return pixels
    rng = np.random.default_rng(seed)
    indices = rng.choice(pixels.shape[0], size=max_pixels, replace=False)
    return pixels[indices]


def run_diagnostics(
    pixels: np.ndarray, cluster_counts: list[int], seed: int, max_silhouette_samples: int = 5000
) -> pd.DataFrame:
    """Fit exploratory K-means models for several cluster counts.

    Args:
        pixels: Standardized training pixels.
        cluster_counts: Candidate numbers of clusters.
        seed: Random seed.
        max_silhouette_samples: Sample size for the silhouette metric.

    Returns:
        DataFrame with inertia, silhouette score and cluster sizes per count.
    """
    rows = []
    rng = np.random.default_rng(seed)
    for k in cluster_counts:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=15)
        labels = model.fit_predict(pixels)
        if pixels.shape[0] > max_silhouette_samples:
            idx = rng.choice(pixels.shape[0], size=max_silhouette_samples, replace=False)
            score = silhouette_score(pixels[idx], labels[idx])
        else:
            score = silhouette_score(pixels, labels)
        sizes = np.bincount(labels, minlength=k)
        rows.append({
            "n_clusters": k,
            "inertia": model.inertia_,
            "silhouette_score": score,
            "cluster_sizes": ",".join(str(s) for s in sizes),
            "percent_largest_cluster": 100.0 * float(sizes.max()) / sizes.sum(),
        })
    return pd.DataFrame(rows)


def select_optimal_cluster_count(diagnostics: pd.DataFrame) -> int:
    """Pick the diagnostic cluster count with the highest silhouette score.

    Args:
        diagnostics: Table produced by :func:`run_diagnostics`, with columns
            ``n_clusters`` and ``silhouette_score``.

    Returns:
        The ``n_clusters`` value achieving the best silhouette score.

    Raises:
        ValueError: If ``diagnostics`` is empty.
    """
    if diagnostics.empty:
        raise ValueError("cannot auto-select a cluster count from empty diagnostics")
    best_row = diagnostics.loc[diagnostics["silhouette_score"].idxmax()]
    return int(best_row["n_clusters"])


def _predict_over_mask(
    fused: np.ndarray,
    mask: np.ndarray,
    model: KMeans | MiniBatchKMeans,
    scaler: StandardScaler | None,
) -> np.ndarray:
    """Predict cluster labels for every finite pixel inside ``mask``.

    Args:
        fused: Fused bands shaped (n_bands, rows, cols).
        mask: Boolean mask of pixels to predict for (need not be the mask
            the model was fit on -- see :func:`predict_full_extent`).
        model: A fitted KMeans/MiniBatchKMeans.
        scaler: The StandardScaler fit alongside ``model``, or None.

    Returns:
        Full-grid integer raster of cluster ids (``CLUSTER_NODATA`` outside
        ``mask`` or where any band is non-finite).
    """
    pixels = extract_training_pixels(fused, mask)
    normalized = scaler.transform(pixels) if scaler is not None else pixels
    labels = model.predict(normalized)

    cluster_raster = np.full(mask.shape, CLUSTER_NODATA, dtype=np.int32)
    flat_mask = mask.reshape(-1)
    finite_positions = np.where(flat_mask)[0]
    finite_of_finite = np.all(np.isfinite(fused.reshape(fused.shape[0], -1).T[flat_mask]), axis=1)
    target_positions = finite_positions[finite_of_finite]
    flat_raster = cluster_raster.reshape(-1)
    flat_raster[target_positions] = labels
    return flat_raster.reshape(mask.shape)


def predict_full_extent(fused: np.ndarray, valid_mask: np.ndarray, result: "ClusteringResult") -> np.ndarray:
    """Predict cluster labels over every valid image pixel, not just the
    building mask the model was fit on.

    Reuses ``result.model``/``result.scaler`` as-is -- nothing about how
    the model was fit changes, this only widens what gets predicted and
    written out afterward. Purely for a nicer-looking, hole-free cluster
    map; every statistic and per-building classification continues to use
    the masked raster from :func:`fit_kmeans`.

    Args:
        fused: Fused bands shaped (n_bands, rows, cols).
        valid_mask: Boolean mask of every pixel with finite data (e.g. the
            AOI's own nodata mask), typically much larger than the
            building mask.
        result: The :class:`ClusteringResult` from :func:`fit_kmeans`.

    Returns:
        Full-grid integer raster of cluster ids (``CLUSTER_NODATA`` where
        ``valid_mask`` is False or any band is non-finite).
    """
    return _predict_over_mask(fused, valid_mask, result.model, result.scaler)


def fit_kmeans(
    fused: np.ndarray,
    mask: np.ndarray,
    band_names: list[str],
    config: ClassificationConfig,
    run_diagnostics_flag: bool = True,
) -> ClusteringResult:
    """Fit the final K-means model restricted to the mask.

    Args:
        fused: Fused bands shaped (n_bands, rows, cols).
        mask: Boolean mask of pixels usable for classification.
        band_names: Names of the fused bands, in order.
        config: Classification configuration. When
            ``config.final_cluster_count`` is None, diagnostics are always
            run (regardless of ``run_diagnostics_flag``) and the cluster
            count with the best silhouette score is used.
        run_diagnostics_flag: Whether to also fit the diagnostic cluster
            counts (3/4/5 by default) when ``final_cluster_count`` is fixed.

    Returns:
        The :class:`ClusteringResult`.
    """
    pixels = extract_training_pixels(fused, mask)
    min_required = config.final_cluster_count or min(config.diagnostic_cluster_counts)
    if pixels.shape[0] < min_required:
        raise ValueError(
            f"only {pixels.shape[0]} valid pixels available, need at least "
            f"{min_required}"
        )

    scaler = StandardScaler() if config.standardize_bands else None
    normalized = scaler.fit_transform(pixels) if scaler is not None else pixels

    diagnostics = (
        run_diagnostics(normalized, config.diagnostic_cluster_counts, config.random_seed)
        if run_diagnostics_flag or config.final_cluster_count is None
        else pd.DataFrame()
    )

    if config.final_cluster_count is None:
        n_clusters = select_optimal_cluster_count(diagnostics)
        LOGGER.info("auto-selected %d clusters (highest silhouette score)", n_clusters)
    else:
        n_clusters = config.final_cluster_count

    training = _sample_pixels(normalized, config.maximum_training_pixels, config.random_seed)
    use_minibatch = (
        config.use_minibatch_above_limit
        and normalized.shape[0] > config.maximum_training_pixels
    )
    if use_minibatch:
        model = MiniBatchKMeans(
            n_clusters=n_clusters,
            max_iter=config.maximum_iterations,
            n_init=config.n_init,
            random_state=config.random_seed,
            batch_size=min(4096, training.shape[0]),
        )
    else:
        model = KMeans(
            n_clusters=n_clusters,
            max_iter=config.maximum_iterations,
            n_init=config.n_init,
            random_state=config.random_seed,
        )
    model.fit(training)
    LOGGER.info(
        "K-means fitted: %d clusters on %d training pixels (of %d total)",
        n_clusters, training.shape[0], normalized.shape[0],
    )

    cluster_raster = _predict_over_mask(fused, mask, model, scaler)

    centroids_scaled = model.cluster_centers_
    centroids_original = (
        scaler.inverse_transform(centroids_scaled) if scaler is not None else centroids_scaled
    )
    centroids = pd.DataFrame(centroids_original, columns=band_names)
    centroids.index.name = "cluster"

    return ClusteringResult(
        model=model, scaler=scaler, cluster_raster=cluster_raster,
        centroids=centroids, band_names=band_names, diagnostics=diagnostics,
        n_clusters=n_clusters,
    )


def save_clustering_artifacts(result: ClusteringResult, output_directory: str | Path) -> dict[str, Path]:
    """Persist the K-means model, scaler and centroid table.

    Args:
        result: Fitted clustering result.
        output_directory: Destination directory.

    Returns:
        Mapping of artifact name to written path.
    """
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "kmeans_model.joblib"
    scaler_path = directory / "kmeans_scaler.joblib"
    centroids_path = directory / "cluster_centroids.csv"
    diagnostics_path = directory / "kmeans_diagnostics.csv"

    joblib.dump(result.model, model_path)
    if result.scaler is not None:
        joblib.dump(result.scaler, scaler_path)
    result.centroids.to_csv(centroids_path)
    if not result.diagnostics.empty:
        result.diagnostics.to_csv(diagnostics_path, index=False)
    return {
        "model": model_path,
        "scaler": scaler_path,
        "centroids": centroids_path,
        "diagnostics": diagnostics_path,
    }
