"""Gram-Schmidt spectral sharpening (pan-sharpening) of Sentinel-2 with a
high-resolution orthophoto band.

Spatial detail in the fused product comes from the orthophoto; spectral
information comes from Sentinel-2. Resampling Sentinel-2 onto the orthophoto
grid does not by itself create new spatial detail -- only the Gram-Schmidt
substitution of the first component does that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.exposure import match_histograms

from ..logging_utils import get_logger

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class GramSchmidtResult:
    """Output of the Gram-Schmidt fusion.

    Attributes:
        fused: Array shaped (n_bands, rows, cols) at high resolution.
        valid_mask: Boolean mask of pixels valid in both inputs.
        synthetic_pan: The synthetic low-resolution panchromatic band used.
    """

    fused: np.ndarray
    valid_mask: np.ndarray
    synthetic_pan: np.ndarray


def build_synthetic_pan(
    multispectral: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Build a synthetic panchromatic band as a weighted mean of MS bands.

    Args:
        multispectral: Array shaped (n_bands, rows, cols), already resampled
            onto the high-resolution grid.
        weights: Optional per-band weights; defaults to equal weights.

    Returns:
        Array shaped (rows, cols).
    """
    n_bands = multispectral.shape[0]
    w = np.ones(n_bands) / n_bands if weights is None else np.asarray(weights)
    w = w / w.sum()
    return np.tensordot(w, multispectral, axes=(0, 0))


def _gram_schmidt_forward(
    components: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonalise a stack of images with the classical Gram-Schmidt process.

    The first "component" is expected to be the synthetic pan band; the
    following ones are the multispectral bands. Each is treated as a vector
    of pixel values.

    Args:
        components: Array shaped (n, rows, cols); component 0 is the pan band.

    Returns:
        Tuple of (orthogonal components shaped like ``components``,
        coefficient matrix used to invert the transform).
    """
    n = components.shape[0]
    flat = components.reshape(n, -1).astype(np.float64)
    ortho = np.zeros_like(flat)
    coeffs = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        vector = flat[i].copy()
        for j in range(i):
            denom = np.dot(ortho[j], ortho[j])
            projection = np.dot(vector, ortho[j]) / denom if denom > 0 else 0.0
            coeffs[i, j] = projection
            vector = vector - projection * ortho[j]
        ortho[i] = vector
        coeffs[i, i] = 1.0
    return ortho.reshape(components.shape), coeffs


def _gram_schmidt_inverse(
    ortho: np.ndarray, coeffs: np.ndarray
) -> np.ndarray:
    """Invert the Gram-Schmidt transform given the orthogonal basis and coeffs.

    Args:
        ortho: Orthogonal components, possibly with component 0 replaced.
        coeffs: Lower-triangular coefficient matrix from the forward pass.

    Returns:
        Reconstructed original-space components.
    """
    n = ortho.shape[0]
    flat_ortho = ortho.reshape(n, -1).astype(np.float64)
    flat_out = np.zeros_like(flat_ortho)
    for i in range(n):
        vector = flat_ortho[i].copy()
        for j in range(i):
            vector = vector + coeffs[i, j] * flat_ortho[j]
        flat_out[i] = vector
    return flat_out.reshape(ortho.shape)


def gram_schmidt_spectral_sharpening(
    multispectral: np.ndarray,
    high_resolution_band: np.ndarray,
    masks: np.ndarray,
) -> GramSchmidtResult:
    """Fuse Sentinel-2 bands with a high-resolution band via Gram-Schmidt.

    Steps: (1) the caller must already have resampled ``multispectral`` onto
    the ``high_resolution_band`` grid; (2) a synthetic low-resolution pan band
    is built here from the resampled bands; (3) the high-resolution band is
    radiometrically matched to that synthetic pan band's range with histogram
    matching; (4) the classical Gram-Schmidt transform is applied to
    [synthetic_pan, ``*multispectral``]; (5) component 0 is replaced by the
    matched high-resolution band; (6) the inverse transform reconstructs the
    fused multispectral bands, which now carry the spatial detail of the
    orthophoto and the spectral content of Sentinel-2; (7) the NoData mask is
    restored.

    This is a real Gram-Schmidt orthogonalisation, not band concatenation.

    Args:
        multispectral: Array shaped (n_bands, rows, cols), resampled onto the
            high-resolution grid, reflectance-like float values.
        high_resolution_band: Array shaped (rows, cols), e.g. orthophoto red.
        masks: Boolean array shaped (rows, cols); True where both inputs are
            valid.

    Returns:
        A :class:`GramSchmidtResult` with the fused bands.
    """
    if multispectral.ndim != 3:
        raise ValueError("multispectral must be shaped (bands, rows, cols)")
    if high_resolution_band.shape != multispectral.shape[1:]:
        raise ValueError("high_resolution_band must match the MS spatial shape")

    fill = np.where(masks, multispectral, 0.0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    hr_fill = np.where(masks, high_resolution_band, 0.0)
    hr_fill = np.where(np.isfinite(hr_fill), hr_fill, 0.0)

    synthetic_pan = build_synthetic_pan(fill)

    valid_vals = hr_fill[masks]
    pan_valid_vals = synthetic_pan[masks]
    if valid_vals.size > 0 and pan_valid_vals.size > 0:
        matched_valid = match_histograms(valid_vals, pan_valid_vals)
        matched = hr_fill.copy()
        matched[masks] = matched_valid
    else:
        matched = hr_fill.copy()

    stack_in = np.concatenate(
        [synthetic_pan[np.newaxis, :, :], fill], axis=0
    )
    ortho, coeffs = _gram_schmidt_forward(stack_in)
    ortho[0] = matched
    reconstructed = _gram_schmidt_inverse(ortho, coeffs)
    fused = reconstructed[1:]

    fused = np.where(masks[np.newaxis, :, :], fused, np.nan).astype(np.float32)
    LOGGER.info(
        "Gram-Schmidt fusion: %d bands, %.1f%% valid pixels",
        fused.shape[0], 100.0 * float(masks.mean()),
    )
    return GramSchmidtResult(fused=fused, valid_mask=masks, synthetic_pan=synthetic_pan)
