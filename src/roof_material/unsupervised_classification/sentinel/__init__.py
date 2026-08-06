"""Sentinel-2 reading, masking, resampling and preprocessing.

The public API of the historical ``sentinel.py`` module is re-exported here so
that ``from roof_material.unsupervised_classification import sentinel`` keeps working while the
implementation stays split into short files.
"""

from .band_reader import (
    NATIVE_RESOLUTION_M,
    BandSource,
    band_name_from_filename,
    discover_bands,
    normalise_band_name,
    read_band,
    select_bands,
)
from .cloud_mask import (
    INVALID_SCL_VALUES,
    combine_masks,
    find_scl_file,
    read_scl,
    scl_valid_mask,
)
from .preprocess import (
    SENTINEL_OUTPUT_NAME,
    SentinelProduct,
    preprocess_sentinel,
    target_grid_for_aoi,
)
from .reflectance import detect_scale_factor, looks_like_digital_numbers, to_reflectance
from .resample import (
    TargetGrid,
    default_grid_for,
    grid_from_bounds,
    reproject_array,
    reproject_mask,
)

__all__ = [
    "NATIVE_RESOLUTION_M",
    "SENTINEL_OUTPUT_NAME",
    "INVALID_SCL_VALUES",
    "BandSource",
    "SentinelProduct",
    "TargetGrid",
    "band_name_from_filename",
    "combine_masks",
    "default_grid_for",
    "detect_scale_factor",
    "discover_bands",
    "find_scl_file",
    "grid_from_bounds",
    "looks_like_digital_numbers",
    "normalise_band_name",
    "preprocess_sentinel",
    "read_band",
    "read_scl",
    "reproject_array",
    "reproject_mask",
    "scl_valid_mask",
    "select_bands",
    "target_grid_for_aoi",
    "to_reflectance",
]
