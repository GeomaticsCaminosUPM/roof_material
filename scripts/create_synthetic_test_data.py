"""Generate small, deterministic synthetic test data for the pipeline.

Produces a synthetic Sentinel-2-like multiband GeoTIFF, a synthetic RGB
orthophoto GeoTIFF covering the same extent, and a synthetic buildings
GeoPackage with reference roof_material labels.

Usage:
    python scripts/create_synthetic_test_data.py --output-dir tests/synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import box

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roof_material.config import DEFAULT_SENTINEL_BANDS, ROOF_MATERIAL_CLASSES  # noqa: E402
from roof_material.raster_io import write_geotiff  # noqa: E402

SEED = 42
CRS = "EPSG:32616"
ORIGIN_X = 500_000.0
ORIGIN_Y = 1_000_000.0
SENTINEL_SIZE = 50
SENTINEL_RES = 10.0
ORTHO_SIZE = 200
ORTHO_RES = 2.5

# Rough per-class synthetic reflectance signature over DEFAULT_SENTINEL_BANDS.
CLASS_SIGNATURES: dict[str, np.ndarray] = {
    "metallic": np.array([0.35, 0.38, 0.40, 0.42, 0.45, 0.47, 0.50, 0.52, 0.48, 0.30, 0.25]),
    "bright_concrete": np.array([0.30, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.36, 0.28, 0.24]),
    "dark_shadow": np.array([0.04, 0.04, 0.05, 0.05, 0.05, 0.06, 0.06, 0.06, 0.05, 0.04, 0.03]),
    "asphalt": np.array([0.10, 0.10, 0.11, 0.11, 0.12, 0.12, 0.13, 0.13, 0.12, 0.09, 0.08]),
}
CLASS_RGB: dict[str, tuple[int, int, int]] = {
    "metallic": (170, 170, 180),
    "bright_concrete": (200, 195, 180),
    "dark_shadow": (25, 25, 30),
    "asphalt": (60, 60, 65),
}


def _building_rectangles(n_buildings: int, extent_m: float) -> list[tuple[float, float, float, float]]:
    """Lay out ``n_buildings`` non-overlapping rectangles within the extent.

    Args:
        n_buildings: Number of buildings to place.
        extent_m: Side length of the square study area, in metres.

    Returns:
        List of (left, bottom, right, top) rectangles in local metres.
    """
    rng = np.random.default_rng(SEED)
    cols = int(np.ceil(np.sqrt(n_buildings)))
    cell = extent_m / cols
    rectangles = []
    for i in range(n_buildings):
        row, col = divmod(i, cols)
        cx = cell * col + cell / 2
        cy = cell * row + cell / 2
        half_w = cell * rng.uniform(0.25, 0.35)
        half_h = cell * rng.uniform(0.25, 0.35)
        rectangles.append((cx - half_w, cy - half_h, cx + half_w, cy + half_h))
    return rectangles


def create_synthetic_dataset(output_dir: Path) -> dict[str, Path]:
    """Create the synthetic Sentinel-2, orthophoto and buildings datasets.

    Args:
        output_dir: Destination directory.

    Returns:
        Mapping of dataset name to written path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    extent_m = SENTINEL_SIZE * SENTINEL_RES
    n_buildings = 18
    rectangles = _building_rectangles(n_buildings, extent_m)
    classes = [ROOF_MATERIAL_CLASSES[i % len(ROOF_MATERIAL_CLASSES)] for i in range(n_buildings)]

    # --- Sentinel-2-like stack -------------------------------------------------
    n_bands = len(DEFAULT_SENTINEL_BANDS)
    sentinel = np.full((n_bands, SENTINEL_SIZE, SENTINEL_SIZE), 0.15, dtype=np.float32)
    sentinel += rng.normal(0, 0.01, sentinel.shape).astype(np.float32)

    for (left, bottom, right, top), cls in zip(rectangles, classes):
        col0 = int(left / SENTINEL_RES)
        col1 = max(col0 + 1, int(right / SENTINEL_RES))
        row0 = SENTINEL_SIZE - int(top / SENTINEL_RES)
        row1 = max(row0 + 1, SENTINEL_SIZE - int(bottom / SENTINEL_RES))
        row0, row1 = max(0, row0), min(SENTINEL_SIZE, row1)
        col0, col1 = max(0, col0), min(SENTINEL_SIZE, col1)
        signature = CLASS_SIGNATURES[cls][:, np.newaxis, np.newaxis]
        sentinel[:, row0:row1, col0:col1] = signature + rng.normal(
            0, 0.01, (n_bands, row1 - row0, col1 - col0)
        ).astype(np.float32)

    sentinel = np.clip(sentinel, 0.0, 1.0).astype(np.float32)
    from rasterio.transform import Affine

    sentinel_transform = Affine(SENTINEL_RES, 0.0, ORIGIN_X, 0.0, -SENTINEL_RES, ORIGIN_Y + extent_m)
    sentinel_path = write_geotiff(
        output_dir / "synthetic_sentinel.tif", sentinel, sentinel_transform, CRS,
        nodata=float("nan"), band_names=list(DEFAULT_SENTINEL_BANDS),
    )

    # --- Orthophoto -------------------------------------------------------------
    ortho = np.full((3, ORTHO_SIZE, ORTHO_SIZE), 140, dtype=np.uint8)
    ortho = (ortho + rng.integers(-5, 5, ortho.shape)).astype(np.uint8)

    for (left, bottom, right, top), cls in zip(rectangles, classes):
        col0 = int(left / ORTHO_RES)
        col1 = max(col0 + 1, int(right / ORTHO_RES))
        row0 = ORTHO_SIZE - int(top / ORTHO_RES)
        row1 = max(row0 + 1, ORTHO_SIZE - int(bottom / ORTHO_RES))
        row0, row1 = max(0, row0), min(ORTHO_SIZE, row1)
        col0, col1 = max(0, col0), min(ORTHO_SIZE, col1)
        color = np.array(CLASS_RGB[cls], dtype=np.int16)[:, np.newaxis, np.newaxis]
        noise = rng.integers(-8, 8, (3, row1 - row0, col1 - col0))
        ortho[:, row0:row1, col0:col1] = np.clip(color + noise, 0, 255).astype(np.uint8)

    ortho_transform = Affine(ORTHO_RES, 0.0, ORIGIN_X, 0.0, -ORTHO_RES, ORIGIN_Y + extent_m)
    ortho_path = write_geotiff(
        output_dir / "synthetic_orthophoto.tif", ortho, ortho_transform, CRS,
        band_names=["red", "green", "blue"],
    )
    import rasterio
    from rasterio.enums import ColorInterp

    with rasterio.open(ortho_path, "r+") as dst:
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]

    # --- Buildings ---------------------------------------------------------------
    geoms = [
        box(ORIGIN_X + left, ORIGIN_Y + bottom, ORIGIN_X + right, ORIGIN_Y + top)
        for left, bottom, right, top in rectangles
    ]
    buildings = gpd.GeoDataFrame(
        {"id": list(range(1, n_buildings + 1)), "roof_material": classes},
        geometry=geoms, crs=CRS,
    )
    buildings_path = output_dir / "synthetic_buildings.gpkg"
    buildings.to_file(buildings_path, driver="GPKG")

    return {"sentinel": sentinel_path, "orthophoto": ortho_path, "buildings": buildings_path}


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tests" / "synthetic",
    )
    args = parser.parse_args()
    paths = create_synthetic_dataset(args.output_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
