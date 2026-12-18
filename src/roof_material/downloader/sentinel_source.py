"""Minimal-window Sentinel-2 L2A acquisition from Microsoft Planetary Computer.

Only the AOI-clipped window of each requested band's cloud-optimised GeoTIFF
(COG) is read, via ``/vsicurl/`` range requests -- never a whole tile. An AOI
can straddle more than one Sentinel-2 MGRS tile (this is common for AOIs
bigger than a single ~110 km tile, or even smaller AOIs sitting near a tile
boundary); a single "least cloud cover" scene search can then return a scene
that only covers a corner of the requested AOI, silently leaving the rest as
NoData. To avoid that, candidate scenes are mosaicked onto one fixed
full-AOI grid, filling gaps from the next-least-cloudy scene until the AOI
is covered or candidates run out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import planetary_computer
import rasterio
from affine import Affine
from pystac_client import Client
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from ..logging_utils import get_logger
from ..raster_io import write_geotiff

LOGGER = get_logger(__name__)

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
MAX_CANDIDATE_SCENES = 8

# Native ground sample distance of each Sentinel-2 L2A reflectance band, used
# to pick the highest-resolution band as the download/stacking reference grid.
NATIVE_RESOLUTION_M: dict[str, int] = {
    "B02": 10, "B03": 10, "B04": 10, "B08": 10,
    "B05": 20, "B06": 20, "B07": 20, "B8A": 20, "B11": 20, "B12": 20,
    "B01": 60, "B09": 60, "B10": 60,
}


#: BOA_ADD_OFFSET of processing baseline 04.00 and later (DN units).
BOA_ADD_OFFSET = -1000.0
#: First sensing date processed with baseline 04.00.
OFFSET_START_DATE = "2022-01-25"
#: Bands that hold reflectance DN. Others (SCL, AOT, WVP) get no offset.
_REFLECTANCE_BANDS = frozenset(NATIVE_RESOLUTION_M)


def boa_offset_for_item(item) -> float:
    """Return the BOA offset (DN units) of one Sentinel-2 L2A STAC item.

    Planetary Computer serves raw ESA digital numbers. From processing
    baseline 04.00, ``reflectance = (DN + (-1000)) / 10000``.

    Args:
        item: STAC item with ``s2:processing_baseline`` and a datetime.

    Returns:
        -1000.0 for baseline 04.00 or later (date fallback), else 0.0.
    """
    baseline = item.properties.get("s2:processing_baseline")
    if baseline:
        try:
            return BOA_ADD_OFFSET if float(baseline) >= 4.0 else 0.0
        except ValueError:
            pass
    when = item.datetime.date().isoformat() if item.datetime else ""
    return BOA_ADD_OFFSET if when >= OFFSET_START_DATE else 0.0


def _highest_resolution_band(bands: list[str]) -> str:
    """Pick the requested band with the smallest (finest) native pixel size.

    Args:
        bands: Sentinel-2 band names requested for download.

    Returns:
        The band name to use as the reference grid, so every other band is
        resampled up to it instead of down to a coarser one.
    """
    return min(bands, key=lambda band: NATIVE_RESOLUTION_M.get(band, 10))


def _search_candidate_items(
    bbox_wgs84: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    max_cloud_cover: float,
    max_items: int = MAX_CANDIDATE_SCENES,
) -> list:
    """Search Planetary Computer for the least-cloudy scene of each MGRS tile touching the AOI.

    An AOI can straddle more than one ~110 km Sentinel-2 MGRS tile. Simply
    taking the N globally least-cloudy results can return several dates of
    the *same* tile (whichever one happens to have very low cloud cover
    repeatedly) while never returning a neighbouring tile at all, leaving
    most of the AOI uncovered. Grouping by ``s2:mgrs_tile`` and keeping the
    best scene per tile guarantees every tile that actually intersects the
    AOI gets a candidate.

    Args:
        bbox_wgs84: (west, south, east, north) in EPSG:4326.
        start_date: ISO date, inclusive.
        end_date: ISO date, inclusive.
        max_cloud_cover: Maximum accepted eo:cloud_cover percentage.
        max_items: Maximum number of candidate scenes to return.

    Returns:
        One item per distinct MGRS tile touching the AOI (its least-cloudy
        scene), sorted by ascending cloud cover, capped at ``max_items``.
    """
    client = Client.open(STAC_URL)
    search = client.search(
        collections=[COLLECTION],
        bbox=bbox_wgs84,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
    )
    items = list(search.items())
    best_per_tile: dict[str, object] = {}
    for item in items:
        tile_id = item.properties.get("s2:mgrs_tile", item.id)
        cloud_cover = item.properties.get("eo:cloud_cover", 100.0)
        current_best = best_per_tile.get(tile_id)
        if current_best is None or cloud_cover < current_best.properties.get("eo:cloud_cover", 100.0):
            best_per_tile[tile_id] = item
    ranked = sorted(best_per_tile.values(), key=lambda item: item.properties.get("eo:cloud_cover", 100.0))
    return ranked[:max_items]


def _target_grid(
    reference_item, reference_band: str, bbox_wgs84: tuple[float, float, float, float]
) -> tuple[Affine, int, int, CRS]:
    """Build a fixed output grid covering the whole AOI, not just one tile's window.

    Uses the reference scene's CRS and native pixel size for the reference
    band, but sizes the grid from the AOI bounds directly -- so it still
    covers the entire AOI even if this particular scene's own footprint
    only overlaps part of it.

    Args:
        reference_item: STAC item whose CRS/resolution defines the grid.
        reference_band: Band whose native resolution sets the pixel size.
        bbox_wgs84: (west, south, east, north) in EPSG:4326.

    Returns:
        Tuple of (transform, width, height, crs).
    """
    signed_href = planetary_computer.sign(reference_item).assets[reference_band].href
    with rasterio.open(f"/vsicurl/{signed_href}") as src:
        crs = src.crs
        pixel_size = abs(src.transform.a)
    west, south, east, north = transform_bounds("EPSG:4326", crs, *bbox_wgs84)
    width = max(int(np.ceil((east - west) / pixel_size)), 1)
    height = max(int(np.ceil((north - south) / pixel_size)), 1)
    transform = Affine(pixel_size, 0.0, west, 0.0, -pixel_size, north)
    return transform, width, height, crs


def _read_band_on_grid(
    signed_href: str, transform: Affine, width: int, height: int, crs: CRS
) -> np.ndarray:
    """Read one band's asset, reprojected/windowed onto a fixed output grid.

    Only the source pixels needed for the destination window are fetched
    (rasterio resolves this internally over ``/vsicurl/``), so this stays a
    partial read even though the asset may be in a different CRS/tile than
    the output grid.

    Args:
        signed_href: Fully signed asset URL.
        transform: Destination affine transform.
        width: Destination width in pixels.
        height: Destination height in pixels.
        crs: Destination CRS.

    Returns:
        Array shaped (height, width), NaN where the source had no data.
    """
    with rasterio.open(f"/vsicurl/{signed_href}") as src:
        with WarpedVRT(
            src, crs=crs, transform=transform, width=width, height=height,
            resampling=Resampling.bilinear, src_nodata=src.nodata, nodata=np.nan,
        ) as vrt:
            return vrt.read(1).astype(np.float32)


def _mosaic_band(
    items: list, band: str, transform: Affine, width: int, height: int, crs: CRS
) -> np.ndarray:
    """Mosaic one band across candidate scenes, filling gaps in cloud-cover order.

    Args:
        items: Candidate STAC items, least-cloudy first.
        band: Band name to read from each item.
        transform: Destination affine transform.
        width: Destination width in pixels.
        height: Destination height in pixels.
        crs: Destination CRS.

    Returns:
        Array shaped (height, width), NaN where no candidate scene had data.
    """
    mosaic = np.full((height, width), np.nan, dtype=np.float32)
    filled = np.zeros((height, width), dtype=bool)
    for item in items:
        if filled.all():
            break
        signed = planetary_computer.sign(item)
        if band not in signed.assets:
            continue
        array = _read_band_on_grid(signed.assets[band].href, transform, width, height, crs)
        array = np.where(array > 0, array, np.nan).astype(np.float32)
        if band in _REFLECTANCE_BANDS:
            # Apply the baseline offset per scene, before scenes are mixed.
            array = array + np.float32(boa_offset_for_item(item))
        valid = np.isfinite(array)
        fill_here = valid & ~filled
        mosaic[fill_here] = array[fill_here]
        filled |= valid
    return mosaic


def download_sentinel(
    bbox_wgs84: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    max_cloud_cover: float,
    bands: list[str],
    output_dir: str | Path,
) -> Path:
    """Download the minimal Sentinel-2 L2A mosaic covering an AOI.

    Args:
        bbox_wgs84: (west, south, east, north) in EPSG:4326.
        start_date: Search window start date.
        end_date: Search window end date.
        max_cloud_cover: Maximum accepted cloud cover percentage.
        bands: Sentinel-2 band names to fetch (e.g. B02, B03, ...).
        output_dir: Destination directory for the assembled GeoTIFF.

    Returns:
        Path to the multiband GeoTIFF written.

    Raises:
        RuntimeError: If no matching scene is found.
    """
    items = _search_candidate_items(bbox_wgs84, start_date, end_date, max_cloud_cover)
    if not items:
        raise RuntimeError(
            f"no Sentinel-2 L2A scene found for bbox={bbox_wgs84} "
            f"between {start_date} and {end_date} with cloud cover < {max_cloud_cover}"
        )
    LOGGER.info(
        "found %d candidate Sentinel-2 scene(s), least cloudy: %s (%.1f%% cloud)",
        len(items), items[0].id, items[0].properties.get("eo:cloud_cover", float("nan")),
    )
    for item in items:
        for band in bands:
            if band not in planetary_computer.sign(item).assets:
                raise RuntimeError(f"band {band} not present in scene {item.id}")

    reference_band = _highest_resolution_band(bands)
    LOGGER.info(
        "using %s (%d m native) as the download reference grid",
        reference_band, NATIVE_RESOLUTION_M.get(reference_band, 10),
    )
    transform, width, height, crs = _target_grid(items[0], reference_band, bbox_wgs84)

    arrays_by_band: dict[str, np.ndarray] = {}
    for band in bands:
        arrays_by_band[band] = _mosaic_band(items, band, transform, width, height, crs)
        valid_fraction = 100.0 * np.isfinite(arrays_by_band[band]).mean()
        if valid_fraction < 99.0:
            LOGGER.warning(
                "band %s only %.1f%% covered by the %d candidate scene(s) searched; "
                "the AOI may need scenes from a wider date range or more tiles",
                band, valid_fraction, len(items),
            )

    stacked = np.stack([arrays_by_band[band] for band in bands]).astype(np.float32)
    destination = Path(output_dir) / "downloaded_sentinel.tif"
    path = write_geotiff(destination, stacked, transform, crs, band_names=bands)
    LOGGER.info("wrote downloaded Sentinel-2 mosaic to %s", path)
    return path
