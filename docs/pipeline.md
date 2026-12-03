# Pipeline stages

For the formulas behind the fusion and clustering steps, see
[Theory & formulas](theory.md). This page covers what each stage does and
why, module by module, in execution order.

## Data acquisition (`downloader/`)

Building footprints are **always** user-supplied -- the downloader never
touches them. Sentinel-2 and the high-resolution basemap are optional: if
`sentinel_path`/`orthophoto_path` are left unset in the config, the CLI
downloads the minimal extent needed automatically.

### Sentinel-2 (`sentinel_source.py`)

Sentinel-2 scenes tile the world in ~110 km MGRS grid cells. An AOI can
straddle more than one tile -- this actually happened with the San José
example's full-city AOI, which touches 4 different tiles (16PGR, 16PHS,
16PHR, 16PGS). A naive "pick the single least-cloud-cover scene" search can
return a scene that only covers a *corner* of the requested AOI (its own
footprint might barely overlap the bbox), silently leaving the rest of the
AOI as NoData with no error raised.

```{admonition} Real bug found and fixed during development
:class: danger

`_search_candidate_items` now groups results by `s2:mgrs_tile` and keeps
the least-cloudy scene **per tile**, so every tile touching the AOI
gets a candidate. `_mosaic_band` then reads each band from every
candidate scene, reprojected onto one fixed grid via
`rasterio.vrt.WarpedVRT`, filling gaps in cloud-cover order until the
AOI is fully covered or candidates run out. Before this fix, the San
José example's Sentinel-2 coverage was **2%** of the AOI; after, **100%**
(99.999% after cloud/NoData masking). See `test_downloader.py`.
```
Only the AOI-sized window of each COG is ever read (via `/vsicurl/` range
requests) -- never a whole scene. The reference grid for stacking bands is
chosen by native resolution (`_highest_resolution_band`), not by whichever
band happens to be first in the config list -- so the mosaic always ends up
on the finest available grid (10 m for B02/B03/B04/B08) regardless of band
ordering.

### Basemap (`basemap_source.py`)

Downloads only the XYZ tiles covering the AOI bounding box (Google
Satellite, Google Hybrid, Esri World Imagery, or Bing), mosaics them into
one GeoTIFF. `resolve_basemap_zoom` maps a user-facing "resolution level"
(0-25, or `None` for "highest available") to each provider's actual maximum
zoom. Because a city-sized AOI at the highest zoom can require millions of
tiles, `clamp_zoom_to_tile_budget` steps the zoom down just enough to keep
the tile count under a budget (default 4000 tiles).

```{admonition} A second real bug, also found and fixed
:class: danger

`mosaic_tiles`'s pixel-size computation used to divide the *whole
mosaic's* width by a single `TILE_SIZE`, inflating the declared pixel
size by roughly the number of tile columns. This corrupts the raster's
georeferencing silently -- no error, just a wrong affine transform --
so every downstream crop read the wrong window. The symptom looked like
a "detail crop" appearing where the full processed extent should have
been. Fixed by computing pixel size from one tile's own width; see the
regression test in `test_downloader.py`.
```
## Sentinel-2 preprocessing

`unsupervised_classification/sentinel/`:

- `band_reader.py`: identifies bands by name/metadata, never by raw
  positional index -- works against SAFE products, loose JP2 files, or a
  pre-built multiband GeoTIFF.
- `reflectance.py`: applies the scale factor to convert digital numbers to
  reflectance when available.
- `cloud_mask.py`: applies SCL (or another quality band) to mask clouds,
  shadows, defective pixels and NoData.
- `resample.py`: reprojects to `processing_crs`, resamples every band to a
  common 10 m grid (bilinear for reflectances, nearest-neighbour for
  masks), and pre-crops around the AOI before the full mask is applied, to
  keep memory/time down.

The 11 bands B02/B03/B04/B05/B06/B07/B08/B8A/B09/B11/B12 are kept; B01/B10
are excluded (atmospheric bands, not useful for surface classification).
Resampling 20 m/60 m bands up to a 10 m grid is documented as exactly what
it is -- **a common grid, not new spatial information** -- and the original
per-band resolution is preserved in `processing_metadata.json`.

## Orthophoto preprocessing

`unsupervised_classification/orthophoto/`: reads the R/G/B bands, crops to
the Sentinel-2-equivalent extent, reprojects to `processing_crs`, resamples
to the configured resolution (2.5-5 m, default 4 m), and writes a valid-data
mask alongside the intermediate GeoTIFF. The original file is never
overwritten.

## Spatial alignment

Before fusion, `alignment.py` checks that both rasters share `processing_crs`
and compatible affine transforms, and estimates any sub-pixel offset between
them from their transforms directly. A warning is raised (not hidden) when
the estimated offset exceeds half an orthophoto pixel -- a real
methodological caveat that gets flagged rather than silently tolerated.

## Gram-Schmidt spectral sharpening

See [Theory & formulas](theory.md#gram-schmidt-spectral-sharpening) for the
actual math. `gram_schmidt.py` implements
`gram_schmidt_spectral_sharpening(multispectral, high_resolution_band,
masks)`: this is a real orthogonal transform, not band concatenation --
verified directly in `test_gram_schmidt.py`.

## Building mask

`masks.py` rasterizes the building footprints (reprojected to
`processing_crs`) onto the fused image's grid. Classification only ever
touches pixels that are inside a footprint, valid in the orthophoto, valid
in every selected Sentinel-2 band, and not NoData. An optional interior
buffer defaults to zero (matching the reference methodology exactly).

## K-means classification

See [Theory & formulas](theory.md#k-means-classification). `clustering.py`
extracts training pixels restricted to the mask, drops non-finite values,
standardizes bands (configurable), draws a reproducible sample when the
pixel volume is large (switching to `MiniBatchKMeans` above
`maximum_training_pixels`), and fits either a fixed cluster count
(`final_cluster_count`, default 4) or auto-selects it via silhouette score
when that's `None`.

## Cluster ↔ material correspondence

See [Theory & formulas](theory.md#cluster-material-correspondence-hungarian-algorithm)
for the Hungarian-algorithm math. `cluster_mapping.py` implements three
mutually exclusive paths, in priority order:

1. **Reference buildings** (`reference_buildings_path` +
   `reference_label_field`): solves the one-to-one cluster→material
   assignment via `scipy.optimize.linear_sum_assignment`. Saves the
   contingency matrix, the resulting `cluster_mapping.yaml`, and an
   agreement percentage. An ambiguous correspondence raises a visible
   warning, never silently picked.
2. **Manual mapping** (`manual_cluster_mapping_path`): validates a
   hand-written YAML has exactly the four clusters, exactly the four known
   classes, and a one-to-one correspondence.
3. **Neither supplied**: clusters are exported as `cluster_0`..`cluster_N`,
   a `cluster_mapping_template.yaml` is written to fill in by hand, and
   `roof_classification_status = mapping_required`. **This is the default** for
   the San José example (see [San José example](examples/san-jose.md)) --
   no material name is ever invented without one of the two mechanisms
   above, or a human filling in the [interactive map](interactive-map.md).

`dark_shadow` is kept as one of the four classes because the reference
methodology calls for it, but it is documented everywhere (README, this
site, the map's popups) as potentially representing an illumination/shadow
condition rather than a physical roofing material.

## Per-building zonal assignment

See [Theory & formulas](theory.md#zonal-per-building-statistics).
`zonal_assignment.py` overlays the classified raster with each building
footprint and computes, per building: `roof_majority_cluster`, `roof_material`,
`roof_majority_pixel_count`, `roof_majority_fraction`, `roof_second_cluster`,
`roof_second_fraction`, `roof_valid_pixel_count`, `roof_total_pixel_count`,
`roof_nodata_fraction`, `roof_cluster_distance_mean`, `roof_cluster_distance_margin`,
`roof_shadow_dominated_flag`, `roof_classification_status`.

```{admonition} A third real bug: an O(n_buildings × raster_size) rescan
:class: danger

The original implementation looped over every building id and rescanned
the *entire* raster (`id_raster == building_id`) to find its pixels.
On the San José dataset's 93,044 buildings, this took **over 25
minutes** for one step. Fixed by grouping all in-footprint pixel
positions by building id once (`_group_pixel_positions_by_building`,
a single sort), then slicing per building -- this brought the same
step down to **2.3 seconds**. See the performance regression test in
`test_zonal_majority.py`.
```
## Outputs

Every pipeline run under `<output_directory>/` writes (non-exhaustive):

| File | What it is |
|---|---|
| `sentinel_preprocessed_10m.tif`, `orthophoto_preprocessed_4m.tif`, `fused_bands.tif` | Intermediate rasters at each stage |
| `building_mask.tif`, `building_id_raster.tif` | Rasterized footprints |
| `kmeans_clusters_4.tif` | **Per-pixel cluster raster** -- the classification result before any semantic mapping |
| `roof_material_classes.tif` | Per-pixel semantic classes, once a mapping exists |
| `buildings_roof_material.gpkg` | The final per-building vector layer, EPSG:4326 |
| `cluster_centroids.csv`, `kmeans_diagnostics.csv`, `cluster_mapping.yaml`, `contingency_matrix.csv` | K-means + mapping artifacts |
| `fusion_quality_report.csv` | Per-band fusion QC metrics |
| `quality_report.md` + `figures/` + `quality_report.pdf` | Human-readable QC report -- see [Quality report](quality-report.md) |
| `cluster_assignment_map.html` | Interactive review/assignment map -- see [Interactive map](interactive-map.md) |
| `processing_metadata.json` | Full parameter/CRS/library-version record for the run |
| `execution.log` | Every step, timed |
