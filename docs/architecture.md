# Architecture

## Package layout

```
src/roof_material/
├── config.py                    # PipelineConfig (pydantic), CLUSTER_COLORS, ROOF_MATERIAL_CLASSES
├── logging_utils.py              # structured logging + log_step() context manager
├── raster_io.py                  # thin rasterio read/write helpers, windowed I/O
├── validation.py                 # pre-flight checks
├── cli.py                        # argparse subcommands, orchestrates everything below
├── downloader/                   # OPTIONAL data acquisition -- never touches classification logic
│   ├── sentinel_source.py        #   Sentinel-2 multi-tile mosaic from Planetary Computer
│   ├── basemap_source.py         #   XYZ tile download + mosaic (Google/Esri/Bing)
│   └── tile_utils.py             #   tile math, zoom<->resolution, tile-count budgeting
├── outputs/                      # SHARED output writers -- method-agnostic
│   ├── interactive_map.py        #   Folium cluster-assignment review map
│   ├── markdown_report.py        #   Markdown + figures/ + PDF quality report
│   ├── raster_overlay.py         #   per-pixel cluster PNG for the map
│   ├── apply_export.py           #   turns the map's export back into a GeoPackage
│   └── metadata.py               #   processing_metadata.json
└── unsupervised_classification/  # THE Gram-Schmidt + K-means method specifically
    ├── sentinel/                 #   band discovery, reflectance, cloud mask, resampling
    ├── orthophoto/               #   RGB reading, panchromatic synthesis
    ├── alignment.py              #   grid alignment checks + resampling to a common grid
    ├── gram_schmidt.py           #   the actual fusion transform
    ├── masks.py                  #   building footprint rasterization
    ├── clustering.py             #   K-means fit + diagnostics
    ├── cluster_mapping.py        #   Hungarian-algorithm / manual-YAML / template resolution
    ├── zonal_assignment.py       #   per-building majority statistics
    └── quality.py                #   fusion QC metrics + matplotlib figure generation
```

This split exists so a hypothetical future classification method (say, a
supervised classifier) could live as a sibling to
`unsupervised_classification/` and reuse `downloader/`, `outputs/`,
`config.py`, `raster_io.py`, `validation.py` and `cli.py` without touching
Gram-Schmidt/K-means-specific code, and without those shared modules ever
importing back into `unsupervised_classification/`.

## CRS handling

Three coordinate reference systems are used, deliberately kept distinct in
every function signature and in `processing_metadata.json`:

| CRS | Where it's used | Why |
|---|---|---|
| `input_crs` (config, default EPSG:4326) | Reading user-supplied buildings/AOI | Lets users hand over data in whatever CRS is natural, most commonly lon/lat |
| `processing_crs` (config, default EPSG:32616, UTM 16N) | Every raster operation: resampling, fusion, masking, K-means | Metric units are required for pixel sizes, buffers and area-based reasoning; EPSG:4326 degrees are not a fixed distance |
| `output_crs` (config, default EPSG:4326) | The final `buildings_roof_material.gpkg` | Standard interchange CRS for the deliverable vector layer |

Reprojecting between these is explicit at every boundary (see
`_aoi_bounds_processing_crs` in `cli.py`, and `alignment.py`) -- nothing
silently assumes degrees are metres or vice versa.

## Configuration model

`config.PipelineConfig` is a pydantic model, so every field is validated on
construction: resolution ranges, zoom-level bounds, the fixed
`roof_material_classes` vocabulary, extra-field rejection. Nested config
groups (`SentinelSearchConfig`, `ClassificationConfig`,
`BuildingMaskConfig`, `ZonalAssignmentConfig`, `NodataConfig`) mirror the
pipeline stages that consume them; see [API reference](api/config.md) for
every field.

## Data flow

```mermaid
flowchart LR
    B[Buildings<br/>user-supplied] --> M[Building mask]
    S2[Sentinel-2<br/>downloaded or user-supplied] --> PS[Preprocess]
    OP[Orthophoto/basemap<br/>downloaded or user-supplied] --> PO[Preprocess]
    PS --> AL[Align to<br/>common grid]
    PO --> AL
    AL --> FU[Gram-Schmidt<br/>fusion]
    FU --> M
    M --> KM[K-means<br/>restricted to mask]
    KM --> CM[Cluster ↔ material<br/>correspondence]
    CM --> ZA[Per-building<br/>zonal assignment]
    ZA --> OUT[buildings_roof_material.gpkg]
    ZA --> MAP[Interactive map]
    FU --> QR[Quality report]
    KM --> QR
```
