# San Jose (Esquivel) example

Runs the full `roof_material` pipeline against the *entire*
`examples/data/SanJose/san_jose_esquivel.gpkg` dataset (93,044 building
footprints, native CRS EPSG:5367 CR05/CRTM05) -- the AOI is that dataset's
own bounding box (~14.5 km x 7.6 km), not an artificial small clip.

## What it does

1. Reads the full 93k-building GeoPackage, drops empty geometries and
   renumbers `id` (the source data has a handful of duplicated ids -- an
   upstream data quality issue -- while `building_id_field` must be unique;
   the original id is kept as `source_id`). No spatial clipping is applied
   -- see `prepare_full_buildings()` in `san_jose_example.py`. The building
   mask only ever rasterizes real footprints, so a rectangular bounding box
   AOI vs. the buildings' exact convex hull makes no difference to what
   gets classified -- only to how much extra margin the downloaded imagery
   covers.
2. Builds a `PipelineConfig` with `sentinel_path=None` and
   `orthophoto_path=None`, so `roof_material.cli` auto-downloads:
   - the minimal Sentinel-2 L2A window covering the AOI from Microsoft
     Planetary Computer, at the highest native resolution among the
     requested bands, and
   - a Google Satellite basemap mosaic covering the same AOI (only the XYZ
     tiles needed, not a whole tile set). Because this AOI is city-sized,
     not a single block, `orthophoto_zoom_level=None` ("highest resolution
     available") is automatically stepped down by
     `clamp_zoom_to_tile_budget` to whatever zoom keeps the tile count
     tractable (a few thousand tiles) -- a warning is logged when this
     happens.
3. Sets `reference_buildings_path` to the same working file, since the real
   dataset already carries a `roof_material` column -- this demonstrates the
   reference-based cluster<->material correspondence (mechanism A, Hungarian
   algorithm) end to end instead of leaving clusters unmapped.
4. Runs the full pipeline (`validate` -> `preprocess` -> `fuse` -> `cluster`
   -> `map-clusters` -> `assign-buildings`) via the package's own
   `roof_material.cli` functions -- this script contains no reimplemented
   pipeline logic.
5. Writes everything under `examples/SanJose/output/`, including the final
   `buildings_roof_material.gpkg` and the interactive
   `cluster_assignment_map.html`.

## Running it

Requires network access (Sentinel-2 + basemap tile download). Because this
processes the whole dataset over a city-sized AOI, expect this to take
substantially longer than a single-block example would -- easily tens of
minutes depending on connection speed and machine.

```bash
cd /home/miguel/Documents/Proyectos/SismicaUPM/code/roof
.venv/bin/python examples/SanJose/san_jose_example.py
```

## Controlling the number of clusters and candidate class names

Near the top of `san_jose_example.py`:

- `NUMBER_OF_CLUSTERS`: fixed cluster count (default `4`), or `None` to
  auto-select the count (from `CANDIDATE_CLUSTER_COUNTS`, default
  `[3, 4, 5]`) with the best silhouette score instead.
- `CANDIDATE_CLASS_NAMES`: initial values shown on the map's per-cluster
  free-text inputs (default the four `roof_material` classes). Can be an
  empty list (`[]`) to start every input blank. A mismatch between its
  length and `NUMBER_OF_CLUSTERS` only triggers a warning, not an error --
  the map's inputs accept any text regardless.

## After it runs

- Open `examples/SanJose/output/cluster_assignment_map.html` directly in a
  browser. Use the **layer control** (top right of the map) to switch the
  background imagery between Google Satellite (shown by default), Google
  Hybrid, Esri World Imagery and OpenStreetMap while inspecting buildings,
  and to toggle the **"Cluster raster (per pixel)"** overlay -- a
  colourized render of `kmeans_clusters_4.tif` itself, not just each
  building's majority colour, so you can see per-pixel classification detail
  (e.g. mixed-material roofs) directly on the map. Cluster/class colours use
  a palette of orange/purple/gold/magenta/brown/amber, deliberately avoiding
  red/green/blue/black since those already dominate satellite imagery
  (vegetation, water, shadow, bare soil) and would be hard to tell apart
  from the basemap underneath. The panel on the right shows one free-text
  input per cluster (pre-filled from `CANDIDATE_CLASS_NAMES`, but any name
  can be typed) and a live "assigned names" box flagging empty, duplicate,
  or stray-whitespace entries as you type -- review the reference-derived
  `cluster_mapping.yaml` there, and adjust it if needed.
- **Export mapping (YAML)** downloads a corrected `cluster_mapping.yaml`.
  Point `manual_cluster_mapping_path` at it in
  `examples/SanJose/output/config.yaml` and re-run:

  ```bash
  .venv/bin/python -m roof_material.cli map-clusters --config examples/SanJose/output/config.yaml --overwrite
  .venv/bin/python -m roof_material.cli assign-buildings --config examples/SanJose/output/config.yaml --overwrite
  ```

- **Export buildings (GeoJSON + roof_material)** downloads every building's
  original columns plus geometry and the `roof_material` resolved from the
  map's current cluster names, no rerun needed. Turn that directly into the
  overwritten GeoPackage with:

  ```bash
  .venv/bin/python -m roof_material.cli apply-export --config examples/SanJose/output/config.yaml --geojson <downloaded_file>.geojson
  ```

- `examples/SanJose/output/quality_report.md` (with its `figures/` folder of
  PNGs) has the QC visualisations and fusion quality metrics, as a 2x3 grid
  comparing the full processed extent against a detail crop for the
  orthophoto, fused image and cluster map; `quality_report.pdf` is a
  rendered copy of the same report (produced via `pandoc`, when it's
  installed); `processing_metadata.json` records every configuration and
  library version used for the run.

## Notes

- On the first run, before any mapping exists, `roof_material` holds
  placeholder `cluster_0`..`cluster_N` values (not null) so the map has
  something to colour immediately.
- This example needs network access to actually download Sentinel-2 and
  basemap tiles -- subsequent runs reuse the cached
  `downloaded_sentinel.tif` / `downloaded_basemap.tif` unless `overwrite` is
  set. If you're running offline, the CLI/package's own unit and
  integration tests (`.venv/bin/python -m pytest tests`) cover
  the full pipeline against synthetic data instead.
- EPSG:5367 (CR05/CRTM05) buildings are reprojected internally to
  EPSG:32616 for processing and back to EPSG:4326 for the final output, per
  the package's CRS conventions (see the main README).
