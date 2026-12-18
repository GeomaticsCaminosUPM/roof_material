# roof_material

Roof material classification from Sentinel-2 + a high-resolution aerial/orthophoto
image, fused via Gram-Schmidt pan-sharpening and classified with unsupervised
K-means restricted to building footprints. Final output is a per-building vector
layer with a `rs_roof` class, in EPSG:4326.

For a deeper technical explanation of every pipeline stage, the package's
internal architecture, and a full walkthrough of the San José example with
real output figures and a map screenshot, see the
[documentation site](https://geomaticscaminosupm.github.io/roof_material/)
(`uv run sphinx-build -b html docs site` to build it locally).

## Quick start (Python)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GeomaticsCaminosUPM/roof_material/blob/main/examples/san_francisco_panama.ipynb)

```bash
pip install git+https://github.com/GeomaticsCaminosUPM/roof_material
# or: uv add git+https://github.com/GeomaticsCaminosUPM/roof_material
```

```python
import roof_material as rm

aoi = (-79.5279, 8.9628, -79.4918, 9.0035)           # EPSG:4326 bbox, polygon file or GeoDataFrame
cfg = rm.prepare(aoi, output_dir="out", n_classes=4)  # footprints + Sentinel-2 + basemap downloaded automatically
rm.assign_clusters(cfg)                               # evidence figure + dropdowns (Jupyter) / prompts (terminal)
gdf = rm.finish(cfg)                                  # rs_roof per footprint, saved in out/buildings_roof_material.gpkg
```

- **Footprints** are downloaded with [footprint_downloaders](https://github.com/GeomaticsCaminosUPM/footprint_downloaders)
  (Overture > OSM > Microsoft, gaps filled) when `buildings` / `buildings_path` is not given.
  Pass your own file or GeoDataFrame to skip it.
- **Labelling the clusters.** K-means ids 0-3 mean nothing by themselves. `assign_clusters`
  shows each cluster's mean colour, area share and a highlighted crop, then asks which of
  `dark_shadow`, `metalic`, `light_concrete`, `asphalt` it is (brightness-based suggestion
  prefilled). Alternatives: `rm.assign_clusters(cfg, labels={0: "asphalt", ...})`,
  a reference layer, or a manual YAML. With none of these the output keeps
  `rs_roofClassificationStatus = "mapping_required"`.
- Without `n_classes` only the three spectral columns are written and there is nothing to label.
- `rm.run(aoi, n_classes=4, cluster_labels={...})` does everything in one call. CLI: `run-all --interactive`.
- Legacy names `metallic` / `bright_concrete` are still accepted and normalised.

## Package layout

```
src/roof_material/
├── config.py, logging_utils.py, raster_io.py, validation.py, cli.py, outputs/
│   -- method-agnostic infrastructure shared by any classification approach
├── unsupervised_classification/
│   -- the Gram-Schmidt + K-means method: sentinel/, orthophoto/, alignment.py,
│      gram_schmidt.py, masks.py, clustering.py, cluster_mapping.py,
│      zonal_assignment.py, quality.py
└── downloader/
    -- Sentinel-2 (Planetary Computer STAC) + basemap (XYZ tile) acquisition
```

`unsupervised_classification/` and `downloader/` only import from the package
root, never the other way around, so a future `supervised_classification/`
sibling could reuse the same infrastructure.

## CRS handling

- **EPSG:4326** is used for all inputs (`input_crs`) and the final output
  vector layer (`output_crs`).
- **EPSG:32616** (`processing_crs`, configurable) is used internally for every
  metric operation: reprojection, resampling, rasterization, buffering.

## Key methodological notes

- Sentinel-2 is a **multispectral** sensor (11 usable bands: B02-B09, B11,
  B12, B01/B10 are excluded). Resampling a 20 m/60 m band onto a 10 m grid
  does **not** create new spatial detail. It only puts bands on a common
  grid. The pipeline records each band's native resolution in
  `processing_metadata.json`.
- Spatial detail in the fused product comes **only** from the orthophoto.
  Spectral information comes from Sentinel-2. The Gram-Schmidt transform
  (`unsupervised_classification/gram_schmidt.py`) is a real orthogonalisation,
  not band concatenation.
- **K-means does not know what its clusters mean.** Cluster ids are purely
  numeric. The pipeline never hardcodes `cluster_0 = metallic`. Instead it
  resolves the mapping via a reference-buildings layer (Hungarian algorithm on
  a contingency table), a manual YAML file, or leaves it unmapped with a
  template to fill in (`rs_roofClassificationStatus = "mapping_required"`).
- `dark_shadow` is documented as a class that may represent **shadow or
  illumination conditions**, not necessarily a physical roof material.
- `rs_roofShare` measures the spatial dominance of the assigned class
  within a building footprint. It is **not** a calibrated probability.

## Naming conventions

By default each building gets three material related columns, all medians over its roof pixels: `rs_clayRatio` (B11 / B12), `rs_ndbi` ((B11 - B08) / (B11 + B08)) and `rs_spectralFlatness` (standard deviation of the bands divided by their mean). Pass `columns="all"` (or a list) for `rs_swirAlbedo`, `rs_ndvi`, `rs_brightness` and `rs_<band>`. These follow paint, shade or vegetation, so they are off by default.

The classification is opt-in: `rm.prepare(aoi, n_classes=4)` runs K-means and adds `rs_roof` (class), `rs_roofShare` (share of roof pixels in that class) and the cluster diagnostics `rs_roofMajorityCluster`, `rs_roofSecond*`, `rs_roofValid*`, `rs_roofClusterDistance*`, `rs_roofClassificationStatus`. Classes `dark_shadow`, `metalic`, `light_concrete`, `asphalt` (aliases `metallic`, `metal`, `bright_concrete`). More on the docs naming page.

## Install

This package is set up with [uv](https://docs.astral.sh/uv/): `pyproject.toml`
and `uv.lock` live at the repository root, and `uv sync` manages the `.venv`
there directly: no subdirectory, no environment-variable redirection.

```bash
uv sync --group docs
```

This installs the package plus its `dev` dependency group (pytest,
playwright, used by the test suite) and the `docs` group (Sphinx + furo,
built with `uv run sphinx-build -b html docs site`) into `.venv`.
Everything below that invokes `.venv/bin/python` (or `.venv/bin/...`) works
against that same environment.

To run something directly through uv instead: `uv run <command>` from the
repository root.

Without uv, a plain venv still works:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

Optional: install [pandoc](https://pandoc.org) plus a LaTeX engine
(`pdflatex`, `xelatex` or `lualatex`) to also get `quality_report.pdf`
rendered automatically after each run. Without it, `quality_report.md` and
its `figures/` folder are still written. The PDF step just logs a warning
and is skipped.

## CLI usage

```bash
python -m roof_material.cli validate           --config config.yaml
python -m roof_material.cli preprocess          --config config.yaml
python -m roof_material.cli fuse                --config config.yaml
python -m roof_material.cli cluster             --config config.yaml
python -m roof_material.cli map-clusters        --config config.yaml
python -m roof_material.cli assign-buildings    --config config.yaml
python -m roof_material.cli run-all             --config config.yaml
```

Add `--overwrite` to force recomputation of already-written outputs. Every
subcommand returns a non-zero exit code on failure and logs to both the
console and `<output_directory>/execution.log`.

Copy `config.example.yaml`, fill in `buildings_path` (always required,
building footprints are never auto-downloaded) and, optionally,
`sentinel_path` / `orthophoto_path`. Leaving those two unset makes
`preprocess`/`run-all` auto-download the minimal Sentinel-2 window
(Microsoft Planetary Computer STAC), always at the highest native resolution
among the requested bands, and a Google Satellite / Esri / Bing basemap
mosaic for the buildings' bounding box. The basemap is downloaded at the
highest zoom level the chosen provider supports. Set
`orthophoto_zoom_level` (0-25) to request a specific level instead. A value
above the provider's real maximum is clamped down to that maximum rather
than failing. For a city-sized AOI (not just a single block), "highest
resolution available" would need an infeasible number of tiles, so the
requested zoom is automatically stepped down to whatever keeps the tile
count tractable (a few thousand tiles), logging a warning when that
happens: see `downloader.clamp_zoom_to_tile_budget`.

### Reviewing and assigning clusters interactively

On the first run, before any cluster<->material correspondence exists,
`rs_roof` is filled with placeholder `cluster_0`..`cluster_N` labels
(not left null) so the map has something meaningful to colour and review
immediately.

After `run-all` (or `cluster` + `map-clusters` + `assign-buildings`), open
`<output_directory>/cluster_assignment_map.html` directly in a browser. It
shows building footprints coloured by cluster/class, a **layer control** (and
a matching in-panel dropdown, with an opacity slider next to it) to switch
the background imagery between Google Satellite (shown by default),
Google Hybrid, Esri World Imagery and OpenStreetMap, and to toggle a
**"Cluster raster (per pixel)"** overlay. A colourized render of
`kmeans_clusters_4.tif` itself, so per-pixel classification detail (not just
each building's majority colour) can be inspected directly on the map.
Cluster/class colours (both this overlay and the building fill colours) use
a palette of orange/purple/gold/magenta/brown/amber
(`config.CLUSTER_COLORS`), deliberately avoiding red/green/blue/black since
those already dominate satellite imagery (vegetation, water, shadow, bare
soil) and would be hard to tell apart from the basemap underneath. The
panel on the right has one free-text input per cluster (with suggestions
from `roof_material_classes`, but any name can be typed) plus a live
"assigned names" box that flags empty, duplicate or stray-whitespace
entries as you type. Two export buttons:

For large building counts, the map file itself can get large. It's fully
self-contained (`file://`, no server), so every building's geometry and
attributes are embedded once (not duplicated: the "Export buildings" button
reads its data back from the rendered map layer, so there is no second copy), and coordinates are rounded to ~1.1 cm precision
(`build_cluster_assignment_map(..., coordinate_precision=7)`, lower for
smaller files) since sub-centimetre precision is never visible on a map
anyway.

- **Export mapping (YAML)** downloads a `cluster_mapping.yaml` in the schema
  expected by `manual_cluster_mapping_path`. Point your config at that file
  and re-run `map-clusters` + `assign-buildings` (or `run-all`) to get final
  labels through the normal pipeline (majority/fraction/status all
  recomputed).
- **Export buildings (GeoJSON + roof_material)** downloads every building's
  original attribute columns plus geometry and the resolved `rs_roof`
  from the current per-cluster names, computed client-side, no network
  round-trip. Turn that into the final GeoPackage (overwriting
  `buildings_roof_material.gpkg`) with:

  ```bash
  python -m roof_material.cli apply-export --config config.yaml --geojson buildings_roof_material.geojson
  ```

  This skips recomputing majority/fraction/status. It's a direct
  attribute overwrite from what you assigned on the map. Use the YAML +
  `assign-buildings` route instead when you want those statistics
  recomputed consistently, e.g. after changing
  `minimum_majority_fraction`.

## Basemap provider terms of service

Google Satellite, Esri World Imagery and Bing Aerial XYZ tiles are fetched only
for the minimal area covering your buildings' bounding box, intended for
evaluation/research use. You are responsible for complying with each
provider's terms of service for your use case. For production or
high-volume use, obtain imagery through each provider's licensed API instead.

## Tests

```bash
.venv/bin/python -m pytest tests -q
```

All tests run fully offline against a small synthetic dataset generated by
`scripts/create_synthetic_test_data.py` (11-band synthetic Sentinel-2 stack,
synthetic RGB orthophoto, synthetic buildings with reference `rs_roof`
labels). Network-dependent acquisition code (`downloader/`) isolates its HTTP
calls into small functions (`_fetch_tile`, `_search_best_item`,
`_read_band_window`) so it can be exercised without hitting the network in
unit tests, but is not itself covered by the offline test suite.

## Example

See `examples/san_francisco_panama.ipynb` (brief, Colab-ready, ends with a 3D
[fancymaps](https://github.com/GeomaticsCaminosUPM/fancymaps) map) and `examples/SanJose/` for an end-to-end run against a clipped subset of a
real building-footprint dataset, including automatic Sentinel-2/basemap
download.

## License

EUPL-1.2. See [`LICENSE`](LICENSE).
