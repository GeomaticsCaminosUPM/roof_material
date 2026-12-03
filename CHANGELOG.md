# Changelog

## Unreleased

- **Breaking:** every column the roof analysis writes now starts with `roof_`: `roof_majority_cluster`,
  `roof_majority_pixel_count`, `roof_majority_fraction`, `roof_second_cluster`, `roof_second_fraction`,
  `roof_valid_pixel_count`, `roof_total_pixel_count`, `roof_nodata_fraction`, `roof_cluster_distance_mean`,
  `roof_cluster_distance_margin`, `roof_shadow_dominated_flag` and `roof_classification_status` (with
  `roof_material` and the spectral indices, which already did). Only the footprint id `building_id` keeps its name.
  Results of earlier runs have the old names. The interactive map and the CSV use the new names too.
- New documentation page *Naming conventions* (`docs/naming.rst`): roof classes and aliases, output columns, spectral indices and files.

- Example notebook: the first code cell after the install defines `OUTPUT = Path("output")` and every file the notebook writes (`work/`, `roof_material.gpkg`, `roof_map.html`) goes below it, so a new project only needs that one name changed. No hard-coded output paths or city names in file names.
- Per-building material-oriented spectral columns: `roof_swir_albedo`, `roof_ndbi`, `roof_clay_ratio`, `roof_spectral_flatness` (`unsupervised_classification/spectra.py`; optional `roof_brightness`, `roof_ndvi` and `roof_<band>`).
- Example notebook expanded: step-by-step explanations, quality-column and spectral-index tables, and plots (rasters and clusters, fusion quality, cluster spectra, material and status counts, quality maps, index violins and scatter, spectra per material, Topic map with the roof class raster).
- Fix: `import roof_material` no longer forces the Agg matplotlib backend, which hid inline figures in Jupyter.
- `assign_clusters(interactive=True)` now shows the clusters on a `fancymaps.match_classes` map with one dropdown per id (preset and `FANCYMAPS_AUTO_ACCEPT=1` supported for headless runs); terminal fallback and explicit `labels` unchanged.
- Example notebook rewritten: AOI (`fancymaps.select_aoi`), footprints (upload or `footprint_downloaders` sources), roof pipeline, map class matching, gpkg, 3D map.
- Fix: footprint GeoDataFrames with non-integer ids (e.g. `overture/<uuid>`) get integer ids, originals kept in `source_id`.

- Footprints are downloaded automatically (`footprint_downloaders`) when `buildings_path` is unset.
- New `assign_clusters` (interactive widgets / terminal / dict) to map K-means ids to `dark_shadow`, `metalic`, `light_concrete`, `asphalt`; `metallic`/`bright_concrete` still accepted.
- New `rm.prepare` / `rm.finish` / `rm.run` API, example notebook `examples/san_francisco_panama.ipynb`, LICENSE added (EUPL-1.2), Sphinx documentation site.
