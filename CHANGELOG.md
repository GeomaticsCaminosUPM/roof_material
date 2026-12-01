# Changelog

## Unreleased

- Per-building material-oriented spectral columns: `roof_swir_albedo`, `roof_ndbi`, `roof_clay_ratio`, `roof_spectral_flatness` (`unsupervised_classification/spectra.py`; optional `roof_brightness`, `roof_ndvi` and `roof_<band>`).
- Example notebook expanded: step-by-step explanations, quality-column and spectral-index tables, and plots (rasters and clusters, fusion quality, cluster spectra, material and status counts, quality maps, index violins and scatter, spectra per material, Topic map with the roof class raster).
- Fix: `import roof_material` no longer forces the Agg matplotlib backend, which hid inline figures in Jupyter.
- `assign_clusters(interactive=True)` now shows the clusters on a `fancymaps.match_classes` map with one dropdown per id (preset and `FANCYMAPS_AUTO_ACCEPT=1` supported for headless runs); terminal fallback and explicit `labels` unchanged.
- Example notebook rewritten: AOI (`fancymaps.select_aoi`), footprints (upload or `footprint_downloaders` sources), roof pipeline, map class matching, gpkg, 3D map.
- Fix: footprint GeoDataFrames with non-integer ids (e.g. `overture/<uuid>`) get integer ids, originals kept in `source_id`.

- Footprints are downloaded automatically (`footprint_downloaders`) when `buildings_path` is unset.
- New `assign_clusters` (interactive widgets / terminal / dict) to map K-means ids to `dark_shadow`, `metalic`, `light_concrete`, `asphalt`; `metallic`/`bright_concrete` still accepted.
- New `rm.prepare` / `rm.finish` / `rm.run` API, example notebook `examples/san_francisco_panama.ipynb`, LICENSE added (EUPL-1.2), Sphinx documentation site.
