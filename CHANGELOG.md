# Changelog

## Unreleased

- **Breaking:** only material-driven indices remain. Removed `rs_swirAlbedo`, `rs_ndbi`, `rs_ndvi`, `rs_brightness`, `rs_spectralFlatness` and `rs_<band>` (they depend on paint, shade/sun, moisture or nearby vegetation, reasons per index in `docs/naming.rst`). `rs_clayRatio` is now the median over the roof pixels of the per-pixel B11/B12 (pixels with B11 or B12 below 0.03 ignored). `compute_roof_spectra(id_raster, fused, building_ids, band_names=None, min_reflectance=0.03)` no longer takes `ortho_rgb`, `include_bands` or `include_visible`. `spectral_index_rasters` and `export_index_rasters` now write only `rs_clayRatio.tif`.

- **Breaking:** columns follow the project convention (camelCase, `rs_` for remote sensing): `roof_material` -> `rs_roof`, `roof_majority_fraction` -> `rs_roofShare`, `roof_swir_albedo` -> `rs_swirAlbedo`, `roof_ndbi` -> `rs_ndbi`, `roof_clay_ratio` -> `rs_clayRatio`, `roof_spectral_flatness` -> `rs_spectralFlatness`, `roof_brightness`/`roof_ndvi` -> `rs_brightness`/`rs_ndvi`, `roof_<band>` -> `rs_<band>`, and the cluster diagnostics to `rs_roofMajorityCluster`, `rs_roofSecondCluster`, `rs_roofSecondShare`, `rs_roofMajorityPixelCount`, `rs_roofValidPixelCount`, `rs_roofTotalPixelCount`, `rs_roofNodataFraction`, `rs_roofClusterDistanceMean`, `rs_roofClusterDistanceMargin`, `rs_roofShadowDominated`, `rs_roofClassificationStatus`. `apply-export` still accepts exports with the old `roof_material` column (with a warning).
- Whole-AOI rasters: `export_full_extent_cluster_raster` is now on by default (cluster and class rasters over every valid pixel), and the new `export_index_rasters` writes `rs_swirAlbedo.tif` and `rs_ndbi.tif` over the whole AOI (`spectral_index_rasters`).
- New documentation page *Naming conventions* (`docs/naming.rst`): roof classes and aliases, output columns, spectral indices and files.

- Example notebook: the first code cell after the install defines `OUTPUT = Path("output")` and every file the notebook writes (`work/`, `roof_material.gpkg`, `roof_map.html`) goes below it, so a new project only needs that one name changed. No hard-coded output paths or city names in file names.
- Per-building material-oriented spectral columns: `rs_swirAlbedo`, `rs_ndbi`, `rs_clayRatio`, `rs_spectralFlatness` (`unsupervised_classification/spectra.py`, optional `rs_brightness`, `rs_ndvi` and `roof_<band>`).
- Example notebook expanded: step-by-step explanations, quality-column and spectral-index tables, and plots (rasters and clusters, fusion quality, cluster spectra, material and status counts, quality maps, index violins and scatter, spectra per material, Topic map with the roof class raster).
- Fix: `import roof_material` no longer forces the Agg matplotlib backend, which hid inline figures in Jupyter.
- `assign_clusters(interactive=True)` now shows the clusters on a `fancymaps.match_classes` map with one dropdown per id (preset and `FANCYMAPS_AUTO_ACCEPT=1` supported for headless runs). Terminal fallback and explicit `labels` unchanged.
- Example notebook rewritten: AOI (`fancymaps.select_aoi`), footprints (upload or `footprint_downloaders` sources), roof pipeline, map class matching, gpkg, 3D map.
- Fix: footprint GeoDataFrames with non-integer ids (e.g. `overture/<uuid>`) get integer ids, originals kept in `source_id`.

- Footprints are downloaded automatically (`footprint_downloaders`) when `buildings_path` is unset.
- New `assign_clusters` (interactive widgets / terminal / dict) to map K-means ids to `dark_shadow`, `metalic`, `light_concrete`, `asphalt`. `metallic`/`bright_concrete` still accepted.
- New `rm.prepare` / `rm.finish` / `rm.run` API, example notebook `examples/san_francisco_panama.ipynb`, LICENSE added (EUPL-1.2), Sphinx documentation site.
