# Testing

```bash
.venv/bin/python -m pytest tests -q
```

69 tests, entirely offline (no network calls) via a synthetic dataset
(`scripts/create_synthetic_test_data.py`: a small Sentinel-2-like GeoTIFF,
a synthetic RGB orthophoto, and a buildings GeoPackage with a reference
`roof_material` column, all in EPSG:32616).

## Coverage

| Area | File(s) | What's checked |
|---|---|---|
| Band selection, CRS, alignment | `test_band_selection.py`, `test_crs.py`, `test_alignment.py` | Band identification by name/metadata, CRS handling, sub-pixel offset detection |
| Gram-Schmidt fusion | `test_gram_schmidt.py` | Shape, genuinely-not-concatenation, NoData restoration, determinism |
| Building mask | `test_masks.py` | Rasterization correctness |
| K-means clustering | `test_clustering.py` | Fixed cluster count, auto-selection via silhouette score |
| Cluster mapping | `test_cluster_mapping.py` | Hungarian-algorithm reference matching, manual YAML validation, template generation |
| Zonal statistics | `test_zonal_majority.py` | Majority/low-dominance/insufficient-data status flags, and a **performance regression test** for the O(n×raster) bug described in [Pipeline stages](pipeline.md) |
| Downloader | `test_downloader.py` | Tile math, zoom resolution/clamping, and a direct regression test for the basemap mosaic georeferencing bug |
| Interactive map | `test_interactive_map.py` | No duplicate data embed, coordinate-precision rounding (and its collapse-to-empty edge case), roof_majority_fraction rounding, basemap options, cluster-overlay wiring |
| Markdown report | `test_markdown_report.py` | Table orientation/renaming, figure-grid structure, graceful no-op when `pandoc` is missing |
| Quality plots | `test_quality_plots.py` | Palette hue checks (no red/green/blue/black/brown), colourbar tick correctness |
| Export round-trip | `test_apply_export.py`, `test_cli_apply_export.py` | GeoJSON→GeoPackage conversion, exercised via the `apply-export` CLI subcommand after a full synthetic `run-all` |
| End to end | `test_integration_synthetic.py` | Full offline `run-all` on the synthetic dataset |

## Philosophy

Every test that asserts *correctness* against a specific numeric bug found
during development (the Sentinel-2 mosaic gap, the basemap georeferencing
inflation, the zonal-assignment rescan) is written as a **regression test**
first: it reproduces the failure mode with a small synthetic case, then
asserts the fix. This is intentional -- these were real, silent bugs (no
exception raised, just wrong output), so the tests exist specifically to
catch a re-introduction, not just to exercise the happy path.
