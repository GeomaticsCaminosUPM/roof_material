# API reference

Generated directly from the source's Google-style docstrings via
Sphinx autodoc (napoleon). Pages are organized to
mirror the package layout described in [Architecture](../architecture.md):

- **[config](config.md)** -- `PipelineConfig` and its nested config groups, `CLUSTER_COLORS`, `ROOF_MATERIAL_CLASSES`
- **[cli](cli.md)** -- CLI entry point and the `run_*` orchestration functions each subcommand calls
- **[validation](validation.md)** -- pre-flight input checks
- **[raster_io](raster_io.md)** -- rasterio read/write helpers
- **[downloader](downloader.md)** -- Sentinel-2 + basemap acquisition
- **[outputs](outputs.md)** -- interactive map, Markdown/PDF report, metadata, export round-trip
- **[unsupervised_classification](unsupervised_classification.md)** -- the Gram-Schmidt + K-means method itself

```{toctree}
:hidden:

assign
config
cli
validation
raster_io
downloader
outputs
unsupervised_classification
```
