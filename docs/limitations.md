# Known limitations

- K-means never knows what a cluster physically represents; a reference
  layer, manual mapping, or human review via the interactive map is
  required for semantic labels -- there is no way around this and the
  package does not try to hide it. See
  [Cluster ↔ material correspondence](pipeline.md#cluster-material-correspondence).
- `dark_shadow` may represent illumination/shadow conditions rather than a
  physical roofing material.
- `roof_majority_fraction` measures spatial dominance within a footprint, not a
  calibrated classification probability -- see
  [Zonal statistics](theory.md#zonal-per-building-statistics).
- Google/Bing basemap tiles are intended for evaluation/research use; the
  caller is responsible for complying with each provider's terms of
  service for their actual use case.
- The interactive map's exported GeoJSON (and hence a re-imported
  `apply-export` GeoPackage) carries the map's coordinate-precision
  rounding (~1.1 cm by default) on geometry; attribute values including
  `roof_material` are unaffected.
- Resampling Sentinel-2's 20 m/60 m bands onto a 10 m grid is a common-grid
  operation, not a source of new spatial information -- the actual spatial
  detail in the fused output comes entirely from the orthophoto/basemap
  (see [Gram-Schmidt spectral sharpening](theory.md#gram-schmidt-spectral-sharpening)).
