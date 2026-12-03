# roof_material

Roof material classification from Sentinel-2 + a high-resolution aerial/orthophoto
image, fused via Gram-Schmidt pan-sharpening and classified with unsupervised
K-means restricted to building footprints. Final output is a per-building
vector layer with a `roof_material` class, in EPSG:4326.

This site is the technical documentation: how each stage actually works, the
package's internal architecture, the math behind the fusion and clustering
steps, a full worked example, and the generated API reference. For install
instructions and a CLI quick-reference, see `README.md` in the
repository.

## What the pipeline does, end to end

Given building footprints, a Sentinel-2 scene and a high-resolution aerial
image of the same area, the pipeline:

1. Preprocesses both images onto a common metric grid.
2. Fuses them with Gram-Schmidt spectral sharpening, so the result has
   Sentinel-2's spectral richness (11 bands) at the aerial image's spatial
   resolution.
3. Restricts pixels to the union of building footprints.
4. Runs K-means (unsupervised, no labels) on those pixels only.
5. Resolves what each numeric cluster *means* -- metallic roof, bare
   concrete, deep shadow, or asphalt/tar -- either from a reference layer of
   known-material buildings, a manually authored mapping, or an interactive
   map where a human assigns it.
6. Assigns each building the class that covers the majority of its
   footprint, with an explicit confidence/dominance measure and status flag
   (not a calibrated probability).

The central methodological point, repeated throughout this documentation
because it shapes almost every design decision:

```{admonition} K-means clusters have no inherent physical meaning
:class: important

Nothing in the unsupervised step knows that "cluster 2" is metallic
roofing. Something else -- a reference dataset, a human, or a manually
written YAML file -- has to say so. The package refuses to guess; see
[Cluster ↔ material correspondence](pipeline.md).
```
## Where to go next

- **[Architecture](architecture.md)** -- package layout, why it's split the
  way it is, CRS handling.
- **[Theory & formulas](theory.md)** -- the actual math: Gram-Schmidt
  orthogonalization, K-means objective, the Hungarian algorithm for cluster
  correspondence, zonal statistics formulas.
- **[Pipeline stages](pipeline.md)** -- what each stage does and why,
  module by module.
- **[Interactive map](interactive-map.md)** and
  **[Quality report](quality-report.md)** -- the two main human-facing
  outputs.
- **[San José example](examples/san-jose.md)** -- a full worked run against
  93,044 real building footprints, with real output figures and a map
  screenshot.
- **[API reference](api/index.md)** -- generated from the source's Google-style
  docstrings.

```{toctree}
:maxdepth: 2
:caption: Contents
:hidden:

installation
architecture
theory
pipeline
naming
interactive-map
quality-report
limitations
testing
examples
api/index
citation
license
```
