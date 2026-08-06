# Quality report

`outputs/markdown_report.py` writes `quality_report.md` plus a `figures/`
folder of real JPEG files (not embedded base64) -- a plain-Markdown report
that renders in any viewer, plus `render_markdown_to_pdf` renders it to
`quality_report.pdf` via `pandoc` + a LaTeX engine when they're available on
`PATH` (a missing `pandoc` only logs a warning, never fails the run: the
Markdown + figures remain the source of truth either way).

## Structure

1. **Metrics tables** -- cluster centroids and fusion QC metrics (see
   [Theory & formulas](theory.md#fusion-quality-metrics) for what each
   metric means), with long column names shortened
   (`mean_spectral_angle_rad` → `spec_angle`) and whichever orientation
   (as-given or transposed) has fewer columns chosen automatically, so a
   table doesn't overflow the PDF page width in either direction.
2. **A 2×3 figure grid**: row 1 is the full processed extent (orthophoto
   RGB, fused RGB, cluster map), row 2 is the same three views on a
   centred detail crop -- so you can both see the whole processed area and
   inspect fine detail on individual roofs.
3. **A diagnostics row**: the per-cluster pixel-count histogram and the
   spectral centroid plot, side by side.

See [San José example](examples/san-jose.md) for the real generated
figures from a full run.

!!! danger "Colourbar bug, fixed"
    The cluster map's colourbar used to be sized to the full 6-colour
    palette regardless of how many clusters were actually present,
    producing unused categories and non-integer tick labels like
    `4.5`/`5.5` for what are always integer cluster ids. It's now sized to
    the clusters actually present -- verified in `test_quality_plots.py` by
    inspecting the rendered colourbar's tick values directly.

## API

See [`unsupervised_classification.quality`](api/unsupervised_classification.md)
and [`outputs.markdown_report`](api/outputs.md) for the full function
reference.
