# Interactive map

`outputs/interactive_map.py` builds a self-contained (`file://`, no server)
Leaflet map via Folium. See the [San José example](examples/san-jose.md) for
a real screenshot.

## What it shows

- **Background imagery**: a layer control *and* an in-panel `<select>`
  dropdown both switch between Google Satellite (default), Google Hybrid,
  Esri World Imagery and OpenStreetMap -- both controls operate on the same
  Leaflet layers so they stay in sync. An **opacity slider** next to the
  dropdown fades the active background layer, so coloured footprints stay
  legible over busy imagery.
- **Building footprints**, coloured by cluster or resolved class, using a
  6-colour palette (`config.CLUSTER_COLORS`) deliberately avoiding red,
  green, blue, black, brown and reddish-brown -- those already dominate
  typical satellite basemap colours (vegetation, water, shadow, bare
  soil/roofs), so a cluster colour from the same family would be hard to
  tell apart from the imagery underneath.
- **A "Cluster raster (per pixel)" overlay**, an `ImageOverlay` built from
  `kmeans_clusters_4.tif` (see `raster_overlay.py`), so the actual per-pixel
  classification -- not just each building's majority colour -- can be
  inspected directly against the imagery.
- **A mapping panel** with one free-text input per cluster (pre-filled with
  suggestions, but any name can be typed), each with a colour swatch
  matching its map colour, and a live "assigned names" box that flags
  empty, duplicate, or stray-whitespace entries as you type.

## Exporting an assignment

Two buttons:

- **Export mapping (YAML)** downloads `cluster_mapping.yaml` for the
  `map-clusters`/`assign-buildings` CLI round-trip (statistics recomputed
  properly).
- **Export buildings (GeoJSON + roof_material)** re-evaluates every
  building's material from the current panel state and downloads a GeoJSON
  with every original column, no network round-trip.
  `roof_material.cli apply-export` then overwrites
  `buildings_roof_material.gpkg` from that file directly.

## Scale: what it took to make this work at 93,000+ buildings

This project was developed against, and tested on, all 93,044 buildings of
the San José dataset. Three fixes mattered:

```{admonition} prefer_canvas=True
:class: danger

Leaflet's default SVG renderer creates one DOM element per polygon. At
tens of thousands of buildings this is what actually made the page
hang/appear blank on open. Canvas rendering draws everything onto one
bitmap instead and stays responsive.
```
```{admonition} No duplicate data embed
:class: danger

The export button used to bake a *second* full copy of the building
GeoJSON into the page just for its own use. Confirmed via file
inspection this roughly doubled file size at 93k buildings (164 MB ->
71 MB once fixed). It now reads the data back out of the
already-rendered Leaflet layer via `.toGeoJSON()`.
```
```{admonition} Coordinate precision rounding, with a collapse-to-empty guard
:class: danger

Geometries default to full float64 precision (~1e-10 degrees), far
beyond anything visible on a map; `coordinate_precision` (default 7
decimal degrees, ~1.1 cm) trims that. A grid this coarse can, in
principle, collapse a small feature to an empty geometry -- verified as
a real edge case in `test_interactive_map.py` -- so any feature this
would happen to keeps its original geometry instead of vanishing from
the map.
```
## API

See [`outputs.interactive_map`](api/outputs.md) for the full function
reference.
