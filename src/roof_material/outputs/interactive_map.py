"""Self-contained interactive Folium map for reviewing cluster assignments.

The generated HTML file is meant to be opened directly (``file://``) with no
server: it renders building footprints coloured by cluster/class, lets the
user switch the background imagery (Google Satellite, Google Hybrid, Esri
World Imagery, OpenStreetMap) via Folium's layer control, and offers an
in-page panel to pick a semantic class per cluster.

Clicking "Export buildings" re-evaluates every building's ``roof_material``
from the current cluster-to-class choices and downloads a GeoJSON carrying
every original attribute column plus the resolved ``roof_material`` (no
network round-trip -- a client-side Blob download). Browsers cannot write a
real GeoPackage (SQLite binary) from JavaScript without a heavy embedded
database engine, so GeoJSON is the export format; ``apply_export.py``
converts and overwrites the original GeoPackage from it in one command. The
export panel reads the building data back out of the already-rendered
Leaflet layer (via ``.toGeoJSON()``) instead of embedding a second copy of
it, since for large building counts a second copy roughly doubled the file
size.
"""

from __future__ import annotations

from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import shapely
from branca.element import MacroElement
from jinja2 import Template

from ..config import CLUSTER_COLORS, ROOF_MATERIAL_CLASSES
from ..logging_utils import get_logger

LOGGER = get_logger(__name__)

# Same palette as the static QC plots (unsupervised_classification/quality.py):
# avoids red/green/blue/black, which already dominate satellite imagery.
_PALETTE = list(CLUSTER_COLORS)

# name -> (xyz url template, attribution). Google/Bing tiles are for
# evaluation/research use only; see downloader/basemap_source.py.
_BASEMAP_LAYERS: dict[str, tuple[str, str]] = {
    "Google Satellite": (
        "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        "Imagery &copy; Google",
    ),
    "Google Hybrid": (
        "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        "Imagery &copy; Google",
    ),
    "Esri World Imagery": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "Imagery &copy; Esri, Maxar, Earthstar Geographics",
    ),
}
# Bing Aerial is intentionally omitted: its XYZ tiles are addressed by
# quadkey, not {x}/{y}/{z}, so it needs a custom TileLayer.get_name/url
# scheme rather than folium's plain template substitution.


def _download_blob_js(var_name: str, filename: str, mime: str) -> str:
    """Return JS that downloads a string variable as a file via a Blob.

    Args:
        var_name: Name of the JS variable already holding the text content.
        filename: Suggested filename for the download.
        mime: MIME type for the Blob.

    Returns:
        A JS statement block performing the download.
    """
    return f"""
            var blob = new Blob([{var_name}], {{type: '{mime}'}});
            var url = URL.createObjectURL(blob);
            var a = document.createElement('a');
            a.href = url;
            a.download = '{filename}';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
    """


class _MappingPanel(MacroElement):
    """A vanilla-JS control panel to pick a class per cluster and export results."""

    _template = Template(
        """
        {% macro html(this, kwargs) %}
        <div id="cluster-mapping-panel" style="
            position: fixed; top: 10px; right: 10px; z-index: 9999;
            background: white; padding: 12px 14px; border-radius: 6px;
            box-shadow: 0 1px 6px rgba(0,0,0,0.4); font-family: sans-serif;
            font-size: 13px; max-width: 260px;">
          <div>
            <b>Background map</b>
            <select id="basemap-select" style="width:100%;margin-top:2px;"></select>
            <div style="margin-top:4px;display:flex;align-items:center;gap:6px;">
              <label for="basemap-opacity" style="white-space:nowrap;">Opacity</label>
              <input type="range" id="basemap-opacity" min="0" max="100" value="100"
                     style="flex:1;">
              <span id="basemap-opacity-value" style="width:2.5em;text-align:right;">100%</span>
            </div>
          </div>
          <b style="display:block;margin-top:10px;">Cluster &rarr; material mapping</b>
          <div id="cluster-inputs"></div>
          <datalist id="class-name-suggestions"></datalist>
          <div style="margin-top:8px;">
            <b>Assigned names (unique)</b>
            <div id="unique-names-box" style="
                margin-top:2px; padding:4px 6px; background:#f5f5f5;
                border:1px solid #ddd; border-radius:4px; min-height:1.4em;
                font-family:monospace; font-size:11px; white-space:pre-wrap;
                word-break:break-all;">(none yet)</div>
          </div>
          <button id="export-mapping-btn" style="margin-top:8px;width:100%;">
            Export mapping (YAML)
          </button>
          <button id="export-buildings-btn" style="margin-top:6px;width:100%;">
            Export buildings (GeoJSON + roof_material)
          </button>
          <div style="margin-top:6px;font-size:11px;color:#555;">
            Save the GeoJSON export over
            <code>{{ this.buildings_filename }}</code>'s folder, then run
            <code>apply-export</code> to overwrite the original GeoPackage
            with the final <code>roof_material</code> values.
          </div>
        </div>
        <script>
        (function() {
          var classNames = {{ this.class_names|tojson }};
          var clusterIds = {{ this.cluster_ids|tojson }};
          var buildingsLayerVarName = {{ this.buildings_layer_var_name|tojson }};
          var palette = {{ this.palette|tojson }};
          var basemapOptions = {{ this.basemap_options|tojson }};
          var mapVarName = {{ this.map_var_name|tojson }};
          var container = document.getElementById('cluster-inputs');
          var suggestions = document.getElementById('class-name-suggestions');
          classNames.forEach(function(name) {
            var opt = document.createElement('option');
            opt.value = name;
            suggestions.appendChild(opt);
          });

          function colorForCluster(cid) {
            var n = Number(cid);
            return palette[((n % palette.length) + palette.length) % palette.length];
          }

          clusterIds.forEach(function(cid) {
            var row = document.createElement('div');
            row.style.marginTop = '4px';
            var swatch = document.createElement('span');
            swatch.style.display = 'inline-block';
            swatch.style.width = '12px';
            swatch.style.height = '12px';
            swatch.style.marginRight = '4px';
            swatch.style.border = '1px solid #333';
            swatch.style.backgroundColor = colorForCluster(cid);
            swatch.title = 'cluster ' + cid + ' colour on the map';
            var label = document.createElement('label');
            label.textContent = 'cluster_' + cid + ': ';
            var input = document.createElement('input');
            input.type = 'text';
            input.id = 'cluster-input-' + cid;
            input.setAttribute('list', 'class-name-suggestions');
            input.style.width = '115px';
            input.placeholder = 'type a class name...';
            // Deliberately NOT pre-filled from classNames -- K-means clusters
            // have no known meaning until a human assigns one (or a reference
            // layer/manual mapping resolves it upstream), so no cluster
            // should look "already assigned" on open. classNames only power
            // the autocomplete suggestions (the <datalist> above).
            input.addEventListener('input', renderUniqueNames);
            row.appendChild(swatch);
            row.appendChild(label);
            row.appendChild(input);
            container.appendChild(row);
          });

          var basemapSelect = document.getElementById('basemap-select');
          basemapOptions.forEach(function(option) {
            var opt = document.createElement('option');
            opt.value = option[1];
            opt.textContent = option[0];
            basemapSelect.appendChild(opt);
          });
          basemapSelect.value = basemapOptions.length ? basemapOptions[0][1] : '';
          basemapSelect.addEventListener('change', function() {
            var map = window[mapVarName];
            basemapOptions.forEach(function(option) {
              var layer = window[option[1]];
              if (!layer) { return; }
              if (option[1] === basemapSelect.value) { map.addLayer(layer); }
              else { map.removeLayer(layer); }
            });
          });

          var opacitySlider = document.getElementById('basemap-opacity');
          var opacityValueLabel = document.getElementById('basemap-opacity-value');
          opacitySlider.addEventListener('input', function() {
            var opacity = Number(opacitySlider.value) / 100;
            opacityValueLabel.textContent = opacitySlider.value + '%';
            // Set on every basemap layer (not just the active one) so
            // whichever one becomes active later already has the chosen
            // opacity applied.
            basemapOptions.forEach(function(option) {
              var layer = window[option[1]];
              if (layer && layer.setOpacity) { layer.setOpacity(opacity); }
            });
          });

          function currentMapping() {
            var mapping = {};
            clusterIds.forEach(function(cid) {
              var input = document.getElementById('cluster-input-' + cid);
              mapping[cid] = input.value.trim();
            });
            return mapping;
          }

          function renderUniqueNames() {
            var mapping = currentMapping();
            var seen = {};
            var display = [];
            clusterIds.forEach(function(cid) {
              var raw = document.getElementById('cluster-input-' + cid).value;
              var trimmed = mapping[cid];
              var flags = [];
              if (raw !== trimmed) { flags.push('has leading/trailing spaces'); }
              if (trimmed === '') { flags.push('empty'); }
              var key = trimmed.toLowerCase();
              if (trimmed !== '' && seen[key]) { flags.push('duplicate of another cluster'); }
              if (trimmed !== '') { seen[key] = true; }
              var line = 'cluster_' + cid + ' -> "' + trimmed + '"';
              if (flags.length) { line += '  [' + flags.join(', ') + ']'; }
              display.push(line);
            });
            document.getElementById('unique-names-box').textContent =
              display.length ? display.join('\\n') : '(none yet)';
          }

          renderUniqueNames();

          document.getElementById('export-mapping-btn').addEventListener('click', function() {
            var mapping = currentMapping();
            var lines = ['cluster_mapping:'];
            clusterIds.forEach(function(cid) {
              lines.push('  ' + cid + ': ' + mapping[cid]);
            });
            var yamlText = lines.join('\\n') + '\\n';
            """
        + _download_blob_js("yamlText", "cluster_mapping.yaml", "text/yaml")
        + """
          });

          document.getElementById('export-buildings-btn').addEventListener('click', function() {
            var mapping = currentMapping();
            var exported = window[buildingsLayerVarName].toGeoJSON();
            exported.features.forEach(function(feature) {
              var cluster = feature.properties.roof_majority_cluster;
              if (cluster !== null && cluster !== undefined && mapping.hasOwnProperty(String(cluster))) {
                feature.properties.roof_material = mapping[String(cluster)];
              }
            });
            var geojsonText = JSON.stringify(exported);
            """
        + _download_blob_js("geojsonText", "buildings_roof_material.geojson", "application/geo+json")
        + """
          });
        })();
        </script>
        {% endmacro %}
        """
    )

    def __init__(
        self,
        cluster_ids: list[int],
        class_names: tuple[str, ...],
        buildings_layer_var_name: str,
        buildings_filename: str,
        basemap_options: list[tuple[str, str]],
        map_var_name: str,
        palette: list[str] = _PALETTE,
    ) -> None:
        """Create the panel.

        Args:
            cluster_ids: Cluster ids to show one text input for.
            class_names: Autocomplete suggestions offered while typing in
                any cluster's input (a shared ``<datalist>``). Never used to
                pre-fill a value -- every input starts blank, since no
                cluster should look already assigned before a human (or an
                upstream reference/manual mapping) has actually decided.
            buildings_layer_var_name: JS variable name of the already
                rendered Leaflet buildings layer (``geojson_layer.get_name()``),
                read back via ``.toGeoJSON()`` on export instead of
                embedding a second copy of the building data.
            buildings_filename: Name of the original GeoPackage, shown as a
                hint for where to save the exported file.
            basemap_options: Ordered (label, JS variable name) pairs for
                every background layer added by :func:`_add_basemap_layers`,
                shown as a ``<select>`` dropdown in the panel so the
                background can be switched without using Folium's separate
                layer control.
            map_var_name: JS variable name of the target ``L.map`` instance,
                used by the basemap dropdown to add/remove layers.
            palette: Hex colours matched to cluster ids, shown as a small
                swatch next to each cluster's input.
        """
        super().__init__()
        self._name = "MappingPanel"
        self.cluster_ids = cluster_ids
        self.class_names = list(class_names)
        self.buildings_layer_var_name = buildings_layer_var_name
        self.buildings_filename = buildings_filename
        self.basemap_options = basemap_options
        self.map_var_name = map_var_name
        self.palette = palette


class _BuildingsLayer(MacroElement):
    """A Leaflet GeoJSON layer built from ``JSON.parse`` instead of a JS literal.

    ``folium.GeoJson`` embeds its data as a raw JavaScript object literal
    (``var x = {...huge object...};``), which the browser's JS engine must
    *parse as code*. For tens of thousands of features that is dramatically
    slower than ``JSON.parse`` of an equivalent string (a dedicated,
    much faster tokenizer) -- slow enough to make the page appear to hang
    or never finish loading. Embedding the same data as a quoted string and
    parsing it at runtime avoids that entirely.
    """

    _template = Template(
        """
        {% macro script(this, kwargs) %}
        var {{ this.layer_var_name }} = (function() {
          var data = JSON.parse({{ this.geojson_text|tojson }});
          var palette = {{ this.palette|tojson }};
          var clusterCol = {{ this.cluster_col|tojson }};
          var popupFields = {{ this.popup_fields|tojson }};

          function colorFor(value) {
            if (value === null || value === undefined) { return '#999999'; }
            var n = Number(value);
            if (!isNaN(n)) {
              return palette[((Math.trunc(n) % palette.length) + palette.length) % palette.length];
            }
            var hash = 0;
            var s = String(value);
            for (var i = 0; i < s.length; i++) { hash = (hash * 31 + s.charCodeAt(i)) | 0; }
            return palette[Math.abs(hash) % palette.length];
          }

          var layer = L.geoJson(data, {
            style: function(feature) {
              return {
                fillColor: colorFor(feature.properties[clusterCol]),
                color: '#333333', weight: 0.6, fillOpacity: 0.7,
              };
            },
            onEachFeature: function(feature, featureLayer) {
              if (popupFields.length && feature.properties) {
                var rows = popupFields
                  .filter(function(f) { return f in feature.properties; })
                  .map(function(f) { return f + ': ' + feature.properties[f]; })
                  .join('<br>');
                featureLayer.bindPopup(rows);
              }
            },
          }).addTo({{ this.map_var_name }});
          return layer;
        })();
        {% endmacro %}
        """
    )

    def __init__(
        self,
        geojson_text: str,
        cluster_col: str,
        popup_fields: list[str],
        map_var_name: str,
        layer_var_name: str,
        palette: list[str] = _PALETTE,
    ) -> None:
        """Create the layer.

        Args:
            geojson_text: The buildings FeatureCollection, already
                JSON-encoded as a string (``json.dumps(...)``).
            cluster_col: Feature property used to pick a fill colour.
            popup_fields: Feature properties shown in each building's popup.
            map_var_name: JS variable name of the target ``L.map`` instance.
            layer_var_name: JS variable name this layer is assigned to, so
                other scripts (the export panel) can reference it.
            palette: Hex colours to cycle through for numeric cluster ids.
        """
        super().__init__()
        self._name = "BuildingsLayer"
        self.geojson_text = geojson_text
        self.cluster_col = cluster_col
        self.popup_fields = popup_fields
        self.map_var_name = map_var_name
        self.layer_var_name = layer_var_name
        self.palette = palette


def _add_basemap_layers(fmap: folium.Map) -> list[tuple[str, str]]:
    """Add the selectable high-resolution imagery layers plus OpenStreetMap.

    Only one layer is shown at a time; the user switches between them with
    Folium's own layer control, or the panel's basemap dropdown (see
    :func:`build_cluster_assignment_map`). The first entry of
    :data:`_BASEMAP_LAYERS` (Google Satellite) is shown by default, since it
    is the highest-resolution option most useful for reviewing roofs;
    OpenStreetMap is available but not shown initially.

    Args:
        fmap: The map to add the base layers to, mutated in place.

    Returns:
        Ordered list of (label, JS variable name) for every basemap layer
        added, first entry shown by default -- passed to the panel so it
        can offer the same choice as a ``<select>`` dropdown.
    """
    options: list[tuple[str, str]] = []
    for is_first, (name, (url, attribution)) in _enumerate_first(_BASEMAP_LAYERS.items()):
        layer = folium.TileLayer(
            tiles=url,
            name=name,
            attr=attribution,
            control=True,
            overlay=False,
            show=is_first,
            max_zoom=20,
        )
        layer.add_to(fmap)
        options.append((name, layer.get_name()))
    osm_layer = folium.TileLayer(
        tiles="OpenStreetMap", name="OpenStreetMap", control=True, show=False,
    )
    osm_layer.add_to(fmap)
    options.append(("OpenStreetMap", osm_layer.get_name()))
    return options


def _enumerate_first(items):
    """Yield (is_first_item, item) pairs for an iterable.

    Args:
        items: Any iterable.

    Yields:
        Tuples of (True only for the first item, item).
    """
    for index, item in enumerate(items):
        yield index == 0, item


def _round_geometry_precision(
    buildings_gdf_4326: gpd.GeoDataFrame, decimals: int = 7
) -> gpd.GeoDataFrame:
    """Snap geometry coordinates to a fixed decimal precision.

    Coordinates keep their full float64 precision by default (roughly 1e-10
    degrees, far beyond any visible or practically meaningful difference),
    which needlessly bloats the embedded GeoJSON for large building counts.
    7 decimal degrees is about 1.1 cm at the equator. This is applied only
    to the copy of the geometry shown/exported by this map -- the
    pipeline's real `buildings_roof_material.gpkg` is untouched -- but note
    the "Export buildings" button does read its geometry back from this
    (rounded) map layer, so a re-imported export carries this same rounding.

    Args:
        buildings_gdf_4326: Building footprints in EPSG:4326.
        decimals: Number of decimal degrees to keep.

    Returns:
        A copy of ``buildings_gdf_4326`` with rounded geometries. A feature
        whose rounding would collapse it to empty/invalid (grid coarser
        than the feature itself -- possible with a very low ``decimals``)
        keeps its original, unrounded geometry instead of vanishing from
        the map.

    Raises:
        ValueError: If ``decimals`` is negative.
    """
    if decimals < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals}")
    rounded = buildings_gdf_4326.copy()
    grid_size = 10 ** (-decimals)
    snapped = shapely.set_precision(rounded.geometry.values, grid_size=grid_size)
    collapsed = shapely.is_empty(snapped) & ~rounded.geometry.is_empty
    if collapsed.any():
        LOGGER.warning(
            "coordinate_precision=%d collapsed %d feature(s) to empty geometry; "
            "keeping their original (unrounded) geometry instead",
            decimals, int(collapsed.sum()),
        )
        snapped = np.where(collapsed, rounded.geometry.values, snapped)
    rounded["geometry"] = snapped
    return rounded


def build_cluster_assignment_map(
    buildings_gdf_4326: gpd.GeoDataFrame,
    cluster_col: str,
    output_html_path: str | Path,
    class_names: tuple[str, ...] = ROOF_MATERIAL_CLASSES,
    source_gpkg_name: str = "buildings_roof_material.gpkg",
    cluster_overlay_path: str | Path | None = None,
    cluster_overlay_bounds: list[list[float]] | None = None,
    coordinate_precision: int = 7,
) -> Path:
    """Build the self-contained interactive cluster-assignment review map.

    Args:
        buildings_gdf_4326: Building footprints with statistics, in EPSG:4326.
        cluster_col: Column used to colour footprints (e.g. "roof_majority_cluster"
            or "roof_material").
        output_html_path: Destination HTML file.
        class_names: Autocomplete suggestions for the four cluster inputs
            (never used to pre-fill a value -- see :class:`_MappingPanel`).
        source_gpkg_name: Filename of the original GeoPackage, shown in the
            panel as a hint for the ``apply-export`` overwrite step.
        cluster_overlay_path: Optional path to a colourized per-pixel cluster
            PNG (see ``outputs.write_cluster_overlay``), added as a
            toggleable raster layer so the per-pixel classification -- not
            just the per-building majority colour -- can be inspected
            directly on the map.
        cluster_overlay_bounds: Required when ``cluster_overlay_path`` is
            given: its geographic bounds as
            ``[[south, west], [north, east]]`` (EPSG:4326).
        coordinate_precision: Decimal degrees kept in the embedded building
            geometries (see :func:`_round_geometry_precision`); reduces file
            size for large building counts without visible effect. Applies
            only to this map, never to the pipeline's real outputs.

    Returns:
        The path of the written HTML file.
    """
    buildings_gdf_4326 = _round_geometry_precision(buildings_gdf_4326, coordinate_precision)
    if "roof_majority_fraction" in buildings_gdf_4326.columns:
        # Displayed in popups as a spatial-dominance indicator, not a
        # calibrated probability -- 2 decimals is plenty and keeps the
        # popup readable instead of a long float64 tail.
        buildings_gdf_4326 = buildings_gdf_4326.copy()
        buildings_gdf_4326["roof_majority_fraction"] = buildings_gdf_4326["roof_majority_fraction"].round(2)

    if buildings_gdf_4326.empty:
        centroid = (0.0, 0.0)
    else:
        bounds = buildings_gdf_4326.total_bounds
        centroid = ((bounds[1] + bounds[3]) / 2.0, (bounds[0] + bounds[2]) / 2.0)

    # prefer_canvas: Leaflet's default SVG renderer creates one DOM element
    # per polygon, which for tens of thousands of buildings is what actually
    # makes the page unresponsive/blank on open -- canvas rendering draws
    # them onto a single bitmap instead, and stays responsive at that scale.
    fmap = folium.Map(
        location=centroid, zoom_start=17, control_scale=True, tiles=None, prefer_canvas=True,
    )
    basemap_options = _add_basemap_layers(fmap)

    if cluster_overlay_path is not None and cluster_overlay_bounds is not None:
        folium.raster_layers.ImageOverlay(
            image=str(cluster_overlay_path),
            bounds=cluster_overlay_bounds,
            name="Cluster raster (per pixel)",
            opacity=0.7,
            show=False,
        ).add_to(fmap)

    popup_fields = [
        c for c in (
            "building_id", "roof_majority_cluster", "roof_material",
            "roof_majority_fraction", "roof_classification_status",
        ) if c in buildings_gdf_4326.columns
    ]

    buildings_layer_var_name = "buildingsLayer"
    buildings_layer = _BuildingsLayer(
        buildings_gdf_4326.to_json(),
        cluster_col=cluster_col,
        popup_fields=popup_fields,
        map_var_name=fmap.get_name(),
        layer_var_name=buildings_layer_var_name,
    )
    buildings_layer.add_to(fmap)

    cluster_ids = sorted(
        {int(v) for v in buildings_gdf_4326.get("roof_majority_cluster", []).dropna().unique()}
    ) if "roof_majority_cluster" in buildings_gdf_4326.columns else [0, 1, 2, 3]
    if not cluster_ids:
        cluster_ids = [0, 1, 2, 3]

    if class_names and len(class_names) != len(cluster_ids):
        LOGGER.warning(
            "%d candidate class name(s) given but %d clusters were found; "
            "names are only used as suggestions/initial values, extra or "
            "missing ones are fine but check this is intentional",
            len(class_names), len(cluster_ids),
        )

    fmap.get_root().add_child(
        _MappingPanel(
            cluster_ids, class_names, buildings_layer_var_name, source_gpkg_name,
            basemap_options=basemap_options, map_var_name=fmap.get_name(),
        )
    )
    folium.LayerControl().add_to(fmap)

    destination = Path(output_html_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(destination))
    LOGGER.info("wrote interactive cluster-assignment map to %s", destination)
    return destination
