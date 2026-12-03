Naming
======

Roof classes, output columns and files of ``roof_material``. Remote-sensing columns start with ``rs_``. The full project
convention is described in the *Naming conventions* page of ``exposure_database``.

Roof classes
------------

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - Class (``rs_roof``)
     - Raster code
     - Also accepted on input
   * - ``dark_shadow``
     - 0
     - none
   * - ``metalic``
     - 1
     - ``metallic``, ``metal``
   * - ``light_concrete``
     - 2
     - ``bright_concrete``
   * - ``asphalt``
     - 3
     - none

The raster code is the position of the class in this list (``roof_material_classes.tif``, -1 = no class).
Cluster ids ``0`` to ``3`` come from K-means and have no names until you match them to a class.

Per-building output columns
---------------------------

Written to ``buildings_roof_material.gpkg`` and ``building_cluster_statistics.csv``. Columns of the roof analysis start with ``rs_``.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Column
     - Meaning
   * - ``building_id``
     - integer id of the footprint (ids that are not integers are replaced, the original kept in ``source_id``)
   * - ``rs_roof``
     - class of the majority cluster (empty when the building is not classified)
   * - ``rs_roofMajorityCluster``, ``rs_roofMajorityPixelCount``, ``rs_roofShare``
     - cluster with most roof pixels, its pixel count and share (0 to 1)
   * - ``rs_roofSecondCluster``, ``rs_roofSecondShare``
     - runner-up cluster and its share
   * - ``rs_roofValidPixelCount``, ``rs_roofTotalPixelCount``, ``rs_roofNodataFraction``
     - classified pixels, all pixels of the footprint, and the share without data
   * - ``rs_roofClusterDistanceMean``, ``rs_roofClusterDistanceMargin``
     - spectral distance to the assigned centroid, and the mean gap to the second-nearest centroid
   * - ``rs_roofShadowDominated``
     - ``True`` when the class is ``dark_shadow``
   * - ``rs_roofClassificationStatus``
     - ``classified``, ``low_dominance`` (majority share below 0.5), ``insufficient_data`` (fewer than 3
       valid pixels) or ``mapping_required`` (no cluster mapping yet)

Spectral index
--------------

One material index, prefixed ``rs_``. It is kept because it follows the roofing material and not the
paint, the light, the water content or the vegetation around:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Column
     - Meaning and range
   * - ``rs_clayRatio``
     - median over the roof pixels of the per-pixel ``B11 / B12`` (about 1.61 and 2.19 micrometres,
       surface reflectance, pixels with B11 or B12 below 0.03 are ignored). About 1 for flat spectra (metal,
       asphalt). Above about 1.15 where the 2.2 micrometre absorption of fired clay, cement or concrete shows.
       Usual range 0.8 to 1.6.

Why this one and not the others (one line each):

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Index
     - Verdict
   * - ``rs_clayRatio`` (B11/B12)
     - **kept**: a ratio cancels sun angle, shade and roof slope. Both bands are shortwave infrared, where
       pigments are transparent and the substrate dominates. It is the Sentinel-2 form of the USGS / Sabins
       clay-mineral ratio. Known weakness: very wet surfaces absorb more at 2.2 than at 1.6 micrometres,
       which raises the ratio a little, and 10 to 20 m pixels still mix roof and street.
   * - ``rs_swirAlbedo`` (mean of B11, B12)
     - **removed**: an absolute reflectance, so shade, sun angle, roof slope, dirt and moisture move it as
       much as the material does.
   * - ``rs_ndbi`` ((B11 - B08) / (B11 + B08))
     - **removed**: B08 is near infrared, high for any vegetation in the pixel, and B11 drops with moisture.
       It measures green and wet versus dry more than roofing material.
   * - ``rs_ndvi``
     - **removed**: vegetation, not roofing material.
   * - ``rs_brightness``
     - **removed**: visible brightness is paint, dirt and shade.
   * - ``rs_spectralFlatness`` (all 11 bands)
     - **removed**: includes the visible and near-infrared bands, so paint colour and vegetation enter it.
   * - ``rs_<band>`` (single band means)
     - **removed**: absolute reflectance of one band. See ``rs_swirAlbedo``.

What the pipeline cannot give. With Sentinel-2 the last band is B12 at 2.19 micrometres, so the 2.2 micrometre
absorption depth (which needs a shoulder beyond it) cannot be computed. ``(B11 - B12) / (B11 + B12)`` and any SWIR-only
spread are monotonic transforms of ``B11 / B12`` and add nothing. The pipeline uses the least cloudy scene of each tile,
not a multi-date composite, so there is no per-date median. The index is as stable as that one scene.

Files
-----

All in the output directory:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - File
     - Content
   * - ``downloaded_sentinel.tif``, ``downloaded_basemap.tif``
     - downloaded Sentinel-2 bands and orthophoto
   * - ``sentinel_preprocessed_10m.tif``, ``orthophoto_preprocessed_4m.tif``
     - cleaned inputs
   * - ``fused_bands.tif``
     - the 11 Sentinel-2 bands sharpened to the orthophoto grid
   * - ``kmeans_clusters_4.tif``
     - cluster id of every pixel (0 to 3, -1 = no data)
   * - ``cluster_mapping.yaml``
     - your cluster id to class matching
   * - ``roof_material_classes.tif``, ``roof_material_classes_full_extent.tif``
     - class code of every pixel inside the footprints, and of every pixel of the whole AOI (see the table above)
   * - ``kmeans_clusters_4_full_extent.tif``
     - cluster id of every pixel of the whole AOI (``export_full_extent_cluster_raster``, on by default)
   * - ``rs_clayRatio.tif``
     - the per-pixel ratio as a continuous map over the whole AOI (``export_index_rasters``, on by default)
   * - ``building_id_raster.tif``, ``building_mask.tif``
     - footprint ids and mask on the same grid
   * - ``buildings_roof_material.gpkg``, ``building_cluster_statistics.csv``
     - the per-building columns above
   * - ``cluster_centroids.csv``, ``kmeans_diagnostics.csv``, ``fusion_quality_report.csv``, ``execution.log``
     - clustering and quality diagnostics
