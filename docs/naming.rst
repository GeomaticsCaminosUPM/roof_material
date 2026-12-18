Naming
======

Roof classes, output columns and files of ``roof_material``. Remote-sensing columns start with ``rs_``. The full project
convention is described in the *Naming conventions* page of ``exposure_database``.

Roof classes
------------

The classes, the ``rs_roof*`` columns and the cluster rasters exist only when the classification is switched on with
``n_classes`` (for example ``n_classes=4``). By default they are not written.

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

Spectral columns
----------------

Three material related columns are written by default. Each is the median over the roof pixels of the
per-pixel value, so mixed edge pixels are ignored. All three are unchanged by a common brightness factor
(sun angle, shade, roof slope). Inputs are surface reflectance, ``(DN + offset) / 10000``, with offset -1000
for processing baseline 04.00 or later. The downloader applies the offset per scene.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Column
     - Meaning and range
   * - ``rs_clayRatio``
     - ``B11 / B12`` (about 1.61 and 2.19 micrometres, pixels with B11 or B12 below 0.03 are ignored). About 1
       for flat spectra (metal, asphalt). Above about 1.15 where the 2.2 micrometre absorption of fired clay,
       cement or concrete shows. Usual range 0.8 to 1.6. Clay-mineral band ratio of Sabins (1999), Ore Geology
       Reviews 14, 157-183 (Landsat TM band 5 over band 7).
   * - ``rs_ndbi``
     - ``(B11 - B08) / (B11 + B08)``, SWIR1 and NIR, range -1 to 1. Normalized Difference Built-up Index of Zha,
       Gu and Wang (2003), Int. J. Remote Sensing 24(3), 583-594 (Landsat TM band 5 and band 4). Higher for dry
       mineral surfaces, lower for vegetation and dark bitumen.
   * - ``rs_spectralFlatness``
     - standard deviation of the band reflectances divided by their mean, over the 11 bands of the fused
       raster. 0 for a flat spectrum, larger for a sloped one. It is a coefficient of variation over the bands,
       not the Wiener entropy.

Opt-in columns. Pass ``columns="all"`` or a list (it replaces the defaults, so name them too):

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Column
     - Meaning
   * - ``rs_swirAlbedo``
     - mean of B11 and B12. An absolute reflectance, so shade, dirt and moisture move it as much as the material.
   * - ``rs_ndvi``
     - ``(B08 - B04) / (B08 + B04)``, Rouse et al. (1974). Vegetation, not roofing material.
   * - ``rs_brightness``
     - mean of B02, B03 and B04 reflectance. Paint, dirt and shade.
   * - ``rs_<band>``
     - mean reflectance of one band, for example ``rs_B11``.

The defaults are the ones that do not follow brightness. Known weaknesses. Very wet surfaces absorb more at 2.2
than at 1.6 micrometres, which raises ``rs_clayRatio`` a little. B08 is high for any vegetation in the pixel, so
``rs_ndbi`` also reacts to green and to moisture. ``rs_spectralFlatness`` includes the visible bands, so paint
colour enters it. 10 to 20 m pixels still mix roof and street.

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
   * - ``rs_clayRatio.tif``, ``rs_ndbi.tif``, ``rs_spectralFlatness.tif``
     - one per-pixel raster per index column, as a continuous map over the whole AOI (``export_index_rasters``, on by default)
   * - ``building_id_raster.tif``, ``building_mask.tif``
     - footprint ids and mask on the same grid
   * - ``buildings_roof_material.gpkg``, ``building_cluster_statistics.csv``
     - the per-building columns above
   * - ``cluster_centroids.csv``, ``kmeans_diagnostics.csv``, ``fusion_quality_report.csv``, ``execution.log``
     - clustering and quality diagnostics
