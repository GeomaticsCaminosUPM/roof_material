Naming conventions
==================

Roof classes, output columns and files of ``roof_material``.

Roof classes
------------

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - Class (``roof_material``)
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

The raster code is the position of the class in this list (``roof_material_classes.tif``; -1 = no class).
Cluster ids ``0`` to ``3`` come from K-means and have no names until you match them to a class.

Per-building output columns
---------------------------

Written to ``buildings_roof_material.gpkg`` and ``building_cluster_statistics.csv``. All of them start with ``roof_``.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Column
     - Meaning
   * - ``building_id``
     - integer id of the footprint (ids that are not integers are replaced, the original kept in ``source_id``)
   * - ``roof_material``
     - class of the majority cluster (empty when the building is not classified)
   * - ``roof_majority_cluster``, ``roof_majority_pixel_count``, ``roof_majority_fraction``
     - cluster with most roof pixels, its pixel count and share (0 to 1)
   * - ``roof_second_cluster``, ``roof_second_fraction``
     - runner-up cluster and its share
   * - ``roof_valid_pixel_count``, ``roof_total_pixel_count``, ``roof_nodata_fraction``
     - classified pixels, all pixels of the footprint, and the share without data
   * - ``roof_cluster_distance_mean``, ``roof_cluster_distance_margin``
     - spectral distance to the assigned centroid, and the mean gap to the second-nearest centroid
   * - ``roof_shadow_dominated_flag``
     - ``True`` when the class is ``dark_shadow``
   * - ``roof_classification_status``
     - ``classified``, ``low_dominance`` (majority share below 0.5), ``insufficient_data`` (fewer than 3
       valid pixels) or ``mapping_required`` (no cluster mapping yet)

Spectral indices
----------------

Material-oriented means over the roof pixels, all prefixed ``roof_``:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Column
     - Meaning and range
   * - ``roof_swir_albedo``
     - mean reflectance of B11 and B12, 0 to 1
   * - ``roof_ndbi``
     - (B11 - B08) / (B11 + B08), -1 to 1
   * - ``roof_clay_ratio``
     - B11 / B12, about 1 for flat spectra
   * - ``roof_spectral_flatness``
     - standard deviation of the band means over their mean, 0 for a flat spectrum
   * - ``roof_brightness``, ``roof_ndvi``
     - optional (``include_visible=True`` in ``compute_roof_spectra``): mean of red, green and blue, 0 to 255;
       (B08 - B04) / (B08 + B04)
   * - ``roof_<band>``
     - optional (``include_bands=True``): mean reflectance of one Sentinel-2 band, e.g. ``roof_B11``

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
   * - ``roof_material_classes.tif``
     - class code of every pixel (see the table above)
   * - ``building_id_raster.tif``, ``building_mask.tif``
     - footprint ids and mask on the same grid
   * - ``buildings_roof_material.gpkg``, ``building_cluster_statistics.csv``
     - the per-building columns above
   * - ``cluster_centroids.csv``, ``kmeans_diagnostics.csv``, ``fusion_quality_report.csv``, ``execution.log``
     - clustering and quality diagnostics

Every column the roof analysis adds starts with ``roof_``, so the names are the same in this package, in
``exposure_database`` and in the maps (the footprint id ``building_id`` is the only exception; ``exposure_database``
keeps it as ``roof_building_id``).
