Installation
============

.. code-block:: bash

    pip install git+https://github.com/GeomaticsCaminosUPM/roof_material
    # or: uv add git+https://github.com/GeomaticsCaminosUPM/roof_material

The package depends on ``footprint-downloaders`` (installed from its git
URL automatically). The example notebook additionally needs the
``notebook`` extra (``ipywidgets``, ``ipykernel`` and ``fancymaps`` for the
3D map):

.. code-block:: bash

    pip install "roof-material[notebook] @ git+https://github.com/GeomaticsCaminosUPM/roof_material"

Quick start
-----------

.. code-block:: python

    import roof_material as rm

    aoi = (-79.5200, 8.9880, -79.4930, 9.0060)  # EPSG:4326 bbox
    cfg = rm.prepare(aoi, output_dir="out")     # downloads footprints, Sentinel-2, basemap
    rm.assign_clusters(cfg)                     # label the K-means clusters
    gdf = rm.finish(cfg)                        # roof_material per footprint

Development
-----------

The project is set up with `uv <https://docs.astral.sh/uv/>`_:

.. code-block:: bash

    uv sync --group dev --group docs
    uv run pytest
    uv run sphinx-build -b html docs site

See :doc:`testing` for the offline test suite.
