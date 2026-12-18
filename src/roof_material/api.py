"""Python API: ``run`` the whole pipeline, or ``prepare`` -> ``assign_clusters`` -> ``finish``."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

from .assign import MAPPING_FILE, assign_clusters
from .config import PipelineConfig
from .logging_utils import configure_logging


def _make_config(aoi, buildings, output_dir, overrides) -> PipelineConfig:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg: dict = {"output_directory": str(out), **overrides}
    if isinstance(buildings, gpd.GeoDataFrame):
        gdf = buildings.copy()
        field = cfg.get("building_id_field", "id")
        numeric = field in gdf.columns and pd.to_numeric(gdf[field], errors="coerce").notna().all()
        if not numeric:  # e.g. "overture/<uuid>" ids from footprint_downloaders: keep them as source_id
            if field in gdf.columns:
                gdf = gdf.rename(columns={field: "source_id"})
            gdf[field] = range(1, len(gdf) + 1)
        path = out / "input_footprints.gpkg"
        gdf.to_file(path)
        cfg["buildings_path"] = str(path)
        cfg.setdefault("input_crs", str(gdf.crs) if gdf.crs else "EPSG:4326")
        geom_4326 = gdf.to_crs(4326).union_all()
    else:
        cfg["buildings_path"] = str(buildings) if buildings else None
        geom_4326 = None
    if aoi is not None:
        if isinstance(aoi, (str, Path)):
            cfg["aoi_path"] = str(aoi)
        elif isinstance(aoi, (gpd.GeoDataFrame, gpd.GeoSeries)):
            path = out / "aoi.gpkg"
            aoi.to_file(path)
            cfg["aoi_path"] = str(path)
        else:
            cfg["aoi_bbox"] = [float(v) for v in aoi]
    if "processing_crs" not in cfg:
        import shapely

        ref = geom_4326 if geom_4326 is not None else shapely.box(*cfg["aoi_bbox"]) if "aoi_bbox" in cfg else None
        if ref is None and cfg.get("aoi_path"):
            ref = gpd.read_file(cfg["aoi_path"]).to_crs(4326).union_all()
        if ref is not None:
            cfg["processing_crs"] = gpd.GeoSeries([ref], crs=4326).estimate_utm_crs().to_string()
    return PipelineConfig(**cfg)


def prepare(aoi=None, buildings=None, output_dir: str | Path = "roof_output", **config) -> PipelineConfig:
    """Download inputs and run preprocessing, fusion and K-means (stops before labelling).

    Args:
        aoi: ``(minx, miny, maxx, maxy)`` in EPSG:4326, a GeoDataFrame or a vector file.
            Footprints are auto-downloaded for it when ``buildings`` is None.
        buildings: Footprints file or GeoDataFrame (optional).
        output_dir: Output folder.
        **config: Any :class:`~roof_material.config.PipelineConfig` field. Notable ones: ``columns``
            (default only ``rs_clayRatio``, ``rs_ndbi`` and ``rs_spectralFlatness``; ``"all"`` or a list adds
            albedo, NDVI, brightness and single bands) and ``n_classes`` (default None, no classification;
            for example 4 runs K-means and the ``rs_roof*`` columns).

    Returns:
        The config, to pass to :func:`assign_clusters` and :func:`finish`.
    """
    from . import cli

    cfg = _make_config(aoi, buildings, output_dir, config)
    configure_logging(cfg.output_directory)
    cli.run_preprocess(cfg)
    cli.run_fuse(cfg)
    cli.run_cluster(cfg)
    return cfg


def finish(cfg: PipelineConfig) -> gpd.GeoDataFrame:
    """Resolve the mapping (``cluster_mapping.yaml`` if present) and label every building.

    Returns:
        Footprints with ``roof_material`` etc. (EPSG:4326); also saved in
        ``<output>/buildings_roof_material.gpkg``.
    """
    from . import cli

    mapping = Path(cfg.output_directory) / MAPPING_FILE
    if mapping.exists() and not (cfg.manual_cluster_mapping_path or cfg.reference_buildings_path):
        cfg = cfg.model_copy(update={"manual_cluster_mapping_path": str(mapping)})
    cli.run_map_clusters(cfg)
    return cli.run_assign_buildings(cfg)


def run(
    aoi=None,
    buildings=None,
    output_dir: str | Path = "roof_output",
    cluster_labels: dict[int, str] | None = None,
    interactive: bool = False,
    **config,
) -> gpd.GeoDataFrame:
    """Full pipeline: footprints (auto) -> imagery (auto) -> clusters -> labels -> buildings.

    Args:
        aoi, buildings, output_dir, ``**config``: See :func:`prepare`.
        cluster_labels: ``{0: "asphalt", ...}`` to skip questions.
        interactive: Ask for labels in the terminal when ``cluster_labels`` is None.
            Without labels the result has ``rs_roofClassificationStatus="mapping_required"``.
            In Jupyter prefer ``prepare`` -> ``assign_clusters`` -> ``finish``.
    """
    cfg = prepare(aoi, buildings, output_dir, **config)
    if cfg.n_classes is None and (cluster_labels is not None or interactive):
        raise ValueError("cluster_labels and interactive need the classification: pass n_classes (for example 4)")
    if cluster_labels is not None or interactive:
        assign_clusters(cfg, cluster_labels, interactive=interactive)
    return finish(cfg)
