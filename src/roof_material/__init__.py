"""Roof material classification: Sentinel-2 + orthophoto fusion, K-means, cluster labelling."""

from .api import finish, prepare, run
from .assign import assign_clusters, show_cluster_evidence
from .config import ROOF_MATERIAL_CLASSES, PipelineConfig

__all__ = ["run", "prepare", "finish", "assign_clusters", "show_cluster_evidence",
           "PipelineConfig", "ROOF_MATERIAL_CLASSES"]
__version__ = "0.1.0"
