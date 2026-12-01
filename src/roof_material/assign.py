"""Assign roof material labels to K-means cluster ids (interactive or not).

K-means ids (0..3) carry no meaning. This module shows per-cluster evidence
(mean RGB, area share, preview crops) and records which label each cluster
is, in a Jupyter widget, a terminal prompt, or from a plain dict.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOF_MATERIAL_CLASSES, PipelineConfig, normalize_class
from .raster_io import read_stack
from .unsupervised_classification.cluster_mapping import write_mapping_yaml

CLUSTER_RASTER = "kmeans_clusters_4.tif"
ORTHO_RASTER = "orthophoto_preprocessed_4m.tif"
MAPPING_FILE = "cluster_mapping.yaml"
# Labels by increasing brightness: a starting suggestion only.
_BRIGHTNESS_HINT = ("dark_shadow", "asphalt", "light_concrete", "metalic")


def validate_labels(labels: dict[int, str], n_clusters: int) -> dict[int, str]:
    """Check a cluster->label dict is complete, known and one-to-one.

    Raises:
        ValueError: On missing clusters, unknown labels or repeated labels.
    """
    labels = {int(k): normalize_class(v) for k, v in labels.items()}
    if set(labels) != set(range(n_clusters)):
        raise ValueError(f"labels must define clusters {list(range(n_clusters))}, got {sorted(labels)}")
    unknown = [v for v in labels.values() if v not in ROOF_MATERIAL_CLASSES]
    if unknown:
        raise ValueError(f"unknown labels {unknown}; choose from {list(ROOF_MATERIAL_CLASSES)}")
    if len(set(labels.values())) != len(labels):
        raise ValueError("each label can be assigned to one cluster only")
    return labels


def cluster_evidence(config: PipelineConfig) -> pd.DataFrame:
    """Per-cluster pixels, area %, mean RGB (0-255) and brightness, from the pipeline outputs."""
    out = Path(config.output_directory)
    clusters = read_stack(out / CLUSTER_RASTER)[0][0].astype(int)
    rgb = read_stack(out / ORTHO_RASTER)[0][:3].astype(float)
    if rgb.shape[1:] != clusters.shape:
        raise ValueError("orthophoto and cluster rasters are on different grids")
    if np.nanmax(rgb) <= 1.5:
        rgb = rgb * 255
    rows = []
    total = int((clusters >= 0).sum())
    for k in range(int(clusters.max()) + 1):
        m = clusters == k
        mean = np.nanmean(rgb[:, m], axis=1) if m.any() else np.zeros(3)
        rows.append({"cluster": k, "pixels": int(m.sum()), "area_pct": 100 * m.sum() / max(total, 1),
                     "r": mean[0], "g": mean[1], "b": mean[2], "brightness": float(mean.mean())})
    return pd.DataFrame(rows).set_index("cluster")


def suggest_labels(evidence: pd.DataFrame) -> dict[int, str]:
    """Brightness-based starting suggestion (only for 4 clusters; else empty)."""
    if len(evidence) != len(_BRIGHTNESS_HINT):
        return {}
    order = evidence["brightness"].sort_values().index
    return {int(k): lab for k, lab in zip(order, _BRIGHTNESS_HINT)}


def show_cluster_evidence(config: PipelineConfig, crop_px: int = 90):
    """Plot a swatch, area share and a highlighted orthophoto crop for each cluster.

    Returns:
        The matplotlib figure.
    """
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter

    out = Path(config.output_directory)
    ev = cluster_evidence(config)
    clusters = read_stack(out / CLUSTER_RASTER)[0][0].astype(int)
    rgb = read_stack(out / ORTHO_RASTER)[0][:3].astype(float)
    if np.nanmax(rgb) > 1.5:
        rgb = rgb / 255
    img = np.clip(np.moveaxis(np.nan_to_num(rgb), 0, -1), 0, 1)
    n = len(ev)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.6), squeeze=False)
    for k in ev.index:
        sw = axes[0, k]
        sw.imshow(np.ones((4, 4, 3)) * (ev.loc[k, ["r", "g", "b"]].to_numpy(float) / 255))
        sw.set_title(f"Cluster {k}\n{ev.loc[k, 'area_pct']:.1f}% of building pixels", fontsize=10)
        sw.axis("off")
        mask = clusters == k
        dens = uniform_filter(mask.astype(np.float32), size=crop_px)
        r, c = np.unravel_index(np.argmax(dens), dens.shape)
        r0, c0 = max(r - crop_px // 2, 0), max(c - crop_px // 2, 0)
        sl = (slice(r0, r0 + crop_px), slice(c0, c0 + crop_px))
        crop = img[sl].copy()
        crop[mask[sl]] = 0.6 * crop[mask[sl]] + 0.4 * np.array([1.0, 0.0, 0.8])
        axes[1, k].imshow(crop)
        axes[1, k].set_title("highlighted in magenta", fontsize=8)
        axes[1, k].axis("off")
    fig.tight_layout()
    return fig


def _save(config: PipelineConfig, labels: dict[int, str]) -> dict[int, str]:
    labels = validate_labels(labels, len(cluster_evidence(config)))
    write_mapping_yaml(labels, Path(config.output_directory) / MAPPING_FILE)
    return labels


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython

        import ipywidgets  # noqa: F401

        return get_ipython().__class__.__name__ == "ZMQInteractiveShell"
    except Exception:  # noqa: BLE001
        return False


class ClusterAssigner:
    """Handle returned by the Jupyter widget; ``.mapping`` is filled after Confirm."""

    def __init__(self) -> None:
        self.mapping: dict[int, str] | None = None


def _widget(config: PipelineConfig, evidence: pd.DataFrame, default: dict[int, str]) -> ClusterAssigner:
    import ipywidgets as w
    from IPython.display import display

    handle = ClusterAssigner()
    options = ["(choose)", *ROOF_MATERIAL_CLASSES]
    drops = {
        k: w.Dropdown(options=options, value=default.get(k, "(choose)"), description=f"Cluster {k}")
        for k in evidence.index
    }
    msg = w.HTML()
    button = w.Button(description="Confirm", button_style="success")

    def on_click(_):
        try:
            handle.mapping = _save(config, {k: d.value for k, d in drops.items()})
            msg.value = f"<b style='color:green'>Saved: {handle.mapping}</b>"
        except ValueError as exc:
            msg.value = f"<b style='color:crimson'>{exc}</b>"

    button.on_click(on_click)
    display(w.VBox([w.HTML("<b>Assign a roof material to each cluster</b> (suggestion prefilled from brightness)"),
                    *drops.values(), button, msg]))
    return handle


def _map_matcher(config: PipelineConfig, preset: dict[int, str], auto_accept: bool | None = None):
    """Interactive map: clusters drawn on a map, one dropdown per id (fancymaps.match_classes).

    The mapping is saved to ``cluster_mapping.yaml`` when the user confirms.
    ``preset`` prefills the dropdowns; with auto-accept (``FANCYMAPS_AUTO_ACCEPT=1``) it is confirmed at once.
    """
    import fancymaps as fm

    layer = fm.RasterLayer(str(Path(config.output_directory) / CLUSTER_RASTER), "K-means clusters")
    matcher = fm.match_classes(layer, list(ROOF_MATERIAL_CLASSES), preset=None,
                               auto_accept=False, title="Assign a roof material to each K-means cluster",
                               unique=True)
    original = matcher.confirm

    def confirm():
        mapping = original()
        _save(config, {int(k): v for k, v in mapping.items()})
        return mapping

    matcher.confirm = confirm
    for i, lab in (preset or {}).items():
        if int(i) in matcher.dropdowns:
            matcher.dropdowns[int(i)].value = lab
    from fancymaps.widgets import env_auto_accept

    if env_auto_accept(auto_accept):
        matcher.confirm()
    return matcher


def _terminal(config: PipelineConfig, evidence: pd.DataFrame, default: dict[int, str]) -> dict[int, str]:
    print(evidence.round(1).to_string())
    labels: dict[int, str] = {}
    for k in evidence.index:
        while True:
            hint = default.get(k, "")
            answer = input(f"Cluster {k} {list(ROOF_MATERIAL_CLASSES)} [{hint}]: ").strip() or hint
            answer = normalize_class(answer)
            if answer in ROOF_MATERIAL_CLASSES and answer not in labels.values():
                labels[k] = answer
                break
            print("  invalid or already used, try again")
    return _save(config, labels)


def assign_clusters(
    config: PipelineConfig,
    labels: dict[int, str] | None = None,
    interactive: bool = True,
    show: bool = True,
):
    """Decide which roof material each K-means cluster is, and save ``cluster_mapping.yaml``.

    Args:
        config: Pipeline config (clusters must already be computed).
        labels: ``{cluster_id: label}``; applied directly, no questions asked.
        interactive: Ask the user (Jupyter widget, else terminal ``input()``)
            when ``labels`` is None. If False and no labels, nothing is
            written and None is returned (``mapping_required`` behaviour).
        show: Plot the per-cluster evidence figure when asking.

    Returns:
        The mapping dict; a :class:`ClusterAssigner` (``.mapping`` set on
        Confirm) in a notebook; or None when unresolved.
    """
    if labels is not None:
        return _save(config, labels)
    if not interactive:
        return None
    evidence = cluster_evidence(config)
    default = suggest_labels(evidence)
    if show:
        import matplotlib.pyplot as plt

        fig = show_cluster_evidence(config)
        if _in_notebook():
            from IPython.display import display

            display(fig)
            plt.close(fig)
        else:
            plt.show(block=False)
    from fancymaps.widgets import env_auto_accept

    if _in_notebook() or env_auto_accept(None):
        return _map_matcher(config, default, auto_accept=None)
    return _terminal(config, evidence, default)
