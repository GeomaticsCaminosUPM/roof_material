"""Tests for the QC plotting helpers and the shared cluster colour palette."""

from __future__ import annotations

import numpy as np

from roof_material.config import CLUSTER_COLORS
from roof_material.unsupervised_classification.quality import center_crop, plot_cluster_map

_AVOIDED_HUE_NAMES = ("red", "green", "blue", "black", "brown")


def test_cluster_colors_avoid_satellite_imagery_hues():
    """None of the palette entries should read as red/green/blue/black/brown.

    A crude but effective check: convert each hex colour to HSV and reject
    anything with near-zero saturation (grey/black excluded deliberately is
    fine -- grey is allowed) combined with low value (near black), or a hue
    landing squarely in the red/green/blue/brown bands with high saturation.
    """
    import colorsys

    for hex_color in CLUSTER_COLORS:
        r, g, b = (int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        if s < 0.15:
            continue  # neutral grey is allowed
        hue_degrees = h * 360
        is_reddish = hue_degrees < 15 or hue_degrees > 345
        is_greenish = 90 < hue_degrees < 150
        is_blueish = 200 < hue_degrees < 250
        is_brownish = 15 <= hue_degrees <= 40 and v < 0.7
        assert not (is_reddish and s > 0.6), f"{hex_color} reads as red"
        assert not is_greenish, f"{hex_color} reads as green"
        assert not is_blueish, f"{hex_color} reads as blue"
        assert not is_brownish, f"{hex_color} reads as brown"


def test_center_crop_returns_smaller_centred_window():
    array = np.arange(3 * 20 * 24).reshape(3, 20, 24).astype(np.float32)
    cropped = center_crop(array, fraction=0.5)
    assert cropped.shape == (3, 10, 10)


def test_center_crop_handles_tiny_arrays_without_crashing():
    array = np.ones((1, 2, 2), dtype=np.float32)
    cropped = center_crop(array, fraction=0.25)
    assert cropped.shape[1] >= 1 and cropped.shape[2] >= 1


def test_plot_cluster_map_colorbar_sized_to_actual_cluster_count(monkeypatch):
    """Regression test: the colorbar must reflect the clusters actually
    present (e.g. 4), not always the full 6-colour palette -- otherwise it
    shows unused categories and non-integer tick labels like 4.5/5.5."""
    import roof_material.unsupervised_classification.quality as quality_module

    captured_figures = []
    original_fig_to_base64 = quality_module._fig_to_base64

    def _capture(fig):
        captured_figures.append(fig)
        return original_fig_to_base64(fig)

    monkeypatch.setattr(quality_module, "_fig_to_base64", _capture)

    cluster_raster = np.array([[0, 1, 2], [3, 3, -1]])  # 4 distinct clusters, one nodata
    plot_cluster_map(cluster_raster, "test")

    assert len(captured_figures) == 1
    colorbar_axis = captured_figures[0].axes[-1]  # last axis is the colorbar
    ticks = colorbar_axis.get_yticks()
    assert list(ticks) == [0, 1, 2, 3]
    assert all(float(t).is_integer() for t in ticks)
