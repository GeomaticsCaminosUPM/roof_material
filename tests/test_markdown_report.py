"""Tests for the Markdown + figures-folder quality report builder."""

from __future__ import annotations

import base64
import io
from unittest.mock import patch

import pandas as pd
from PIL import Image

from roof_material.outputs.markdown_report import (
    _prepare_table_for_markdown,
    build_quality_report_markdown,
    render_markdown_to_pdf,
    slugify,
)


def _fake_png_data_uri(color: tuple[int, int, int] = (10, 20, 30)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color=color).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def test_slugify_produces_filesystem_safe_names():
    assert slugify("Fused RGB (bands 3,2,1)") == "fused_rgb_bands_3_2_1"
    assert slugify("") == "figure"


def test_prepare_table_transposes_only_when_it_reduces_width():
    wide = pd.DataFrame([[1.0] * 11], index=["only_row"], columns=[f"b{i}" for i in range(11)])
    prepared = _prepare_table_for_markdown(wide)
    assert prepared.shape[1] < wide.shape[1]

    tall = pd.DataFrame({"a": range(11), "b": range(11)})
    prepared_tall = _prepare_table_for_markdown(tall)
    assert prepared_tall.shape == tall.shape  # left as-is, transposing would widen it


def test_prepare_table_shortens_known_long_headers():
    # 3 rows keeps this un-transposed (rows > cols) so renamed headers stay
    # as columns, isolating the renaming behaviour from the orientation one.
    table = pd.DataFrame({
        "mean_spectral_angle_rad": [0.02, 0.03, 0.01],
        "percent_valid_pixels": [99.9, 98.0, 100.0],
    })
    prepared = _prepare_table_for_markdown(table)
    assert "spec_angle" in prepared.columns
    assert "valid_%" in prepared.columns
    assert "mean_spectral_angle_rad" not in prepared.columns


def test_build_quality_report_markdown_writes_figures_and_grid(tmp_path):
    figures = {"Pixels per cluster": _fake_png_data_uri()}
    grid_figures = [[("Orthophoto RGB", _fake_png_data_uri()), ("Cluster map", _fake_png_data_uri())]]
    tables = {"Cluster centroids": pd.DataFrame({"B02": [0.1, 0.2]})}

    md_path = build_quality_report_markdown(
        figures, tables, tmp_path / "quality_report.md", grid_figures=grid_figures,
    )

    assert md_path.exists()
    content = md_path.read_text(encoding="utf-8")
    assert "Cluster centroids" in content
    assert "Full extent vs. detail crop" not in content  # this header lives in cli.py's callers
    assert "Pixels per cluster" in content
    figures_dir = tmp_path / "figures"
    assert (figures_dir / "pixels_per_cluster.png").exists()
    assert (figures_dir / "orthophoto_rgb.png").exists()


def test_build_quality_report_markdown_extra_grid_sections_are_separate_tables(tmp_path):
    grid_figures = [[("A", _fake_png_data_uri()), ("B", _fake_png_data_uri())]]
    extra_sections = [[[("Hist", _fake_png_data_uri()), ("Centroids", _fake_png_data_uri())]]]

    md_path = build_quality_report_markdown(
        {}, {}, tmp_path / "report.md", grid_figures=grid_figures, extra_grid_sections=extra_sections,
    )
    content = md_path.read_text(encoding="utf-8")
    # Two independent tables, each with their own 2-column header row.
    assert content.count("| --- | --- |") == 2


def test_render_markdown_to_pdf_returns_none_when_pandoc_missing(tmp_path):
    md_path = tmp_path / "report.md"
    md_path.write_text("# hello\n", encoding="utf-8")
    with patch("shutil.which", return_value=None):
        result = render_markdown_to_pdf(md_path, tmp_path / "report.pdf")
    assert result is None
