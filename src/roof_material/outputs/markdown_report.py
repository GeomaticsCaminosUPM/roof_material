"""Markdown + figures-folder quality report, with an optional rendered PDF.

Replaces the single self-contained HTML report: figures are written as real
JPEG files under a ``figures/`` subfolder, referenced from a Markdown file
that renders in any Markdown viewer or editor, and -- when ``pandoc`` is
available on PATH -- also rendered to a PDF via ``pandoc`` + a LaTeX engine.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from ..logging_utils import get_logger

LOGGER = get_logger(__name__)

GridRow = list[tuple[str, str]]
GridFigures = list[GridRow]


def slugify(title: str) -> str:
    """Turn a figure title into a filesystem-safe base filename.

    Args:
        title: Human-readable figure title.

    Returns:
        A lowercase, underscore-separated slug.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return slug or "figure"


_EXTENSION_BY_MIME = {"image/jpeg": "jpg", "image/png": "png"}


def _data_uri_extension(data_uri: str) -> str:
    """Pick a file extension matching a data URI's declared MIME type."""
    header = data_uri.split(",", 1)[0]
    for mime, extension in _EXTENSION_BY_MIME.items():
        if mime in header:
            return extension
    return "jpg"


def save_data_uri(data_uri: str, path: Path) -> Path:
    """Decode a base64 image data URI and write it to disk.

    Args:
        data_uri: A ``data:image/<type>;base64,...`` string, as produced by
            the plotting helpers in ``quality.py``.
        path: Destination file path.

    Returns:
        The path written.
    """
    _, _, encoded = data_uri.partition(",")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(encoded))
    return path


def write_figures(
    figures: dict[str, str],
    grid_sections: list[GridFigures] | None,
    figures_dir: Path,
) -> tuple[dict[str, str], list[GridFigures] | None]:
    """Write every figure's image file and return title -> relative path maps.

    Args:
        figures: Mapping figure title -> base64 image data URI.
        grid_sections: Optional list of grid tables, each a list of rows of
            (title, base64 image data URI).
        figures_dir: Destination directory for the image files.

    Returns:
        Tuple of (figures title -> relative path, grid sections with
        relative paths instead of data URIs).
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_paths = {}
    for title, data_uri in figures.items():
        filename = f"{slugify(title)}.{_data_uri_extension(data_uri)}"
        save_data_uri(data_uri, figures_dir / filename)
        figure_paths[title] = f"{figures_dir.name}/{filename}"

    section_paths: list[GridFigures] | None = None
    if grid_sections:
        section_paths = []
        for section in grid_sections:
            grid_paths: GridFigures = []
            for row in section:
                row_paths: GridRow = []
                for title, data_uri in row:
                    filename = f"{slugify(title)}.{_data_uri_extension(data_uri)}"
                    save_data_uri(data_uri, figures_dir / filename)
                    row_paths.append((title, f"{figures_dir.name}/{filename}"))
                grid_paths.append(row_paths)
            section_paths.append(grid_paths)
    return figure_paths, section_paths


def _grid_table_markdown(grid_figures: GridFigures, image_width_percent: int = 30) -> str:
    """Render grid figure rows as a Markdown table (images in cells).

    Args:
        grid_figures: Rows of (title, relative image path).
        image_width_percent: Width attribute applied to each image, so a
            PDF/HTML render keeps images side by side instead of full width.

    Returns:
        A Markdown table string.
    """
    n_cols = len(grid_figures[0])
    header = "| " + " | ".join(title for title, _ in grid_figures[0]) + " |"
    separator = "|" + "|".join([" --- "] * n_cols) + "|"
    lines = [header, separator]
    for row in grid_figures:
        cells = [f"![{title}]({path}){{width={image_width_percent}%}}" for title, path in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


_SHORT_COLUMN_NAMES: dict[str, str] = {
    "correlation": "corr",
    "mean_diff": "mean_d",
    "stddev_diff": "std_d",
    "rmse": "rmse",
    "mean_spectral_angle_rad": "spec_angle",
    "percent_valid_pixels": "valid_%",
    "cluster_sizes": "sizes",
    "percent_largest_cluster": "largest_%",
    "silhouette_score": "silhouette",
    "n_clusters": "k",
}


def _prepare_table_for_markdown(table: pd.DataFrame) -> pd.DataFrame:
    """Rename, round and orient a table so it doesn't overflow a rendered page.

    Long column names (e.g. ``mean_spectral_angle_rad``) are shortened, and
    whichever orientation -- as given, or transposed -- has fewer columns is
    used, since a table wider than it is tall is what overflows the PDF's
    page width (a table with more rows than columns should be left alone,
    since transposing it would only make it wider).

    Args:
        table: Metrics table to prepare.

    Returns:
        A copy of ``table``, renamed, rounded to 3 decimals, and transposed
        if that gives fewer columns.
    """
    prepared = table.rename(columns=_SHORT_COLUMN_NAMES).round(3)
    if prepared.shape[1] > prepared.shape[0]:
        prepared = prepared.transpose()
    return prepared


def build_quality_report_markdown(
    figures: dict[str, str],
    metrics_tables: dict[str, pd.DataFrame],
    output_md_path: str | Path,
    grid_figures: GridFigures | None = None,
    extra_grid_sections: list[GridFigures] | None = None,
) -> Path:
    """Write the QC visualisations and metrics as a Markdown report.

    Args:
        figures: Mapping figure title -> base64 PNG data URI, rendered as a
            simple figure list (any figure not part of a grid section).
        metrics_tables: Mapping table title -> DataFrame.
        output_md_path: Destination ``.md`` file. Figures are written next
            to it under a ``figures/`` subfolder.
        grid_figures: Optional rows of (title, base64 PNG data URI) rendered
            as a table -- e.g. one row for the full processed extent and one
            row for a detail crop, both showing the same views side by side.
        extra_grid_sections: Optional additional grid tables (each its own
            list of rows), rendered after ``grid_figures`` -- e.g. a single
            row placing the cluster-size histogram and the spectral
            centroid plot side by side.

    Returns:
        The path of the written Markdown file.
    """
    destination = Path(output_md_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figures_dir = destination.parent / "figures"
    all_sections = ([grid_figures] if grid_figures else []) + list(extra_grid_sections or [])
    figure_paths, section_paths = write_figures(figures, all_sections, figures_dir)

    lines = ["# Roof material pipeline - quality report", ""]

    lines.append("## Metrics")
    lines.append("")
    for title, table in metrics_tables.items():
        lines.append(f"### {title}")
        lines.append("")
        lines.append(_prepare_table_for_markdown(table).to_markdown(floatfmt=".3f"))
        lines.append("")

    if section_paths or figure_paths:
        lines.append("## Figures")
        lines.append("")

    for section in section_paths or []:
        lines.append(_grid_table_markdown(section))
        lines.append("")

    for title, path in figure_paths.items():
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"![{title}]({path}){{width=60%}}")
        lines.append("")

    destination.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("wrote quality report markdown to %s", destination)
    return destination


def render_markdown_to_pdf(md_path: str | Path, pdf_path: str | Path) -> Path | None:
    """Render a Markdown report to PDF via ``pandoc``, if it is available.

    Args:
        md_path: Path to the Markdown report (image paths must be relative
            to this file's directory).
        pdf_path: Destination PDF path.

    Returns:
        The PDF path written, or None if ``pandoc`` is not on PATH or the
        conversion failed -- the Markdown + figures remain the source of
        truth in that case, so this is not treated as a hard error.
    """
    if shutil.which("pandoc") is None:
        LOGGER.warning("pandoc not found on PATH; skipping PDF render of %s", md_path)
        return None

    md_path = Path(md_path)
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "pandoc", str(md_path), "-o", str(pdf_path),
        f"--resource-path={md_path.parent}",
        "-V", "geometry:margin=1in",
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, OSError) as exc:  # noqa: BLE001
        detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        LOGGER.warning("pandoc PDF render failed for %s: %s", md_path, detail)
        return None
    LOGGER.info("wrote quality report PDF to %s", pdf_path)
    return pdf_path
