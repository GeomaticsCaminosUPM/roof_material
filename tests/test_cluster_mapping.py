"""Tests for cluster<->material mapping resolution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from roof_material.unsupervised_classification.cluster_mapping import (
    load_manual_mapping,
    resolve_cluster_mapping,
    resolve_mapping_from_contingency,
    write_mapping_template,
)


def test_hungarian_recovers_true_mapping():
    # cluster 0 -> asphalt, 1 -> metallic, 2 -> bright_concrete, 3 -> dark_shadow
    contingency = pd.DataFrame(
        {
            0: [50, 1, 0, 2],
            1: [0, 60, 1, 0],
            2: [1, 0, 55, 0],
            3: [0, 0, 1, 45],
        },
        index=["asphalt", "metallic", "bright_concrete", "dark_shadow"],
    )
    mapping, ambiguous = resolve_mapping_from_contingency(contingency)
    assert mapping == {0: "asphalt", 1: "metallic", 2: "bright_concrete", 3: "dark_shadow"}
    assert ambiguous is False


def test_manual_yaml_rejects_incomplete_mapping(tmp_path):
    path = tmp_path / "mapping.yaml"
    path.write_text(yaml.safe_dump({"cluster_mapping": {0: "metallic", 1: "asphalt"}}))
    with pytest.raises(ValueError):
        load_manual_mapping(path, 4)


def test_manual_yaml_rejects_duplicate_classes(tmp_path):
    path = tmp_path / "mapping.yaml"
    path.write_text(yaml.safe_dump({"cluster_mapping": {
        0: "metallic", 1: "metallic", 2: "asphalt", 3: "dark_shadow",
    }}))
    with pytest.raises(ValueError):
        load_manual_mapping(path, 4)


def test_manual_yaml_accepts_valid_mapping(tmp_path):
    path = tmp_path / "mapping.yaml"
    valid = {0: "metallic", 1: "bright_concrete", 2: "dark_shadow", 3: "asphalt"}
    path.write_text(yaml.safe_dump({"cluster_mapping": valid}))
    mapping = load_manual_mapping(path, 4)
    assert mapping == valid


def test_neither_path_produces_template_and_mapping_required(tmp_path):
    result = resolve_cluster_mapping(
        reference_buildings_path=None,
        manual_mapping_path=None,
        id_raster=np.full((5, 5), -1),
        cluster_raster=np.full((5, 5), -1),
        n_clusters=4,
        building_id_field="id",
        reference_label_field="roof_material",
        output_directory=tmp_path,
    )
    assert result.source == "unmapped"
    assert result.mapping == {}
    assert (tmp_path / "cluster_mapping_template.yaml").exists()


def test_write_mapping_template_lists_all_clusters(tmp_path):
    path = write_mapping_template(4, tmp_path / "template.yaml")
    raw = yaml.safe_load(path.read_text().split("\n", 2)[-1]) if False else yaml.safe_load(
        "\n".join(line for line in path.read_text().splitlines() if not line.startswith("#"))
    )
    assert set(raw["cluster_mapping"].keys()) == {0, 1, 2, 3}
