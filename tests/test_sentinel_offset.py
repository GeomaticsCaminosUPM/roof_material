"""BOA offset of Sentinel-2 L2A scenes by processing baseline."""

from datetime import UTC, datetime
from types import SimpleNamespace

from roof_material.downloader.sentinel_source import boa_offset_for_item


def _item(baseline, when):
    props = {} if baseline is None else {"s2:processing_baseline": baseline}
    return SimpleNamespace(properties=props, datetime=datetime(*when, tzinfo=UTC))


def test_baseline_decides():
    assert boa_offset_for_item(_item("03.01", (2021, 6, 1))) == 0.0
    assert boa_offset_for_item(_item("04.00", (2022, 2, 1))) == -1000.0
    assert boa_offset_for_item(_item("05.10", (2024, 2, 1))) == -1000.0


def test_date_fallback():
    assert boa_offset_for_item(_item(None, (2021, 12, 31))) == 0.0
    assert boa_offset_for_item(_item(None, (2022, 1, 25))) == -1000.0


def test_synthetic_dn_gives_same_reflectance():
    import numpy as np
    from roof_material.unsupervised_classification.sentinel.reflectance import (
        to_reflectance,
    )

    pre = to_reflectance(np.array([2500.0]) + boa_offset_for_item(_item("03.01", (2021, 6, 1))))
    post = to_reflectance(np.array([3500.0]) + boa_offset_for_item(_item("05.10", (2024, 6, 1))))
    assert np.allclose(pre, post)
    assert np.allclose(pre, 0.25)
