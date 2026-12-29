from types import SimpleNamespace

import numpy as np
import pytest

from study import casebook, freeze


def test_ranks_disagreement_sign_and_issue_ties():
    entries = [SimpleNamespace(name=n) for n in ("Z", "B", "C", "A")]
    values = np.full((4, 3, 2), 0.5)
    # Z is the largest gain. A and B tie, with A first. C is the most negative.
    values[0, :, 1] = [0.5, 0.625, 0.75]
    values[2, :, 1] = [0.125, 0.25, 0.375]
    assert list(casebook.indices(entries, values)) == [(0, 2, 1), (1, 3, 0), (3, 0, 1)]
    with pytest.raises(ValueError):
        list(casebook.indices(entries, values[:, :2]))
    values[0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        list(casebook.indices(entries, values))


def test_validation_selection_is_deterministic_and_full_precision():
    rows = list(casebook.selection(freeze.RECORDS, "validation"))
    assert [r["rank"] for r in rows] == [1, 318, 635]
    assert [r["id"] for r in rows] == ["S780809", "S788070", "S783913"]
    assert [r["origin"] for r in rows] == [12, 12, 24]
    diff = [r["event"][1] - r["event"][0] for r in rows]
    assert diff[0] < diff[1] < 0 < diff[2]


def test_probability_raster_precision_and_shape():
    p = np.random.default_rng(80).random((96, 96))
    y = casebook.read_raster(casebook.raster(p))
    np.testing.assert_allclose(y / 255, p, atol=0.5 / 255, rtol=0)
    z = p > 0.2
    np.testing.assert_array_equal(casebook.read_raster(casebook.raster(z)), z * 255)
    with pytest.raises(ValueError):
        casebook.raster(p[:95])
    with pytest.raises(ValueError):
        casebook.raster(np.full_like(p, np.nan))
