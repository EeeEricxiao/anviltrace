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


@pytest.mark.parametrize("origin", [12, 24, 36])
def test_study_verification_covers_only_future_peaks_and_includes_equality(origin):
    from lab.build import check_truth

    clip = np.zeros((49, 2, 96, 96), np.uint8)
    clip[origin, 0, 1, 1] = 150
    clip[origin + 1, 0, 2, 2] = 133
    clip[origin + 12, 0, 3, 3] = 134
    clip[origin + 2, 0, 4, 4] = 132
    obs = np.zeros((96, 96), bool)
    obs[2, 2] = obs[3, 3] = True
    spec = {"id": "demo", "origin": origin}
    row = {**spec, "truth": casebook.raster(obs)}
    check_truth(spec, clip.tobytes(), row, 133)
    with pytest.raises(ValueError, match="observations"):
        check_truth(spec, clip.tobytes(), row, 134)
    with pytest.raises(ValueError, match="issue"):
        check_truth(spec, clip.tobytes(), {**row, "origin": 0}, 133)
