import numpy as np
import pytest

from anviltrace.formats import pool
from study.cpu_replay import cases, rebuild, verify
from study.freeze import RECORDS


def test_raw_tile_reconstruction_and_half_up_ties():
    raw = np.random.default_rng(123).integers(0, 255, size=(49, 384, 384), dtype=np.uint8)
    raw[0, :4, :4] = 0
    raw[0, 1, 3] = 8
    rebuilt = rebuild(raw)
    assert rebuilt[0, :, 0, 0].tolist() == [8, 1]
    np.testing.assert_array_equal(rebuilt, pool(raw))
    raw[-1, -1, -1] = 255
    with pytest.raises(ValueError, match="raw sequence"):
        rebuild(raw)


def test_explicit_time_classes_including_the_no_hit_class():
    # Three locations. First hits occur at 2, never, and 1 (with a repeat at 2).
    hits = np.array([[0, 0, 1], [1, 0, 1]], dtype=bool)
    point = np.array([[0.1, 0.7, 0.5], [0.3, 0.2, 0.6]])
    cdf = np.array([[0.1, 0.7, 0.5], [0.35, 0.8, 0.75]])
    values = verify(point, cdf, hits)
    assert values["point"] == pytest.approx((0.01 + 0.49 + 0.25 + 0.49 + 0.04 + 0.16) / 6)
    assert values["first"] == pytest.approx((0.01 + 0.49 + 0.25 + 0.65**2 + 0.64 + 0.25**2) / 6)
    assert values["time"] == pytest.approx(
        (
            0.1**2
            + (0.25 - 1) ** 2
            + 0.65**2
            + 0.7**2
            + 0.1**2
            + (0.2 - 1) ** 2
            + (0.5 - 1) ** 2
            + 0.25**2
            + 0.25**2
        )
        / 3
    )
    cdf[1, 1] = 0.4
    with pytest.raises(ValueError, match="invalid"):
        verify(point, cdf, hits)


def test_validation_forecast_join():
    rows = list(cases(RECORDS, "validation"))
    assert len(rows) == 635
    assert all(len(issues) == 3 for _, _, issues in rows)
    assert len({(s.label, idx) for s, idx, _ in rows}) == 635
