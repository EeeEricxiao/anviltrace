import csv
import io
from datetime import datetime, timedelta

import numpy as np
import pytest
import torch

from anviltrace.panel import Event
from study import metrics, runtime
from study.metrics import EDGES, ORIGINS, PROBES, K, T


def records(n):
    t = datetime(2017, 1, 1)
    return [
        Event(f"R{i:06}", 1, i, i + 1, "Hail", t, t + timedelta(hours=4), "train") for i in range(n)
    ]


def test_time_brier_matches_explicit_distribution():
    g = torch.Generator().manual_seed(643)
    pmf = torch.rand(3, T + 1, K, 2, 5, generator=g).double()
    pmf /= pmf.sum(1, keepdim=True)
    y = torch.zeros_like(pmf)
    y[0, 0] = 1
    y[1, 3] = 1
    y[2, T] = 1
    score = metrics.time_brier((pmf[:, :-1] - y[:, :-1]).cumsum(1))
    torch.testing.assert_close(score, (pmf - y).square().sum(1).mean((1, 2, 3)))
    torch.testing.assert_close(
        metrics.time_brier(torch.zeros_like(pmf[:, :-1])), torch.zeros(3, dtype=pmf.dtype)
    )


def test_histogram_edges_include_one_in_the_last_bin():
    p = torch.from_numpy(EDGES).view(1, 1, 1, 1, -1).expand(2, T, K, 3, -1)
    h = metrics.histogram(p, (p >= 0.9).float())
    assert np.all(h[:, :, :-1, 0] == 6)
    assert np.all(h[:, :, -1, 0] == 12)
    assert np.all(h[:, :, -1, 1] == 12)
    np.testing.assert_allclose(h[0, 0, :-1, 2], EDGES[:-2] * 6)


def test_case_surface_calibration_and_current_subgroup_are_consistent(tmp_path):
    rng = np.random.default_rng(304)
    events = records(4)
    data = rng.integers(0, 255, (len(events), 49, 2, 2, 3), dtype=np.uint8)
    m = metrics.Measures(events, reliability={"demo"})
    reference = []
    needs = []
    for origin, sl, x, y in runtime.blocks(data, torch.device("cpu"), 3):
        now = runtime.indicators(x[:, -1:, 0])[0]
        point, first = runtime.indicators(y)
        m.begin(origin, sl, now, point, first)
        m.score("demo", "first", now)
        m.score("demo", "point", now)
        reference.append((first - now).square().numpy())
        needs.append((1 - now).expand_as(first).numpy())
    m.save(tmp_path)
    er = np.concatenate(reference)
    mask = np.concatenate(needs)
    assert m.case["first/demo"].mean() == pytest.approx(er.mean(dtype=np.float64))
    np.testing.assert_array_equal(m.full["first/demo"], er.sum((0, 3, 4)))
    np.testing.assert_array_equal(m.below["first/demo"], (er * mask).sum((0, 3, 4)))
    rows = list(csv.DictReader(io.StringIO(m.cases().decode("ascii"))))
    assert len(rows) == len(events) * len(ORIGINS)
    assert rows[-1]["issue_utc"] == "2017-01-01T03:00:00"
    assert len(m.surfaces().splitlines()) == 1 + 2 * T * K
    assert len(m.reliability_bins().splitlines()) == 1 + 2 * len(PROBES) * K * (len(EDGES) - 1)
    with pytest.raises(ValueError, match="repeated"):
        m.begin(origin, sl, now, point, first)


def test_missing_and_duplicate_forecasts_raise():
    m = metrics.Measures(records(2))
    y = torch.zeros(2, T, K, 4, 3)
    m.begin(12, slice(0, 2), y[:, :1], y, y)
    m.score("p", "first", y)
    with pytest.raises(ValueError, match="duplicate"):
        m.score("p", "first", y)
    with pytest.raises(ValueError, match="missing"):
        m.check()


@pytest.mark.parametrize("bad", [float("nan"), -0.1, 1.1, 0.6])
def test_malformed_or_inverted_arrivals_raise(bad):
    m = metrics.Measures(records(1))
    y = torch.zeros(1, T, K, 2, 3)
    m.begin(12, slice(0, 1), y[:, :1], y, y)
    f = torch.zeros_like(y)
    f[:, 2, 0] = bad
    with pytest.raises(ValueError, match="probabilities"):
        m.score("test", "first", f)
