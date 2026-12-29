"""Independently integrate a path below threshold and reproduce the saturated cell."""

import json

import numpy as np
import pytest
import torch

from anviltrace import peak
from study.peak import cohort, lock, support


@pytest.mark.parametrize("t", [1, 2, 5, 12])
def test_never_by_refresh_masks(t):
    rng = np.random.default_rng(935 + t)
    p = rng.uniform(0.1, 0.99, t)
    keep = rng.uniform(0, 1, t - 1)
    assert support.never(p, np.ones(t - 1)) == pytest.approx(min(p))
    assert support.never(p, np.zeros(t - 1)) == pytest.approx(np.prod(p))
    a = peak.reweight(
        torch.tensor(1 - p)[None, :, None], torch.tensor(keep)[None], torch.ones(1, 2)
    )
    assert support.never(p, keep) == pytest.approx(a.peak[0, 0].item(), rel=2e-12, abs=0)
    for bad in ([np.nan], [-0.1], [1.1], [], [0.2] * 13):
        with pytest.raises(ValueError):
            support.never(bad, [1] * max(0, len(bad) - 1))


def test_saturation_in_both_runtime_outputs_and_mismatched_cases():
    summary = support.check()
    for values in summary.values():
        assert values["as_scored"] == 0
        assert 1.12e-9 < values["category_check"] < 1.13e-9
        assert 1.20e-8 < values["at_5_below"] < 1.21e-8
    base = cohort.RECORDS
    record = json.loads((base / "support.json").read_bytes())
    clips = [c for c in cohort.inventory() if c.split == "sep"]
    raw = (base / "sep" / "cases.csv").read_bytes()
    key = lock.check()
    with pytest.raises(ValueError, match="inputs"):
        support.inspect({**record, "cell": [40, 0]}, raw, clips, key)
    record["fields"]["cpu"]["truth"][0] = 17
    with pytest.raises(ValueError, match="witness"):
        support.inspect(record, raw, clips, key)
