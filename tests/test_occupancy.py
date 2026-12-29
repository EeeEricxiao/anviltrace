import numpy as np
import pytest
import torch

from anviltrace.arrival import arrival
from study import occupancy, occupancy_audit


def test_gapped_and_unbroken_counts():
    hits = torch.zeros(4, 12, 1, 1, 1)
    hits[0, ::2] = 1
    hits[1, 6:] = 1
    hits[2, [0, 1, 2, 5, 6, 7]] = 1
    counts, truth = occupancy.outcomes(hits)
    assert counts.flatten().tolist() == [6, 6, 6, 0]
    assert truth[:, 12:, 0, 0, 0].tolist() == [[0, 0, 0], [1, 1, 1], [1, 1, 0], [0, 0, 0]]
    assert truth[:, :12].sum((1, 2, 3, 4)).tolist() == [6, 6, 6, 0]


def test_tensor_probabilities_and_both_score_denominators():
    # All paths of a shared rank with identical one-step probabilities
    # have either no hits or 12 hits. Against a single three-step run
    # both categories are wrong, while the binary questions still vary.
    p = torch.full((1, 12, 6, 2, 3), 0.25)
    r = torch.ones((1, 11, 2, 3))
    pmf, probs = occupancy.predict(p, r, "torch")
    assert torch.all(probs == 0.25)
    y = torch.zeros_like(p)
    y[:, :3] = 1
    count, hits = occupancy.outcomes(y)
    issues, sums = occupancy.score(pmf, probs, count, hits)
    np.testing.assert_allclose(issues, [[0.1875, 1 + 0.75**2 + 0.25**2, 0.75**2, 0.75**2, 0.25**2]])
    assert sums.shape == (15, 6, 3)
    np.testing.assert_allclose(sums[0, 0], [6, 1.5, 6 * 0.75**2])


def test_random_marginal_equivalence():
    rng = torch.Generator().manual_seed(443)
    p = torch.rand((4, 12, 6, 3, 8), generator=rng).sort(2, descending=True).values
    r = torch.rand((4, 11, 3, 8), generator=rng)
    for k in [r, torch.zeros_like(r), torch.ones_like(r), torch.full_like(r, 0.68)]:
        _, probs = occupancy.predict(p, k, "torch")
        torch.testing.assert_close(probs[:, 0], arrival(p, k)[:, -1], atol=6e-7, rtol=1e-6)
    with pytest.raises(ValueError):
        occupancy.predict(p, torch.full_like(r, float("nan")), "torch")


def test_supplementary_bootstrap_contrasts():
    entries = occupancy_audit.compare.entries(occupancy_audit.freeze.RECORDS, "validation")
    scores = np.ones((len(entries), 4, 5)) * 0.1
    scores[:, 0, :] *= 0.8
    results = list(occupancy_audit.contrasts(entries, scores, 8))
    assert len(results) == 15
    for row in results:
        assert row[:3] == (8, 103, 134)
        np.testing.assert_allclose(row[11:14], [20] * 3)
        assert row[14:] == (len(entries), 0, 0)
