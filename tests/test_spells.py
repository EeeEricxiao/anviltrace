import itertools

import numpy as np
import pytest
import torch

from anviltrace.arrival import arrival, count_moments
from anviltrace.spells import count_pmf, streak_cdf


def brute(values, rates):
    """Enumerate refresh masks and integrate rank intervals separately per segment."""
    n = len(values)
    count = np.zeros(n + 1)
    run = np.zeros((n, n))
    for mask in itertools.product((0, 1), repeat=n - 1):
        prob = np.prod(np.where(mask, rates, 1 - rates))
        breaks = [i + 1 for i, b in enumerate(mask) if not b]
        segments = np.split(values, breaks)
        possibilities = []
        for probs in segments:
            edges = sorted(set([0.0, 1.0, *probs]))
            possibilities.append(
                [((a + b) / 2 < probs, b - a) for a, b in zip(edges[:-1], edges[1:], strict=True)]
            )
        for parts in itertools.product(*possibilities):
            hits = np.concatenate([z[0] for z in parts])
            weight = prob * np.prod([z[1] for z in parts])
            count[hits.sum()] += weight
            best = current = 0
            for t, hit in enumerate(hits):
                current = current + 1 if hit else 0
                best = max(best, current)
                run[:best, t] += weight
    return count, run


@pytest.mark.parametrize(
    "probs", [[0.8], [0.4] * 4, [0.0, 0.7, 0.15, 1.0, 0.35], [0.9, 0.07, 0.3, 0.3, 0.99, 0.25]]
)
def test_count_and_consecutive_run_probabilities(probs):
    n = len(probs)
    keep = torch.linspace(0.25, 0.9, n - 1, dtype=torch.double)[None, :]
    p = torch.tensor(probs, dtype=torch.double).view(1, n, 1)
    count, run = brute(p[0, :, 0].numpy(), keep[0].numpy())
    np.testing.assert_allclose(count_pmf(p, keep)[0, :, 0].numpy(), count, atol=1e-12)
    for length in range(1, n + 1):
        trial = streak_cdf(p, keep, length)
        np.testing.assert_allclose(trial[0, :, 0].numpy(), run[length - 1], atol=1e-12)


@pytest.mark.parametrize("rate", [0, 1, 0.71])
def test_counts_agree_with_second_moments_and_longer_runs_are_rarer(rate):
    rng = torch.Generator().manual_seed(310)
    p = torch.rand((5, 12, 6), generator=rng, dtype=torch.double).sort(2, descending=True).values
    keep = p.new_full((5, 11), rate)
    pmf = count_pmf(p, keep)
    mu, var = count_moments(p, keep)
    bins = torch.arange(13)[None, :, None]
    torch.testing.assert_close(pmf.sum(1), torch.ones_like(mu))
    torch.testing.assert_close((pmf * bins).sum(1), mu)
    torch.testing.assert_close((pmf * (bins - mu[:, None]).square()).sum(1), var)
    paths = torch.stack([streak_cdf(p, keep, n) for n in range(1, 13)])
    torch.testing.assert_close(paths[0], arrival(p, keep))
    torch.testing.assert_close(1 - pmf[:, 0], paths[0, :, -1])
    assert (paths.diff(dim=0) <= 1e-12).all()
    assert (paths.diff(dim=3) <= 1e-12).all()
    assert (paths.diff(dim=2) >= -1e-12).all()
    if rate == 0:
        torch.testing.assert_close(paths[-1, :, -1], p.prod(1))
    if rate == 1:
        torch.testing.assert_close(paths[-1, :, -1], p.min(1).values)


def test_spell_validation_and_piecewise_derivatives():
    p = torch.tensor([0.13, 0.53, 0.42, 0.81], dtype=torch.double).view(1, 4, 1)
    keep = p.new_tensor([[0.62, 0.41, 0.89]])
    for n in [0, -1, True, 3.5, 5]:
        with pytest.raises(ValueError):
            streak_cdf(p, keep, n)
    with pytest.raises(ValueError, match="select cells"):
        count_pmf(p[..., None], keep[..., None])
    p.requires_grad_()
    keep.requires_grad_()
    assert torch.autograd.gradcheck(count_pmf, (p, keep))
    assert torch.autograd.gradcheck(lambda a, b: streak_cdf(a, b, 2), (p, keep))
