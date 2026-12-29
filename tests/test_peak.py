"""Compare full-window tilting against an independent rational path enumeration."""

from fractions import Fraction
from itertools import product

import pytest
import torch

from anviltrace import arrival, peak, spells


def probability(path, p, keep):
    """For each refresh mask, intersect all category intervals in each constant-rank run."""
    total = Fraction(0)
    k = len(p[0])
    for retain in product((False, True), repeat=len(keep)):
        mass = Fraction(1)
        lo, hi = Fraction(0), Fraction(1)
        for t, cat in enumerate(path):
            if t:
                if retain[t - 1]:
                    mass *= keep[t - 1]
                else:
                    mass *= (1 - keep[t - 1]) * max(hi - lo, 0)
                    lo, hi = Fraction(0), Fraction(1)
            if cat != k:
                lo = max(lo, p[t][cat])
            if cat:
                hi = min(hi, p[t][cat - 1])
        total += mass * max(hi - lo, 0)
    return total


def exhaustive(p, keep, weights, length):
    t, k = p.shape
    results = [
        torch.zeros(size, dtype=torch.float64)
        for size in ((t, k), (t, k), (k + 1,), (t + 1, k), (t, k))
    ]
    point, cdf, maximum, count, streak = results
    z = Fraction(0)
    rows = [list(map(Fraction, row)) for row in p.tolist()]
    retention = list(map(Fraction, keep.tolist()))
    values = list(map(Fraction, weights.tolist()))
    for path in product(range(k + 1), repeat=t):
        mass = probability(path, rows, retention) * values[max(path)]
        if not mass:
            continue
        z += mass
        v = float(mass)
        maximum[max(path)] += v
        for level in range(k):
            hits = run = best = 0
            for j, cat in enumerate(path):
                hit = cat > level
                run = run + 1 if hit else 0
                best = max(best, run)
                hits += int(hit)
                point[j, level] += hit * v
                cdf[j, level] += (hits > 0) * v
                streak[j, level] += (best >= length) * v
            count[hits, level] += v
    return tuple(x / float(z) for x in results)


def close(a, b):
    torch.testing.assert_close(a, b, rtol=2e-13, atol=2e-14)


@pytest.mark.parametrize(
    "keep", [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.5], [0.25, 0.625, 0.875]]
)
def test_full_paths_against_exact_rationals(keep):
    p = torch.tensor([[1.0, 0.5], [0.75, 0.75], [0.25, 0.125], [0.5, 0.0]], dtype=torch.float64)
    w = torch.tensor([3.0, 0.25, 64.0], dtype=p.dtype)
    r = torch.tensor(keep, dtype=p.dtype)
    inputs = (p[None], r[None], w[None])
    for length in (1, 2, 4):
        actual = (
            *peak.reweight(*inputs),
            peak.count_pmf(*inputs),
            peak.streak_cdf(*inputs, length),
        )
        expected = exhaustive(p, r, w, length)
        for x, y in zip(actual, expected, strict=True):
            close(x[0], y)


def fixture(t=12, k=6):
    g = torch.Generator().manual_seed(319)
    p = torch.rand((4, t, k), generator=g, dtype=torch.float64).sort(dim=-1, descending=True).values
    r = torch.rand((4, t - 1), generator=g, dtype=p.dtype)
    w = torch.exp(6 * torch.rand((4, k + 1), generator=g, dtype=p.dtype))
    return p, r, w


@pytest.mark.parametrize("t,k", [(1, 1), (1, 4), (3, 2), (12, 6)])
def test_uniform_recovers_every_released_query(t, k):
    p, r, w = fixture(t, k)
    w = w[:, :1].expand_as(w)
    result = peak.reweight(p, r, w)
    close(result.point, p)
    close(result.cdf, arrival.arrival(p, r))
    close(result.peak, peak.peak_pmf(p, r))
    close(peak.count_pmf(p, r, w), spells.count_pmf(p, r))
    for length in {1, t, min(3, t)}:
        close(peak.streak_cdf(p, r, w, length), spells.streak_cdf(p, r, length))


def test_future_influences_posterior_first_scan():
    p = torch.full((1, 2, 1), 0.5)
    r = torch.zeros((1, 1))
    w = torch.tensor([[1.0, 3.0]])
    z = peak.reweight(p, r, w)
    # Four paths have tilted probabilities (1,3,3,3)/10. A one-lead tilt would give .75.
    close(z.point, torch.tensor([[[0.6], [0.6]]], dtype=torch.float64))
    close(z.cdf, torch.tensor([[[0.6], [0.9]]], dtype=torch.float64))
    close(z.peak, torch.tensor([[0.1, 0.9]], dtype=torch.float64))


def test_posterior_identities_and_scale_invariance():
    p, r, w = fixture()
    out = peak.reweight(p, r, w)
    for original, rescaled in zip(out, peak.reweight(p, r, w * 1e120), strict=True):
        close(original, rescaled)
    q = peak.peak_pmf(p, r) * w
    close(out.peak, q / q.sum(dim=1, keepdim=True))
    close(out.cdf[:, -1], out.peak[:, 1:].flip(1).cumsum(1).flip(1))
    close(out.cdf[:, 0], out.point[:, 0])
    assert (out.point <= out.cdf + 1e-14).all()
    assert (out.cdf.diff(dim=1) >= -1e-14).all()
    assert (out.cdf.diff(dim=2) <= 1e-14).all()
    assert (out.point.diff(dim=2) <= 1e-14).all()
    first = arrival.first_mass(out.cdf)
    assert (first[:, :-1] <= out.point + 1e-14).all()
    count = peak.count_pmf(p, r, w)
    close(count.sum(1), torch.ones_like(count[:, 0]))
    close(count[:, 0], 1 - out.cdf[:, -1])
    close((torch.arange(13)[None, :, None] * count).sum(1), out.point.sum(1))
    last = peak.streak_cdf(p, r, w, 1)
    close(last, out.cdf)
    for length in (2, 3, 6, 12):
        run = peak.streak_cdf(p, r, w, length)
        assert not run[:, : length - 1].any()
        assert (run <= last + 1e-14).all()
        assert (run[:, -1] <= count[:, length:].sum(1) + 1e-14).all()
        last = run
    close(last[:, -1], count[:, -1])


def test_impossible_class_gets_no_mass_even_after_large_tilt():
    p = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]])
    r = torch.tensor([[0.5]])
    w = torch.tensor([[10.0, 1.0, 1e-12, 1e20]])
    close(peak.reweight(p, r, w).peak, torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64))


def test_spatial_batch_preserves_cell_order_and_precision():
    p, r, w = fixture(5, 3)
    p, r, w = (x.float() for x in (p, r, w))
    batch = peak.reweight(p, r, w)

    def spatial(x):
        return x.movedim(0, -1).unflatten(-1, (2, 2)).unsqueeze(0)

    field = peak.reweight(spatial(p), spatial(r), spatial(w))
    for x, y in zip(field, batch, strict=True):
        close(x, spatial(y))
    close(peak.peak_pmf(spatial(p), spatial(r)), spatial(peak.peak_pmf(p, r)))


def test_differentiable_through_distinct_bands():
    inputs = tuple(x[:1].requires_grad_() for x in fixture(3, 2))

    def all_queries(p, r, w):
        return (*peak.reweight(p, r, w), peak.count_pmf(p, r, w), peak.streak_cdf(p, r, w, 2))

    assert torch.autograd.gradcheck(all_queries, inputs, fast_mode=True)


def test_invalid_weights_layout_and_levels():
    p, r, w = fixture()
    for bad in (w[:, :-1], w.long(), w * 0, -w, w * float("nan"), w * float("inf")):
        with pytest.raises(ValueError):
            peak.reweight(p, r, bad)
    with pytest.raises(ValueError, match="dynamic range"):
        peak.reweight(p, r, torch.tensor([[1e-300] + [1e300] * 6] * 4, dtype=torch.float64))
    with pytest.raises(ValueError, match="backend"):
        peak.reweight(p, r, w, backend="other")
    with pytest.raises(ValueError, match="select"):
        peak.count_pmf(p[..., None], r[..., None], w[..., None])
    for length in (0, False, 1.5, 13):
        with pytest.raises(ValueError, match="length"):
            peak.streak_cdf(p, r, w, length)
    with pytest.raises(ValueError, match="decrease"):
        peak.reweight(p.flip(-1), r, w)
