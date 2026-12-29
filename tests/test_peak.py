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


def test_weight_comparison_and_cuda_guards_on_cpu():
    p, r, w = fixture()
    with pytest.raises(ValueError, match="at least one"):
        peak.compare_weights(p, r)
    with pytest.raises(ValueError, match="CUDA"):
        peak.compare_weights(p, r, w, backend="cuda")
    for output, weight in zip(peak.compare_weights(p, r, w, 1 / w), (w, 1 / w), strict=True):
        for x, y in zip(output, peak.reweight(p, r, weight), strict=True):
            close(x, y)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
@pytest.mark.parametrize("boundaries", [False, True])
def test_cap_kernel_directly_against_full_band_state(boundaries):
    pytest.importorskip("cuda.bindings")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        g = torch.Generator().manual_seed(927)
        p = (
            torch.rand((3, 12, 6, 5, 7), generator=g, dtype=torch.float64)
            .pow(5)
            .sort(2, descending=True)
            .values
        )
        r = torch.rand((3, 11, 5, 7), generator=g, dtype=torch.float64)
        w = torch.exp(torch.rand((3, 7, 5, 7), generator=g, dtype=torch.float64) * 6)
        if boundaries:
            p = (p * 8).round() / 8
            r[0], r[1] = 0, 1
            p[:, 0, :, 0, 0] = 0
            p[:, -1, :, 0, 0] = 1
            w[0, :, 0, 0] = 1
            w[0, 0, 0, 0] = 4096
        p, r, w = (a.cuda().transpose(-1, -2) for a in (p, r, w))
        baseline = peak.compare_weights(p, r, w, 1 / w)
        projected = peak.compare_weights(p, r, w, 1 / w, backend="cuda")
        for result, reference in zip(projected, baseline, strict=True):
            for value, goal in zip(result, reference, strict=True):
                torch.testing.assert_close(value, goal, rtol=5e-12, atol=2e-12)
            assert (result.cdf.diff(dim=1) >= 0).all()
            assert (result.cdf.diff(dim=2) <= 2e-12).all()
            assert (result.cdf >= result.point - 2e-12).all()
            close(result.peak.sum(1), torch.ones_like(r[:, 0]))
        stream.synchronize()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cap_kernel_wont_silently_drop_gradients_or_excessive_weights():
    pytest.importorskip("cuda.bindings")
    p, r, w = (a.cuda() for a in fixture())
    with pytest.raises(ValueError, match="differentiation"):
        peak.reweight(p.requires_grad_(), r, w, backend="cuda")
    with pytest.raises(ValueError, match="differentiation"):
        peak.reweight(p.detach(), r, w.requires_grad_(), backend="cuda")
    scales = torch.ones_like(w)
    scales[:, 0] = 4097
    with pytest.raises(ValueError, match="4096"):
        peak.reweight(p.detach(), r, scales, backend="cuda")
    with pytest.raises(ValueError, match="12 leads"):
        peak.reweight(p[:, :4].detach(), r[:, :3], w.detach(), backend="cuda")


@pytest.mark.parametrize("mode", ["independent", "shared", "mixed"])
def test_path_probabilities_and_posterior_samples(mode):
    keep = {"independent": [0.0, 0.0, 0.0], "shared": [1.0, 1.0, 1.0], "mixed": [0.25, 0.5, 0.875]}[
        mode
    ]
    p = torch.tensor([[0.5, 0.125], [0.75, 0.75], [0.75, 0.5], [0.25, 0.0]], dtype=torch.float64)
    r = torch.tensor(keep, dtype=p.dtype)
    w = torch.tensor([0.125, 1.0, 3.0], dtype=p.dtype)
    paths = torch.tensor(list(product(range(3), repeat=4)), dtype=torch.long)
    rows = [list(map(Fraction, row)) for row in p.tolist()]
    numerators = [
        float(probability(seq, rows, list(map(Fraction, keep)))) * float(w[max(seq)])
        for seq in paths.tolist()
    ]
    expected = torch.tensor(numerators, dtype=p.dtype)
    expected /= expected.sum()
    exact = peak.path_probability(
        p.expand(len(paths), -1, -1), r.expand(len(paths), -1), w.expand(len(paths), -1), paths
    )
    close(exact, expected)
    n = 60000

    def draw():
        return peak.sample_cell(
            p[None], r[None], w[None], n, generator=torch.Generator().manual_seed(72)
        )

    sample = draw()
    assert sample.shape == (1, n, 4) and torch.equal(sample, draw())
    index = (sample[0] * torch.tensor([27, 9, 3, 1])).sum(1)
    counts = torch.bincount(index, minlength=len(paths))
    assert not counts[exact == 0].any()
    # This check exercises the sampler only. The PMF comparison above is exact.
    assert ((counts - n * exact).abs() <= 7 * (n * exact * (1 - exact)).sqrt() + 5).all()


def test_sample_boundaries_and_bad_paths():
    p = torch.tensor([[[1.0, 1.0, 0.0]], [[0.0, 0.0, 0.0]]])
    r = torch.empty(2, 0)
    w = torch.tensor([[1.0, 1.0, 0.1, 1.0], [0.2, 1.0, 1.0, 1.0]])
    y = peak.sample_cell(p, r, w, 60)
    assert (y[0] == 2).all() and (y[1] == 0).all()
    close(peak.path_probability(p, r, w, y[:, 0]), torch.ones(2, dtype=torch.float64))
    for n in (True, 0, -2, 0.5):
        with pytest.raises(ValueError, match="count"):
            peak.sample_cell(p, r, w, n)
    for seq in (y, y[:, 0].float(), y[:, 0] + 3, y[:, 0] - 1):
        with pytest.raises(ValueError, match="integer"):
            peak.path_probability(p, r, w, seq)
