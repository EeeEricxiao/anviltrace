import itertools

import numpy as np
import pytest
import torch

from anviltrace.arrival import arrival, count_moments, first_mass, sample_cell


def brute(p, keep):
    """Independent oracle. Enumerate every refresh pattern and integrate ranks."""
    q = np.zeros_like(p)
    mean = np.zeros(p.shape[1])
    moment2 = np.zeros_like(mean)
    for bits in itertools.product((0, 1), repeat=len(keep)):
        w = np.prod(np.where(bits, keep, 1 - keep))
        if not w:
            continue
        cuts = [i + 1 for i, b in enumerate(bits) if b == 0]
        survival = np.ones(p.shape[1])
        prefix = []
        mu = np.zeros_like(mean)
        variance = np.zeros_like(mean)
        for run in np.split(p, cuts):
            prefix.extend(1 - survival * (1 - np.maximum.accumulate(run, axis=0)))
            survival = survival * (1 - run.max(axis=0))
            m = run.sum(axis=0)
            mu += m
            variance += np.minimum(run[None, :, :], run[:, None, :]).sum(axis=(0, 1)) - m * m
        mean += w * mu
        moment2 += w * (variance + mu * mu)
        q += w * np.array(prefix)
    return q, mean, moment2 - mean * mean


@pytest.mark.parametrize("leads", [1, 2, 5, 7, 12])
def test_exhaustive_histories(leads):
    g = torch.Generator().manual_seed(83 + leads)
    p = (
        torch.rand((1, leads, 6), generator=g, dtype=torch.double)
        .sort(dim=2, descending=True)
        .values
    )
    k = torch.rand((1, leads - 1), generator=g, dtype=torch.double)
    a = arrival(p, k)
    m, v = count_moments(p, k)
    expected = brute(p[0].numpy(), k[0].numpy())
    for x, y in zip((a, m, v), expected, strict=True):
        np.testing.assert_allclose(x[0].numpy(), y, atol=2e-11, rtol=1e-12)


def test_gradients_and_boundaries():
    g = torch.Generator().manual_seed(121)
    p = torch.rand((2, 4, 2), generator=g, dtype=torch.double).sort(dim=2, descending=True).values
    k = torch.full((2, 3), 0.35, dtype=torch.double)
    assert torch.autograd.gradcheck(arrival, (p.requires_grad_(), k.requires_grad_()))
    torch.testing.assert_close(arrival(p, torch.ones_like(k)), p.cummax(1).values)
    torch.testing.assert_close(arrival(p, torch.zeros_like(k)), 1 - (1 - p).cumprod(1))
    up = arrival(p, k * 1.8)
    down = arrival(p, k)
    assert (up <= down + 1e-12).all()


def test_interval_and_nested_thresholds():
    g = torch.Generator().manual_seed(322)
    p = torch.rand((4, 12, 6, 9, 3), generator=g).sort(dim=2, descending=True).values
    k = torch.rand((4, 11, 9, 3), generator=g)
    p[0] = 0
    p[1] = 1
    q = arrival(p, k)
    assert (q.diff(dim=1) >= -1e-6).all() and (q.diff(dim=2) <= 1e-6).all()
    assert (q >= p - 1e-6).all()
    assert (q <= 1 - (1 - p).cumprod(1) + 1e-6).all()
    assert (arrival(p[:, 4:], k[:, 4:]) <= q[:, 4:] + 1e-6).all()
    mass = first_mass(q)
    assert (mass >= 0).all()
    torch.testing.assert_close(mass.sum(1), torch.ones_like(p[:, 0]))
    assert (mass[0, -1] == 1).all() and (mass[1, 0] == 1).all()


def test_path_sampling_and_first_passage():
    p = torch.tensor([[[0.75, 0.7], [0.95, 0.02], [0.90, 0.33], [0.33, 0.01]]])
    k = torch.tensor([[1.0, 0.0, 0.3]])
    paths = sample_cell(p, k, 75000, generator=torch.Generator().manual_seed(5))
    hit = paths[:, :, :, None] > torch.arange(2)
    actual = hit.cummax(dim=2).values.float().mean(dim=1)
    torch.testing.assert_close(actual, arrival(p, k), rtol=0, atol=0.006)
    assert not ((paths[:, :, 0] >= 1) & (paths[:, :, 1] < 1)).any()
    mu, var = count_moments(p, k)
    torch.testing.assert_close(hit.sum(dim=2).float().mean(dim=1), mu, rtol=0, atol=0.012)
    torch.testing.assert_close(hit.sum(dim=2).float().var(dim=1), var, rtol=0, atol=0.014)


def test_reject_invalid_inputs():
    p = torch.tensor([[[0.6, 0.3], [0.4, 0.1]]])
    k = torch.tensor([[0.5]])
    for x, y in [
        (p.flip(2), k),
        (p, k.unsqueeze(-1)),
        (p, k.double()),
        (p[:, 0], k),
        (p[:, :0], k),
        (p * 2, k),
        (p, k * torch.nan),
        (p, k - 1),
        (p, k + 1),
        (p.long(), k.long()),
    ]:
        with pytest.raises(ValueError):
            arrival(x, y)
    with pytest.raises(ValueError):
        first_mass(p)
    with pytest.raises(ValueError):
        arrival(p, k, backend="cuda")
    with pytest.raises(ValueError):
        arrival(p, k, backend="other")
    with pytest.raises(ValueError):
        sample_cell(p, k, 0)
