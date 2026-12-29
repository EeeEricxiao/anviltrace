import importlib.util

import pytest
import torch

from anviltrace.arrival import arrival, count_moments
from anviltrace.duration import count_grid, streak_grid
from anviltrace.predict import Predictor, example

cuda = pytest.mark.skipif(
    importlib.util.find_spec("cuda") is None or not torch.cuda.is_available(),
    reason="CUDA runtime and bindings required",
)


def test_tiled_tensor_reference_has_correct_time_and_space_axes():
    rng = torch.Generator().manual_seed(8855)
    x = (
        torch.rand((2, 5, 4, 3, 7), dtype=torch.float64, generator=rng)
        .sort(2, descending=True)
        .values
    )
    p = x.transpose(-2, -1)
    r = torch.rand((2, 4, 3, 7), dtype=x.dtype, generator=rng).transpose(-2, -1)
    count = count_grid(p, r, chunk_size=5)
    assert count.shape == (2, 6, 4, 7, 3)
    f = arrival(p, r)
    torch.testing.assert_close(count.sum(1), torch.ones_like(count[:, 0]))
    torch.testing.assert_close(count[:, 0], 1 - f[:, -1])
    torch.testing.assert_close(streak_grid(p, r, 1, chunk_size=3), f)
    weights = torch.arange(6).reshape(1, -1, 1, 1, 1)
    mean, var = count_moments(p, r)
    torch.testing.assert_close((weights * count).sum(1), mean)
    torch.testing.assert_close(((weights - mean.unsqueeze(1)).square() * count).sum(1), var)
    for length in range(1, 6):
        prob = streak_grid(p, r, length, chunk_size=9)
        assert torch.all(prob[:, : length - 1] == 0)
        assert torch.all(prob[:, -1] <= count[:, length:].sum(1) + 1e-12)
    torch.testing.assert_close(streak_grid(p, r, 5)[:, -1], count[:, 5])


def test_one_lead_and_gradients():
    p = torch.tensor([[[0.7, 0.2]]])
    keep = torch.empty(1, 0)
    torch.testing.assert_close(count_grid(p, keep), torch.cat([1 - p, p], 1))
    torch.testing.assert_close(streak_grid(p, keep, 1), p)
    x = torch.tensor(
        [[[[0.2, 0.4]], [[0.6, 0.8]], [[0.35, 0.25]]]], dtype=torch.double, requires_grad=True
    )
    r = torch.full((1, 2, 2), 0.7, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: count_grid(a, b, chunk_size=1), (x, r))
    assert torch.autograd.gradcheck(lambda a, b: streak_grid(a, b, 2, chunk_size=1), (x, r))


def test_invalid_shapes_and_options():
    x = torch.ones(1, 12, 3)
    k = torch.zeros(1, 11)
    for n in [-1, 0, 13, True, 1.5]:
        with pytest.raises(ValueError):
            streak_grid(x, k, n)
    for options in [{"backend": "cuda"}, {"chunk_size": 0}, {"backend": "foo"}]:
        with pytest.raises(ValueError):
            count_grid(x, k, **options)
    with pytest.raises(ValueError):
        count_grid(x, k[:, 1:])
    with pytest.raises(ValueError):
        streak_grid(x, k.fill_(float("nan")), 1)


def parity(p, r, lengths):
    for n in (0, *lengths):
        fn = count_grid if n == 0 else streak_grid
        args = [] if n == 0 else [n]
        expected = fn(p.double(), r.double(), *args)
        actual = fn(p, r, *args, backend="cuda")
        torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=2e-6)
        assert torch.equal(actual, fn(p, r, *args, backend="cuda"))


@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("shape", [(1, 12, 1), (3, 12, 5, 13), (1, 12, 6, 7, 11)])
def test_half_warp_boundaries_and_ties(shape):
    rng = torch.Generator(device="cuda").manual_seed(847)
    p = (
        torch.rand((*shape, 2), device="cuda", generator=rng)
        .sort(2, descending=True)
        .values[..., 1]
    )
    p[:, 0] = 0
    p[:, -1] = 1
    p[:, 5:9] = p[:, 3:4].clone()
    r = torch.rand((shape[0], 11, *shape[3:], 2), device="cuda", generator=rng)[..., 0]
    r[:, 1::4] = 0
    r[:, 2::4] = 1
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        parity(p, r, range(1, 13))
        for k in (0.0, 1.0):
            parity(p, torch.full_like(r, k), (1, 2, 6, 12))
            parity(torch.full_like(p, k), r, (1, 2, 6, 12))
    torch.cuda.current_stream().wait_stream(stream)
    with pytest.raises(ValueError, match="differentiate"):
        count_grid(p.requires_grad_(), r, backend="cuda")


@pytest.mark.cuda
@cuda
def test_full_sevir_grid_across_all_levels():
    model = Predictor(device="cuda", kernel="cuda")
    forecast = model(example())
    p, r = forecast.point[None].cuda(), forecast.keep[None].cuda()
    parity(p, r, (1, 2, 3, 6, 12))
    c = count_grid(p, r, backend="cuda")
    torch.testing.assert_close(c[:, 0], 1 - forecast.cdf[None, -1].cuda(), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(
        streak_grid(p, r, 1, backend="cuda")[0].cpu(), forecast.cdf, rtol=2e-6, atol=2e-6
    )
