import importlib.util

import pytest
import torch

from anviltrace.arrival import arrival

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        importlib.util.find_spec("cuda") is None or not torch.cuda.is_available(),
        reason="CUDA runtime and bindings required",
    ),
]


def evaluate(p, k, g, backend):
    f = arrival(p, k, backend=backend, validate=False)
    dp, dk = torch.autograd.grad(f, (p, k), g)
    return f, dp, dk


@pytest.mark.parametrize("shape", [(1,), (2, 3, 7), (2, 96, 96)])
def test_scalar_batch_and_spatial_gradients(shape):
    generator = torch.Generator(device="cuda").manual_seed(883)
    p = torch.rand((shape[0], 12, 6, *shape[1:]), generator=generator, device="cuda")
    p = p.sort(2, descending=True).values
    k = torch.rand((shape[0], 11, *shape[1:]), generator=generator, device="cuda")
    p[0, 1:4] = p[0, 0].clone()
    p[0, 8] = 1
    p[0, -1] = 0
    k[0, ::3] = 1
    k[0, 1::3] = 0
    g = torch.randn(p.shape, generator=generator, device="cuda")
    p.requires_grad_()
    k.requires_grad_()
    actual = evaluate(p, k, g, "cuda")
    expected = evaluate(p, k, g, "torch")
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=6e-6, rtol=2e-5)
    for a, b in zip(actual, evaluate(p, k, g, "cuda"), strict=True):
        assert torch.equal(a, b)


def test_nondefault_stream_and_strided_inputs():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p = torch.linspace(1, 0, 6, device="cuda").reshape(1, 1, 6, 1).expand(3, 12, 6, 29)
        k = torch.full((3, 11, 58), 0.6, device="cuda")[:, :, ::2]
        assert not p.is_contiguous() and not k.is_contiguous()
        p.requires_grad_()
        k.requires_grad_()
        g = torch.ones_like(p)
        a = evaluate(p, k, g, "cuda")
        b = evaluate(p, k, g, "torch")
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y, atol=7e-6, rtol=2e-5)
        with pytest.raises(ValueError):
            arrival(p.double(), k.double(), backend="cuda")
    stream.synchronize()


@pytest.mark.parametrize("shape", [(3, 1, 8, 12), (1, 12, 48, 48), (2, 12, 96, 96)])
def test_transport_and_pullback(shape):
    from anviltrace.model import mix

    b, t, h, w = shape
    rng = torch.Generator(device="cuda").manual_seed(21)

    def random(c):
        return torch.randn((b, t, c, h, w), device="cuda", generator=rng)

    bank = torch.randn((b, 3, 7, h, w), device="cuda", generator=rng).softmax(2)
    q = random(7).softmax(2).requires_grad_()
    weights = random(4).softmax(2).requires_grad_()
    # Fractional sites exercise all four corners without derivative kinks at exact ties.
    coords = (
        torch.randint(-2, max(h, w) + 2, (b, t, 2, h, w), device="cuda", generator=rng).float()
        + 0.375
    ).requires_grad_()
    grad = random(7)

    def solve(backend):
        f = mix(bank, q, weights, coords, backend=backend)
        return f, *torch.autograd.grad(f, (q, weights, coords), grad)

    for x, y in zip(solve("cuda"), solve("torch"), strict=True):
        torch.testing.assert_close(x, y, rtol=3e-5, atol=4e-5)


def test_same_model_on_both_backends():
    from anviltrace.model import AnvilTrace

    torch.manual_seed(1617)
    model = AnvilTrace().eval().cuda()
    x = torch.randint(0, 255, (2, 13, 2, 32, 32), device="cuda", dtype=torch.uint8)
    with torch.no_grad():
        a = model(x)
        b = model(x, backend="cuda")
        for u, v in zip(a, b, strict=True):
            torch.testing.assert_close(u, v, rtol=3e-5, atol=1e-5)
