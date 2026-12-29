"""Independent derivative, optimization, support and feature tests."""

import importlib.util
import math

import pytest
import torch

from anviltrace.conditioning import bounded, context, weights
from study.peak import solve

DT = torch.float64


def test_history_counts_have_unique_spatial_support_and_signed_trend():
    x = torch.zeros(2, 13, 2, 96, 96, dtype=torch.uint8)
    x[0, 0, 0, 0, :5] = 133
    x[0, 2:7, 0, 4, 4] = 219
    x[0, -1, 0, 4, 4] = 181
    x[0, -1, 1, 4, 4] = 151
    x[0, -1, 0, 3, 3] = 133
    w = context(x)

    def norm(n):
        return math.log1p(n) / math.log1p(9216)

    expected = torch.tensor(
        [1.0, 181 / 254, 151 / 254, 219 / 254, norm(2), norm(1), norm(1), norm(2) - norm(5)],
        dtype=DT,
    )
    torch.testing.assert_close(w[0, 4, 4], expected)
    torch.testing.assert_close(w[0, 90, 80, 4:], expected[4:])
    assert (w[1, :, :, 0] == 1).all() and not w[1, :, :, 1:].any()
    with pytest.raises(ValueError):
        context(x[:, :12])
    with pytest.raises(ValueError):
        context(x.float())
    x[0, 0, 1, 3, 3] = 1
    with pytest.raises(ValueError):
        context(x)
    x[0, 0, 0, 3, 3] = 255
    with pytest.raises(ValueError):
        context(x)


def test_bounded_relative_weights_and_gauge():
    y = torch.tensor([[1.0, 2.0, 7.0], [-9.0, -2.0, 1.0]], dtype=DT)
    w, limited = bounded(y)
    assert limited.tolist() == [False, True]
    torch.testing.assert_close(w, bounded(y + 1e3)[0])
    assert float(w.min()) == pytest.approx(math.exp(-6))
    x = context(torch.zeros(2, 13, 2, 96, 96, dtype=torch.uint8))
    b = torch.arange(7, dtype=DT)[None]
    post = weights(x, b)
    torch.testing.assert_close(post, weights(x, b.expand(8, -1)))
    assert post.shape == (2, 7, 96, 96)
    with pytest.raises(ValueError):
        weights(x, b.expand(5, -1))
    with pytest.raises(ValueError):
        weights(x, b * float("nan"))


def random_blocks(device="cpu"):
    gen = torch.Generator().manual_seed(19)
    x = torch.randn(57, 4, dtype=DT, generator=gen)
    x[:, 0] = 1.0
    q = torch.randn(57, 5, dtype=DT, generator=gen).softmax(1)
    y = torch.randint(0, 5, (57,), generator=gen)
    return [
        solve.Block(*[a[sl].to(device) for a in (x, q, y)]) for sl in (slice(0, 9), slice(9, None))
    ]


@pytest.mark.parametrize("d", [1, 4])
def test_exact_second_order_terms_against_autograd(d):
    blocks = random_blocks()
    beta = torch.linspace(-1, 1, steps=d * 5, dtype=DT).view(d, 5).requires_grad_()
    ridge = 0.03

    def independent(b):
        cases = []
        for v in blocks:
            logits = v.q.log() + v.x[:, :d] @ b
            assigned = logits.softmax(1).gather(1, v.y[:, None])
            cases.append(v.q.gather(1, v.y[:, None]).log() - assigned.log())
        return torch.cat(cases).mean() + (ridge / 2) * b.square().sum()

    f, g, h = solve.objective(blocks, beta.detach(), ridge)
    true_value = independent(beta)
    true_gradient = torch.autograd.grad(true_value, beta)[0]
    exact = torch.autograd.functional.hessian(independent, beta).reshape(d * 5, d * 5)
    for a, b in ((f, true_value), (g, true_gradient), (h, exact)):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-14)
    assert torch.linalg.eigvalsh(h).min() >= ridge - 1e-14


def test_invert_known_distribution_and_gradient():
    base = torch.tensor([0.5, 0.3, 0.2], dtype=DT)
    target = torch.tensor([0.2, 0.5, 0.3], dtype=DT)
    label = torch.repeat_interleave(torch.arange(3), torch.tensor([20, 50, 30]))
    block = solve.Block(torch.ones(100, 1, dtype=DT), base.expand(100, -1), label)
    b, steps = solve.fit([block], 1, 1e-9)
    theoretical = (target / base).log()
    torch.testing.assert_close(b[0], theoretical - theoretical.mean(), rtol=0, atol=1e-7)
    assert steps[-1]["gradient_max"] <= solve.TOLERANCE
    assert all(a["loss"] >= z["loss"] - 1e-15 for a, z in zip(steps, steps[1:], strict=False))
    observed = solve.rank_score([block], b)
    assert observed["peak_brier"] == pytest.approx((0.8 * 0.2 + 0.3 * 0.7) / 2, abs=1e-12)
    assert observed["limited"] == 0


def test_fit_is_independent_of_chunk_boundaries():
    blocks = random_blocks()
    merged = solve.Block(*(torch.cat([getattr(v, key) for v in blocks]) for key in ("x", "q", "y")))
    a, sa = solve.fit([merged], 4, 1e-4)
    b, sb = solve.fit(blocks, 4, 1e-4)
    torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-11)
    assert max(sa[-1]["gradient_max"], sb[-1]["gradient_max"]) <= solve.TOLERANCE


def test_zero_support_uses_finite_contrast_and_flags_it():
    x = torch.ones(3, 1, dtype=DT)
    q = torch.tensor([[1.0, 0.0], [0.2, 0.8], [0.4, 0.6]], dtype=DT)
    y = torch.tensor([1, 1, 0])
    block = solve.Block(x, q, y)
    assert block.facts() == (3, 1)
    beta, steps = solve.fit([block], 1, 1e-2)
    assert torch.isfinite(beta).all() and steps[-1]["gradient_max"] <= solve.TOLERANCE
    with pytest.raises(ValueError):
        solve.Block(x, q / 2, y)
    with pytest.raises(ValueError):
        solve.Block(x * 2, q, y)
    with pytest.raises(ValueError):
        solve.Block(x, q, y + 1)
    with pytest.raises(ValueError):
        solve.fit([block], 1, 0)


def test_grid_rejects_missing_values_and_prefers_stronger_ridge_on_tie():
    grid = [{"ridge": r, "select": {"peak_brier": 0.3}} for r in solve.RIDGE]
    assert solve.choose(grid) == max(solve.RIDGE)
    with pytest.raises(ValueError):
        solve.choose(grid[1:])
    grid[0]["select"]["peak_brier"] = float("nan")
    with pytest.raises(ValueError):
        solve.choose(grid)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("cuda") is None,
    reason="CUDA required",
)
def test_gpu_newton_matches_cpu():
    b, _ = solve.fit(random_blocks(), 4, 1e-6)
    a, _ = solve.fit(random_blocks("cuda"), 4, 1e-6)
    torch.testing.assert_close(a.cpu(), b, rtol=1e-9, atol=1e-11)


def test_fitting_cannot_request_an_evaluation_panel(tmp_path):
    from study.peak import fit

    for name in ("jan-apr", "may-aug", "sep", "transfer", "test"):
        with pytest.raises(ValueError, match="2018 development only"):
            fit.make_blocks(None, tmp_path, name, None)


def test_development_labels_see_only_future_maxima():
    from types import SimpleNamespace

    from study.peak import fit

    history = torch.zeros(1, 13, 2, 96, 96, dtype=torch.uint8)
    history[0, -1, 0, 0, 0] = 254
    forecast = SimpleNamespace(
        point=torch.full((1, 12, 6, 96, 96), 0.2),
        keep=torch.zeros(1, 11, 96, 96),
    )
    future = torch.zeros(1, 12, 96, 96, dtype=torch.uint8)
    future[0, 0, 0, 1] = 16
    future[0, 6, 0, 2] = 132
    future[0, 11, 0, 3] = 219
    part = fit.examples(forecast, history, future)
    assert part.y[:4].tolist() == [0, 1, 2, 6]
    assert part.x[0, 1] == 1 and part.x[0, 3] == 1
    assert part.q.shape == (9216, 7)
    assert part.facts() == (9216, 2)
