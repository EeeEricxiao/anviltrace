import numpy as np
import pytest
import torch

from anviltrace.model import AnvilTrace, features, mix, pixel_grid
from anviltrace.train import WEIGHTS, Recipe, loss_terms, schedule, select_batch, squares


def test_bank_equality_including_empty_and_top_codes():
    levels = torch.tensor([16, 74, 133, 160, 181, 219], dtype=torch.uint8).view(1, 6, 1, 1)
    x = torch.zeros((1, 13, 2, 8, 8), dtype=torch.uint8)
    x[0, -1, 0, 0] = torch.tensor([0, 15, 16, 74, 133, 160, 181, 219], dtype=torch.uint8)
    inputs, bank = features(x, levels)
    assert inputs.shape == (1, 32, 8, 8)
    assert bank[0, 0, :, 0].argmax(dim=0).tolist() == [0, 0, 1, 2, 3, 4, 5, 6]
    torch.testing.assert_close(bank.sum(2), torch.ones((1, 3, 8, 8)))
    assert bank[0, 1, 0, 0, 0].item() == 1.0


def test_partial_border_uses_innovation_mass_only_for_missing_corners():
    bank = torch.zeros((1, 3, 7, 8, 8), dtype=torch.float64)
    bank[:, :, 4] = 1
    q = torch.zeros((1, 1, 7, 8, 8), dtype=torch.float64)
    q[:, :, 6] = 1
    weights = torch.zeros((1, 1, 4, 8, 8), dtype=torch.float64)
    weights[:, :, 1] = 1
    coords = pixel_grid(8, 8, "cpu").double() - 0.5
    pred = mix(bank, q, weights, coords)
    assert pred[0, 0, 4, 0, 0] == 0.25 and pred[0, 0, 6, 0, 0] == 0.75
    assert pred[0, 0, 4, 0, 4] == 0.5
    assert pred[0, 0, 4, 7, 7] == 1.0
    assert torch.equal(mix(bank, q, weights, coords + 20), q)
    with pytest.raises(ValueError):
        mix(bank.requires_grad_(), q, weights, coords)


def test_transport_finite_differences():
    g = torch.Generator().manual_seed(302)

    def sample(ch):
        return (
            torch.randn((1, 2, ch, 2, 2), generator=g, dtype=torch.float64)
            .softmax(2)
            .requires_grad_()
        )

    bank = torch.randn((1, 3, 7, 2, 2), generator=g, dtype=torch.float64).softmax(2)
    xy = pixel_grid(2, 2, "cpu").double().repeat(1, 2, 1, 1, 1) - 0.35
    xy[:, 1] += 1
    args = (sample(7), sample(4), xy.requires_grad_())
    assert torch.autograd.gradcheck(lambda *a: mix(bank, *a), args, fast_mode=True)


@pytest.mark.parametrize("transport", [True, False])
def test_shapes_nesting_normalization_and_loss(transport):
    torch.manual_seed(84)
    model = AnvilTrace(transport=transport).to(memory_format=torch.channels_last)
    history = torch.randint(0, 255, (2, 13, 2, 16, 24), dtype=torch.uint8)
    truth = torch.randint(0, 255, (2, 12, 16, 24), dtype=torch.uint8)
    r = model(history)
    assert r.category.shape == (2, 12, 7, 16, 24)
    assert r.offset.shape == (2, 12, 2, 16, 24)
    assert r.weights.shape == (2, 12, 4, 16, 24)
    torch.testing.assert_close(r.category.sum(dim=2), torch.ones_like(r.point[:, :, 0]))
    torch.testing.assert_close(r.weights.sum(dim=2), torch.ones_like(r.point[:, :, 0]))
    assert (r.point.diff(dim=2) <= 1e-6).all() and (r.cdf.diff(dim=2) <= 1e-6).all()
    assert (r.cdf.diff(dim=1) >= -1e-6).all()
    if not transport:
        assert (r.offset == 0).all() and (r.weights[:, :, 0] == 1).all()
    cost = sum(loss_terms(r, truth, model.levels, torch.tensor(WEIGHTS).view(1, 1, 6, 1, 1)))
    assert 0 < cost < 30
    cost.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in model.parameters())
    with pytest.raises(ValueError):
        model(history[:, :12])
    with pytest.raises(ValueError):
        model(history.float())


def test_sampling_schedule_covers_epochs_and_synchronizes_transforms():
    cfg = Recipe(steps=12, batch=2)
    code, lr = schedule(cfg, 8)
    assert np.array_equal(code, schedule(cfg, 8)[0])
    assert np.isclose(lr[-1], 0.04 * cfg.lr)
    assert np.array_equal(
        np.sort(code[:, :, 0].reshape(3, 8), axis=1), np.tile(np.arange(8), (3, 1))
    )
    assert (code[:, :, 1] >= 0).all() and (code[:, :, 1] < 25).all()
    grid = torch.from_numpy(squares(4))
    assert len(torch.unique(grid, dim=0)) == 8
    data = torch.arange(8 * 49 * 2 * 4 * 4).view(8, 49, 2, 4, 4)
    items = torch.from_numpy(code[0])
    history, future = select_batch(data, items, torch.arange(25), grid)
    for i, (event, start, op) in enumerate(items.tolist()):
        assert torch.equal(
            history[i, -1, 0].flatten(), data[event, start + 12, 0].flatten()[grid[op]]
        )
        assert torch.equal(future[i, 0].flatten(), data[event, start + 13, 0].flatten()[grid[op]])
        assert torch.equal(future[i, -1].flatten(), data[event, start + 24, 0].flatten()[grid[op]])
