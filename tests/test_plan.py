import hashlib

import numpy as np
import pytest
import torch
from safetensors.torch import save

from anviltrace.formats import ORIGINS
from anviltrace.model import AnvilTrace
from anviltrace.weights import load_model, restore
from study import plan, runtime, tune


def test_checked_restore_rejects_invalids_and_preserves_rng(tmp_path):
    model = AnvilTrace().eval()
    state = model.state_dict()
    raw = save(state)
    fn = tmp_path / "example.safetensors"
    fn.write_bytes(raw)
    before = torch.random.get_rng_state()
    loaded = load_model(fn, sha256=hashlib.sha256(raw).hexdigest())
    assert torch.equal(before, torch.random.get_rng_state())
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    x = torch.randint(0, 255, (1, 13, 2, 16, 16), dtype=torch.uint8)
    torch.testing.assert_close(loaded(x).point, model(x).point)
    with pytest.raises(ValueError, match="checksum"):
        load_model(fn, sha256="0" * 64)
    with pytest.raises(ValueError, match="names"):
        restore(save({"other": torch.zeros(1)}))
    key = next(k for k in state if "running_var" in k)
    with pytest.raises(ValueError, match="layout"):
        restore(save({**state, key: state[key].double()}))
    for value in (float("inf"), float("nan"), -1.0):
        with pytest.raises(ValueError, match="value"):
            restore(save({**state, key: torch.full_like(state[key], value)}))


def test_run_plan_and_validation_choice():
    assert len(plan.RUNS) == 9 and len(plan.CALIBRATE) == 6
    assert len({r.seed for r in plan.RUNS.values()}) == 3
    for name, cfg in plan.RUNS.items():
        assert (cfg.transport and cfg.joint == 1) == name.startswith("main-")
        assert (cfg.joint == 0) == name.startswith("instant-")
        assert cfg.transport == (name in plan.CALIBRATE)
    scores = np.ones((51, 6))
    scores[7:9, 0] = 0
    assert tune.decision(scores)["rate"] == 0.14
    scores[0] = np.nan
    with pytest.raises(ValueError):
        tune.decision(scores)


def test_blocks_cover_targets_once_exclude_current_and_ignore_future():
    data = np.broadcast_to(
        np.arange(49, dtype=np.uint8)[None, :, None, None, None], (5, 49, 2, 2, 2)
    ).copy()
    seen = np.zeros((5, 49), dtype=int)
    for t, sl, x, y in runtime.blocks(data, torch.device("cpu"), 3):
        assert t in ORIGINS and x.shape[1] == 13
        assert int(x.max()) == t and int(y.min()) == t + 1
        seen[sl, t + 1 : t + 13] += 1
    assert not seen[:, :13].any() and np.all(seen[:, 13:] == 1)
    sample = torch.tensor([16, 0, 74, 73], dtype=torch.uint8).view(1, 4, 1, 1)
    point, first = runtime.indicators(sample)
    assert point[0, :, 0].flatten().tolist() == [1, 0, 1, 1]
    assert first[0, :, 0].flatten().tolist() == [1] * 4
    assert first[0, :, 1].flatten().tolist() == [0, 0, 1, 1]


def test_scalar_tuning_agrees_with_extremes_across_cells():
    p = torch.rand((3, 12, 6, 3, 5)).sort(2, descending=True).values
    y = torch.randint(0, 2, p.shape).cummax(1).values.float()
    s = tune.sweep(p, y, (0.0, 1.0), "torch")
    for f, v in zip([1 - (1 - p).cumprod(1), p.cummax(1).values], s, strict=True):
        ref = (f - y).square().double().sum((0, 1, 3, 4))
        torch.testing.assert_close(v, ref, rtol=2e-6, atol=1e-7)
