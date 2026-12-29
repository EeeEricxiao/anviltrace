"""Independent CPU checks exercise data axes and alternate reductions."""

import numpy as np
import pytest
import torch

from anviltrace import conditioning, peak
from anviltrace.formats import pool
from study.peak import evaluate, replay, scores


def test_pool_and_covariates_for_independent_replay():
    rng = np.random.default_rng(340)
    x = rng.integers(0, 255, size=(49, 384, 384), dtype=np.uint8)
    x[:2] = 0
    x[0, 0, 0] = 8
    x[1, 1, 1] = 7
    pooled = replay.alternate_pool(x)
    assert pooled[0, 1, 0, 0] == 1 and pooled[1, 1, 0, 0] == 0
    np.testing.assert_array_equal(pooled, pool(x))
    for t in scores.ORIGINS:
        history = pooled[t - 12 : t + 1]
        design = conditioning.context(torch.from_numpy(history[None]))
        np.testing.assert_allclose(
            replay.features(history), design[0].numpy(), rtol=1e-14, atol=1e-14
        )
    x[0, 0, 0] = 255
    with pytest.raises(ValueError):
        replay.alternate_pool(x)


def test_numpy_loss_matches_tensor_program():
    rng = np.random.default_rng(123)
    p = np.sort(rng.random((1, 12, 6, 2, 3)), axis=2)[:, :, ::-1].copy()
    r = rng.random((1, 11, 2, 3))
    w = rng.random((1, 7, 2, 3))
    out = peak.reweight(*map(torch.from_numpy, (p, r, w)))
    truth = rng.random(p.shape) < p
    reference = replay.measurements(out, truth[0])
    actual, _, _ = evaluate.summarize_issue(
        out,
        torch.zeros(1, 2, 3, dtype=torch.bool),
        torch.tensor(truth, dtype=torch.float32),
        torch.tensor(np.maximum.accumulate(truth, axis=1), dtype=torch.float32),
    )
    row = dict(zip(scores.FIELDS, actual[0].tolist(), strict=True))
    assert row.pop("limited") == 0
    assert row == pytest.approx(reference, rel=1e-13, abs=1e-14)


def test_replay_reports_support_changes_and_enforces_labels():
    goal = np.zeros((3, len(scores.NAMES)))
    replayed = goal.copy()
    replayed[1, 0] = 1
    replayed[:, scores.NAMES.index("raw/point")] += 1e-7
    summary = replay.check(replayed, goal)
    assert summary["compared"] == 135 and summary["matched_counts"] == 27
    assert summary["cpu_unsupported"] == [0, 1, 0]
    assert summary["max_error"] == pytest.approx(1e-7)
    replayed[0, 1] += 1
    with pytest.raises(AssertionError):
        replay.check(replayed, goal)
    replayed[0, 1] = 0
    replayed[:, -1] = 0.001
    with pytest.raises(ValueError):
        replay.check(replayed, goal)


def test_alternate_native_replay_checks_bytes_and_both_receipts(tmp_path):
    from anviltrace import source
    from study.peak import cohort, obtain, repool

    clip = next(c for c in cohort.inventory() if c.split == "sep")
    # Asymmetric markers expose time, channel and spatial transpositions.
    grid = np.zeros((49, 384, 384), dtype=np.uint8)
    grid[3, 7, 38] = 181
    grid[-1, 256, 346] = 219
    raw = grid.transpose(1, 2, 0).tobytes()
    pooled = pool(grid).tobytes()
    native = tmp_path / "native archive"
    source.encode(source.record(native, obtain.SHARDS[clip.archive - 1], clip.index), raw)
    file = tmp_path / "pooled" / (clip.tag + ".bin")
    source.write(file, pooled)
    a, b = cohort.digest(raw), cohort.digest(pooled)
    assert repool.check_clip(tmp_path, native, clip, (a, b)) == (len(raw), len(pooled))
    with pytest.raises(ValueError, match="native receipt"):
        repool.check_clip(tmp_path, native, clip, (b, b))
    with pytest.raises(ValueError, match="alternate aggregation"):
        repool.check_clip(tmp_path, native, clip, (a, a))
    file.write_bytes(pooled[:-1] + b"x")
    with pytest.raises(ValueError, match="pooled cache"):
        repool.check_clip(tmp_path, native, clip, (a, b))
