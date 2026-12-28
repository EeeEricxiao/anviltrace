import numpy as np
import pytest

from anviltrace.formats import SIDE, STEPS
from study import flow


def test_stationary_does_not_move_and_unknown_edges_are_separate():
    last = np.zeros((SIDE, SIDE), np.uint8)
    last[11, 7] = 181
    speed = np.zeros((SIDE, SIDE, 2), np.float32)
    x, _, valid = flow.advect(last, speed)
    assert valid.all() and np.all(x == last)
    speed[:, :, 0] = -1
    x, avg, v = flow.advect(last, speed)
    for t in range(STEPS):
        assert x[t, 11, 8 + t] == 181
        assert not v[t, :, : t + 1].any() and v[t, :, t + 1 :].all()
    point, path = flow.keys(x, avg, v, last)
    assert point.shape == path.shape == x.shape
    assert np.all(point[0, :, 0] // flow.LEVELS // flow.GROUPS == flow.GROUPS - 1)
    assert x[-1].sum() == 181
    assert np.maximum.accumulate(x)[-1].sum() == 181 * STEPS


def test_frequencies_shrink_to_valid_coherent_curves():
    r = np.random.default_rng(19)
    zero = np.zeros((STEPS, SIDE, SIDE), np.uint8)
    flags = np.ones_like(zero, dtype=bool)
    tables = np.zeros(flow.SHAPE, np.int64)
    pairs = flow.keys(zero, zero, flags, zero[0])
    targets = r.integers(0, 255, zero.shape, dtype=np.uint8)
    flow.update(tables, pairs, targets)
    assert np.all(tables.sum(axis=(2, 3, 4, 5)) == SIDE * SIDE)
    observed = flow.hard(targets).sum(axis=(2, 3))
    cats = tables[0].sum(axis=(1, 2, 3))
    actual = cats[:, 1:][:, ::-1].cumsum(axis=1)[:, ::-1]
    np.testing.assert_array_equal(observed, actual)
    payload = flow.pack(tables)
    recovered = flow.unpack(payload)
    np.testing.assert_array_equal(tables, recovered)
    pred, climate = flow.probabilities(recovered)
    # A nonzero prior can round to one in the float32 tail of long maxima.
    assert np.all((pred > 0) & (pred <= 1))
    assert np.all((climate > 0) & (climate < 1))
    np.testing.assert_array_equal(pred[0, flow.OFFSET - 1], climate[0, 0, :, 0, 0])
    assert np.all(np.diff(pred, axis=2) <= 0)
    assert np.all(np.diff(climate[1], axis=0) >= 0)
    with pytest.raises(ValueError):
        flow.unpack(payload[:-1])
    with pytest.raises(ValueError):
        flow.pack(-tables)


def test_rearrangement_bounds_and_nesting():
    rng = np.random.default_rng(902)
    p = np.sort(rng.random((2, STEPS, 6, 3, 5)), axis=2)[:, :, ::-1].copy()
    x, y = p
    f = flow.rearrange(x, y)
    assert np.all(np.diff(f, axis=0) >= 0)
    assert np.all(np.diff(f, axis=1) <= 0)
    assert np.all(f >= x)
    assert np.all(np.diff(f, axis=0, prepend=0.0) <= x + 1e-12)
    assert np.array_equal(f[0], x[0])


def test_actual_dis_is_repeatable_for_a_moving_patch():
    flow.single_thread()
    h = np.zeros((13, 2, SIDE, SIDE), np.uint8)
    for i in range(13):
        h[i, :, 14:39, 24 + i : 35 + i] = np.arange(11, dtype=np.uint8) * 19
    controls = flow.Control(np.zeros(flow.SHAPE, np.int64))
    velocity = flow.velocities(h, controls.policy)
    assert np.median(velocity[18:34, 38:45, 0]) < -0.5
    assert np.linalg.norm(velocity, axis=-1).max() <= controls.policy.speed + 1e-5
    for a, b in zip(controls(h), controls(h), strict=True):
        np.testing.assert_array_equal(a, b)
