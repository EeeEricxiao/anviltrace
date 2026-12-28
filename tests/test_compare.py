from datetime import datetime, timedelta

import numpy as np
import pytest

from study import compare as c
from study import evaluate, plan


def entry(i, hour, episode=0):
    t = datetime(2019, 1, 1) + timedelta(hours=hour)
    return c.Entry(f"s{i}", 1, i, episode, t)


def test_block_linkage_extends_an_episode_in_unsorted_inventory():
    rows = [entry(0, 25, 7), entry(1, 0, 7), entry(2, 13), entry(3, 33), entry(4, 41.01)]
    assert c.blocks(rows).tolist() == [0, 0, 0, 0, 1]
    assert c.blocks(rows, 16).tolist() == [0] * 5
    with pytest.raises(ValueError):
        c.blocks(rows, 3)


@pytest.mark.parametrize(
    "split,expected",
    [
        ("validation", [(103, 134), (51, 212)]),
        ("test", [(159, 115), (96, 222)]),
        ("transfer", [(66, 88), (19, 262)]),
    ],
)
def test_catalog_block_counts_and_separation(split, expected):
    rows = c.entries(c.BASE, split)
    for gap, (count, big) in zip(c.GAPS, expected, strict=True):
        labels = c.blocks(rows, gap)
        size = np.bincount(labels)
        assert (len(size), size.max()) == (count, big)
        mapping = {}
        for e, g in zip(rows, labels, strict=True):
            if e.episode:
                assert mapping.setdefault(e.episode, g) == g
        t = sorted((e.start, g) for e, g in zip(rows, labels, strict=True))
        for (a, x), (b, y) in zip(t[:-1], t[1:], strict=True):
            assert x == y or (b - a) > timedelta(hours=gap)


def test_paired_bootstrap_weights_events_including_replicated_blocks():
    labels = np.array([0, 1, 1, 1, 1, 1, 1, 1])
    n = 43
    w = c.resample(labels, n)
    np.testing.assert_allclose(w[:, labels].sum(axis=1), np.ones(n))
    rng = np.random.Generator(np.random.PCG64(c.RANDOM))
    ids = rng.integers(2, size=(n, 2))
    scores = np.arange(len(labels))
    means = w @ np.bincount(labels, scores)
    explicit = [np.concatenate([scores[labels == b] for b in row]).mean() for row in ids]
    np.testing.assert_allclose(means, explicit)
    with pytest.raises(ValueError):
        c.resample(np.zeros(5, dtype=int))


def test_constant_skill_has_degenerate_interval_for_every_method():
    assert c.SEEDS == plan.SEEDS and c.PRIMARY == plan.PRIMARY
    names = [f"{t}/{method}" for t, methods in evaluate.TASKS.items() for method in methods]
    rng = np.random.default_rng(7654)
    values = rng.random((5, 3, 1)) * np.array(
        [0.75 if name.endswith(c.PRIMARY) else 1 for name in names]
    )
    rows = c.estimate([entry(i, i * 36) for i in range(5)], names, values, 8)
    primary = [r for r in rows if r[4] == c.PRIMARY]
    assert len(primary) == len(names) - 3
    assert len(rows) == len({tuple(row[3:6]) for row in rows})
    for r in primary:
        np.testing.assert_allclose(r[11:14], [25, 25, 25])
        assert r[14:] == [5, 0, 0]
