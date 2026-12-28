"""Recompute paired estimates and time-cluster intervals with only NumPy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent / "records"
ORIGINS = (12, 24, 36)
SEEDS = (4357, 6691, 8821)
PRIMARY = "main-4357"
DRAWS = 9999
RANDOM = 61937
GAPS = (8, 16)


@dataclass(frozen=True)
class Entry:
    name: str
    shard: int
    index: int
    episode: int
    start: datetime


def entries(base, split):
    source = "transfer.csv" if split == "transfer" else "events.csv"
    with (base / source).open(encoding="ascii", newline="") as f:
        selected = []
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            shard, index = int(row["shard"]), int(row["index"])
            tag = row["id"] + (f"-{index:04d}" if shard == 7 else "")
            selected.append(
                Entry(
                    tag, shard, index, int(row["episode"]), datetime.fromisoformat(row["first_utc"])
                )
            )
    if not selected or len(selected) != len({e.name for e in selected}):
        raise ValueError("inventory is empty or ambiguous")
    return selected


def blocks(events, hours=8):
    """Connected time intervals [start, start + hours], extended through last episode mate."""
    if hours < 4 or not events:
        raise ValueError("blocks must cover each four-hour record")
    last = {}
    for e in events:
        if e.episode:
            last[e.episode] = max(last.get(e.episode, e.start), e.start)
    group = -1
    end = None
    labels = np.empty(len(events), dtype=int)
    for i, e in sorted(enumerate(events), key=lambda item: item[1].start):
        if end is None or e.start > end:
            group += 1
        linked_end = last.get(e.episode, e.start) + timedelta(hours=hours)
        end = linked_end if end is None else max(end, linked_end)
        labels[i] = group
    return labels


def load(base, split):
    events = entries(base, split)
    folder = base / split
    summary = json.loads((folder / "summary.json").read_bytes())
    raw = (folder / "cases.csv").read_bytes()
    if (
        summary["split"] != split
        or summary["events"] != len(events)
        or hashlib.sha256(raw).hexdigest() != summary["files"]["cases.csv"]
    ):
        raise ValueError("cases do not match split")
    reader = csv.reader(io.StringIO(raw.decode("ascii")))
    header = next(reader)
    keys = header[5:]
    if (
        header[:5] != ["id", "shard", "index", "origin", "issue_utc"]
        or len(keys) != len(set(keys))
        or set(keys) != set(summary["averages"])
    ):
        raise ValueError("invalid case header")
    values = np.empty((len(events), len(ORIGINS), len(keys)))
    for i, e in enumerate(events):
        for j, origin in enumerate(ORIGINS):
            row = next(reader, None)
            issue = e.start + timedelta(minutes=origin * 5)
            if (
                row is None
                or row[:5] != [e.name, str(e.shard), str(e.index), str(origin), issue.isoformat()]
                or len(row) != len(header)
            ):
                raise ValueError(f"case order or label mismatch at {e.name}")
            values[i, j] = np.asarray(row[5:], dtype=float)
    if next(reader, None) is not None or not np.all((values >= 0) & (values <= 2.000001)):
        raise ValueError("invalid loss rows")
    np.testing.assert_allclose(
        values.mean((0, 1)), [summary["averages"][k] for k in keys], rtol=2e-10
    )
    return events, keys, values


def augment(keys, values):
    """Average losses over the three fits for a seed-paired comparison.

    This is the performance of a uniformly chosen fit. A predictive mixture
    averages probabilities instead, and already has its own score column.
    """
    scores = {name: values[:, i] for i, name in enumerate(keys)}
    for task in ["first", "point", "time"]:
        for kind in ["main", "direct", "instant", "constant"]:
            if (task, kind) == ("point", "constant"):
                continue
            members = [scores[f"{task}/{kind}-{s}"] for s in SEEDS]
            scores[f"{task}/mean-{kind}"] = np.mean(members, axis=0)
    return scores


def pairs(scores):
    for key in scores:
        task, method = key.split("/")
        if method == PRIMARY or method.startswith("mean-"):
            continue
        yield task, PRIMARY, method
    for task in ("point", "first", "time"):
        for other in ("direct", "instant", "constant", "calibrated", "mixture"):
            if task == "point" and other == "constant":
                continue
            reference = "mean-" + other if other in ("direct", "instant", "constant") else other
            yield task, "mean-main", reference
        for seed in SEEDS[1:]:
            for control in ("direct", "instant", "constant"):
                if task == "point" and control == "constant":
                    continue
                yield task, f"main-{seed}", f"{control}-{seed}"


def resample(labels, draws=DRAWS, seed=RANDOM):
    """Each row is a draw of blocks. Every event receives its block's multiplicity."""
    if len(labels) == 0 or draws < 1 or np.min(labels) < 0:
        raise ValueError("empty bootstrap")
    k = int(np.max(labels)) + 1
    size = np.bincount(labels, minlength=k)
    if k < 2 or np.any(size == 0):
        raise ValueError("at least two consecutive blocks required")
    generator = np.random.Generator(np.random.PCG64(seed))
    ids = generator.integers(k, size=(draws, k))
    counts = np.bincount(
        (ids + np.arange(draws)[:, None] * k).ravel(), minlength=draws * k
    ).reshape(draws, k)
    return counts / (counts @ size)[:, None]


def quantiles(x):
    return np.quantile(x, [0.025, 0.975], method="linear").tolist()


def estimate(events, keys, values, gap):
    labels = blocks(events, gap)
    scores = augment(keys, values.mean(axis=1))
    names = list(scores)
    data = np.stack([scores[key] for key in names], axis=1)
    size = np.bincount(labels)
    totals = np.zeros((len(size), len(names)))
    np.add.at(totals, labels, data)
    samples = resample(labels) @ totals
    center = data.mean(axis=0)
    rows = []
    for task, candidate, reference in pairs(scores):
        a, b = (names.index(f"{task}/{u}") for u in (candidate, reference))
        if center[b] <= 0 or (samples[:, b] <= 0).any():
            raise ValueError("zero reference score")
        skill = 100 * (1 - center[a] / center[b])
        loss = 100 * (1 - samples[:, a] / samples[:, b])
        change = samples[:, b] - samples[:, a]
        rows.append(
            [
                gap,
                len(size),
                int(size.max()),
                task,
                candidate,
                reference,
                center[a],
                center[b],
                center[b] - center[a],
                *quantiles(change),
                skill,
                *quantiles(loss),
                int((data[:, a] < data[:, b]).sum()),
                int((data[:, a] == data[:, b]).sum()),
                int((data[:, a] > data[:, b]).sum()),
            ]
        )
    return rows


def compare(base, split):
    events, keys, values = load(base, split)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "gap_hours",
            "blocks",
            "largest",
            "task",
            "candidate",
            "reference",
            "loss",
            "reference_loss",
            "improvement",
            "low",
            "high",
            "skill_pct",
            "skill_low",
            "skill_high",
            "wins",
            "ties",
            "losses",
        ]
    )
    for gap in GAPS:
        for row in estimate(events, keys, values, gap):
            w.writerow([f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for v in row])
    return f.getvalue().encode("ascii")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("validation", "test", "transfer"))
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument(
        "--save",
        action="store_true",
        help="write into the selected split folder, refusing to overwrite",
    )
    a = p.parse_args()
    content = compare(a.base, a.split)
    target = a.base / a.split / "comparison.csv"
    if a.save:
        with target.open("xb") as f:
            f.write(content)
    else:
        original = target.read_bytes()
        if original != content:
            raise ValueError("recomputed table differs from the published table")
        print("matched", target.name, hashlib.sha256(content).hexdigest())
    for row in csv.DictReader(io.StringIO(content.decode("ascii"))):
        if row["gap_hours"] == "8" and row["task"] == "first" and row["candidate"] == PRIMARY:
            print(row["reference"], row["skill_pct"], row["skill_low"], row["skill_high"])


if __name__ == "__main__":
    main()
