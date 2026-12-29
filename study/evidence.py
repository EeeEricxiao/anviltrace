"""Audit the published study with Python and NumPy alone.

Checks internal consistency, not the origin of the observations. Full forecast
reproduction requires the data and the fitted models (see study/README.md).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta
from itertools import combinations, product
from pathlib import Path

import numpy as np

from . import compare, freeze

SPLITS = {"validation": 635, "test": 1050, "transfer": 1466}
BLOCKS = {
    "validation": ((103, 134), (51, 212)),
    "test": ((159, 115), (96, 222)),
    "transfer": ((66, 88), (19, 262)),
}
SEEDS = (4357, 6691, 8821)
PRIMARY = "main-4357"
CUTS = (16, 74, 133, 160, 181, 219)
LEADS = tuple(range(5, 61, 5))
PROBES = (5, 30, 60)
EDGES = np.array(
    [
        0,
        0.001,
        0.002,
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.95,
        0.98,
        0.99,
        0.995,
        0.998,
        0.999,
        1,
    ],
    dtype=np.float32,
)
RUNS = {f"{m}-{s}" for s in SEEDS for m in ("main", "direct", "instant")}
POINT = RUNS | {"mixture", "calibrated", "persistence", "advection", "climate"}
DERIVED = {"independent", "shared"} | {f"constant-{s}" for s in SEEDS}
FIRST = POINT | DERIVED
DESIGN = {"first": FIRST, "point": POINT, "time": FIRST}
CALIBRATED = {PRIMARY, "calibrated", "mixture", "constant-4357", "independent", "shared"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="ascii", newline="") as stream:
        table = csv.DictReader(stream, strict=True)
        if not table.fieldnames or len(set(table.fieldnames)) != len(table.fieldnames):
            raise ValueError(f"{path.name} has an invalid header")
        for row in table:
            if None in row or None in row.values():
                raise ValueError(f"ragged {path.name}")
            yield row


def inventory(base):
    included = {"train": 1841, **SPLITS}
    episodes = {}
    end = None
    for name, target in [
        ("events", dict(train=1841, validation=635, test=1050, missing=374, cadence=10)),
        ("transfer", dict(transfer=1466, outside=736, missing=37)),
    ]:
        items = list(rows(base / (name + ".csv")))
        require(Counter(r["split"] for r in items) == target, f"inventory counts, {name}")
        keys = {(r["shard"], r["index"]) for r in items}
        require(len(keys) == len(items), "repeated HDF5 key")
        for split in target.keys() & included.keys():
            selected = [r for r in items if r["split"] == split]
            starts = [datetime.fromisoformat(r["first_utc"]) for r in selected]
            stops = [datetime.fromisoformat(r["last_utc"]) for r in selected]
            require(
                all(b - a == timedelta(hours=4) for a, b in zip(starts, stops, strict=True)),
                "incomplete sequence",
            )
            episodes[split] = {int(r["episode"]) for r in selected if int(r["episode"])}
            if split == "transfer":
                require(
                    len(starts) == 1466
                    and len(set(starts)) == 184
                    and len({r["id"] for r in selected}) == 1455,
                    "transfer de-duplication",
                )
    for split, n in included.items():
        events = compare.entries(base, split)
        require(len(events) == n, f"missing {split} entries")
        if end is not None:
            require(min(e.start for e in events) > end, "overlapping time ranges")
        end = max(e.start for e in events) + timedelta(hours=4)
    require([len(episodes[s]) for s in included] == [1709, 588, 978, 0], "episode counts")
    for a, b in combinations(episodes.values(), 2):
        require(not (a & b), "episode crosses splits")


def training(base):
    meta = read(base / "fit.json")
    curves = (base / "curves.csv").read_bytes().splitlines(keepends=True)
    require(len(curves) == 226 and curves[0].startswith(b"name,"), "training log length")
    header = curves[0][5:]
    schedules = {}
    for run in sorted(RUNS):
        trace = meta["trace"][run]
        kind, seed = run.split("-")
        config = {
            "batch": 16,
            "steps": 12000,
            "ema": 0.01,
            "lr": 0.002,
            "transport": kind != "direct",
            "seed": int(seed),
            "joint": float(kind != "instant"),
        }
        require(
            trace["config"] == config and trace["result"]["weights"] == meta["weights"][run],
            f"training recipe or weight mismatch for {run}",
        )
        schedule = trace["schedule_sha256"], trace["rates_sha256"]
        require(schedules.setdefault(seed, schedule) == schedule, "unpaired schedules")
        lines = [
            line.partition(b",")[2] for line in curves[1:] if line.startswith(run.encode() + b",")
        ]
        require(
            [int(r.partition(b",")[0]) for r in lines] == [10, *range(500, 12001, 500)],
            f"monitor steps, {run}",
        )
        raw = header + b"".join(lines)
        require(hashlib.sha256(raw).hexdigest() == trace["curve_sha256"], f"training curve, {run}")
    tune = read(base / "tuning.json")
    grid = [i / 50 for i in range(51)]
    families = {name for name in RUNS if not name.startswith("direct-")}
    require(
        tune["validation_sha256"] == meta["validation_sha256"]
        and tune["grid"] == grid
        and set(tune["models"]) == set(meta["retention"]) == families,
        "retention design",
    )
    averages = read(base / "validation" / "summary.json")["averages"]
    for run, record in tune["models"].items():
        scores = np.asarray(record["by_level"])
        require(scores.shape == (51, 6) and ((scores >= 0) & (scores <= 1)).all(), "grid scores")
        means = scores.mean(1)
        np.testing.assert_allclose(means, record["mean"], rtol=1e-13)
        i = int(means.argmin())
        require(
            record["sha256"] == meta["weights"][run]
            and grid[i] == record["rate"] == meta["retention"][run],
            "wrong retention optimum",
        )
        key = "first/" + run.replace("main-", "constant-")
        np.testing.assert_allclose(means[i], averages[key], rtol=2e-10)
    return meta


def outcomes(keys, values):
    require(
        set(keys) == {f"{task}/{m}" for task, methods in DESIGN.items() for m in methods},
        "method set differs",
    )
    loss = dict(zip(keys, values.transpose(2, 0, 1), strict=True))
    for task in DESIGN:
        main = np.mean([loss[f"{task}/main-{s}"] for s in SEEDS], axis=0)
        require(
            np.all(loss[task + "/mixture"] <= main + 2e-7), f"mixture violates convexity, {task}"
        )
    # Time-category errors are differences of cumulative errors with zeros
    # appended on both ends. The extreme eigenvalues of D.T @ D give bounds
    # for every issue, including the factor of 12 from lead averaging.
    n = len(LEADS)
    delta = 2 * np.cos(np.pi / (n + 1))
    for name in FIRST:
        cdf = loss["first/" + name]
        pmf = loss["time/" + name]
        require(
            np.all((pmf >= n * (2 - delta) * cdf - 1e-7) & (pmf <= n * (2 + delta) * cdf + 1e-7)),
            f"inconsistent time and cumulative scores, {name}",
        )
    for key in keys:
        if not key.startswith("time/"):
            require(np.max(loss[key]) <= 1 + 2e-6, "invalid binary score")


def surfaces(path, summary):
    n = summary["events"] * 3 * 96**2
    table = {}
    for row in rows(path):
        key = row["task"], row["method"], int(row["lead"]), int(row["level"])
        require(key not in table and int(row["n"]) == n, f"duplicate or wrong exposure, {key}")
        h, b, new = (int(row[k]) for k in ("hits", "below_n", "below_hits"))
        error, below = float(row["loss_sum"]), float(row["below_loss_sum"])
        require(
            0 <= new <= b <= n
            and 0 <= h - new <= n - b
            and 0 <= below <= b + 1e-5
            and -1e-5 <= error - below <= n - b + 1e-5,
            f"invalid cell counts or squared errors, {key}",
        )
        table[key] = h, b, new, error, below

    expected = {
        (task, m, t, k)
        for task, methods in (("point", POINT), ("first", FIRST))
        for m, t, k in product(methods, LEADS, CUTS)
    }
    require(set(table) == expected, "incomplete score surface")
    for task, methods in (("point", POINT), ("first", FIRST)):
        for method in methods:
            errors = []
            for t, k in product(LEADS, CUTS):
                current = table[task, method, t, k]
                require(current[:3] == table[task, PRIMARY, t, k][:3], "different truth by method")
                h, b, new, error, below = current
                errors.append(error)
                if method == "persistence":
                    # False positives among active cells plus false negatives among inactive.
                    require(below == new and error == n - b - h + 2 * new, "persistence identity")
                if task == "first" and t == 5:
                    source = method
                    if method in DERIVED:
                        source = method.replace("constant-", "main-") if "-" in method else PRIMARY
                    np.testing.assert_allclose(
                        current, table["point", source, t, k], rtol=2e-7, atol=1e-7
                    )
            np.testing.assert_allclose(
                np.mean(errors) / n, summary["averages"][task + "/" + method], rtol=2e-10
            )

    for k in CUTS:
        before = np.zeros(3, dtype=np.int64)
        base = table["point", PRIMARY, 5, k][1]
        for t in LEADS:
            counts = {}
            for task in ("point", "first"):
                h, b, new = table[task, PRIMARY, t, k][:3]
                require(base == b, "initial condition changed with lead")
                counts[task] = np.array([h, new, h - new])
            p, a = counts["point"], counts["first"]
            require(
                np.all((before <= a) & (p <= a) & (a <= before + p)), "impossible first-hit counts"
            )
            before = a

    for t, task in product(LEADS, ("point", "first")):
        hits, below = np.array([table[task, PRIMARY, t, k][:2] for k in CUTS]).T
        require(np.all(np.diff(hits) <= 0) and np.all(np.diff(below) >= 0), "threshold order")
    return table


def brier_bounds(n, hits, total, lo, hi):
    """Bounds on a bin's total squared error given only the published moments.

    Assign as much mass as possible to hits and average separately within
    each outcome for the lower bound. Use the chord of x² and the least
    possible mass on hits for the upper bound.
    """
    misses = n - hits
    maximum = min(hits * hi, total - misses * lo)
    minimum = max(hits * lo, total - misses * hi)
    low = (hits - maximum) ** 2 / hits if hits else 0
    if misses:
        low += (total - maximum) ** 2 / misses
    high = (lo + hi) * total - lo * hi * n + hits - 2 * minimum
    return low, high


def reliability(path, table, n):
    bins = {}
    for row in rows(path):
        key = row["task"], row["method"], int(row["lead"]), int(row["level"])
        slot = int(row["bin"])
        require(0 <= slot < len(EDGES) - 1 and (key, slot) not in bins, "invalid bin index")
        lo, hi = map(float, EDGES[slot : slot + 2])
        require(np.float32(row["lower"]) == lo and np.float32(row["upper"]) == hi, "bin edge")
        size, hits, total = int(row["n"]), int(row["hits"]), float(row["forecast_sum"])
        require(
            0 <= hits <= size and size * (lo - 1e-6) <= total <= size * (hi + 1e-6), "bin moments"
        )
        # Account for arithmetic at a boundary and the 12-digit CSV sums.
        bins[key, slot] = size, hits, *brier_bounds(size, hits, total, lo - 1e-6, hi + 1e-6)
    keys = {key for key in table if key[1] in CALIBRATED and key[2] in PROBES}
    require(set(bins) == set(product(keys, range(len(EDGES) - 1))), "incomplete reliability table")
    for key in keys:
        size, hits, lo, hi = np.sum([bins[key, j] for j in range(len(EDGES) - 1)], axis=0)
        observed, _, _, error, _ = table[key]
        require((size, hits) == (n, observed), f"reliability row totals, {key}")
        require(lo - 3e-7 * n <= error <= hi + 3e-7 * n, f"impossible binned Brier loss, {key}")


def boundaries(events, hours):
    """Cut only between sufficiently distant starts with no episode straddling the cut."""
    order = sorted(range(len(events)), key=lambda i: events[i].start)
    last = {events[i].episode: j for j, i in enumerate(order) if events[i].episode}
    labels = np.zeros(len(events), dtype=int)
    pending = -1
    block = 0
    for j, i in enumerate(order):
        if (
            j > pending
            and j
            and events[i].start - events[order[j - 1]].start > timedelta(hours=hours)
        ):
            block += 1
        labels[i] = block
        pending = max(pending, last.get(events[i].episode, -1))
    return labels


def contrasts():
    for task, methods in DESIGN.items():
        for other in sorted(methods - {PRIMARY}):
            yield task, PRIMARY, other
        controls = ["direct", "instant"]
        if task != "point":
            controls.append("constant")
        for other in controls:
            for seed in SEEDS[1:]:
                yield task, f"main-{seed}", f"{other}-{seed}"
            yield task, "mean-main", "mean-" + other
        yield task, "mean-main", "calibrated"
        yield task, "mean-main", "mixture"


def draw_means(labels, scores, draws=9999):
    # Rebuild the bootstrap from integer block counts instead of applying
    # normalized weights. The denominator changes with every draw.
    n = int(labels.max()) + 1
    rng = np.random.Generator(np.random.PCG64(61937))
    picks = rng.integers(n, size=(draws, n))
    weights = np.zeros((draws, n))
    np.add.at(weights, (np.arange(draws)[:, None], picks), 1)
    totals = np.stack([scores[labels == i].sum(axis=0) for i in range(n)])
    return (weights @ totals) / (weights @ np.bincount(labels))[:, None]


def intervals(path, split, events, keys, values):
    table = {}
    for row in rows(path):
        key = int(row["gap_hours"]), row["task"], row["candidate"], row["reference"]
        require(key not in table, "repeated interval")
        table[key] = row
    require(
        set(table) == {(h, *pair) for h, pair in product([8, 16], contrasts())}, "contrast design"
    )
    eventscores = dict(zip(keys, values.mean(axis=1).T, strict=True))
    for task, family in product(DESIGN, ("main", "direct", "instant", "constant")):
        if task == "point" and family == "constant":
            continue
        series = [eventscores[f"{task}/{family}-{s}"] for s in SEEDS]
        eventscores[f"{task}/mean-{family}"] = np.mean(series, axis=0)
    names = list(eventscores)
    scores = np.stack(list(eventscores.values()), axis=1)
    columns = (
        "loss",
        "reference_loss",
        "improvement",
        "low",
        "high",
        "skill_pct",
        "skill_low",
        "skill_high",
    )
    for h, expected in zip((8, 16), BLOCKS[split], strict=True):
        labels = boundaries(events, h)
        counts = np.bincount(labels)
        require((len(counts), int(counts.max())) == expected, "unexpected block sizes")
        draws = draw_means(labels, scores)
        estimates, reported = [], []
        for task, a, b in contrasts():
            row = table[h, task, a, b]
            require((int(row["blocks"]), int(row["largest"])) == expected, "wrong table blocks")
            i, j = names.index(task + "/" + a), names.index(task + "/" + b)
            x, y = scores[:, i], scores[:, j]
            u, v = draws[:, i], draws[:, j]
            require(np.all(v > 0), "zero baseline error")
            counts = [int(row[k]) for k in ("wins", "ties", "losses")]
            require(counts == [(x < y).sum(), (x == y).sum(), (x > y).sum()], "event win totals")
            estimates.append(
                [
                    x.mean(),
                    y.mean(),
                    (y - x).mean(),
                    *np.percentile(v - u, [2.5, 97.5]),
                    100 * (y - x).mean() / y.mean(),
                    *np.percentile(100 * (v - u) / v, [2.5, 97.5]),
                ]
            )
            reported.append([float(row[k]) for k in columns])
        # Last place in a ten-significant-digit CSV plus summation order.
        np.testing.assert_allclose(reported, estimates, rtol=5.1e-10, atol=2e-12)


def panel(base, split):
    folder = base / split
    summary = read(folder / "summary.json")
    index = base / ("transfer.csv" if split == "transfer" else "events.csv")
    require(
        summary["events"] == SPLITS[split]
        and summary["origins"] == [12, 24, 36]
        and summary["fit_sha256"] == freeze.digest(base / "fit.json")
        and summary["inventory_sha256"] == freeze.digest(index),
        "data or fit mismatch",
    )
    require(
        summary["files"]
        == {
            name: freeze.digest(folder / name)
            for name in ("cases.csv", "surfaces.csv", "reliability.csv")
        },
        "score checksum mismatch",
    )
    events, keys, values = compare.load(base, split)
    outcomes(keys, values)
    table = surfaces(folder / "surfaces.csv", summary)
    reliability(folder / "reliability.csv", table, len(events) * 3 * 96**2)
    intervals(folder / "comparison.csv", split, events, keys, values)
    return len(events), len(keys), len(table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, help="also verify the bytes of all nine weights")
    p.add_argument("--split", choices=SPLITS, help="limit scoring checks to one panel")
    a = p.parse_args()
    print("Freeze", freeze.check(models=a.models))
    inventory(freeze.RECORDS)
    training(freeze.RECORDS)
    for name in [a.split] if a.split else SPLITS:
        n, k, fields = panel(freeze.RECORDS, name)
        print(
            f"{name}: {n} events, {3 * n} issues, {k} scores per issue, "
            f"{fields} surface rows, {2 * len(list(contrasts()))} paired intervals verified"
        )


if __name__ == "__main__":
    main()
