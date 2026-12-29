"""Reproduce supplementary count and run checks without PyTorch or raw data."""

from __future__ import annotations

import argparse
import csv
import io
from itertools import product

import numpy as np

from . import compare, evidence, freeze
from .evidence import CUTS, read, require, rows

LENGTHS = (2, 3, 6)
METHODS = ("main-4357", "constant-4357", "independent", "shared")
TASKS = ("count-rps", "count-brier", *(f"run-{j}" for j in LENGTHS))
QUERIES = (*(("count", j) for j in range(1, 13)), *(("run", j) for j in LENGTHS))
COLUMNS = (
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
)


def issues(base, split, folder):
    meta = read(folder / "summary.json")
    fit = read(base / "fit.json")
    sources = read(base / split / "summary.json")
    require(
        meta["split"] == split
        and meta["events"] == sources["events"] == evidence.SPLITS[split]
        and meta["freeze"] == freeze.digest(base / "freeze.json")
        and meta["primary_summary"] == freeze.digest(base / split / "summary.json")
        and meta["weights"] == fit["weights"][METHODS[0]]
        and meta["retention"] == fit["retention"][METHODS[0]],
        "duration inputs",
    )
    require(
        meta["files"] == {k: freeze.digest(folder / k) for k in ("issues.csv", "thresholds.csv")},
        "duration file checksum",
    )
    keys = [f"{task}/{m}" for m, task in product(METHODS, TASKS)]
    data = []
    prefix = ["id", "shard", "index", "origin", "issue_utc"]
    for a, b in zip(rows(base / split / "cases.csv"), rows(folder / "issues.csv"), strict=True):
        require(list(b) == prefix + keys and all(a[k] == b[k] for k in prefix), "issue mismatch")
        data.append([float(b[k]) for k in keys])
    x = np.array(data).reshape(meta["events"], 3, len(METHODS), len(TASKS))
    require(np.all((x >= 0) & (x <= 2.000001)), "invalid duration scores")
    require(set(meta["averages"]) == set(keys), "incomplete duration metrics")
    np.testing.assert_allclose(
        x.mean((0, 1)).ravel(), [meta["averages"][k] for k in keys], rtol=2e-10
    )
    return x.mean(axis=1)


def surfaces(base, split, folder, averages):
    cells = evidence.SPLITS[split] * 3 * 96**2
    dims = (len(METHODS), len(QUERIES), len(CUTS))
    raw = np.full((*dims, 3), np.nan)
    for r in rows(folder / "thresholds.csv"):
        m = METHODS.index(r["method"])
        a = QUERIES.index((r["kind"], int(r["cutoff"])))
        k = CUTS.index(int(r["level"]))
        require(np.isnan(raw[m, a, k]).all() and int(r["n"]) == cells, "duplicate or wrong counts")
        raw[m, a, k] = int(r["hits"]), float(r["probability_sum"]), float(r["loss_sum"])
    require(np.all((raw >= 0) & (raw <= cells * (1 + 2e-6))), "invalid or missing duration surface")
    require((raw[:, :, :, 0] == raw[0, :, :, 0]).all(), "different observed counts")
    cut = np.array(LENGTHS) - 1
    for z in [raw[..., 0], raw[..., 1]]:
        require(
            np.all(np.diff(z[:, :12], axis=1) <= 0.01)
            and np.all(np.diff(z[:, 12:], axis=1) <= 0.01)
            and np.all(np.diff(z, axis=2) <= 0.01)
            and np.all(z[:, 12:] <= z[:, cut] + 0.01),
            "count or streak inclusion",
        )
    # All retention policies share the same expected count per threshold.
    expected = raw[:, :12, :, 1].sum(axis=1)
    np.testing.assert_allclose(
        expected, np.broadcast_to(expected[0], expected.shape), rtol=4e-6, atol=1e-4
    )
    loss = raw[..., 2] / cells
    np.testing.assert_allclose(loss[:, :12].mean((1, 2)), averages[:, 0], rtol=2e-10)
    np.testing.assert_allclose(loss[:, 12:].mean(2), averages[:, 2:], rtol=2e-10)
    checks = set()
    for r in rows(base / split / "surfaces.csv"):
        if r["task"] != "first" or r["method"] not in METHODS or int(r["lead"]) != 60:
            continue
        m, k = METHODS.index(r["method"]), CUTS.index(int(r["level"]))
        require((m, k) not in checks and int(r["hits"]) == raw[m, 0, k, 0], "first-hit label")
        checks.add((m, k))
        np.testing.assert_allclose(
            float(r["loss_sum"]) / cells, loss[m, 0, k], rtol=1e-6, atol=1e-9
        )
    require(len(checks) == len(METHODS) * len(CUTS), "missing first-hit cross-check")


def contrasts(events, values, hours):
    labels = evidence.boundaries(events, hours)
    blocks = np.bincount(labels)
    draws = evidence.draw_means(labels, values.reshape(len(values), -1)).reshape(
        -1, *values.shape[1:]
    )
    for k, task in enumerate(TASKS):
        for j, method in enumerate(METHODS[1:], 1):
            x, y = values[:, 0, k], values[:, j, k]
            a, b = draws[:, 0, k], draws[:, j, k]
            require(b.min() > 0, "undefined skill")
            yield (
                hours,
                len(blocks),
                int(blocks.max()),
                task,
                METHODS[0],
                method,
                x.mean(),
                y.mean(),
                (y - x).mean(),
                *compare.quantiles(b - a),
                100 * (y - x).mean() / y.mean(),
                *compare.quantiles(100 * (b - a) / b),
                int((x < y).sum()),
                int((x == y).sum()),
                int((x > y).sum()),
            )


def tables(base, split, folder):
    values = issues(base, split, folder)
    surfaces(base, split, folder, values.mean(axis=0))
    events = compare.entries(base, split)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    for h in (8, 16):
        for r in contrasts(events, values, h):
            writer.writerow([f"{x:.10g}" if isinstance(x, (float, np.floating)) else x for x in r])
    return stream.getvalue().encode("ascii")


def audit(base, split):
    folder = base / split / "duration"
    calc = csv.reader(io.StringIO(tables(base, split, folder).decode("ascii")))
    with (folder / "comparison.csv").open(encoding="ascii", newline="") as f:
        data = csv.reader(f)
        require(next(calc) == next(data), "duration interval schema")
        for a, b in zip(calc, data, strict=True):
            require(a[:6] == b[:6] and a[14:] == b[14:], "duration interval groups")
            np.testing.assert_allclose(
                np.asarray(a[6:14], float), np.asarray(b[6:14], float), rtol=1e-9, atol=1e-11
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=evidence.SPLITS)
    args = p.parse_args()
    freeze.check()
    for split in [args.split] if args.split else evidence.SPLITS:
        audit(freeze.RECORDS, split)
        print(split, "count, run, +60 min cross-checks and 30 intervals verified")


if __name__ == "__main__":
    main()
