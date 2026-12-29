"""Recompute full score tables in a separate tree and compare every issue."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch

from anviltrace import source

from . import compare, evaluate, evidence, freeze, occupancy, occupancy_audit, plan, runtime

CORE = ("cases.csv", "comparison.csv", "reliability.csv", "surfaces.csv", "summary.json")
EXTRA = tuple(
    "duration/" + name
    for name in ("issues.csv", "thresholds.csv", "summary.json", "comparison.csv")
)
KEY = ["id", "shard", "index", "origin", "issue_utc"]


def differences(expected, actual, n):
    with (
        expected.open(encoding="ascii", newline="") as a,
        actual.open(encoding="ascii", newline="") as b,
    ):
        left, right = csv.reader(a), csv.reader(b)
        fields = next(left)
        if (
            fields != next(right)
            or fields[:5] != KEY
            or len(fields) == 5
            or len(set(fields)) != len(fields)
        ):
            raise ValueError("issue table schema")
        maximum = dict.fromkeys(fields[5:], 0.0)
        count = 0
        for x, y in zip(left, right, strict=True):
            if x[:5] != y[:5] or len(x) != len(fields) or len(y) != len(fields):
                raise ValueError("issue alignment or missing values")
            for j, k in enumerate(fields[5:], 5):
                delta = abs(float(x[j]) - float(y[j]))
                if not math.isfinite(delta):
                    raise ValueError("nonfinite issue score")
                maximum[k] = max(maximum[k], delta)
            count += 1
        if count != n:
            raise ValueError("wrong number of forecasts")
        return maximum


def run(root, models, output, split, device, batch, *, core_only=False):
    ref = freeze.RECORDS
    if output.resolve().is_relative_to(ref.resolve()):
        raise ValueError("use a separate output directory")
    for name in ("events.csv", "transfer.csv", "fit.json"):
        source.write(output / name, (ref / name).read_bytes())
    folder = output / split
    evaluate.measure(root, models, split, folder, device, batch)
    source.write(folder / "comparison.csv", compare.compare(output, split))
    evidence.panel(output, split)
    actual = plan.read(folder / "summary.json")
    known = plan.read(ref / split / "summary.json")
    if actual["pooled_sha256"] != known["pooled_sha256"]:
        raise ValueError("different evaluation observations")
    n = evidence.SPLITS[split] * 3
    deltas = differences(ref / split / "cases.csv", folder / "cases.csv", n)
    files = list(CORE)
    if not core_only:
        # The supplement is always tied to the published primary inputs and
        # selected rate. It carries that summary fingerprint in its own receipt.
        occupancy.measure(root, split, folder / "duration", device, batch)
        occupancy_audit.tables(ref, split, folder / "duration")
        extra = "duration/issues.csv"
        deltas.update(differences(ref / split / extra, folder / extra, n))
        files.extend(EXTRA)
    hashes = {name: freeze.digest(folder / name) for name in files}
    changed = [name for name, h in hashes.items() if h != freeze.digest(ref / split / name)]
    print(
        f"{split}: {len(deltas)} scores per issue, worst absolute difference {max(deltas.values()):.4g}"
    )
    print("Different files", changed)
    return {"issues": n, "sha256": hashes, "changed": changed, "max_abs_issue_difference": deltas}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path, help="separate results tree")
    p.add_argument("--split", choices=evidence.SPLITS)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument(
        "--exact", action="store_true", help="require byte equality, including hardware metadata"
    )
    p.add_argument(
        "--core-only", action="store_true", help="omit the supplementary count and run analysis"
    )
    a = p.parse_args()
    if a.batch < 1:
        p.error("a positive batch size is required")
    lock = freeze.check(models=a.models)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = runtime.configure(a.cpu)
    panels = {}
    for name in [a.split] if a.split else evidence.SPLITS:
        result = run(a.root, a.models, a.output, name, device, a.batch, core_only=a.core_only)
        panels[name] = result
        if a.exact and result["changed"]:
            raise ValueError(f"{name} did not reproduce exactly")
    name = "rescore" + ("-" + a.split if a.split else "") + ".json"
    source.write(a.output / name, plan.encode({"freeze": lock, "panels": panels}))


if __name__ == "__main__":
    main()
