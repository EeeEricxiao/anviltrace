"""Compare complete CPU and CUDA peak studies using only the released tables and NumPy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import audit, cohort, lock, reliability, scores

PANELS = cohort.SPLITS[2:]
CPU = cohort.RECORDS / "cpu-panels"
RECEIPT = cohort.RECORDS / "runtime.json"
FILES = ("cases.csv", "reliability.csv", "summary.json", "run.json")
COUNTS = tuple(
    i
    for i, name in enumerate(scores.NAMES)
    if name.startswith("observed-") or name.endswith("/limited")
)
FLOATS = tuple(i for i in range(1, len(scores.NAMES)) if i not in COUNTS)


def issue_errors(clips, gpu, cpu):
    """Keep support counts separate. Rounding at probability one can change them."""
    for rows in (gpu, cpu):
        scores.valid(rows)
        if len(rows) != len(clips):
            raise ValueError("wrong number of clips")
    if not np.array_equal(gpu[:, :, COUNTS], cpu[:, :, COUNTS]):
        raise ValueError("different observations or different coefficient clipping")
    diff = np.abs(cpu[:, :, FLOATS] - gpu[:, :, FLOATS])
    if diff.max() > 1e-5:
        raise ValueError("large discrepancy in issue score or mean probability")
    i, j, k = np.unravel_index(diff.argmax(), diff.shape)
    # Each field is already a grid average. This is not a per-cell error bound.
    errors = {}
    for method in scores.METHODS:
        ids = [n for n, f in enumerate(FLOATS) if scores.NAMES[f].startswith(method + "/")]
        errors[method] = float(diff[:, :, ids].max())
    return {
        "counts_matched": gpu[:, :, COUNTS].size,
        "values": diff.size,
        "max_abs": float(diff[i, j, k]),
        "max_by_method": errors,
        "worst": {
            "tag": clips[i].tag,
            "origin": scores.ORIGINS[j],
            "field": scores.NAMES[FLOATS[k]],
            "cpu": float(cpu[i, j, FLOATS[k]]),
            "cuda": float(gpu[i, j, FLOATS[k]]),
        },
        "unsupported": {
            "cpu": int(cpu[:, :, 0].sum()),
            "cuda": int(gpu[:, :, 0].sum()),
            "issues_with_different_counts": int(np.count_nonzero(cpu[:, :, 0] != gpu[:, :, 0])),
        },
    }


def bin_changes(gpu, cpu):
    """Lower bound on reassignments from fixed-bin histograms with known binary labels."""
    if gpu.shape != reliability.SHAPE or cpu.shape != gpu.shape:
        raise ValueError("different bin axes")
    # Within each method, level and outcome, at most min(a,b) entries stay in a bin.
    # A pair of opposite crossings can be invisible in aggregate counts.
    n, h = (cpu - gpu).transpose(3, 0, 1, 2)[:2]
    changed = np.stack((h, n - h), -1)
    if (changed.sum(2) != 0).any():
        raise ValueError("bin tables cover different observations")
    minimum = np.maximum(changed, 0).sum((2, 3))
    return {
        "minimum_reassignments": int(minimum.sum()),
        "minimum_by_method": {
            k: int(row.sum()) for k, row in zip(scores.METHODS, minimum, strict=True)
        },
        "different_count_or_hit_bins": int(np.any(changed != 0, axis=-1).sum()),
        "bins": n.size,
    }


def peak_intervals(gpu, cpu):
    """Read the validated stored values to avoid comparing BLAS reduction roundoff."""
    data = {}
    for gap in map(str, scores.GAPS):

        def vector(record, gap=gap):
            row = record["gaps"][gap]["context-vs-raw"]["peak"]
            return [row["skill_pct"], *row["skill_ci_pct"]]

        a, b = vector(gpu), vector(cpu)
        data[gap] = {
            "cuda": a,
            "cpu": b,
            "max_abs_percentage_points": max(abs(x - y) for x, y in zip(a, b, strict=True)),
            "same_signs": bool(np.array_equal(np.sign(a), np.sign(b))),
        }
    return data


def tables(root, clips, receipt, frozen, backend):
    # Verify paired scores, the second block bootstrap and all bin constraints on each
    # device independently before comparing their rows.
    folder = root / clips[0].split
    audit.verify(clips, folder, receipt, frozen)
    raw = {k: (folder / k).read_bytes() for k in FILES}
    if json.loads(raw["run.json"])["backend"] != backend:
        raise ValueError("wrong runtime for panel")
    report = json.loads(raw["summary.json"])
    return (
        report,
        scores.read_cases(clips, raw["cases.csv"]),
        reliability.verify(raw["reliability.csv"], report),
        {k: cohort.digest(v) for k, v in raw.items()},
    )


def compare(root, panels=PANELS):
    if not panels or len(set(panels)) != len(panels) or not set(panels) <= set(PANELS):
        raise ValueError("expected distinct evaluation panels")
    frozen = lock.check()
    inventory = cohort.inventory()
    result = {}
    for name in panels:
        clips = [c for c in inventory if c.split == name]
        receipt = (cohort.RECORDS / (name + ".csv")).read_bytes()
        gpu, ga, gb, gd = tables(cohort.RECORDS, clips, receipt, frozen, "cuda")
        cpu, ca, cb, cd = tables(root, clips, receipt, frozen, "torch")
        result[name] = {
            "issues": gpu["issues"],
            "cell_forecasts": gpu["cells"],
            "sha256": {"cpu": cd, "cuda": gd},
            "paired": issue_errors(clips, ga, ca),
            "bins": bin_changes(gb, cb),
            "peak_skill_pct_and_ci": peak_intervals(gpu, cpu),
        }
    return {"freeze_sha256": frozen, "panels": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, help="Fresh CPU output root in place of the released CPU tables"
    )
    parser.add_argument("--split", choices=PANELS, nargs="+", default=PANELS)
    parser.add_argument(
        "--output", type=Path, help="Write a new comparison without replacing existing files"
    )
    args = parser.parse_args()
    report = compare(args.reference or CPU, args.split)
    if args.reference is None:
        stored = json.loads(RECEIPT.read_bytes())
        if set(stored["panels"]) != set(PANELS):
            raise ValueError("unexpected panel set in runtime record")
        stored["panels"] = {p: stored["panels"][p] for p in args.split}
        if scores.encode(report) != scores.encode(stored):
            raise ValueError("runtime comparison differs from the published record")
    if args.output:
        with args.output.open("xb") as out:
            out.write(scores.encode(report))
    for name, r in report["panels"].items():
        p = r["paired"]
        gap = max(v["max_abs_percentage_points"] for v in r["peak_skill_pct_and_ci"].values())
        print(
            name,
            r["issues"],
            "issues",
            p["values"],
            "values",
            p["counts_matched"],
            "matched counts",
            "max abs",
            p["max_abs"],
            "max peak skill or interval change (pp)",
            gap,
            "support",
            p["unsupported"],
            "bin reassignment lower bound",
            r["bins"]["minimum_reassignments"],
        )


if __name__ == "__main__":
    main()
