"""Verify browser replay receipts and reconstruct peak intervals from per-clip losses."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import audit, cohort, lock, scores

PANELS = cohort.SPLITS[2:]


def provenance(frozen, cases, receipt):
    parity = json.loads((cohort.PRIOR / "parity.json").read_bytes())
    lab = cohort.HERE.parents[1] / "lab"

    def sha(name):
        return cohort.digest((lab / name).read_bytes())

    return {
        "freeze": frozen,
        "fit": cohort.digest((cohort.RECORDS / "fit.json").read_bytes()),
        "wasm": parity["wasm_sha256"],
        "weights": parity["exported_sha256"],
        "law": sha("peak.js"),
        "runtime": sha("runtime.js"),
        "scorer": sha("peak-replay.mjs"),
        "inputs": cohort.digest(receipt),
        "cases": cohort.digest(cases),
    }


def differences(rows, clips, fields, values):
    expected = {f"{m}/{q}" for m in scores.METHODS for q in (*scores.FORECAST, *scores.BRIER)}
    if set(fields) != expected or any(
        type(x) not in {int, float} or not 0 <= x <= 1e-5 for x in fields.values()
    ):
        raise ValueError("invalid issue error bounds")
    if [r[0] for r in rows] != [c.tag for c in clips]:
        raise ValueError("incomplete or reordered web clips")
    raw = np.asarray([r[1:] for r in rows])
    if (
        raw.shape != (len(clips), len(scores.METHODS))
        or raw.dtype.kind not in "fiu"
        or not ((raw >= 0) & (raw <= 1)).all()
    ):
        raise ValueError("invalid web losses")
    base = scores.loss_cube(values.mean(1))[:, :, 0]
    # Average the six bounds. A clip has three issues with the same six thresholds.
    bounds = [sum(fields[f"{m}/{key}"] for key in scores.BRIER) / 6 for m in scores.METHODS]
    largest = np.abs(base - raw).max(0)
    if (largest > np.asarray(bounds) + 1e-14).any():
        raise ValueError("recorded clip loss outside per-field bounds")
    return raw, float(largest.max())


def support(rows, clips):
    valid = {(c.tag, t) for c in clips for t in scores.ORIGINS}
    if any(
        (tag, t) not in valid
        or type(t) is not int
        or type(n) is not int
        or not 1 <= n <= scores.CELLS
        for tag, t, n in rows
    ) or len({(tag, t) for tag, t, _ in rows}) != len(rows):
        raise ValueError("invalid support counts")
    return sum(n for _, _, n in rows)


def contrast(losses, clips, gap, report):
    """Sum paired block losses for the browser and compare with the original CUDA interval."""
    labels = scores.blocks([c.entry for c in clips], gap)
    totals = np.zeros((int(labels.max()) + 1, len(scores.METHODS)))
    np.add.at(totals, labels, losses)
    draws = scores.resample(labels) @ totals
    raw = scores.METHODS.index("raw")
    adjusted = scores.METHODS.index("context")
    if (draws[:, raw] <= 0).any():
        raise ValueError("undefined paired skill")
    ratio = 100 * (1 - losses[:, adjusted].sum() / losses[:, raw].sum())
    interval = scores.quantiles(100 * (1 - draws[:, adjusted] / draws[:, raw]))
    baseline = report["gaps"][str(gap)]["context-vs-raw"]["peak"]
    delta = max(
        abs(a - b)
        for a, b in zip(
            [ratio, *interval], [baseline["skill_pct"], *baseline["skill_ci_pct"]], strict=True
        )
    )
    if not math.isfinite(delta):
        raise ValueError("nonfinite skill difference")
    return {
        "skill_pct": float(ratio),
        "skill_ci_pct": interval,
        "max_abs_percentage_points": float(delta),
    }


def verify(panel, record, entries, frozen):
    if panel not in PANELS:
        raise ValueError("unknown panel")
    clips = [c for c in entries if c.split == panel]
    base = cohort.RECORDS
    folder = base / panel
    receipt = (base / (panel + ".csv")).read_bytes()
    cases = (folder / "cases.csv").read_bytes()
    issues = len(clips) * len(scores.ORIGINS)
    if (
        record["panel"] != panel
        or record["sha256"] != provenance(frozen, cases, receipt)
        or record["methods"] != list(scores.METHODS)
        or record["issues"] != issues
        or record["matched_observations"] != issues * len(scores.CUTS)
        or record["values"] != issues * len(scores.METHODS) * len(scores.CUTS) * 2
    ):
        raise ValueError("different browser runtime, thresholds or population")
    ref = audit.verify(clips, folder, receipt, frozen)
    original = scores.read_cases(clips, cases)
    js, max_diff = differences(record["clips"], clips, record["max_abs_by_field"], original)
    return {
        "max_abs_issue_field": max(record["max_abs_by_field"].values()),
        "max_abs_peak_per_clip": max_diff,
        "unsupported": support(record["unsupported"], clips),
        "gaps": {str(g): contrast(js, clips, g, ref) for g in scores.GAPS},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=cohort.RECORDS, help="Contains PANEL/web.json")
    p.add_argument("--split", nargs="+", choices=PANELS, default=PANELS)
    args = p.parse_args()
    entries = cohort.inventory()
    frozen = lock.check()
    for name in args.split:
        data = json.loads((args.folder / name / "web.json").read_bytes())
        print(name, json.dumps(verify(name, data, entries, frozen), allow_nan=False))


if __name__ == "__main__":
    main()
