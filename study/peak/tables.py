"""One source for the offline dashboard and the human-readable study tables."""

from __future__ import annotations

import json

import numpy as np

from . import audit, cohort, lock, reliability, scores

PANELS = cohort.SPLITS[2:]


def coverage(clips, cases, report):
    """Count a clip or time block once if a cell hits the level in any of its issues."""
    data = scores.read_cases(clips, cases)
    fields = [scores.NAMES.index(f"observed-{k}") for k in scores.CUTS]
    counts = data[:, :, fields].astype(np.int64)
    occupied = (counts > 0).any(1)
    result = {"hits": counts.sum((0, 1)).tolist(), "clips": occupied.sum(0).tolist(), "blocks": {}}
    if result["clips"][-1] != report["clips_with_219"]:
        raise ValueError("inconsistent high-threshold clip count")
    for gap in scores.GAPS:
        labels = scores.blocks([c.entry for c in clips], gap)
        totals = [int(np.unique(labels[mask]).size) for mask in occupied.T]
        if totals[-1] != report["gaps"][str(gap)]["blocks_with_219"]:
            raise ValueError("inconsistent high-threshold block count")
        result["blocks"][str(gap)] = totals
    return result


def panel(clips, folder, receipt, frozen):
    """Check every issue, then use the recorded decimals for identical browser builds."""
    audit.verify(clips, folder, receipt, frozen)
    report = json.loads((folder / "summary.json").read_bytes())
    bins = reliability.verify((folder / "reliability.csv").read_bytes(), report)
    counts = coverage(clips, (folder / "cases.csv").read_bytes(), report)
    return {
        **report,
        "coverage": counts,
        "bins": dict(zip(scores.METHODS, bins.tolist(), strict=True)),
    }


def load():
    frozen = lock.check()
    rows = cohort.inventory()
    base = cohort.RECORDS
    return {
        "version": 2,
        "freeze": frozen,
        "fit": cohort.digest((base / "fit.json").read_bytes()),
        "network": lock.BASE_SHA,
        "edges": reliability.EDGES.tolist(),
        "panels": {
            name: panel(
                [c for c in rows if c.split == name],
                base / name,
                (base / (name + ".csv")).read_bytes(),
                frozen,
            )
            for name in PANELS
        },
    }


def payload():
    return json.dumps(
        load(), ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
