"""One source for the offline dashboard and the human-readable study tables."""

from __future__ import annotations

import json

from . import audit, cohort, lock, reliability, scores

PANELS = cohort.SPLITS[2:]


def panel(clips, folder, receipt, frozen):
    """Check every issue, then use the recorded decimals for identical browser builds."""
    audit.verify(clips, folder, receipt, frozen)
    report = json.loads((folder / "summary.json").read_bytes())
    bins = reliability.verify((folder / "reliability.csv").read_bytes(), report)
    return {**report, "bins": dict(zip(scores.METHODS, bins.tolist(), strict=True))}


def load():
    frozen = lock.check()
    rows = cohort.inventory()
    base = cohort.RECORDS
    return {
        "version": 1,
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
