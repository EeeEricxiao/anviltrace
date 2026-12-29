"""Reduce checked study tables to the quantities displayed in the web lab."""

from __future__ import annotations

import json
from collections import defaultdict

from study import casebook, evidence, freeze, occupancy_audit
from study.evidence import CUTS, LEADS, PRIMARY, PROBES, rows

PANELS = ("test", "transfer", "validation")


def estimates(folder):
    tables = defaultdict(dict)
    groups = {}
    for path in [folder, folder / "duration"]:
        for r in rows(path / "comparison.csv"):
            if r["candidate"] != PRIMARY:
                continue
            task = r["task"]
            method = r["reference"]
            gap = r["gap_hours"]
            block = [int(r["blocks"]), int(r["largest"])]
            if groups.setdefault(gap, block) != block:
                raise ValueError("inconsistent time groups")
            center = {k: float(r[k]) for k in ("loss", "reference_loss", "skill_pct")}
            center.update({k: int(r[k]) for k in ("wins", "ties", "losses")})
            record = tables[task].setdefault(method, center.copy())
            if gap in record or any(record[k] != v for k, v in center.items()):
                raise ValueError("unmatched center estimates")
            record[gap] = [float(r["skill_low"]), float(r["skill_high"])]
    if any("8" not in a or "16" not in a for table in tables.values() for a in table.values()):
        raise ValueError("missing block sensitivity")
    return tables, groups


def surfaces(folder):
    # Level-major, then lead. Keep sums to distinguish the changing
    # denominator in the initially-below subset.
    result = {}
    for r in rows(folder / "surfaces.csv"):
        task = result.setdefault(r["task"], {"totals": [None] * 72, "methods": {}})
        i = CUTS.index(int(r["level"])) * len(LEADS) + LEADS.index(int(r["lead"]))
        sums = task["methods"].setdefault(r["method"], [None] * 72)
        sums[i] = [float(r["loss_sum"]), float(r["below_loss_sum"])]
        task["totals"][i] = [int(r[k]) for k in ("n", "hits", "below_n", "below_hits")]
    return result


def reliability(folder):
    # Nested level, lead and bin indices. All bins, including empty ones,
    # remain available for keyboard users and the CSV export.
    result = defaultdict(dict)
    for r in rows(folder / "reliability.csv"):
        bins = result[r["task"]].setdefault(r["method"], [None] * len(CUTS) * len(PROBES))
        i = CUTS.index(int(r["level"])) * len(PROBES) + PROBES.index(int(r["lead"]))
        if bins[i] is None:
            bins[i] = [None] * (len(evidence.EDGES) - 1)
        bins[i][int(r["bin"])] = [int(r["n"]), int(r["hits"]), float(r["forecast_sum"])]
    return result


def panel(base, name):
    evidence.panel(base, name)
    occupancy_audit.audit(base, name)
    folder = base / name
    scores, groups = estimates(folder)
    return {
        "cases": [] if name == "validation" else casebook.check(base, name)["cases"],
        "n": evidence.SPLITS[name],
        "scores": scores,
        "groups": groups,
        "surfaces": surfaces(folder),
        "reliability": reliability(folder),
    }


def payload(development=False):
    base = freeze.RECORDS
    lock = freeze.check()
    evidence.inventory(base)
    evidence.training(base)
    names = ("validation",) if development else PANELS
    raw = {
        "version": 1,
        "freeze": lock,
        "primary": PRIMARY,
        "levels": CUTS,
        "leads": LEADS,
        "probes": PROBES,
        "edges": [float(str(x)) for x in evidence.EDGES],
        "panels": {name: panel(base, name) for name in names},
    }
    return json.dumps(raw, allow_nan=False, separators=(",", ":")).encode("ascii")
