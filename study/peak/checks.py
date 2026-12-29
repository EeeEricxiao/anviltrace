"""Independent checks of peak-score pairing and recorded cross-runtime replays.

This is a read-only consumer of the frozen scorer. It never fits or selects a model.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import timedelta

import numpy as np

from . import cohort, scores


def groups(clips, hours):
    """Time components via adjacent gaps in sorted centers. All windows are equally long."""
    if hours not in (8, 16):
        raise ValueError("unknown block width")
    order = sorted(range(len(clips)), key=lambda i: clips[i].center)
    boundaries = [
        i
        for i in range(1, len(order))
        if clips[order[i]].center - clips[order[i - 1]].center > timedelta(hours=hours)
    ]
    if not boundaries:
        raise ValueError("not enough blocks")
    return np.split(order, boundaries)


def paired(clips, raw, report):
    """Recompute principal contrasts by summing sampled blocks, with no weight matrix."""
    records = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    n = len(clips)
    if len(records) != 3 * n or report["seed"] != 61937 or report["draws"] != 9999:
        raise ValueError("wrong bootstrap inputs")
    loss = np.empty((3 * n, 3))
    for j, name in enumerate(("raw", "global", "context")):
        columns = [f"{name}/brier-{k}" for k in (16, 74, 133, 160, 181, 219)]
        loss[:, j] = [sum(float(row[key]) for key in columns) / 6 for row in records]
    means = loss.reshape(n, 3, 3).mean(axis=1)
    for hours in (8, 16):
        summary = report["gaps"][str(hours)]
        parts = groups(clips, hours)
        count = len(parts)
        if count != summary["blocks"] or max(map(len, parts)) != summary["largest_block"]:
            raise ValueError("time components do not match")
        index = np.random.Generator(np.random.PCG64(61937)).integers(count, size=(9999, count))
        sizes = np.array(list(map(len, parts)))
        mass = sizes[index].sum(axis=1)
        totals = np.stack([means[p].sum(0) for p in parts])
        # Direct gather instead of constructing per-clip multiplicities.
        sampled = np.column_stack([totals[:, j][index].sum(1) for j in range(3)])
        for label, a, b in (
            ("context-vs-raw", 2, 0),
            ("global-vs-raw", 1, 0),
            ("context-vs-global", 2, 1),
        ):
            row = summary[label]["peak"]
            delta = sampled[:, b] - sampled[:, a]
            diff = means[:, b] - means[:, a]
            omit = [(diff.sum() - diff[p].sum()) / (n - len(p)) for p in parts]
            for key, expected in (
                ("improvement", diff.mean()),
                ("improvement_ci", np.percentile(delta / mass, [2.5, 97.5])),
                ("omit_one_block", [min(omit), max(omit)]),
                ("skill_pct", 100 * diff.sum() / means[:, b].sum() if means[:, b].sum() else None),
                (
                    "skill_ci_pct",
                    np.percentile(100 * delta / sampled[:, b], [2.5, 97.5])
                    if np.all(sampled[:, b] > 0)
                    else None,
                ),
            ):
                actual = row[key]
                if expected is None and actual is None:
                    continue
                if (
                    actual is None
                    or expected is None
                    or not np.allclose(actual, expected, rtol=2e-9, atol=5e-12)
                ):
                    raise ValueError(f"paired peak contrast differs at {hours}/{label}/{key}")


def browser(record, freeze):
    """Bind the recorded equivalence test to the exact JS kernel and compiled engine."""
    prior = json.loads((cohort.PRIOR / "parity.json").read_bytes())
    path = cohort.HERE.parents[1] / "lab" / "peak.js"
    if (
        record["freeze_sha256"] != freeze
        or record["engine_sha256"] != prior["wasm_sha256"]
        or record["peak_js_sha256"] != cohort.digest(path.read_bytes())
        or (record["clips"], record["issues"], record["cell_issues"]) != (10, 30, 240)
        or set(record["results"]) != {"context", "global", "demo"}
    ):
        raise ValueError("browser inputs or coverage differ")
    for row in record["results"].values():
        if row["entries"] != 97920 or not 0 <= row["max_abs"] <= 1e-10:
            raise ValueError("invalid browser parity record")


def cpu(clips, raw, record):
    """Bind the native CPU replay and every count to the first stored clip per split."""
    if record["clip"] != clips[0].tag or record["cases_sha256"] != cohort.digest(raw):
        raise ValueError("unmatched CPU input")
    trial = np.asarray(record["cpu"], dtype=np.float64)
    scores.valid(trial[None])
    base = scores.read_cases(clips, raw)[0]
    labels = [
        i for i, k in enumerate(scores.NAMES) if k.startswith("observed-") or k.endswith("/limited")
    ]
    values = [i for i in range(1, len(scores.NAMES)) if i not in labels]
    errors = np.abs(trial[:, values] - base[:, values])
    if (
        not np.array_equal(trial[:, labels], base[:, labels])
        or trial[:, 0].tolist() != record["cpu_unsupported"]
        or base[:, 0].tolist() != record["reference_unsupported"]
        or errors.size != record["compared"]
        or trial[:, labels].size != record["matched_counts"]
        or float(errors.max()) != record["max_error"]
        or errors.max() > 1e-5
    ):
        raise ValueError("inconsistent CPU replay")


def identities(entries, folder):
    """Verify separation by content, including differently named event records."""
    kept = [c for c in entries if c.split in cohort.SPLITS]
    tags = {c.tag for c in kept}
    native, pooled = set(), set()
    for name in ("development", *cohort.SPLITS[2:]):
        roles = cohort.SPLITS[:2] if name == "development" else (name,)
        members = [c for c in kept if c.split in roles]
        receipt = cohort.receipts((folder / (name + ".csv")).read_bytes(), members)
        for before, after in receipt.values():
            native.add(before)
            pooled.add(after)
    if {len(tags), len(native), len(pooled)} != {len(kept)}:
        raise ValueError("repeated clip identity or duplicate radar content")
    return len(kept), len({c.name for c in kept})
