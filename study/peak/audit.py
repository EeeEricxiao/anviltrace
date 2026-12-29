"""Rebuild outcomes and paired intervals from the recorded issues using just NumPy."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import checks, cohort, lock, reliability, scores


def check_equal(actual, expected, location="report"):
    if type(actual) is not type(expected):
        raise ValueError(f"wrong type at {location}")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"wrong fields at {location}")
        for k in expected:
            check_equal(actual[k], expected[k], location + "/" + k)
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            check_equal(a, b, f"{location}/{i}")
    elif isinstance(expected, float):
        if not math.isfinite(actual) or not math.isclose(
            actual, expected, rel_tol=2e-10, abs_tol=5e-12
        ):
            raise ValueError(f"numeric mismatch at {location}")
    elif actual != expected:
        raise ValueError(f"value mismatch at {location}")


def benchmark(record, fit_sha):
    if (
        record["network_sha256"] != lock.BASE_SHA
        or record["coefficients_sha256"] != fit_sha
        or record["example"] != "S770190/12"
        or record["queries"] != ["global", "context"]
        or record["history_sha256"]
        != "48abfca82c30647dce9e47f45c0b21b31a5e785fbdb450581c1f79992ff4979d"
        or record["warmup"] != 2
        or record["paired_rounds"] != 12
    ):
        raise ValueError("benchmark configuration mismatch")
    for k in ("torch", "cuda"):
        samples = record["timings_ns"][k]
        if len(samples) != 12 or not all(type(x) is int and x > 0 for x in samples):
            raise ValueError("invalid benchmark samples")
        if (
            np.median(samples) != record["median_ns"][k]
            or record["max_additional_allocated_bytes"][k] <= 0
        ):
            raise ValueError("benchmark summary mismatch")
    med = record["median_ns"]
    check_equal(record["speedup"], med["torch"] / med["cuda"])
    for name in ("global", "context"):
        errors = record["max_abs"][name]
        if set(errors) != {"point", "cdf", "peak"} or not all(
            0 <= v <= 1e-11 for v in errors.values()
        ):
            raise ValueError("benchmark parity failure")


def verify(clips, folder, receipt, lock_sha):
    cohort.receipts(receipt, clips)
    meta = json.loads((folder / "run.json").read_bytes())
    raw = (folder / "cases.csv").read_bytes()
    table = (folder / "reliability.csv").read_bytes()
    if (
        meta["freeze_sha256"] != lock_sha
        or meta["panel_sha256"] != cohort.digest(receipt)
        or meta["cases_sha256"] != cohort.digest(raw)
        or meta["reliability_sha256"] != cohort.digest(table)
        or meta["batch"] != 8
        or meta["backend"] not in {"torch", "cuda"}
        or not 0 <= meta["max_error"] <= 1e-10
    ):
        raise ValueError("different inputs or invalid posterior probabilities")
    report = scores.summarize(clips, raw)
    check_equal(report, json.loads((folder / "summary.json").read_bytes()))
    reliability.verify(table, report)
    checks.paired(clips, raw, report)
    return report


def audit(folder, panels):
    lock_sha = lock.check()
    base = cohort.RECORDS
    print("frozen inputs", lock_sha)
    entries = cohort.inventory()
    checks.browser(json.loads((base / "browser.json").read_bytes()), lock_sha)
    stored = folder.resolve() == base.resolve()
    if stored:
        unique, names = checks.identities(entries, base)
        print(unique, "distinct native and pooled clips across", names, "event IDs")
        replay = json.loads((base / "cpu.json").read_bytes())
        if replay["freeze_sha256"] != lock_sha or set(replay["panels"]) != set(cohort.SPLITS[2:]):
            raise ValueError("CPU replay provenance mismatch")
    for panel in panels:
        if panel not in cohort.SPLITS[2:]:
            raise ValueError("unknown evaluation panel")
        clips = [c for c in entries if c.split == panel]
        result = verify(clips, folder / panel, (base / (panel + ".csv")).read_bytes(), lock_sha)
        if stored:
            checks.cpu(clips, (base / panel / "cases.csv").read_bytes(), replay["panels"][panel])
        row = result["gaps"]["8"]["context-vs-raw"]["peak"]
        estimate = row["skill_pct"]
        label = "undefined" if estimate is None else f"{estimate:.6f}%"
        print(
            panel,
            result["clips"],
            "clips",
            result["issues"],
            "issues",
            "peak skill",
            label,
            row["skill_ci_pct"],
        )
    print("paired bootstrap, omission ranges, browser inputs and parity bounds agree")
    if stored:
        benchmark(
            json.loads((base / "benchmark.json").read_bytes()),
            cohort.digest((base / "fit.json").read_bytes()),
        )
        print("CPU replay, benchmark inputs, parity, samples and medians agree")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=cohort.RECORDS)
    p.add_argument("--split", nargs="+", choices=cohort.SPLITS[2:], default=cohort.SPLITS[2:])
    args = p.parse_args()
    audit(args.results, args.split)


if __name__ == "__main__":
    main()
