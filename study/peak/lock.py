"""Check the old benchmark and the follow-up inputs without importing PyTorch."""

from __future__ import annotations

import argparse
import json
import math
import re

import numpy as np

from study import freeze

from . import cohort, scores

FILES = (
    "src/anviltrace/catalog.py",
    "src/anviltrace/predict.py",
    "src/anviltrace/assets/study.json",
    "src/anviltrace/conditioning.py",
    "src/anviltrace/peak.py",
    "src/anviltrace/peak.cu",
    "src/anviltrace/_nvrtc.py",
    "study/records/archives.json",
    "study/records/freeze.json",
    "study/records/transfer.csv",
    "study/requirements.txt",
)
STUDY = (
    "PROTOCOL.md",
    "cohort.py",
    "obtain.py",
    "solve.py",
    "fit.py",
    "scores.py",
    "reliability.py",
    "evaluate.py",
    "benchmark.py",
    "replay.py",
    "lock.py",
    "records/cohort.csv",
    "records/development.csv",
    "records/fit.json",
)
LOCK = cohort.RECORDS / "freeze.json"
BASE_SHA = "a354f1aae71c639a5b168c91764f9641e055755d60634fdc32684cb9826aa45d"
PENALTIES = (1e-6, 1e-5, 1e-4, 1e-3)


def cells(label):
    n = (
        sum(cohort.EXPECTED[k] for k in cohort.SPLITS[:2])
        if label == "development"
        else cohort.EXPECTED[label]
    )
    return n * scores.CELLS * len(scores.ORIGINS)


def validate_score(v, label):
    if (
        v["cells"] != cells(label)
        or not 0 <= v["limited"] <= v["cells"]
        or not 0 <= v["peak_brier"] <= 1
    ):
        raise ValueError("invalid fit score or population")


def validate_trace(record, d):
    theta = np.asarray(record["coefficients"], dtype=float)
    steps = record["trace"]
    if theta.shape != (d, 7) or not np.isfinite(theta).all() or not steps:
        raise ValueError("invalid calibration coefficients")
    previous = math.inf
    for i, step in enumerate(steps):
        loss = step["loss"]
        norm = step["gradient_max"]
        if not math.isfinite(loss) or not 0 <= norm < math.inf or loss > previous + 1e-13:
            raise ValueError("invalid optimization path")
        if i + 1 < len(steps) and not 0 < step["step"] <= 1:
            raise ValueError("invalid step")
        previous = loss
    if steps[-1]["gradient_max"] > 1e-8:
        raise ValueError("fit did not converge")


def validate_fit(record, receipt_sha):
    if (
        record["network_sha256"] != BASE_SHA
        or record["cohort_sha256"] != cohort.COHORT_SHA
        or record["receipts_sha256"] != receipt_sha
        or record["max_log_span"] != 6
        or record["batch"] != 16
        or record["backend"] not in {"torch", "cuda"}
        or record["features"]
        != [
            "intercept",
            "local_peak",
            "local_mean",
            "local_peak_history",
            "current_extent_133",
            "current_extent_181",
            "history_extent_219",
            "extent_change_133",
        ]
        or set(record["adjustments"]) != {"global", "context"}
    ):
        raise ValueError("wrong network, features or fit profile")
    for label in ("fit", "select"):
        size = record["populations"][label]
        if (
            size["clips"] != cohort.EXPECTED[label]
            or size["cells"] != cells(label)
            or not 0 <= size["zero_support"] <= size["cells"]
            or not re.fullmatch("[0-9a-f]{64}", size["examples_sha256"])
        ):
            raise ValueError("wrong development split")
        validate_score(record["raw"][label], label)
    for name, d in (("global", 1), ("context", 8)):
        fits = record["adjustments"][name]
        grid = fits["grid"]
        if tuple(v["ridge"] for v in grid) != PENALTIES:
            raise ValueError("wrong penalty sequence")
        for v in grid:
            validate_trace(v, d)
            for label in ("fit", "select"):
                validate_score(v[label], label)
        winner = min(grid, key=lambda v: (v["select"]["peak_brier"], -v["ridge"]))
        final = fits["final"]
        if final["ridge"] != winner["ridge"]:
            raise ValueError("the December selector disagrees with the final fit")
        validate_trace(final, d)
        validate_score(final["development"], "development")


def snapshot(root=freeze.ROOT):
    base = root / "study" / "peak" / "records"
    original = freeze.check(root=root)
    files = sorted((*FILES, *(f"study/peak/{item}" for item in STUDY)))
    hashes = {name: freeze.digest(root / name) for name in files}
    clips = [c for c in cohort.inventory(base) if c.split in cohort.SPLITS[:2]]
    development = (base / "development.csv").read_bytes()
    cohort.receipts(development, clips)
    validate_fit(json.loads((base / "fit.json").read_bytes()), cohort.digest(development))
    return {
        "format": 1,
        "study_v1_sha256": original,
        "primary": "jan-apr/context-vs-raw/peak",
        "held_out": {s: cohort.EXPECTED[s] for s in cohort.SPLITS[2:]},
        "sha256": hashes,
    }


def check(root=freeze.ROOT):
    raw = (root / "study" / "peak" / "records" / "freeze.json").read_bytes()
    actual = snapshot(root)
    if raw != scores.encode(actual):
        expected = json.loads(raw)
        changed = [k for k, v in actual["sha256"].items() if expected.get("sha256", {}).get(k) != v]
        raise ValueError(f"changed peak study inputs {changed}")
    return cohort.digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    if args.create:
        if any(
            (cohort.RECORDS / s).exists() or (cohort.RECORDS / f"{s}.csv").exists()
            for s in cohort.SPLITS[2:]
        ):
            p.error("cannot create the lock after held-out records have been written")
        content = scores.encode(snapshot())
        with LOCK.open("xb") as f:
            f.write(content)
    print("Verified v0.1.0 lock and", len(FILES) + len(STUDY), "follow-up files", check())


if __name__ == "__main__":
    main()
