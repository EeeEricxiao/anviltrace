"""Verify the exact study inputs committed before acquiring the two evaluation panels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "study" / "records"
LOCK = RECORDS / "freeze.json"
CORE = (
    "_device.py",
    "arrival.py",
    "formats.py",
    "model.py",
    "panel.py",
    "rank.cu",
    "source.py",
    "train.py",
    "transport.cu",
    "weights.py",
    "assets/main-4357.safetensors",
)
STUDY = (
    "PROTOCOL.md",
    "plan.py",
    "tune.py",
    "runtime.py",
    "flow.py",
    "collect.py",
    "evaluate.py",
    "metrics.py",
    "compare.py",
    "freeze.py",
)
RECEIPTS = (
    "fit.json",
    "tuning.json",
    "curves.csv",
    "flow.bin",
    "events.csv",
    "transfer.csv",
    "validation/summary.json",
    "validation/cases.csv",
    "validation/reliability.csv",
    "validation/surfaces.csv",
    "validation/comparison.csv",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def listed():
    return sorted(
        [
            *(f"src/anviltrace/{name}" for name in CORE),
            *(f"study/{name}" for name in STUDY),
            *(f"study/records/{name}" for name in RECEIPTS),
        ]
    )


def check_models(folder, weights):
    if len(weights) != 9 or len(set(weights.values())) != 9:
        raise ValueError("expected nine distinct trained weights")
    if folder is None:
        return
    for name, key in weights.items():
        choices = [folder / f"{name}.safetensors", folder / name / "model.safetensors"]
        found = [path for path in choices if path.is_file()]
        if len(found) != 1 or digest(found[0]) != key:
            raise ValueError(f"ambiguous or changed study weights for {name}")


def snapshot(root=ROOT, models=None):
    records = root / "study" / "records"
    hashes = {name: digest(root / name) for name in listed()}
    fit = json.loads((records / "fit.json").read_bytes())
    weights = fit["weights"]
    expected = {
        f"{kind}-{seed}" for kind in ("main", "direct", "instant") for seed in (4357, 6691, 8821)
    }
    if set(weights) != expected:
        raise ValueError("model design differs")
    check_models(models, weights)
    if weights["main-4357"] != hashes["src/anviltrace/assets/main-4357.safetensors"]:
        raise ValueError("packaged model differs")
    for field, name in [("flow", "flow.bin"), ("tuning", "tuning.json"), ("curves", "curves.csv")]:
        if fit[field] != hashes["study/records/" + name]:
            raise ValueError(f"fitted input differs for {field}")
    validation = json.loads((records / "validation" / "summary.json").read_bytes())
    if (
        validation["split"] != "validation"
        or validation["events"] != 635
        or validation["pooled_sha256"] != fit["validation_sha256"]
        or validation["fit_sha256"] != hashes["study/records/fit.json"]
    ):
        raise ValueError("different validation run")
    return {
        "format": 1,
        "primary": "main-4357",
        "reference": "calibrated",
        "outcome": "first",
        "held_out": {"test": 1050, "transfer": 1466},
        "weights": weights,
        "sha256": hashes,
    }


def check(root=ROOT, models=None):
    path = root / "study" / "records" / "freeze.json"
    expected = json.loads(path.read_bytes())
    observed = snapshot(root, models)
    if observed != expected:
        expected_hashes = expected.get("sha256", {})
        changed = [k for k, v in observed["sha256"].items() if v != expected_hashes.get(k)]
        raise ValueError(f"study freeze mismatch, changed files {changed}")
    return digest(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, help="also check the nine local networks")
    p.add_argument(
        "--create",
        action="store_true",
        help="make a new prospective record without replacing an existing one",
    )
    args = p.parse_args()
    if args.create:
        if args.models is None:
            p.error("creating the freeze requires the complete set of fitted models")
        if any((RECORDS / s).exists() for s in ("test", "transfer")):
            p.error("cannot freeze after writing held-out results")
        data = snapshot(models=args.models)
        payload = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("ascii")
        with LOCK.open("xb") as stream:
            stream.write(payload)
    print(f"Checked {len(listed())} files, freeze", check(models=args.models))


if __name__ == "__main__":
    main()
