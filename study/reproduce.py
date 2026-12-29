"""Verify a fresh set of nine fits against the prospectively frozen bytes.

The output contains digests and counts only. The check concerns a replay on
one software and hardware stack. It is intentionally stricter than approximate
statistical reproduction on different hardware.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from anviltrace import source

from . import collect, freeze, plan


def compare(target, got, name):
    expected = freeze.digest(target)
    if source.digest(got) != expected:
        raise ValueError(f"repeated {name} differs from the frozen run")
    return expected


def check(root, models):
    lock = freeze.check(models=models)
    records = collect.release_records(root, models)
    summary = {key: compare(freeze.RECORDS / key, raw, key) for key, raw in records.items()}
    reference = plan.read(freeze.RECORDS / "fit.json")
    results = {}
    for name, cfg in plan.RUNS.items():
        trace = reference["trace"][name]
        wanted = {
            "model.safetensors": reference["weights"][name],
            "recipe.json": trace["recipe_sha256"],
            "curve.csv": trace["curve_sha256"],
            "result.json": source.digest(plan.encode(trace["result"])),
        }
        actual = {k: freeze.digest(models / name / k) for k in wanted}
        if wanted != actual:
            raise ValueError(f"different training artifacts for {name}")
        results[name] = {
            "artifacts": actual,
            "steps": cfg.steps,
            "loss_series": trace["result"]["loss_series"],
        }
    return {"freeze": lock, "runtime": reference["runtime"], "aggregate": summary, "runs": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = check(a.root, a.models)
    if a.output:
        source.write(a.output, plan.encode(result))
    for key in result["runs"]:
        print("matched", key)
    print("reconstructed", ", ".join(result["aggregate"]))


if __name__ == "__main__":
    main()
