"""Check the installed forecasting API against published scores for every lab issue."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from anviltrace import source
from anviltrace.catalog import PRIMARY, PROFILES
from anviltrace.ensemble import load_study
from anviltrace.predict import Predictor
from lab.fetch import records

from . import freeze
from .cpu_replay import CUTS, verify


def selected_rows(base, examples):
    tables = {}
    for split in ("validation", "test", "transfer"):
        tags = {r["id"] for r in examples if r.get("panel", "validation") == split}
        if not tags:
            continue
        with (base / split / "cases.csv").open(encoding="ascii", newline="") as f:
            for r in csv.DictReader(f):
                if r["id"] in tags:
                    key = r["id"], int(r["origin"])
                    if key in tables:
                        raise ValueError("duplicate issue key")
                    tables[key] = r
    if len(tables) != len(examples) * 3:
        raise ValueError("incomplete score lookup")
    return tables


def check_cell(prediction):
    row = prediction.cell(48, 48)
    point = prediction.point[:, 2, 48, 48].numpy()
    by = prediction.cdf[:, 2, 48, 48].numpy()
    np.testing.assert_allclose(row["point"], point, atol=3e-6)
    np.testing.assert_allclose(row["by"], by, atol=3e-6)
    np.testing.assert_allclose(np.cumsum(row["first"]), by, atol=3e-6)
    np.testing.assert_allclose(sum(row["count"]), 1, atol=1e-7)
    np.testing.assert_allclose(row["none"], row["count"][0], atol=1e-7)
    np.testing.assert_allclose(np.dot(np.arange(13), row["count"]), sum(row["point"]), atol=1e-7)
    if np.any(np.array(row["run_by"]) > by + 3e-6):
        raise ValueError("run probability exceeds cumulative arrival")


def compare(clips, models=None, development=False):
    lock = freeze.check(models=models)
    examples = records(development=development)
    if json.loads((clips / "examples.json").read_bytes()) != examples:
        raise ValueError("different example selection")
    rows = selected_rows(freeze.RECORDS, examples)
    engines = {PRIMARY: Predictor()}
    if models is not None:
        for k in [*PROFILES, "mixture"]:
            if k != PRIMARY:
                engines[k] = load_study(models, k)
    errors = {name: {key: 0.0 for key in ("first", "point", "time")} for name in engines}
    for spec in examples:
        tag = spec["id"]
        clip = (clips / (tag + ".avc")).read_bytes()
        if hashlib.sha256(clip).hexdigest() != spec["clip"]:
            raise ValueError("bad clip")
        x = np.frombuffer(clip, dtype=np.uint8).reshape(49, 2, 96, 96)
        for t in (12, 24, 36):
            scores = rows[tag, t]
            history = x[t - 12 : t + 1]
            hits = x[t + 1 : t + 13, 0, None] >= CUTS
            for name, engine in engines.items():
                pred = engine(history)
                if pred.name != name or pred.input_sha256 != hashlib.sha256(history).hexdigest():
                    raise ValueError("wrong model or history")
                check_cell(pred)
                measured = verify(pred.point.numpy(), pred.cdf.numpy(), hits)
                for task, v in measured.items():
                    delta = abs(v - float(scores[task + "/" + name]))
                    if not np.isfinite(delta) or delta > 1e-6:
                        raise ValueError(f"{tag} {t} {name} {task} score difference {delta}")
                    errors[name][task] = max(errors[name][task], delta)
        print(tag, "matched", len(engines), "models x three origins", flush=True)
    return {
        "freeze": lock,
        "issues": len(rows),
        "torch": str(torch.__version__),
        "clips": {r["id"]: r["clip"] for r in examples},
        "max_abs_issue_error": errors,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clips", type=Path)
    p.add_argument("--models", type=Path, help="check all study fits and their mixture")
    p.add_argument("--development", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 3))
    result = compare(a.clips, a.models, a.development)
    print(
        "Largest absolute issue error",
        max(max(v.values()) for v in result["max_abs_issue_error"].values()),
    )
    if a.output:
        raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")
        source.write(a.output, raw)


if __name__ == "__main__":
    main()
