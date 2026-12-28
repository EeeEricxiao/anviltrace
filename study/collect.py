"""Bind fitted networks, exact schedules, development data and control parameters."""

from __future__ import annotations

import argparse
import io
from dataclasses import asdict
from pathlib import Path

import numpy as np

from anviltrace import panel, source
from anviltrace.formats import ORIGINS, SIDE

from . import evaluate, flow, plan


def receipt(root, numbers):
    items = {}
    for i in numbers:
        shard = source.ALL[i - 1]
        folder = root / shard.label
        items[shard.key] = {
            "bytes": shard.length,
            "sha256": (folder / "SHA256").read_text(encoding="ascii").strip(),
            "rows_sha256": source.digest((folder / "rows.csv").read_bytes()),
            "pooled_sha256": source.digest((folder / "pooled.csv").read_bytes()),
        }
    return items


def release_records(root, folder):
    train, values = panel.load(root, "train")
    train_sha = source.digest(values)
    del values
    validation, data = panel.load(root, "validation")
    idx = np.linspace(0, len(validation) - 1, 128, dtype=int)
    monitor = [validation[i].name for i in idx]
    monitor_sha = source.digest(data[idx])
    validation_sha = source.digest(data)
    del data

    flow_raw = (folder / "flow.bin").read_bytes()
    checks = flow.unpack(flow_raw)
    n = len(train) * len(ORIGINS) * SIDE**2
    if not np.all(checks.sum(axis=(2, 3, 4, 5)) == n):
        raise ValueError("incomplete advection frequencies")

    buf = io.StringIO()
    weights, trace, orders = {}, {}, {}
    runtime = None
    for name, cfg in plan.RUNS.items():
        result = plan.audit(folder, name)
        meta = plan.read(folder / name / "recipe.json")
        if (
            meta["training"] != [e.name for e in train]
            or meta["monitor"] != monitor
            or meta["training_sha256"] != train_sha
            or meta["monitor_sha256"] != monitor_sha
        ):
            raise ValueError(f"data mismatch in {name}")
        if runtime is None:
            runtime = meta["runtime"]
        elif runtime != meta["runtime"]:
            raise ValueError("unmatched training environments")
        pair = (meta["schedule_sha256"], meta["rates_sha256"])
        if orders.setdefault(cfg.seed, pair) != pair:
            raise ValueError("unmatched schedule")

        weights[name] = result["weights"]
        curve = (folder / name / "curve.csv").read_bytes()
        trace[name] = {
            "config": asdict(cfg),
            "schedule_sha256": pair[0],
            "rates_sha256": pair[1],
            "recipe_sha256": source.digest((folder / name / "recipe.json").read_bytes()),
            "curve_sha256": source.digest(curve),
            "result": result,
        }
        lines = curve.decode("ascii").splitlines()
        if not buf.tell():
            buf.write("name," + lines[0] + "\n")
        for line in lines[1:]:
            buf.write(name + "," + line + "\n")
    if len(set(weights.values())) != len(plan.RUNS):
        raise ValueError("repeated weight bytes")
    raw = (folder / "tuning.json").read_bytes()
    fitted = plan.read(folder / "tuning.json")
    rates = evaluate.calibration(fitted, weights)
    if fitted["validation_sha256"] != validation_sha:
        raise ValueError("validation data mismatch")
    curves = buf.getvalue().encode("ascii")
    lock = {
        "weights": weights,
        "trace": trace,
        "runtime": runtime,
        "monitor": monitor,
        "monitor_sha256": monitor_sha,
        "validation_sha256": validation_sha,
        "training_sha256": train_sha,
        "flow": source.digest(flow_raw),
        "tuning": source.digest(raw),
        "curves": source.digest(curves),
        "retention": rates,
        "development": receipt(root, [1, 2, 3, 4]),
    }
    return {
        "fit.json": plan.encode(lock),
        "curves.csv": curves,
        "flow.bin": flow_raw,
        "tuning.json": raw,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("records", type=Path)
    args = p.parse_args()
    files = release_records(args.root, args.folder)
    for key, raw in files.items():
        source.write(args.records / key, raw)
        print(key, len(raw), source.digest(raw))


if __name__ == "__main__":
    main()
