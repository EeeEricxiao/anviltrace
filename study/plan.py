"""Training plan and verification for the prospective comparisons."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from anviltrace import source
from anviltrace.train import Recipe, schedule, tensor_digest
from anviltrace.weights import restore

SEEDS = (4357, 6691, 8821)
KINDS = ("main", "direct", "instant")
RUNS = {
    f"{kind}-{seed}": Recipe(
        seed=seed, transport=kind != "direct", joint=0.0 if kind == "instant" else 1.0
    )
    for seed in SEEDS
    for kind in KINDS
}
PRIMARY = f"main-{SEEDS[0]}"
CALIBRATE = tuple(n for n in RUNS if not n.startswith("direct-"))
GRID = tuple(i / 50 for i in range(51))


def encode(record):
    return (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def read(path):
    return json.loads(path.read_bytes())


def audit(folder, name):
    cfg = RUNS[name]
    root = folder / name
    meta = read(root / "recipe.json")
    if (
        meta["config"] != asdict(cfg)
        or not meta["graph"]
        or meta["pilot"]
        or meta["interval"] != 500
    ):
        raise ValueError(f"unexpected recipe {name}")
    train, check = map(set, (meta["training"], meta["monitor"]))
    if (len(train), len(check)) != (1841, 128) or train & check:
        raise ValueError("wrong training or monitor panel")
    code, rates = schedule(cfg, len(train))
    if meta["schedule_sha256"] != source.digest(code) or meta["rates_sha256"] != source.digest(
        rates
    ):
        raise ValueError("schedule mismatch")
    curve = np.loadtxt(root / "curve.csv", delimiter=",", skiprows=1)
    steps = [10, *range(500, cfg.steps + 1, 500)]
    if (
        curve.shape != (len(steps), 13)
        or not np.isfinite(curve).all()
        or curve[:, 0].tolist() != steps
    ):
        raise ValueError("incomplete training curve")
    raw = (root / "model.safetensors").read_bytes()
    model = restore(raw, cfg.transport)
    record = read(root / "result.json")
    if (
        source.digest(raw) != record["weights"]
        or record["tensors"] != tensor_digest(model.state_dict())
        or record["parameters"] != sum(p.numel() for p in model.parameters())
    ):
        raise ValueError(f"weights do not match {name}")
    return record


def launch(root, folder, name):
    cfg = RUNS[name]
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "anviltrace.train",
        str(root),
        str(folder / name),
        "--seed",
        str(cfg.seed),
        "--joint",
        str(cfg.joint),
    ]
    if not cfg.transport:
        cmd.append("--no-transport")
    if not (folder / name / "result.json").is_file():
        print(name, "starting", flush=True)
        subprocess.run(cmd, check=True)
    print(name, "verified", audit(folder, name)["weights"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--only", nargs="+", choices=RUNS, default=list(RUNS))
    a = p.parse_args()
    for name in a.only:
        launch(a.root, a.folder, name)


if __name__ == "__main__":
    main()
