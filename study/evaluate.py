"""Measure the frozen networks and controls on all three issue times per record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from anviltrace import panel, source
from anviltrace.arrival import arrival
from anviltrace.formats import ORIGINS

from . import flow, metrics, plan, runtime, tune

BASE = Path(__file__).resolve().parent / "records"
CONTROLS = ("persistence", "advection", "climate", "calibrated")
EXTRA = ("independent", "shared", *(f"constant-{s}" for s in plan.SEEDS))
POINT = (*CONTROLS, *plan.RUNS, "mixture")
FIRST = (*POINT, *EXTRA)
TASKS = {"point": POINT, "first": FIRST, "time": FIRST}


def calibration(info, weights):
    if tuple(info["grid"]) != plan.GRID or set(info["models"]) != set(plan.CALIBRATE):
        raise ValueError("calibration design mismatch")
    result = {}
    for name, entry in info["models"].items():
        if entry["sha256"] != weights[name]:
            raise ValueError("mismatched calibrated model")
        if entry["rate"] != tune.decision(entry["by_level"])["rate"]:
            raise ValueError("wrong validation optimum")
        result[name] = entry["rate"]
    return result


def fitted(folder, records, device):
    lock = plan.read(records / "fit.json")
    weights = lock["weights"]
    if set(weights) != set(plan.RUNS):
        raise ValueError("wrong weight set")
    networks = {n: runtime.network(folder, n, device, weights[n]) for n in plan.RUNS}
    control = (records / "flow.bin").read_bytes()
    if source.digest(control) != lock["flow"]:
        raise ValueError("wrong flow calibration")
    counts = flow.unpack(control)
    tune_bytes = (records / "tuning.json").read_bytes()
    if source.digest(tune_bytes) != lock["tuning"]:
        raise ValueError("wrong rank calibration")
    rates = calibration(json.loads(tune_bytes), weights)
    return networks, flow.Control(counts), rates


def simple(scores, current, history, control):
    device = history.device
    scores.score("persistence", "point", current)
    scores.score("persistence", "first", current)
    for task, avg in zip(("point", "first"), control.climate, strict=True):
        scores.score("climate", task, torch.from_numpy(avg).to(device))
    controls = [control(a) for a in history.cpu().numpy()]
    trace, point, cdf = (
        torch.from_numpy(np.stack(z)).to(device) for z in zip(*controls, strict=True)
    )
    raw, top = runtime.indicators(trace)
    scores.score("advection", "point", raw)
    scores.score("advection", "first", top)
    scores.score("calibrated", "point", point)
    scores.score("calibrated", "first", cdf)


def neural(scores, history, networks, rates, backend):
    members = []
    for name, model in networks.items():
        result = model(history, backend=backend)
        point = result.point
        scores.score(name, "point", point)

        def constant(rate, shape=result.keep, p=point):
            return arrival(p, torch.full_like(shape, rate), backend=backend, validate=False)

        if name.startswith("instant-"):
            # There was no gradient for this model's rank logits.
            scores.score(name, "first", constant(rates[name]))
            continue
        scores.score(name, "first", result.cdf)
        if name.startswith("main-"):
            seed = name.split("-")[1]
            scores.score(f"constant-{seed}", "first", constant(rates[name]))
            members.append((point, result.cdf))
        if name == plan.PRIMARY:
            scores.score("independent", "first", constant(0.0))
            scores.score("shared", "first", point.cummax(dim=1).values)

    # Average the three distributions, not logits or retention parameters.
    if len(members) != len(plan.SEEDS):
        raise ValueError("incomplete mixture")
    for task, tensors in zip(("point", "first"), zip(*members, strict=True), strict=True):
        scores.score("mixture", task, torch.stack(tensors).mean(dim=0))


@torch.inference_mode()
def run(
    events, values, fitted_models, device, batch, *, log_every=25, reliability=metrics.RELIABILITY
):
    flow.single_thread()
    networks, control, rates = fitted_models
    backend = runtime.backend(device)
    scores = metrics.Measures(events, reliability=reliability)
    for j, (origin, sl, x, y) in enumerate(runtime.blocks(values, device, batch)):
        current = runtime.indicators(x[:, -1:, 0])[0]
        point, hit = runtime.indicators(y)
        scores.begin(origin, sl, current, point, hit)
        simple(scores, current, x, control)
        neural(scores, x, networks, rates, backend)
        if log_every and (j + 1) % log_every == 0:
            print(origin, sl.stop, "of", len(events), flush=True)
    if set(scores.case) != {f"{task}/{name}" for task, names in TASKS.items() for name in names}:
        raise ValueError("incomplete design")
    scores.check()
    return scores


def measure(root, folder, split, output, device, batch, records=BASE):
    objects = fitted(folder, records, device)
    events, values = panel.load(root, split)
    table = panel.event_csv(panel.panel(root, transfer=split == "transfer"))
    known = records / ("transfer.csv" if split == "transfer" else "events.csv")
    if table != known.read_bytes():
        raise ValueError("population mismatch")
    scores = run(events, values, objects, device, batch)
    files = scores.save(output)
    result = {
        "split": split,
        "events": len(events),
        "origins": list(ORIGINS),
        "pooled_sha256": source.digest(values),
        "inventory_sha256": source.digest(table),
        "fit_sha256": source.digest((records / "fit.json").read_bytes()),
        "files": files,
        "averages": {k: float(v.mean()) for k, v in scores.case.items()},
        "batch": batch,
        "backend": runtime.backend(device),
    }
    source.write(output / "summary.json", plan.encode(result))
    print(split, len(events), flush=True)
    for key in sorted(scores.case):
        if key.startswith("first/"):
            print(key, metrics.precise(scores.case[key].mean()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=("validation", "test", "transfer"))
    p.add_argument("output", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batch", type=int, default=12)
    a = p.parse_args()
    measure(a.root, a.folder, a.split, a.output, runtime.configure(a.cpu), a.batch)


if __name__ == "__main__":
    main()
