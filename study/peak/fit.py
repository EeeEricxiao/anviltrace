"""Select the ridge on December 2018 and refit each adjustment on 2018 alone."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from anviltrace import source
from anviltrace.catalog import PRIMARY, PROFILES
from anviltrace.conditioning import MAX_LOG_SPAN, NAMES, context
from anviltrace.formats import CUTS, ORIGINS, SIDE
from anviltrace.peak import peak_pmf
from anviltrace.predict import asset
from anviltrace.weights import restore
from study import runtime
from study.plan import encode

from . import obtain, solve
from .cohort import COHORT_SHA, EXPECTED, RECORDS, digest

BATCH = 16
METHODS = {"global": 1, "context": len(NAMES)}
NETWORK = PROFILES[PRIMARY].sha256


def model(device):
    raw = asset(PRIMARY + ".safetensors").read_bytes()
    if digest(raw) != NETWORK:
        raise ValueError("wrong base model")
    return restore(raw).to(device)


def examples(forecast, history, future):
    design = context(history)
    q = peak_pmf(forecast.point, forecast.keep)
    cuts = future.new_tensor(CUTS)
    peak = (future.amax(1)[..., None] >= cuts).sum(-1)
    return solve.Block(
        design.reshape(-1, len(NAMES)),
        q.movedim(1, -1).reshape(-1, len(CUTS) + 1).contiguous(),
        peak.reshape(-1),
    )


def make_blocks(net, root, split, device):
    if split not in {"fit", "select"}:
        raise ValueError("2018 development only")
    clips, data = obtain.load(root, split)
    parts = []
    fingerprint = hashlib.sha256()
    missed = total = 0
    for origin, sl, history, future in runtime.blocks(data, device, BATCH):
        prediction = net(history, backend=runtime.backend(device))
        part = examples(prediction, history, future)
        parts.append(part)
        n, zero = part.facts()
        total += n
        missed += zero
        for value, layout in ((part.x, "<f8"), (part.q, "<f8"), (part.y, "u1")):
            fingerprint.update(value.cpu().numpy().astype(layout, copy=False).tobytes())
        if sl.start == 0:
            print(split, "origin", origin, flush=True)
    if len(clips) != EXPECTED[split] or total != len(clips) * len(ORIGINS) * SIDE**2:
        raise ValueError("wrong development population")
    info = {
        "examples_sha256": fingerprint.hexdigest(),
        "clips": len(clips),
        "cells": total,
        "zero_support": missed,
    }
    print(split, info, flush=True)
    return parts, info


def estimation(parts, d, ridge):
    beta, trace = solve.fit(parts, d, ridge)
    if trace[-1]["gradient_max"] > 1e-8:
        raise RuntimeError("gradient tolerance not met")
    return beta, {"ridge": ridge, "coefficients": beta.tolist(), "trace": trace}


def search(fit, select, method):
    size = METHODS[method]
    candidates = []
    for ridge in solve.RIDGE:
        beta, record = estimation(fit, size, ridge)
        record["fit"] = solve.rank_score(fit, beta)
        record["select"] = solve.rank_score(select, beta)
        candidates.append(record)
        print(method, ridge, len(record["trace"]), record["select"], flush=True)
    best = solve.choose(candidates)
    all_parts = fit + select
    beta, final = estimation(all_parts, size, best)
    final["development"] = solve.rank_score(all_parts, beta)
    print(method, "refit", best, len(final["trace"]), final["development"], flush=True)
    return {"grid": candidates, "final": final}


@torch.inference_mode()
def train(root, device):
    net = model(device)
    fit, a = make_blocks(net, root, "fit", device)
    select, b = make_blocks(net, root, "select", device)
    zero = fit[0].q.new_zeros(1, len(CUTS) + 1)
    raw = {"fit": solve.rank_score(fit, zero), "select": solve.rank_score(select, zero)}
    print("raw", raw, flush=True)
    return {
        "network_sha256": NETWORK,
        "cohort_sha256": COHORT_SHA,
        "receipts_sha256": digest((RECORDS / "development.csv").read_bytes()),
        "features": NAMES,
        "max_log_span": MAX_LOG_SPAN,
        "batch": BATCH,
        "backend": runtime.backend(device),
        "populations": {"fit": a, "select": b},
        "raw": raw,
        "adjustments": {name: search(fit, select, name) for name in METHODS},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    data = encode(train(args.root, runtime.configure(args.cpu)))
    source.write(args.output, data)
    print("fit SHA-256", digest(data), flush=True)


if __name__ == "__main__":
    main()
