"""Compare continuous-band cell queries on exactly the same WASM raw forecasts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from anviltrace import conditioning, peak, source
from anviltrace.formats import ORIGINS
from study.peak import cohort, lock, scores

from . import fetch

HERE = Path(__file__).resolve().parent
MODES = ("context", "global", "demo")
LENGTHS = (1, 2, 3, 4, 6, 12)


def read(module, network, folder):
    program = HERE / "peak.check.mjs"
    proc = subprocess.run(
        ["node", str(program), str(module), str(network), str(folder)],
        check=True,
        capture_output=True,
        timeout=300,
    )
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    base = fetch.records()
    case_ids = {v["id"] for v in base}
    expected = {(name, t) for name in case_ids for t in ORIGINS}
    if {(r["id"], r["origin"]) for r in rows} != expected:
        raise ValueError("missing parity issues")
    ids = {(r["id"], r["origin"], r["i"]) for r in rows}
    if len(ids) != len(rows) or not all(0 <= i < 9216 for _, _, i in ids):
        raise ValueError("invalid parity cells")
    for name, t in expected:
        if any((name, t, i) not in ids for i in (0, 95, 48 * 97, 95 * 96, 9215, 3129)):
            raise ValueError("missing coordinate probe")
    return base, rows


def design(base, rows, folder):
    features = {}
    for spec in base:
        name = spec["id"]
        raw = (folder / (name + ".avc")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["clip"]:
            raise ValueError("bad parity clip")
        clip = torch.from_numpy(np.frombuffer(raw, np.uint8).copy().reshape(49, 2, 96, 96))
        for t in ORIGINS:
            features[name, t] = conditioning.context(clip[t - 12 : t + 1][None]).view(-1, 8)
    return torch.stack([features[r["id"], r["origin"]][r["i"]] for r in rows])


def fitted(x, mode):
    if mode == "demo":
        w = x.new_ones((len(x), 7))
        w[:, 6] = 0.25
        return w
    fit = json.loads((cohort.RECORDS / "fit.json").read_bytes())
    beta = x.new_tensor(fit["adjustments"][mode]["final"]["coefficients"])
    return conditioning.bounded(x[:, : len(beta)] @ beta)[0]


def compare(p, keep, w, js):
    if js.shape != (len(p), 6, 69) or not np.isfinite(js).all():
        raise ValueError("invalid parity array")
    steps = js[:, :, 0]
    if any(set(row) != set(LENGTHS) for row in steps):
        raise ValueError("missing run lengths")
    result = peak.reweight(p, keep, w)
    run = torch.zeros_like(result.point)
    for n in LENGTHS:
        candidate = peak.streak_cdf(p, keep, w, n)
        run = torch.where(torch.from_numpy(steps == n)[:, None], candidate, run)
    first = torch.diff(result.cdf, dim=1, prepend=torch.zeros_like(result.cdf[:, :1]))
    expected = (
        torch.cat(
            [
                result.point,
                result.cdf,
                first,
                run,
                peak.count_pmf(p, keep, w),
                result.peak[:, :, None].expand(-1, -1, 6),
            ],
            dim=1,
        )
        .transpose(1, 2)
        .numpy()
    )
    error = np.abs(expected - js[:, :, 1:])
    if not np.isfinite(error).all() or error.max() > 2e-12:
        raise ValueError(f"peak parity discrepancy {error.max()}")
    return float(error.max()), error.size


@torch.inference_mode()
def check(module, network, folder):
    frozen = lock.check()
    base, rows = read(module, network, folder)
    x = design(base, rows, folder)
    p = torch.tensor([r["point"] for r in rows], dtype=torch.float64).reshape(-1, 12, 6)
    r = torch.tensor([z["keep"] for z in rows], dtype=torch.float64)
    result = {}
    for mode in MODES:
        values = []
        for row in rows:
            tests = row["tests"]
            if tuple(v["mode"] for v in tests) != MODES:
                raise ValueError("missing adjustment")
            values.append(tests[MODES.index(mode)]["values"])
        errors = []
        count = 0
        for left in range(0, len(p), 48):
            part = slice(left, left + 48)
            error, n = compare(p[part], r[part], fitted(x[part], mode), np.asarray(values[part]))
            errors.append(error)
            count += n
        result[mode] = {"max_abs": max(errors), "entries": count}
    return {
        "freeze_sha256": frozen,
        "engine_sha256": cohort.digest(module.read_bytes()),
        "peak_js_sha256": cohort.digest((HERE / "peak.js").read_bytes()),
        "clips": len(base),
        "issues": len(base) * len(ORIGINS),
        "cell_issues": len(rows),
        "results": result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wasm", type=Path)
    p.add_argument("network", type=Path)
    p.add_argument("examples", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    result = check(args.wasm, args.network, args.examples)
    print(result)
    if args.output:
        source.write(args.output, scores.encode(result))


if __name__ == "__main__":
    main()
