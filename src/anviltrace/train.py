"""Reproducible training from validated, per-event caches. No network access."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save

from . import panel, source
from .formats import CUTS, HISTORY, SIDE, STEPS
from .model import AnvilTrace

WEIGHTS = (1.0, 1.0, 1.5, 2.0, 2.5, 4.0)


@dataclass(frozen=True)
class Recipe:
    seed: int = 4357
    steps: int = 12000
    batch: int = 16
    lr: float = 0.002
    transport: bool = True
    joint: float = 1.0
    ema: float = 0.01

    def __post_init__(self):
        if (
            self.steps < 10
            or self.batch < 1
            or not 0 < self.lr < 1
            or not 0 < self.ema <= 1
            or not 0 <= self.joint <= 4
        ):
            raise ValueError("invalid recipe")


def schedule(recipe: Recipe, n: int):
    rng = np.random.default_rng(recipe.seed)
    count = recipe.steps * recipe.batch
    # Shuffle whole event epochs. Each event gets a random origin and one
    # of eight joint transformations applied to every history and target.
    event = np.concatenate([rng.permutation(n) for _ in range(math.ceil(count / n))])[:count]
    starts = rng.integers(0, 25, count)
    transform = rng.integers(0, 8, count)
    items = np.stack((event, starts, transform), axis=1)
    warm = min(recipe.steps // 10, 500)
    i = np.arange(1, recipe.steps + 1)
    cosine = 0.5 + 0.5 * np.cos(np.pi * np.maximum(0, i - warm) / (recipe.steps - warm))
    rates = np.minimum(i / warm, 1) * (0.04 + 0.96 * cosine) * recipe.lr
    return items.reshape(recipe.steps, recipe.batch, 3).astype(np.int64), rates.astype(np.float32)


def squares(side=SIDE):
    a = np.arange(side**2).reshape(side, side)
    all_views = [np.rot90(y, k) for y in (a, a.T) for k in range(4)]
    return np.stack(all_views).reshape(8, -1).astype(np.int64)


def select_batch(data, code, times, symmetry):
    ids, starts, aug = code.unbind(1)
    b = len(code)
    clip = data[ids[:, None], starts[:, None] + times]
    _, s, c, h, w = clip.shape
    perm = symmetry[aug].unsqueeze(1).expand(-1, s * c, -1)
    transformed = clip.view(b, s * c, h * w).gather(2, perm).view_as(clip)
    return transformed[:, :HISTORY], transformed[:, HISTORY:, 0]


def loss_terms(result, truth, levels, weights):
    threshold = levels.view(1, 1, -1, 1, 1)
    observed = truth[:, :, None] >= threshold
    any_hit = truth.cummax(dim=1).values[:, :, None] >= threshold
    labels = observed.sum(dim=2, keepdim=True)
    # Proper scores for each scan and for each cumulative exceedance.
    likelihood = result.category.gather(2, labels)
    nll = -likelihood.clamp_min(1e-8).log().mean()
    instant = ((result.point - observed.float()).square() * weights).mean() * len(CUTS)
    passage = ((result.cdf - any_hit.float()).square() * weights).mean() * len(CUTS)
    return nll, instant, passage


def tensor_digest(state):
    h = hashlib.sha256()
    for k in sorted(state):
        v = state[k].detach().contiguous().cpu().numpy()
        h.update(f"{k} {v.dtype} {list(v.shape)}\n".encode("ascii"))
        h.update(v.tobytes())
    return h.hexdigest()


def setup(seed, device):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_bf16_supported():
            raise ValueError("training uses bfloat16 convolutions on this GPU")


class Step:
    """One static-shape batch. All captured tensors have stable addresses."""

    def __init__(self, recipe, data, device):
        self.cfg = recipe
        self.device = device
        self.gpu = device.type == "cuda"
        self.backend = "cuda" if self.gpu else "torch"
        self.net = AnvilTrace(transport=recipe.transport).to(
            device, memory_format=torch.channels_last
        )
        self.net.train()
        self.ema = copy.deepcopy(self.net).requires_grad_(False).eval()
        self.data = data
        self.code = torch.zeros((recipe.batch, 3), device=device, dtype=torch.long)
        self.lr = torch.zeros((), device=device)
        self.symmetry = torch.from_numpy(squares()).to(device)
        self.times = torch.arange(HISTORY + STEPS, device=device)
        self.weights = torch.tensor(WEIGHTS, device=device).view(1, 1, -1, 1, 1)
        self.opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.lr if self.gpu else recipe.lr,
            betas=(0.9, 0.99),
            weight_decay=0.01,
            fused=self.gpu,
            capturable=self.gpu,
        )
        self.smooth = []
        self.counters = []
        for a, b in zip(
            self.ema.state_dict().values(), self.net.state_dict().values(), strict=True
        ):
            (self.smooth if a.is_floating_point() else self.counters).append((a, b))

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        history, truth = select_batch(self.data, self.code, self.times, self.symmetry)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
            prediction = self.net(history, backend=self.backend)
        ce, point, first = loss_terms(prediction, truth, self.net.levels, self.weights)
        cost = 0.35 * ce + point + self.cfg.joint * first
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=self.gpu)
        self.opt.step()
        with torch.no_grad():
            for a, b in self.smooth:
                a.lerp_(b, self.cfg.ema)
            for a, b in self.counters:
                a.copy_(b)
        return torch.stack(
            [cost.detach(), ce.detach(), point.detach(), first.detach(), norm.detach()]
        )


@torch.inference_mode()
def assess(model, events, device, backend, batch=8):
    # A fixed validation monitor. The full benchmark uses all three origins.
    totals = torch.zeros(7, device=device, dtype=torch.float64)
    levels = model.levels.view(1, 1, -1, 1, 1)
    for block in events.split(batch):
        history = block[:, :HISTORY]
        future = block[:, HISTORY : HISTORY + STEPS, 0]
        out = model(history, backend=backend)
        y = (future[:, :, None] >= levels).float()
        passage = y.cummax(dim=1).values
        pers = (history[:, -1:, 0:1] >= levels).float()

        def error(a, b):
            return (a - b).square().mean()

        stats = torch.stack(
            [
                error(out.point, y),
                error(out.cdf, passage),
                error(pers, y),
                error(pers, passage),
                error(1 - (1 - out.point).cumprod(dim=1), passage),
                error(out.point.cummax(dim=1).values, passage),
                out.keep.mean(),
            ]
        )
        totals += stats.double() * len(block)
    return (totals / len(events)).tolist()


def run(root, output, recipe, device, *, pilot=False, monitor=128, interval=500, graph=True):
    if output.exists():
        raise FileExistsError("select a new run directory")
    if interval < 1 or monitor <= 0:
        raise ValueError("invalid monitoring interval or panel")
    output.mkdir(parents=True)
    setup(recipe.seed, device)
    if graph and device.type != "cuda":
        raise ValueError("CUDA graphs need a CUDA device")
    events, values = panel.load(root, "train", shards=[1] if pilot else None)
    if pilot:
        # Development smoke test only. These events all belong to training.
        mask = np.asarray([e.first.isoformat()[:10] < "2017-06-28" for e in events])
        watch = values[~mask]
        values = values[mask]
        selected = [e.name for i, e in enumerate(events) if mask[i]]
        observed = [e.name for i, e in enumerate(events) if not mask[i]]
    else:
        selected = [e.name for e in events]
        validation, validation_data = panel.load(root, "validation")
        idx = np.linspace(0, len(validation) - 1, min(monitor, len(validation)), dtype=int)
        watch = validation_data[idx]
        observed = [validation[i].name for i in idx]
        del validation_data
    if set(selected) & set(observed):
        raise ValueError("overlapping monitor")
    schedule_np, rates_np = schedule(recipe, len(selected))
    runtime = {
        "torch": str(torch.__version__),
        "device": str(device),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    metadata = {
        "config": asdict(recipe),
        "runtime": runtime,
        "graph": graph,
        "pilot": pilot,
        "training": selected,
        "monitor": observed,
        "interval": interval,
        "training_sha256": source.digest(values),
        "monitor_sha256": source.digest(watch),
        "schedule_sha256": source.digest(schedule_np),
        "rates_sha256": source.digest(rates_np),
    }
    source.write(
        output / "recipe.json", (json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode()
    )
    print(runtime, asdict(recipe), "events", len(selected), len(observed), flush=True)
    archive = torch.from_numpy(values).to(device)
    check = torch.from_numpy(watch).to(device)
    del watch, values
    codes = torch.from_numpy(schedule_np).to(device)
    rates = torch.from_numpy(rates_np).to(device)
    step = Step(recipe, archive, device)
    log = torch.zeros((recipe.steps, 5), device=device)
    cg = torch.cuda.CUDAGraph() if graph else None
    started = time.perf_counter()
    headers = [
        "step",
        "cost",
        "ce",
        "point",
        "arrival",
        "grad_norm",
        "val_point",
        "val_arrival",
        "val_persist_point",
        "val_persist_arrival",
        "val_independent",
        "val_frozen",
        "retention",
    ]
    last = 0
    captured = None
    with (output / "curve.csv").open("x", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers)
        for j in range(recipe.steps):
            step.code.copy_(codes[j])
            step.lr.copy_(rates[j])
            if device.type == "cpu":
                step.opt.param_groups[0]["lr"] = float(rates_np[j])
            if cg is not None and j >= 5:
                if j == 5:
                    with torch.cuda.graph(cg, stream=torch.cuda.current_stream()):
                        captured = step.step()
                cg.replay()
                out = captured
            else:
                out = step.step()
            log[j].copy_(out)
            if (j + 1) % interval == 0 or j == recipe.steps - 1 or j == 9:
                stats = log[last : j + 1].double().mean(dim=0).tolist()
                last = j + 1
                scores = assess(step.ema, check, device, step.backend)
                line = [*stats, *scores]
                if not all(math.isfinite(x) for x in line):
                    raise RuntimeError("nonfinite training or monitor value")
                writer.writerow([last, *[f"{x:.9g}" for x in line]])
                f.flush()
                print(
                    last,
                    f"{time.perf_counter() - started:.2f}s",
                    " ".join(f"{x:.5f}" for x in line),
                    flush=True,
                )
    state = {k: v.detach().contiguous().cpu() for k, v in step.ema.state_dict().items()}
    params = tensor_digest(state)
    weights = save(state)
    source.write(output / "model.safetensors", weights)
    result = {
        "weights": source.digest(weights),
        "tensors": params,
        "loss_series": source.digest(log.cpu().numpy()),
        "parameters": sum(v.numel() for v in step.net.parameters()),
    }
    source.write(
        output / "result.json", (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
    )
    print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--no-transport", action="store_true")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=4357)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--joint", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.01)
    p.add_argument("--interval", type=int, default=500)
    p.add_argument("--monitor", type=int, default=128)
    args = p.parse_args()
    cfg = Recipe(
        seed=args.seed,
        steps=args.steps,
        batch=args.batch,
        lr=args.lr,
        transport=not args.no_transport,
        joint=args.joint,
        ema=args.ema,
    )
    if args.cpu:
        run(
            args.root,
            args.output,
            cfg,
            torch.device("cpu"),
            pilot=args.pilot,
            interval=args.interval,
            monitor=args.monitor,
            graph=False,
        )
    else:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            run(
                args.root,
                args.output,
                cfg,
                torch.device("cuda"),
                pilot=args.pilot,
                interval=args.interval,
                monitor=args.monitor,
                graph=not args.eager,
            )
        stream.synchronize()


if __name__ == "__main__":
    main()
