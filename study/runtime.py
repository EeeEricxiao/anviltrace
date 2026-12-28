"""Study inference helpers. Every method sees the same issue-time information."""

from __future__ import annotations

import torch

from anviltrace.formats import CUTS, HISTORY, ORIGINS, STEPS
from anviltrace.weights import load_model

from .plan import RUNS


def configure(cpu):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cpu" if cpu else "cuda")


def backend(device):
    return "cuda" if device.type == "cuda" else "torch"


def path(folder, name):
    # Use either the release bundle or the output of the training plan.
    flat = folder / f"{name}.safetensors"
    run = folder / name / "model.safetensors"
    if flat.exists() and run.exists():
        raise ValueError("ambiguous weights directory")
    return flat if flat.exists() else run


def network(folder, name, device, sha256=None):
    return load_model(path(folder, name), transport=RUNS[name].transport, sha256=sha256).to(device)


def blocks(values, device, batch):
    if batch < 1 or not len(values):
        raise ValueError("empty evaluation")
    for origin in ORIGINS:
        for i in range(0, len(values), batch):
            sl = slice(i, min(i + batch, len(values)))
            arr = values[sl, origin + 1 - HISTORY : origin + 1 + STEPS]
            tensor = torch.from_numpy(arr).to(device)
            yield origin, sl, tensor[:, :HISTORY], tensor[:, HISTORY:, 0]


def indicators(future, levels=CUTS):
    cuts = future.new_tensor(levels).view(1, 1, -1, 1, 1)
    y = future.unsqueeze(2) >= cuts
    hit = future.cummax(dim=1).values.unsqueeze(2) >= cuts
    return y.float(), hit.float()
