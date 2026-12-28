"""Multiscale radar model with backward trajectories and an innovation component."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .arrival import Backend, arrival
from .formats import CUTS, HISTORY, STEPS


class Forecast(NamedTuple):
    # Ordered categories sum to one. Threshold index zero starts at level 16.
    category: Tensor
    point: Tensor
    keep: Tensor
    cdf: Tensor
    offset: Tensor
    weights: Tensor


def reference_mix(bank: Tensor, q: Tensor, w: Tensor, coords: Tensor) -> Tensor:
    """Gather three fixed histograms. Missing bilinear corners use the local innovation."""
    b, t, c, h, x = q.shape
    # Mask the valid fraction explicitly instead of copying an edge storm out of frame.
    raw = bank.reshape(b, 3 * c, h, x)
    raw = torch.cat((raw, torch.ones_like(raw[:, :1])), dim=1)
    grid = coords.permute(0, 1, 3, 4, 2).reshape(b, t * h, x, 2)
    norm = (grid + 0.5) * grid.new_tensor([2 / x, 2 / h]) - 1
    samples = F.grid_sample(raw, norm, mode="bilinear", padding_mode="zeros", align_corners=False)
    values = samples.reshape(b, 3 * c + 1, t, h, x).transpose(1, 2)
    mixture = values[:, :, :-1].reshape(b, t, 3, c, h, x)
    valid = values[:, :, -1:]
    fallback = w[:, :, :1] + (1 - valid) * w[:, :, 1:].sum(dim=2, keepdim=True)
    return q * fallback + (mixture * w[:, :, 1:, None]).sum(dim=2)


def mix(bank: Tensor, q: Tensor, w: Tensor, coords: Tensor, backend: Backend = "torch") -> Tensor:
    if bank.requires_grad:
        raise ValueError("the observation bank must be constant")
    if q.ndim != 5 or q.shape[2] != 7 or not q.numel():
        raise ValueError("expected seven innovation categories")
    b, t, _, h, x = q.shape
    shapes = [(b, 3, 7, h, x), (b, t, 4, h, x), (b, t, 2, h, x)]
    for a, shape in zip((bank, w, coords), shapes, strict=True):
        if a.shape != shape or a.dtype != q.dtype or a.device != q.device:
            raise ValueError("mixture buffers do not match")
    if not q.is_floating_point():
        raise ValueError("expected floating probabilities")
    if backend == "torch":
        return reference_mix(bank, q, w, coords)
    if backend != "cuda" or not q.is_cuda or q.dtype != torch.float32:
        raise ValueError("expected torch or the float32 CUDA backend")
    from ._device import Transport

    return Transport.apply(*(a.contiguous() for a in (bank, q, w, coords)))


class Conv(nn.Sequential):
    def __init__(self, c, d, k=3, s=1, activated=True):
        layers = [
            nn.Conv2d(c, d, k, s, padding=(k - 1) // 2, bias=False),
            nn.BatchNorm2d(d, eps=1e-4),
        ]
        if activated:
            layers.append(nn.ReLU())
        super().__init__(*layers)


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pair = nn.Sequential(Conv(c, c), Conv(c, c, activated=False))
        nn.init.constant_(self.pair[1][1].weight, 0.5)

    def forward(self, x):
        return F.relu(self.pair(x) + x)


class Decode(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.lift = Conv(c, d, k=1, activated=False)
        self.refine = Residual(d)

    def forward(self, x, skip):
        y = F.interpolate(self.lift(x), scale_factor=2, mode="nearest")
        return self.refine(F.relu(y + skip))


class Backbone(nn.Module):
    """Four resolutions. The coarsest features summarize a 32 km neighborhood per pixel."""

    def __init__(self, channels=(24, 40, 64, 96)):
        super().__init__()
        a, b, c, d = channels
        self.stem = nn.Sequential(Conv(HISTORY * 2 + len(CUTS), a), Residual(a))
        self.second = nn.Sequential(Conv(a, b, 2, 2), Residual(b))
        self.third = nn.Sequential(Conv(b, c, 2, 2), Residual(c), Residual(c))
        self.low = nn.Sequential(Conv(c, d, 2, 2), Residual(d), Residual(d))
        self.up3 = Decode(d, c)
        self.up2 = Decode(c, b)
        self.up1 = Decode(b, a)
        self.merge = Conv(a, 64)
        self.out = nn.Conv2d(64, 4 + STEPS * (7 + 4) + STEPS - 1, kernel_size=1)
        self.init_heads()

    @torch.no_grad()
    def init_heads(self):
        # Begin with short translations, a broad prior over echo intensities and
        # less transport at longer leads. All head biases are trainable.
        self.out.weight.mul_(0.15)
        self.out.weight[:4].mul_(0.2)
        bias = self.out.bias
        bias.zero_()
        cls, blend, keep = torch.split(bias[4:], [STEPS * 7, STEPS * 4, STEPS - 1])
        cls.view(STEPS, 7)[:] = torch.tensor([0.70, 0.17, 0.065, 0.025, 0.018, 0.015, 0.007]).log()
        t = torch.linspace(0, 1, STEPS)
        blend.view(STEPS, 4)[:] = torch.stack(
            (-0.3 + 1.8 * t, 0.7 - 4 * t, 0.2 - 2 * t, -1 + 1.5 * t), dim=-1
        )
        keep.fill_(1.0)

    def forward(self, inputs):
        a = self.stem(inputs)
        b = self.second(a)
        c = self.third(b)
        d = self.low(c)
        x = self.up1(self.up2(self.up3(d, c), b), a)
        return self.out(self.merge(x))


def features(history: Tensor, levels: Tensor) -> tuple[Tensor, Tensor]:
    """Past peak and mean, plus the six final-scan indicators."""
    b, t, c, h, x = history.shape
    above = (history[:, -1, 0:1] >= levels).float()
    inputs = torch.cat((history.reshape(b, t * c, h, x).float() / 127.0, above), dim=1)
    # The local histogram uses the same category boundaries as the output.
    bins = torch.cat((1 - above[:, 0:1], above[:, :-1] - above[:, 1:], above[:, -1:]), dim=1)
    bank = torch.stack(
        (
            bins,
            F.avg_pool2d(bins, 3, 1, 1, count_include_pad=False),
            F.avg_pool2d(bins, 7, 1, 3, count_include_pad=False),
        ),
        dim=1,
    )
    return inputs, bank


def pixel_grid(h: int, w: int, device) -> Tensor:
    y, x = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    return torch.stack((x, y)).float().reshape(1, 1, 2, h, w)


class AnvilTrace(nn.Module):
    """Forecast [B,13,2,H,W] uint8 SEVIR histories with H and W divisible by eight."""

    def __init__(self, *, transport: bool = True):
        super().__init__()
        self.transport = transport
        self.backbone = Backbone()
        self.register_buffer(
            "levels", torch.tensor(CUTS, dtype=torch.uint8).view(1, 6, 1, 1), persistent=False
        )
        self.register_buffer(
            "time",
            torch.arange(1, STEPS + 1, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, history: Tensor, *, backend: Backend = "torch") -> Forecast:
        if (
            history.ndim != 5
            or history.shape[1:3] != (HISTORY, 2)
            or history.dtype != torch.uint8
            or min(history.shape) <= 0
            or history.shape[-1] % 8
            or history.shape[-2] % 8
        ):
            raise ValueError("expected uint8 [batch,13,2,height,width] with spatial multiples of 8")
        b, _, _, h, x = history.shape
        inputs, bank = features(history, self.levels)
        logits = self.backbone(inputs.contiguous(memory_format=torch.channels_last)).float()
        with torch.autocast(device_type=logits.device.type, enabled=False):
            move, cls, blend, renew = torch.split(
                logits, [4, 7 * STEPS, 4 * STEPS, STEPS - 1], dim=1
            )
            keep = renew.sigmoid()
            v = 2.5 * move[:, :2].tanh()
            curve = move[:, 2:].tanh()
            lead = self.time.view(1, STEPS, 1, 1, 1)
            offset = lead * (v[:, None] + (lead / STEPS) * curve[:, None])
            weights = blend.reshape(b, STEPS, 4, h, x).softmax(dim=2)
            q = cls.reshape(b, STEPS, 7, h, x).softmax(dim=2)
            if self.transport:
                coords = pixel_grid(h, x, history.device) + offset
                category = mix(bank, q, weights, coords, backend)
            else:
                category = q
                offset = torch.zeros_like(offset)
                weights = torch.zeros_like(weights)
                weights[:, :, 0] = 1
            # Sum from the strongest class to protect small tail probabilities.
            c = category[:, :, 1:].flip(2).cumsum(dim=2).flip(2)
            p = c.clamp(0.0, 1.0)
            cdf = arrival(p, keep, backend=backend, validate=False)
            return Forecast(category, p, keep, cdf, offset, weights)
