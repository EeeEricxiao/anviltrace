"""Fold BatchNorm and tile output channels for the standalone WebAssembly runtime."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
from torch import nn

from anviltrace import source
from anviltrace.model import Conv
from anviltrace.weights import restore

FLOATS = 711672
HEADER = struct.Struct("<4sIII32s")


def layers(model):
    """Return convolution pairs in execution order, including the final bias."""
    trunk = model.backbone
    wrapped = []
    for entry in trunk.modules():
        if isinstance(entry, Conv):
            if entry[0].bias is not None or not isinstance(entry[1], nn.BatchNorm2d):
                raise ValueError("unexpected block")
            wrapped.append((entry[0], entry[1]))
    wrapped.append((trunk.out, None))
    if [m for m in trunk.modules() if isinstance(m, nn.Conv2d)] != [m for m, _ in wrapped]:
        raise ValueError("some layers have no exported parameters")
    return wrapped


def fold(conv, norm):
    """Fold in float64 once, then round each coefficient to float32."""
    w = conv.weight.detach().cpu().double().numpy()
    if norm is None:
        return w, conv.bias.detach().cpu().double().numpy()
    if norm.training:
        raise ValueError("fold in evaluation mode")
    gamma, beta, mean, var = [
        x.detach().cpu().double().numpy()
        for x in (norm.weight, norm.bias, norm.running_mean, norm.running_var)
    ]
    scale = gamma / np.sqrt(var + norm.eps)
    return w * scale[:, None, None, None], beta - mean * scale


def layout(w, b):
    out, inp, kx, ky = w.shape
    n = (-out) % 8
    pad = np.pad(w, ((0, n), (0, 0), (0, 0), (0, 0)))
    # [output tile, row, col, input, 8 outputs], followed by that layer's bias.
    kernel = pad.reshape(-1, 8, inp, kx, ky).transpose(0, 3, 4, 2, 1)
    return np.concatenate([kernel.ravel(), np.pad(b, (0, n))]).astype("<f4")


def pack(raw):
    model = restore(raw)
    network = layers(model)
    data = np.concatenate([layout(*fold(*pair)) for pair in network]).astype("<f4")
    if data.size != FLOATS or not np.isfinite(data).all():
        raise ValueError("unexpected parameter count or values")
    return (
        HEADER.pack(b"AVM1", 1, len(network), FLOATS, bytes.fromhex(source.digest(raw)))
        + data.tobytes()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = pack(a.source.read_bytes())
    source.write(a.output, result)
    print(HEADER.unpack_from(result)[:4], len(result), source.digest(result))


if __name__ == "__main__":
    main()
