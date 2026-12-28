import numpy as np
import torch

from anviltrace.predict import asset, digest
from anviltrace.weights import restore
from lab.export import FLOATS, HEADER, layers, pack


def test_folded_network_layout_and_exact_fingerprint():
    raw = asset("main-4357.safetensors").read_bytes()
    net = restore(raw)
    export = pack(raw)
    assert HEADER.unpack_from(export) == (b"AVM1", 1, 27, FLOATS, bytes.fromhex(digest(raw)))
    weights = np.frombuffer(export, offset=HEADER.size, dtype="<f4")
    assert weights.size == FLOATS and np.isfinite(weights).all()
    rng = torch.Generator().manual_seed(1987)
    cursor = 0
    for conv, norm in layers(net):
        o, i, k, _ = conv.weight.shape
        stride = conv.stride
        co = ((o + 7) // 8) * 8
        last = cursor + co * i * k * k
        w = (
            weights[cursor:last]
            .reshape(-1, k, k, i, 8)
            .transpose(0, 4, 3, 1, 2)
            .reshape(co, i, k, k)
        )
        b = weights[last : last + co]
        cursor = last + co
        assert np.all(w[o:] == 0) and np.all(b[o:] == 0)
        x = torch.randn(1, i, 12, 12, generator=rng)
        truth = conv(x)
        if norm is not None:
            truth = norm(truth)
        got = torch.nn.functional.conv2d(
            x, torch.tensor(w[:o]), torch.tensor(b[:o]), stride, conv.padding
        )
        torch.testing.assert_close(got, truth, atol=6e-5, rtol=1e-5)
    assert cursor == len(weights)
