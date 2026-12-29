"""Exact hit counts and completed-run probabilities for all forecast cells.

Use the tensor backend for differentiable queries and arbitrary horizon
lengths. The inference-only CUDA specialization covers 12 leads and any
positive number of thresholds. Neither backend samples trajectories.
"""

from __future__ import annotations

import ctypes
import functools
import math
from importlib.resources import files

import torch
from torch import Tensor

from .arrival import Backend, _layout
from .spells import count_pmf, streak_cdf


@functools.cache
def _load(context, device):
    from cuda.bindings import driver, nvrtc

    from ._device import _check

    major, minor = torch.cuda.get_device_capability(device)
    src = files("anviltrace").joinpath("duration.cu").read_bytes()
    prog = _check(nvrtc.nvrtcCreateProgram(src, b"duration.cu", 0, [], []))
    try:
        opts = [b"--std=c++17", f"--gpu-architecture=sm_{major}{minor}".encode("ascii")]
        (code,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(code):
            log = b" " * int(_check(nvrtc.nvrtcGetProgramLogSize(prog)))
            _check(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.rstrip(b"\0").decode("utf8", errors="replace"))
        image = b" " * int(_check(nvrtc.nvrtcGetCUBINSize(prog)))
        _check(nvrtc.nvrtcGetCUBIN(prog, image))
    finally:
        _check(nvrtc.nvrtcDestroyProgram(prog))
    module = _check(driver.cuModuleLoadData(image))
    return module, {
        k: _check(driver.cuModuleGetFunction(module, k.encode("ascii")))
        for k in ("count_grid", "streak_grid")
    }


def _cuda(p, keep, length):
    if not p.is_cuda or p.shape[1] != 12 or p.dtype != torch.float32:
        raise ValueError("duration kernels need float32 CUDA tensors with 12 leads")
    if torch.is_grad_enabled() and (p.requires_grad or keep.requires_grad):
        raise ValueError("use backend='torch' to differentiate the duration law")
    b, t, k, *space = p.shape
    sites = math.prod(space)
    jobs = b * k * sites
    width = t + int(length is None)
    if max(p.numel(), width * jobs) >= 2**31:
        raise ValueError("duration grid exceeds CUDA indexing limits")
    try:
        from cuda.bindings import driver
    except ImportError as exc:
        raise RuntimeError("Install anviltrace[cuda] for the duration kernels") from exc
    from ._device import _check, _tensor_context

    p, keep = p.contiguous(), keep.contiguous()
    result = p.new_empty((b, width, k, *space))
    symbol = "count_grid" if length is None else "streak_grid"
    buffers = [ctypes.c_void_p(a.data_ptr()) for a in (p, keep, result)]
    dims = [sites, k, jobs]
    if length is not None:
        dims.append(length)
    args = [*buffers, *(ctypes.c_int32(i) for i in dims)]
    ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
    with torch.cuda.device(p.device), _tensor_context(driver, p) as ctx:
        _, kernels = _load(ctx, p.device)
        stream = torch.cuda.current_stream(p.device)
        threads = 128
        jobs_per_block = threads // 16
        _check(
            driver.cuLaunchKernel(
                kernels[symbol],
                (jobs + jobs_per_block - 1) // jobs_per_block,
                1,
                1,
                threads,
                1,
                1,
                0,
                driver.CUstream(stream.cuda_stream),
                ctypes.addressof(ptrs),
                0,
            )
        )
    return result


def _grid(p, keep, length, backend, chunk_size, validate):
    _layout(p, keep, validate)
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if backend == "cuda":
        return _cuda(p, keep, length)
    if backend != "torch":
        raise ValueError("unknown duration backend")
    b, t, k, *space = p.shape
    n = b * math.prod(space)
    probs = p.movedim((1, 2), (-2, -1)).reshape(n, t, k)
    rates = keep.movedim(1, -1).reshape(n, t - 1)
    chunks = []
    for i in range(0, n, chunk_size):
        x = probs[i : i + chunk_size]
        r = rates[i : i + chunk_size]
        chunks.append(count_pmf(x, r) if length is None else streak_cdf(x, r, length))
    return torch.cat(chunks, dim=0).reshape(b, *space, -1, k).movedim((-2, -1), (1, 2))


def count_grid(
    p: Tensor,
    keep: Tensor,
    *,
    backend: Backend = "torch",
    chunk_size: int = 1024,
    validate: bool = True,
) -> Tensor:
    """Return probability of exactly j hits for j=0..T in axis 1.

    The inputs follow arrival(p, keep). The output has shape
    [batch, T+1, threshold, *space]. chunk_size bounds the number of
    simultaneous cell queries in the tensor reference. The tensor path
    always validates individual chunks. Pass validate=False to skip the
    global value checks for trusted model outputs on the CUDA path.
    """
    return _grid(p, keep, None, backend, chunk_size, validate)


def streak_grid(
    p: Tensor,
    keep: Tensor,
    length: int,
    *,
    backend: Backend = "torch",
    chunk_size: int = 1024,
    validate: bool = True,
) -> Tensor:
    """Chance of completing a run of at least length consecutive future hits.

    Returns [batch, T, threshold, *space] prefix probabilities. A hit
    before the first lead cannot extend the run. See count_grid for
    backend, validation and chunk size conventions.
    """
    if type(length) is not int or p.ndim < 2 or not 1 <= length <= p.shape[1]:
        raise ValueError("run length must be in 1..number of leads")
    return _grid(p, keep, length, backend, chunk_size, validate)
