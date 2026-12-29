"""Small loader for inference kernels compiled in the allocation's CUDA context."""

from __future__ import annotations

import ctypes
import functools
from importlib.resources import files

import torch


@functools.cache
def _load(context, device, filename, names):
    from cuda.bindings import driver, nvrtc

    from ._device import _check

    major, minor = torch.cuda.get_device_capability(device)
    src = files("anviltrace").joinpath(filename).read_bytes()
    prog = _check(nvrtc.nvrtcCreateProgram(src, filename.encode("ascii"), 0, [], []))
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
    return module, {k: _check(driver.cuModuleGetFunction(module, k.encode("ascii"))) for k in names}


def launch(filename, symbol, arrays, dimensions, jobs, lanes):
    """Launch contiguous, prevalidated tensors followed by int32 dimensions."""
    try:
        from cuda.bindings import driver
    except ImportError as exc:
        raise RuntimeError("Install anviltrace[cuda] for NVRTC inference kernels") from exc
    from ._device import _check, _tensor_context

    p = arrays[0]
    if any(a.device != p.device or not a.is_contiguous() or a.dtype != p.dtype for a in arrays):
        raise ValueError("expected contiguous launch buffers with a common dtype and device")
    names = {
        "duration.cu": ("count_grid", "streak_grid"),
        "peak.cu": ("peak_grid",),
    }[filename]
    buffers = [ctypes.c_void_p(a.data_ptr()) for a in arrays]
    args = [*buffers, *(ctypes.c_int32(i) for i in dimensions)]
    ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
    with torch.cuda.device(p.device), _tensor_context(driver, p) as ctx:
        _, kernels = _load(ctx, p.device, filename, names)
        stream = torch.cuda.current_stream(p.device)
        threads = 128
        jobs_per_block = threads // lanes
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
