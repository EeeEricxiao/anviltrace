"""NVRTC specialization. The public tensor reference has no CUDA imports."""

from __future__ import annotations

import ctypes
import functools
import math
from contextlib import contextmanager
from importlib.resources import files

import torch
from torch.autograd.function import once_differentiable


def _check(reply):
    code, *values = reply
    if int(code):
        raise RuntimeError(f"CUDA call failed ({code!r})")
    return values[0] if values else None


@functools.cache
def _load(ctx, device):
    from cuda.bindings import driver, nvrtc

    major, minor = torch.cuda.get_device_capability(device)
    binary = b"\n".join(
        files("anviltrace").joinpath(n).read_bytes() for n in ("rank.cu", "transport.cu")
    )
    prog = _check(nvrtc.nvrtcCreateProgram(binary, b"rank.cu", 0, [], []))
    options = [b"--std=c++17", f"--gpu-architecture=sm_{major}{minor}".encode("ascii")]
    try:
        (code,) = nvrtc.nvrtcCompileProgram(prog, len(options), options)
        if int(code):
            log = b" " * int(_check(nvrtc.nvrtcGetProgramLogSize(prog)))
            _check(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.rstrip(b"\0").decode("utf8", errors="replace"))
        image = b" " * int(_check(nvrtc.nvrtcGetCUBINSize(prog)))
        _check(nvrtc.nvrtcGetCUBIN(prog, image))
    finally:
        _check(nvrtc.nvrtcDestroyProgram(prog))
    module = _check(driver.cuModuleLoadData(image))
    kernels = {
        n: _check(driver.cuModuleGetFunction(module, n.encode("ascii")))
        for n in ("crossings", "pullback", "advect", "adjoint")
    }
    return module, kernels


@contextmanager
def _tensor_context(driver, tensor):
    # A PyTorch autograd worker can have a current stream but no current
    # driver context. Borrow the allocation's context just for this launch.
    owning = _check(
        driver.cuPointerGetAttribute(
            driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_CONTEXT,
            driver.CUdeviceptr(tensor.data_ptr()),
        )
    )
    if not int(owning):
        raise RuntimeError("CUDA buffer has no owning context")
    pushed = int(owning) != int(_check(driver.cuCtxGetCurrent()))
    if pushed:
        _check(driver.cuCtxPushCurrent(owning))
    try:
        yield int(owning)
    finally:
        if pushed:
            _check(driver.cuCtxPopCurrent())


def _launch(name, p, keep, *arrays):
    try:
        from cuda.bindings import driver
    except ImportError as exc:
        raise RuntimeError("Install anviltrace[cuda] to use the optional NVRTC kernel") from exc
    if name in {"advect", "adjoint"}:
        if keep.ndim != 5 or keep.shape[2] != 7 or not p.is_cuda:
            raise ValueError("invalid transport input")
        b, t, _, h, w = keep.shape
        jobs = b * t * h * w
        if (
            p.shape != (b, 3, 7, h, w)
            or min(b, t, h, w) <= 0
            or max(p.numel(), keep.numel()) >= 2**31
        ):
            raise ValueError("invalid transport bank or index overflow")
        mix = (b, t, 4, h, w)
        xy = (b, t, 2, h, w)
        want = [mix, xy, keep.shape]
        if name == "adjoint":
            want.extend([keep.shape, mix, xy])
        integers = [t, h, w, jobs]
    elif name in {"crossings", "pullback"}:
        sites = math.prod(p.shape[3:])
        jobs = p.shape[0] * 6 * sites
        if not p.is_cuda or p.ndim < 3 or p.shape[1:3] != (12, 6) or not 0 < p.numel() < 2**31:
            raise ValueError("wrong CUDA probability shape or index overflow")
        if keep.shape != (p.shape[0], 11, *p.shape[3:]):
            raise ValueError("wrong retention shape")
        want = (
            [p.shape]
            if name == "crossings"
            else [p.shape, p.shape, p.shape, (len(p), 11, 6, *p.shape[3:])]
        )
        integers = [sites, jobs]
    else:
        raise ValueError("unknown CUDA symbol")
    if [tuple(x.shape) for x in arrays] != want:
        raise ValueError("wrong launch buffers")
    args = []
    for tensor in (p, keep, *arrays):
        if tensor.device != p.device or tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError("CUDA expects contiguous float32 buffers on one device")
        args.append(ctypes.c_void_p(tensor.data_ptr()))
    args.extend(ctypes.c_int32(i) for i in integers)
    ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
    with torch.cuda.device(p.device), _tensor_context(driver, p) as context:
        stream = torch.cuda.current_stream(p.device)
        _, kernels = _load(context, p.device)
        threads = 128
        _check(
            driver.cuLaunchKernel(
                kernels[name],
                (jobs + threads - 1) // threads,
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


class FirstHit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, keep):
        out = torch.empty_like(p)
        _launch("crossings", p, keep, out)
        ctx.save_for_backward(p, keep, out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        p, keep, out = ctx.saved_tensors
        dp = torch.empty_like(p)
        dr = p.new_empty(len(p), 11, 6, *p.shape[3:])
        _launch("pullback", p, keep, out, grad.contiguous(), dp, dr)
        return dp, dr.sum(dim=2)


class Transport(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, q, w, coords):
        out = torch.empty_like(q)
        _launch("advect", bank, q, w, coords, out)
        ctx.save_for_backward(bank, q, w, coords)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        bank, q, w, coords = ctx.saved_tensors
        dq, dw, dxy = [torch.empty_like(x) for x in (q, w, coords)]
        _launch("adjoint", bank, q, w, coords, grad.contiguous(), dq, dw, dxy)
        return None, dq, dw, dxy
