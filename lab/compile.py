"""Build the small import-free inference engine using Zig 0.14.1."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAGS = [
    "cc",
    "-target",
    "wasm32-freestanding",
    "-msimd128",
    "-std=c17",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-O3",
    "-ffp-contract=off",
    "-fno-math-errno",
    "-ffreestanding",
    "-fno-strict-aliasing",
    "-fno-stack-protector",
    "-nostdlib",
    "-Wl,--no-entry",
    "-Wl,--export-memory",
    "-Wl,--strip-all",
    "-Wl,-z,stack-size=131072",
]


def compile_engine(compiler, path):
    executable = shutil.which(str(compiler))
    if not executable:
        raise FileNotFoundError("Zig missing, pass --zig with the executable path")
    version = subprocess.check_output([executable, "version"], text=True).strip()
    if version != "0.14.1":
        raise ValueError("reproducing the build requires Zig 0.14.1")
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([executable, *FLAGS, "lab/engine.c", "-o", str(path)], cwd=ROOT, check=True)
    raw = path.read_bytes()
    if not raw.startswith(b"\0asm\x01\0\0\0") or len(raw) > 100000:
        raise ValueError("unrecognized WebAssembly binary")
    print("SIMD128 engine", len(raw), "bytes")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--zig", default=os.environ.get("ZIG", "zig"))
    a = p.parse_args()
    compile_engine(a.zig, a.destination)


if __name__ == "__main__":
    main()
