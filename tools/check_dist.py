"""Compare a wheel and source archive against this checkout with the standard library."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def clean(name):
    path = PurePosixPath(name)
    if (
        not name
        or name != path.as_posix()
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or ":" in name
    ):
        raise ValueError("unexpected archive path")
    return name


def entries(path):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as bundle:
            for info in bundle.infolist():
                if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("unexpected link or directory in wheel")
                yield clean(info.filename), bundle.read(info)
    else:
        prefix = path.name.removesuffix(".tar.gz") + "/"
        with tarfile.open(path, "r:gz") as bundle:
            for item in bundle:
                if not item.isfile() or not item.name.startswith(prefix):
                    raise ValueError("unexpected source archive member")
                yield clean(item.name[len(prefix) :]), bundle.extractfile(item).read()


def read(path):
    files = {}
    for name, raw in entries(path):
        if name in files:
            raise ValueError("duplicate member " + name)
        files[name] = raw
    return files


def file_set(folder):
    return {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
    }


def verify_record(wheel, record):
    checks = {}
    for name, digest, size in csv.reader(io.StringIO(wheel[record].decode("utf-8"))):
        if name in checks:
            raise ValueError("duplicate RECORD entry")
        checks[name] = (digest, size)
    expected = {}
    for name, raw in wheel.items():
        value = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode("ascii").rstrip("=")
        expected[name] = ("sha256=" + value, str(len(raw))) if name != record else ("", "")
    if checks != expected:
        raise ValueError("wheel RECORD is inconsistent")


def check(folder):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    base = project["name"] + "-" + project["version"]
    wheel = read(folder / (base + "-py3-none-any.whl"))
    src = read(folder / (base + ".tar.gz"))
    dist = base + ".dist-info/"
    verify_record(wheel, dist + "RECORD")
    code = file_set("src/anviltrace")
    expected = {name.removeprefix("src/"): name for name in code}
    expected.update({"anviltrace/assets/DATA.md": "DATA.md", dist + "licenses/LICENSE": "LICENSE"})
    generated = {dist + k for k in ["METADATA", "WHEEL", "RECORD", "entry_points.txt"]}
    if set(wheel) != set(expected) | generated:
        raise ValueError(f"wheel contents differ {set(wheel) ^ (set(expected) | generated)}")
    for key, name in expected.items():
        if (ROOT / name).read_bytes() != wheel[key]:
            raise ValueError("changed wheel member " + key)
    required = code | {"LICENSE", "pyproject.toml", ".gitignore", ".gitattributes"}
    required.update(p.name for p in ROOT.glob("*.md"))
    for name in ["tests", "study", "docs", "examples", "lab", "tools"]:
        required.update(file_set(name))
    if set(src) != required | {"PKG-INFO"}:
        raise ValueError(f"source contents differ {set(src) ^ (required | {'PKG-INFO'})}")
    for name in required:
        if (ROOT / name).read_bytes() != src[name]:
            raise ValueError("changed source member " + name)
    for meta in [wheel[dist + "METADATA"], src["PKG-INFO"]]:
        info = BytesParser().parsebytes(meta)
        if (
            info["Name"] != project["name"]
            or info["Version"] != project["version"]
            or info["License-Expression"] != "MIT"
        ):
            raise ValueError("package metadata disagreement")
    if b"anviltrace = anviltrace.cli:main" not in wheel[dist + "entry_points.txt"]:
        raise ValueError("missing console entry point")
    print("Verified", len(wheel), "wheel members and", len(src), "source members")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
