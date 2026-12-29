"""Assemble a release into a new directory or verify it against a trusted source checkout.

Verification uses only the standard library and does not execute any downloaded code.
Run from the checkout root with `python -m tools.release --help`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tomllib
import zipfile
import zlib
from pathlib import Path

from lab import markup

from . import check_dist

ROOT = check_dist.ROOT
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
BASE = f"anviltrace-{VERSION}"
WHEEL = BASE + "-py3-none-any.whl"
SOURCE = BASE + ".tar.gz"
MODELS = BASE + "-models.zip"
SITE = BASE + "-site.zip"
OFFLINE = "AnvilTrace.html"
MANIFEST = "release-manifest.json"
SUMS = "SHA256SUMS"
ASSETS = (WHEEL, SOURCE, MODELS, SITE, OFFLINE)
STUDY = ROOT / "study" / "records"
PEAK = ROOT / "study" / "peak" / "records"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checksums(files):
    return "".join(f"{sha(v)}  {k}\n" for k, v in sorted(files.items())).encode("ascii")


def unpack(data):
    """Read only the expected flat, stored ZIP format without extracting members."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries = z.infolist()
        if len(entries) > 32 or sum(i.file_size for i in entries) > len(data):
            raise ValueError("unexpected archive size")
        values = {}
        for item in entries:
            name = check_dist.clean(item.filename)
            if (
                "/" in name
                or name in values
                or item.compress_type != zipfile.ZIP_STORED
                or item.external_attr >> 16 != 0o100644
                or item.date_time != (1980, 1, 1, 0, 0, 0)
            ):
                raise ValueError("expected regular, unique, stored ZIP members")
            values[name] = z.read(item)
        if list(values) != sorted(values):
            raise ValueError("unordered archive")
        return values


def weights(files):
    raw = (ROOT / "src" / "anviltrace" / "assets" / "study.json").read_bytes()
    catalog = json.loads(raw)["weights"]
    if (
        len(catalog) != 9
        or files.get("study.json") != raw
        or files.get("LICENSE") != (ROOT / "LICENSE").read_bytes()
    ):
        raise ValueError("wrong weight catalog or license")
    expected = {key + ".safetensors": digest for key, digest in catalog.items()}
    if set(files) != set(expected) | {"README.md", "LICENSE", "study.json", SUMS}:
        raise ValueError("incomplete weight bundle")
    for name, digest in expected.items():
        if sha(files[name]) != digest:
            raise ValueError(f"weight digest differs for {name}")
    if files[SUMS] != checksums({k: v for k, v in files.items() if k != SUMS}):
        raise ValueError("inconsistent weight checksums")
    if not files["README.md"].startswith(f"# AnvilTrace {VERSION} study weights\n".encode()):
        raise ValueError("stale weight instructions")


def packed(data, size, expected):
    """Bound decompression and require one complete gzip member."""
    reader = zlib.decompressobj(31)
    payload = reader.decompress(data, size + 1)
    if (
        len(payload) != size
        or not reader.eof
        or reader.unused_data
        or reader.unconsumed_tail
        or sha(payload) != expected
    ):
        raise ValueError("incomplete, oversized or different browser data")


def site(files, offline):
    parity = json.loads((STUDY / "parity.json").read_bytes())
    if (
        sha(files["network.avm"]) != parity["exported_sha256"]
        or sha(files["engine.wasm"]) != parity["wasm_sha256"]
    ):
        raise ValueError("wrong browser engine or network")
    cases = json.loads((STUDY / "examples.json").read_bytes())
    for panel in ("test", "transfer"):
        rows = json.loads((STUDY / panel / "examples.json").read_bytes())["cases"]
        cases.extend(markup.public_case(r) for r in rows)
    tables = json.loads((ROOT / "lab" / "tables.json").read_bytes())
    clips = {r["id"] + ".avz": r["clip"] for r in cases}
    order = ("engine.wasm", "network.avm", *clips, "study.avz", "peak.avz")
    expected = set(order)
    if len(clips) != 10 or set(files) != expected | {"index.html"}:
        raise ValueError("incomplete or unexpected site files")
    for name, row in tables.items():
        packed(files[name], row["bytes"], row["sha256"])
    for name, digest in clips.items():
        packed(files[name], 49 * 2 * 96 * 96, digest)
    assets = {k: files[k] for k in order}
    pages = markup.pages(
        assets,
        cases,
        tables["study.avz"]["bytes"],
        tables["peak.avz"]["bytes"],
        parity["model_sha256"],
        VERSION,
    )
    for name, html in pages:
        if html != (offline if name == OFFLINE else files["index.html"]):
            raise ValueError(f"{name} differs from the trusted templates and assets")


def manifest(commit, files):
    if not re.fullmatch("[0-9a-f]{40}", commit) or set(files) != set(ASSETS):
        raise ValueError("expected a commit ID and all five payloads")
    weights(unpack(files[MODELS]))
    assets = unpack(files[SITE])
    site(assets, files[OFFLINE])
    result = {
        "commit": commit,
        "repository": PROJECT["urls"]["Repository"],
        "tag": "v" + VERSION,
        "study_freeze_sha256": sha((STUDY / "freeze.json").read_bytes()),
        "peak_freeze_sha256": sha((PEAK / "freeze.json").read_bytes()),
        "peak_fit_sha256": sha((PEAK / "fit.json").read_bytes()),
        "files": {k: {"size": len(v), "sha256": sha(v)} for k, v in files.items()},
        "site": {k: sha(v) for k, v in assets.items()},
    }
    return (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("ascii")


def verify(folder, commit=None):
    files = {name: (folder / name).read_bytes() for name in (*ASSETS, MANIFEST)}
    if (folder / SUMS).read_bytes() != checksums(files):
        raise ValueError("release checksums differ")
    raw = files.pop(MANIFEST)
    reported = json.loads(raw)["commit"]
    if raw != manifest(commit or reported, files):
        raise ValueError("release manifest mismatch")
    check_dist.check(folder)
    print("Verified", VERSION, reported, "9 weights, 15 site files, offline HTML and checksums")


def assemble(folder, commit, dist, demo, models):
    from study.package import archive, payload

    check_dist.check(dist)
    sub = demo / "site"
    files = {
        WHEEL: (dist / WHEEL).read_bytes(),
        SOURCE: (dist / SOURCE).read_bytes(),
        MODELS: archive(payload(models)),
        SITE: archive({p.name: p.read_bytes() for p in sub.iterdir()}),
        OFFLINE: (demo / OFFLINE).read_bytes(),
    }
    files[MANIFEST] = manifest(commit, files)
    files[SUMS] = checksums(files)
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        with (folder / name).open("xb") as target:
            target.write(data)
    verify(folder, commit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("lab", help="Check the built split site and offline page").add_argument(
        "directory", type=Path
    )
    for cmd in ("verify", "assemble"):
        option = sub.add_parser(cmd)
        option.add_argument("directory", type=Path)
        option.add_argument("--commit", required=cmd == "assemble", help="Full source revision")
        if cmd == "assemble":
            for key in ("dist", "demo", "models"):
                option.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    if a.mode == "lab":
        site(
            {p.name: p.read_bytes() for p in (a.directory / "site").iterdir()},
            (a.directory / OFFLINE).read_bytes(),
        )
        print("Verified both HTML templates, engine, network, ten clips and two study tables")
    elif a.mode == "assemble":
        assemble(a.directory, a.commit, a.dist, a.demo, a.models)
    else:
        verify(a.directory, a.commit)


if __name__ == "__main__":
    main()
