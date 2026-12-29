"""Restore the selected public VIL ranges, then verify every native and pooled record."""

from __future__ import annotations

import argparse
import csv
import http.client
import io
import json
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from anviltrace import source
from anviltrace.formats import FEATURES, FRAMES, SIDE, pool

from .cohort import ARCHIVES, PRIOR, RECEIPT_HEADER, RECORDS, SPLITS, digest, inventory, receipts

SHARDS = tuple(source.Shard(*meta, "RANDOMEVENTS") for meta in ARCHIVES)
PANELS = {"development": SPLITS[:2], **{s: (s,) for s in SPLITS[2:]}}
PER_GROUP = 4
RETRY_CHUNK = source.RECORD // 2
RETRY = {408, 429, 500, 502, 503, 504}
SHAPE = (FRAMES, FEATURES, SIDE, SIDE)


class ShortBody(OSError):
    """A version-matched response ended before its advertised length."""


class Direct(urllib.request.HTTPRedirectHandler):
    """Fail closed instead of forwarding a range to a new location."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("unexpected redirect from public archive")


def read_body(res, req, shard, start, stop, deadline):
    if res.status != 206 or res.url != req.full_url:
        raise ValueError("expected a partial response from the original URL")
    expected = {
        "Content-Range": f"bytes {start}-{stop - 1}/{shard.length}",
        "Content-Length": str(stop - start),
        "ETag": f'"{shard.etag}"',
    }
    if any(res.headers.get(k) != v for k, v in expected.items()):
        raise ValueError("wrong version, range or content length")
    if res.headers.get("Content-Encoding", "identity") != "identity":
        raise ValueError("unexpected content encoding")
    data = bytearray()
    while len(data) < stop - start:
        if time.monotonic() >= deadline:
            raise TimeoutError("slow archive response")
        block = res.read1(min(1 << 20, stop - start - len(data)))
        if not block:
            raise ShortBody("truncated archive response")
        data.extend(block)
    if len(data) != stop - start or res.read(1):
        raise ValueError("extra bytes after requested range")
    return bytes(data)


def fetch(shard, start, stop):
    if shard not in SHARDS or not 0 <= start < stop <= shard.length:
        raise ValueError("invalid range or unknown archive")
    if stop - start > PER_GROUP * source.RECORD:
        raise ValueError("range too large")
    req = urllib.request.Request(
        source.BASE + "data/" + shard.key,
        headers={
            "Accept-Encoding": "identity",
            "Range": f"bytes={start}-{stop - 1}",
            "If-Match": f'"{shard.etag}"',
        },
    )
    client = urllib.request.build_opener(Direct())
    for i in range(6):
        try:
            deadline = time.monotonic() + 150
            with client.open(req, timeout=45) as res:
                return read_body(res, req, shard, start, stop, deadline)
        except (OSError, http.client.IncompleteRead, EOFError) as exc:
            if i == 5 or isinstance(exc, urllib.error.HTTPError) and exc.code not in RETRY:
                raise
            print(shard.label, start, type(exc).__name__, "retry", i + 1, flush=True)
            time.sleep(min(2**i, 16))
            retry_small = isinstance(exc, (ShortBody, TimeoutError, http.client.IncompleteRead))
            if i >= 1 and retry_small and stop - start > RETRY_CHUNK:
                # Restart a repeatedly interrupted range in at most eight
                # pieces. Every piece has its own If-Match and byte checks.
                return b"".join(
                    fetch(shard, a, min(a + RETRY_CHUNK, stop))
                    for a in range(start, stop, RETRY_CHUNK)
                )
    raise RuntimeError("retry budget exhausted")


def groups(indices):
    """Coalesce consecutive requests without ever including a held-out row."""
    a = end = None
    for i in indices:
        if a is not None and i < end:
            raise ValueError("indices must be strictly increasing")
        if a is not None and (i != end or end - a == PER_GROUP):
            yield a, end
            a = None
        if a is None:
            a = i
        end = i + 1
    if a is not None:
        yield a, end


def ensure_metadata(root, shard, ids, live):
    if live:
        for name, start, end in (("head", 0, source.HEAD), ("tail", shard.tail, shard.length)):
            path = root / shard.label / name
            if not path.exists():
                source.write(path, fetch(shard, start, end))
    head, tail = source.bookends(root, shard, ids, download=False)
    print(shard.label, "HDF5 layout and all IDs verified", digest(head + tail), flush=True)


def restore(root, cache, shard, clips, live, workers, expected):
    pending = [c.index for c in clips if not source.record(cache, shard, c.index).exists()]
    if pending and not live:
        raise FileNotFoundError(f"{len(pending)} selected records absent from cache")
    required = len(pending) * (source.RECORD + 65536) + len(clips) * int(np.prod(SHAPE))
    if shutil.disk_usage(root).free < required + 2**30:
        raise OSError("insufficient space for selected records")
    started = time.monotonic()

    def wire_path(index):
        return cache / shard.label / "wire" / f"{index:04d}.sha256"

    def retrieve(pair):
        a, b = pair
        data = fetch(shard, source.HEAD + a * source.RECORD, source.HEAD + b * source.RECORD)
        for i in range(a, b):
            raw = data[(i - a) * source.RECORD : (i + 1 - a) * source.RECORD]
            source.write(wire_path(i), (digest(raw) + "\n").encode("ascii"))
            source.encode(source.record(cache, shard, i), raw)
        return b - a

    def process(c):
        raw = source.decode(source.record(cache, shard, c.index))
        native = digest(source.hwc(raw))
        if cache == root / "native" and not expected:
            if wire_path(c.index).read_bytes() != (native + "\n").encode("ascii"):
                raise ValueError(f"source round trip failed for {c.tag}")
        if expected and expected[c.tag][0] != native:
            raise ValueError(f"source digest mismatch for {c.tag}")
        pooled = pool(raw).tobytes()
        key = digest(pooled)
        if expected and expected[c.tag][1] != key:
            raise ValueError(f"pool digest mismatch for {c.tag}")
        source.write(root / "pooled" / (c.tag + ".bin"), pooled)
        return f"{c.tag},{c.split},{native},{key}\n"

    with ThreadPoolExecutor(max_workers=workers) as executor:
        done = 0
        for i, count in enumerate(executor.map(retrieve, groups(pending))):
            done += count
            if i % 15 == 0 or done == len(pending):
                rate = done * source.RECORD / max(1e-3, time.monotonic() - started) / 1e6
                print(
                    shard.label, f"{done}/{len(pending)} new rows", f"{rate:.2f} MB/s", flush=True
                )
        return (",".join(RECEIPT_HEADER) + "\n" + "".join(executor.map(process, clips))).encode(
            "ascii"
        )


def paths(root, panel):
    name = panel + ".csv"
    return RECORDS / name, root / "receipts" / name


def compare_legacy(legacy, clips, content):
    """Authenticate reused rows against the full archive receipt from v0.1.0."""
    obj = source.TRANSFER
    archive = json.loads((PRIOR / "archives.json").read_bytes())[obj.key]
    rows = (legacy / obj.label / "rows.csv").read_bytes()
    if digest(rows) != archive["rows_sha256"]:
        raise ValueError("legacy inventory changed")
    old = list(csv.DictReader(io.StringIO(rows.decode("ascii"))))
    selected = receipts(content, clips)
    for c in clips:
        r = old[c.index]
        if (
            r["id"] != c.name
            or int(r["index"]) != c.index
            or r["missing"] != "0"
            or r["hwc_sha256"] != selected[c.tag][0]
        ):
            raise ValueError("September observation differs from original archive")


def obtain(action, root, panel, workers, legacy=None):
    if action not in {"inspect", "fetch", "verify"} or panel not in PANELS:
        raise ValueError("unknown archive operation or panel")
    if panel != "development":
        from . import lock

        lock.check()
    all_rows = inventory()
    clips = [c for c in all_rows if c.split in PANELS[panel]]
    archive = clips[0].archive
    if {c.archive for c in clips} != {archive}:
        raise ValueError("a panel must use a single archive")
    shard = SHARDS[archive - 1]
    ids = [c.name for c in all_rows if c.archive == archive]
    cache = root / "native"
    live = action != "verify"
    if legacy is not None:
        if shard != source.TRANSFER or not legacy.is_dir():
            raise ValueError("legacy reuse is available only for September")
        cache = legacy
        live = False
    root.mkdir(exist_ok=True, parents=True)
    ensure_metadata(cache, shard, ids, live)
    if action == "inspect":
        return
    public, local = paths(root, panel)
    expected = receipts(public.read_bytes(), clips) if public.is_file() else {}
    content = restore(root, cache, shard, clips, live, workers, expected)
    if legacy is not None:
        compare_legacy(legacy, clips, content)
    if expected and public.read_bytes() != content:
        raise ValueError("receipt bytes changed")
    source.write(local, content)
    print(panel, len(clips), "selected records verified", digest(content), flush=True)


def load(root, split):
    """Return only the verified clips for a single requested split."""
    if split not in SPLITS:
        raise ValueError("unknown split")
    panel = next(k for k, v in PANELS.items() if split in v)
    members = [c for c in inventory() if c.split in PANELS[panel]]
    public, local = paths(root, panel)
    raw = public.read_bytes()
    if raw != local.read_bytes():
        raise ValueError("receipt manifest mismatch")
    checks = receipts(raw, members)
    clips = [c for c in members if c.split == split]
    data = np.empty((len(clips), *SHAPE), dtype=np.uint8)
    for i, c in enumerate(clips):
        path = root / "pooled" / (c.tag + ".bin")
        if path.stat().st_size != data[i].nbytes:
            raise ValueError(f"wrong pooled length for {c.tag}")
        raw = path.read_bytes()
        if digest(raw) != checks[c.tag][1]:
            raise ValueError(f"wrong pooled checksum for {c.tag}")
        data[i].reshape(-1)[:] = np.frombuffer(raw, np.uint8)
    return clips, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inspect", "fetch", "verify"))
    p.add_argument("root", type=Path)
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    p.add_argument("--legacy", type=Path, help="Read-only v0.1.0 cache for September")
    args = p.parse_args()
    obtain(args.action, args.root, args.panel, args.workers, args.legacy)


if __name__ == "__main__":
    main()
