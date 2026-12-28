"""Read selected SEVIR VIL archives with bounded memory.

The source objects are uncompressed, row-contiguous HDF5. Store each record
losslessly in time-major order and keep both HDF5 bookends. Replaying a shard
recovers every byte of the original S3 object including the ID table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zstandard as zstd

BASE = "https://sevir.s3.us-west-2.amazonaws.com/"
HEAD = 2048
SIZE = 384
FRAMES = 49
RECORD = SIZE * SIZE * FRAMES
PART = 8 * 2**20
CATALOG_SHA = "3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57"
CATALOG_SIZE = 33_838_047
CATALOG_TAG = "f3bca535d25b6733647d45e27b59ed41-5"


@dataclass(frozen=True)
class Shard:
    label: str
    count: int
    length: int
    etag: str
    family: str = "STORMEVENTS"

    @property
    def key(self):
        year, dates = self.label.split("-", 1)
        return f"vil/{year}/SEVIR_VIL_{self.family}_{year}_{dates}.h5"

    @property
    def tail(self):
        return HEAD + self.count * RECORD


SHARDS = (
    Shard("2017-0101_0630", 193, 1394497418, "f4e6968b688731478d90b6d6f5dae457-167"),
    Shard("2017-0701_1231", 685, 4949371586, "738881bf5ccd7a8a371b84d24e1b503e-591"),
    Shard("2018-0101_0630", 793, 5729709818, "2bcd1db8e5489dab4127f55edb3f4703-684"),
    Shard("2018-0701_1231", 847, 6119878934, "f884cc39ce97503df5d4545320a6d1aa-730"),
    Shard("2019-0101_0630", 851, 6148780350, "6d6aa64570442bcdc542e5a17b38ef97-733"),
    Shard("2019-0701_1231", 541, 3908920610, "7ad3bee3d643e24caf95943a91c0d74e-466"),
)
TRANSFER = Shard(
    "2019-0901_1231", 2239, 16177589614, "2e79e0247dcc133c0d44c4c8cea755c5-1929", "RANDOMEVENTS"
)
ALL = (*SHARDS, TRANSFER)
BY_NAME = {s.key: s for s in ALL}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    """Atomic create with no clobber on Windows and POSIX filesystems."""
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.stat().st_size != len(data) or path.read_bytes() != data:
            raise ValueError(f"different existing file {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.close()
            if os.name == "nt":
                # Windows rename fails rather than replacing an existing target.
                tmp.rename(path)
            else:
                os.link(tmp, path)
        finally:
            out.close()
            tmp.unlink(missing_ok=True)


def fetch(key, etag, size, start=0, stop=None, attempts=6):
    """Read an exact half-open byte interval of a named, version-pinned object."""
    end = size if stop is None else stop
    if not 0 <= start < end <= size or end - start > 64 * 2**20:
        raise ValueError("invalid range")
    if key != "CATALOG.csv" and key.removeprefix("data/") not in BY_NAME:
        raise ValueError("unknown object")
    tag = f'"{etag}"'
    headers = {"If-Match": tag, "Accept-Encoding": "identity"}
    partial = (start, end) != (0, size)
    if partial:
        headers["Range"] = f"bytes={start}-{end - 1}"
    req = urllib.request.Request(BASE + key, headers=headers)
    for attempt in range(attempts):
        try:
            deadline = time.monotonic() + 150
            with urllib.request.urlopen(req, timeout=45) as res:
                if res.url != req.full_url or res.status != (206 if partial else 200):
                    raise ValueError("unexpected response")
                if res.headers.get("ETag") != tag:
                    raise ValueError("source object changed")
                if (
                    partial
                    and res.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{size}"
                ):
                    raise ValueError("unrecognized byte range")
                wire = bytearray()
                while len(wire) <= end - start:
                    # Per-socket timeouts alone allow a trickling response to
                    # hold a worker indefinitely. Check between buffered reads.
                    if time.monotonic() > deadline:
                        raise TimeoutError("slow object range")
                    chunk = res.read1(min(1 << 20, end - start + 1 - len(wire)))
                    if not chunk:
                        break
                    wire.extend(chunk)
                if len(wire) != end - start:
                    raise OSError("short body")
                return bytes(wire)
        except (OSError, EOFError, http.client.IncompleteRead) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in {
                408,
                429,
                500,
                502,
                503,
                504,
            }:
                raise
            if attempt + 1 == attempts:
                raise
            print(key, start, type(exc).__name__, "retry", attempt + 1, flush=True)
            time.sleep(min(2**attempt, 20))
    raise RuntimeError("empty attempt budget")


def catalog(root, download=False, *, transfer=False):
    f = root / "CATALOG.csv"
    if not f.exists() and download:
        raw = fetch("CATALOG.csv", CATALOG_TAG, CATALOG_SIZE)
        if digest(raw) != CATALOG_SHA:
            raise ValueError("invalid catalog download")
        write(f, raw)
    if f.stat().st_size != CATALOG_SIZE or digest(f.read_bytes()) != CATALOG_SHA:
        raise ValueError("invalid SEVIR catalog")
    shards = (TRANSFER,) if transfer else SHARDS
    names = {s.key for s in shards}
    with f.open(encoding="utf-8", newline="") as records:
        rows = [
            r for r in csv.DictReader(records) if r["img_type"] == "vil" and r["file_name"] in names
        ]
    if len(rows) != sum(s.count for s in shards):
        raise ValueError("unexpected population")
    if not transfer and len({r["id"] for r in rows}) != len(rows):
        raise ValueError("unexpected storm identifier collision")
    pattern = r"R[0-9]{14}" if transfer else r"S[0-9]{6}"
    rows.sort(key=lambda r: (r["file_name"], int(r["file_index"])))
    for (key, pos), r in zip(
        ((s.key, i) for s in shards for i in range(s.count)), rows, strict=True
    ):
        if (
            r["file_name"] != key
            or int(r["file_index"]) != pos
            or not re.fullmatch(pattern, r["id"])
            or (r["size_x"], r["size_y"]) != ("384", "384")
        ):
            raise ValueError("catalog index mismatch")
    return rows


def chw(raw):
    if len(raw) != RECORD:
        raise ValueError("wrong VIL byte count")
    return np.frombuffer(raw, dtype=np.uint8).reshape(SIZE, SIZE, FRAMES).transpose(2, 0, 1).copy()


def hwc(x):
    if x.shape != (FRAMES, SIZE, SIZE) or x.dtype != np.uint8:
        raise ValueError("wrong VIL array layout")
    return x.transpose(1, 2, 0).tobytes()


def record(root, shard, index):
    if not 0 <= index < shard.count:
        raise ValueError("index outside shard")
    return root / shard.label / f"{index:04d}.zst"


def decode(path):
    if path.stat().st_size > RECORD + 65536:
        raise ValueError("oversize compressed record")
    data = path.read_bytes()
    h = zstd.get_frame_parameters(data)
    if h.content_size != RECORD or h.window_size > RECORD or not h.has_checksum:
        raise ValueError("unexpected compressed frame")
    raw = zstd.ZstdDecompressor().decompress(data, allow_extra_data=False)
    if len(raw) != RECORD:
        raise ValueError("incomplete compressed record")
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAMES, SIZE, SIZE)


def encode(path, raw):
    data = chw(raw)
    buffer = zstd.ZstdCompressor(level=2, write_checksum=True).compress(data)
    write(path, buffer)


def bookends(root, shard, ids, download):
    """Open only the HDF5 metadata. Reject any change to the pinned layout."""
    import h5py

    pieces = {}
    for name, start, end in (("head", 0, HEAD), ("tail", shard.tail, shard.length)):
        path = root / shard.label / name
        if download and not path.exists():
            write(path, fetch("data/" + shard.key, shard.etag, shard.length, start, end))
        if path.stat().st_size != end - start:
            raise ValueError("wrong metadata length")
        pieces[name] = path.read_bytes()

    class Shell(io.BytesIO):
        def seek(self, off, whence=0):
            if whence == os.SEEK_END:
                return super().seek(shard.length + off)
            return super().seek(off, whence)

        def readinto(self, dest):
            addr = self.tell()
            if shard.tail <= addr < shard.length:
                data = pieces["tail"][addr - shard.tail : addr - shard.tail + len(dest)]
                dest[: len(data)] = data
                self.seek(addr + len(data))
                return len(data)
            return super().readinto(dest)

    with h5py.File(Shell(pieces["head"]), "r") as f:
        if set(f) != {"vil", "id"}:
            raise ValueError("unexpected HDF5 dataset")
        d = f["vil"]
        if (d.id.get_offset(), d.chunks, d.dtype, d.shape) != (
            HEAD,
            None,
            np.uint8,
            (shard.count, SIZE, SIZE, FRAMES),
        ):
            raise ValueError("noncontiguous or wrong source layout")
        if f["id"][:].astype(str).tolist() != ids:
            raise ValueError("HDF5 event identifiers disagree with catalog")
    return pieces["head"], pieces["tail"]


class Multipart:
    """Recompute the S3 multipart entity tag and a full SHA-256 in one pass."""

    def __init__(self):
        self.sha = hashlib.sha256()
        self.block = bytearray()
        self.parts = []
        self.count = 0

    def feed(self, raw):
        self.count += len(raw)
        self.sha.update(raw)
        offset = 0
        while offset < len(raw):
            n = min(PART - len(self.block), len(raw) - offset)
            self.block.extend(raw[offset : offset + n])
            offset += n
            if len(self.block) == PART:
                self.parts.append(hashlib.md5(self.block, usedforsecurity=False).digest())
                self.block.clear()

    def etag(self):
        parts = self.parts.copy()
        if self.block:
            parts.append(hashlib.md5(self.block, usedforsecurity=False).digest())
        value = hashlib.md5(b"".join(parts), usedforsecurity=False).hexdigest()
        return f"{value}-{len(parts)}"


def download_records(root, shard, workers, group):
    remaining = []
    for start in range(0, shard.count, group):
        left, right = start, min(shard.count, start + group)
        while left < right and record(root, shard, left).exists():
            left += 1
        while left < right and record(root, shard, right - 1).exists():
            right -= 1
        if left < right:
            remaining.append((left, right))
    started = time.monotonic()
    done = 0
    lock = threading.Lock()

    def chunk(interval):
        nonlocal done
        a, b = interval
        block = fetch(
            "data/" + shard.key,
            shard.etag,
            shard.length,
            HEAD + a * RECORD,
            HEAD + b * RECORD,
        )
        for k in range(a, b):
            raw = block[(k - a) * RECORD : (k - a + 1) * RECORD]
            path = record(root, shard, k)
            if not path.exists():
                encode(path, raw)
            elif hwc(decode(path)) != raw:
                raise ValueError(f"record mismatch {k}")
        with lock:
            done += b - a
            if done % (group * 12) == 0 or done <= group:
                rate = (done * RECORD / 1e6) / max(1e-6, time.monotonic() - started)
                print(shard.label, done, f"new records, {rate:.2f} MB/s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(chunk, remaining):
            pass


def verify(root, shard, ids, head, tail):
    h = Multipart()
    h.feed(head)
    receipts = []
    for i, name in enumerate(ids):
        data = decode(record(root, shard, i))
        raw = hwc(data)
        h.feed(raw)
        receipts.append(f"{i},{name},{digest(raw)},{int(np.count_nonzero(data == 255))}\n")
    h.feed(tail)
    if h.etag() != shard.etag or h.count != shard.length:
        raise ValueError("reconstructed object does not match pinned S3 entity tag")
    key = h.sha.hexdigest()
    content = "index,id,hwc_sha256,missing\n" + "".join(receipts)
    write(root / shard.label / "rows.csv", content.encode("ascii"))
    write(root / shard.label / "SHA256", (key + "\n").encode("ascii"))
    print(shard.label, len(receipts), h.count, key, flush=True)
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("catalog", "inspect", "fetch", "verify"))
    p.add_argument("root", type=Path)
    p.add_argument("--shards", type=int, nargs="+", choices=range(1, 8), default=[1])
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    p.add_argument("--group", type=int, choices=range(1, 9), default=4)
    args = p.parse_args()
    live = args.action != "verify"
    rows = catalog(args.root, live)
    if 7 in args.shards:
        rows.extend(catalog(args.root, transfer=True))
    if args.action == "catalog":
        print(len(rows), "selected VIL records")
        return
    for idx in dict.fromkeys(args.shards):
        shard = ALL[idx - 1]
        ids = [r["id"] for r in rows if r["file_name"] == shard.key]
        head, tail = bookends(args.root, shard, ids, live)
        print(shard.label, "HDF5 layout and IDs verified", len(ids), flush=True)
        if args.action == "inspect":
            continue
        if args.action == "fetch":
            download_records(args.root, shard, args.workers, args.group)
        verify(args.root, shard, ids, head, tail)


if __name__ == "__main__":
    main()
