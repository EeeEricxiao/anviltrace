"""Verify archive shape, byte limits, trusted templates, version and payload integrity."""

import gzip
import io
import json
import zipfile
import zlib

import pytest

from anviltrace import __version__
from lab import markup
from study.package import archive
from tools import release


def test_release_version_and_manifest_shape():
    assert release.VERSION == __version__
    assert len(set(release.ASSETS)) == 5
    assert (
        release.checksums({"different": b"a", "also": b"b"})
        == (release.sha(b"b") + "  also\n" + release.sha(b"a") + "  different\n").encode()
    )
    with pytest.raises(ValueError, match="commit ID"):
        release.manifest("main", {k: b"" for k in release.ASSETS})
    with pytest.raises(ValueError, match="five payloads"):
        release.manifest("a" * 40, {})


def test_unpacked_payloads_have_only_sorted_flat_files():
    files = {"z": b"data", "a": b"abc"}
    assert release.unpack(archive(files)) == files
    for name in ("../weights", "sub/data", "a:b", "link"):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            item = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            item.external_attr = (0o120777 if name == "link" else 0o100644) << 16
            z.writestr(item, b"unused")
        with pytest.raises(ValueError):
            release.unpack(buffer.getvalue())


@pytest.mark.parametrize("mode", ["compressed", "time", "order", "count"])
def test_foreign_zip_layout_is_rejected(mode):
    buf = io.BytesIO()
    names = (
        ["b", "a"]
        if mode == "order"
        else [f"file{i:02}" for i in range(33 if mode == "count" else 1)]
    )
    with zipfile.ZipFile(buf, "w") as z:
        for name in names:
            item = zipfile.ZipInfo(name, (1981 if mode == "time" else 1980, 1, 1, 0, 0, 0))
            item.external_attr = 0o100644 << 16
            item.compress_type = (
                zipfile.ZIP_DEFLATED if mode == "compressed" else zipfile.ZIP_STORED
            )
            z.writestr(item, b"tiny")
    with pytest.raises(ValueError):
        release.unpack(buf.getvalue())


def test_one_gzip_frame_with_exact_decoded_content():
    plain = b"table" * 1000
    compressed = gzip.compress(plain)
    digest = release.sha(plain)
    release.packed(compressed, len(plain), digest)
    for data in (
        compressed[:-1],
        compressed + b"x",
        compressed + gzip.compress(b""),
        gzip.compress(b"table" * 1001),
        gzip.compress(b"other" * 1000),
    ):
        with pytest.raises((ValueError, zlib.error)):
            release.packed(data, len(plain), digest)


def test_release_detects_stale_model_notes_and_modified_weights(monkeypatch, tmp_path):
    files = {f"w{i}.safetensors": bytes([i]) for i in range(9)}
    catalog = json.dumps(
        {"weights": {k.split(".")[0]: release.sha(v) for k, v in files.items()}}
    ).encode()
    files.update(
        {
            "README.md": f"# AnvilTrace {release.VERSION} study weights\n".encode(),
            "LICENSE": b"terms",
            "study.json": catalog,
        }
    )
    files["SHA256SUMS"] = release.checksums(files)
    path = tmp_path / "src" / "anviltrace" / "assets"
    path.mkdir(parents=True)
    (path / "study.json").write_bytes(catalog)
    (tmp_path / "LICENSE").write_bytes(files["LICENSE"])
    monkeypatch.setattr(release, "ROOT", tmp_path)
    release.weights(files)
    altered = {**files, "w1.safetensors": b"different"}
    with pytest.raises(ValueError, match="weight digest"):
        release.weights(altered)
    old = {**files, "README.md": b"stale"}
    old["SHA256SUMS"] = release.checksums({k: v for k, v in old.items() if k != "SHA256SUMS"})
    with pytest.raises(ValueError, match="stale"):
        release.weights(old)
    with pytest.raises(ValueError, match="incomplete"):
        release.weights({**files, "extra": b""})


def test_trusted_markup_distinguishes_offline_policy_assets_and_version():
    parity = json.loads((release.STUDY / "parity.json").read_bytes())
    pages = dict(markup.pages({"unit.avz": b"abc"}, [], 1, 0, parity["model_sha256"], __version__))
    offline, online = pages["AnvilTrace.html"], pages["site/index.html"]
    assert b"connect-src 'none'" in offline and b"connect-src 'self'" in online
    assert b'asset-unit.avz">YWJj</script>' in offline and b'asset-unit.avz"></script>' in online
    for page in (offline, online):
        assert f"MIT · {release.VERSION}</span>".encode() in page
        assert b"{{ASSETS}}" not in page
    with pytest.raises(ValueError):
        list(markup.pages({}, [], 0, 0, "foreign", __version__))
