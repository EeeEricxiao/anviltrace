"""Pack verified Safetensors into a deterministic, platform-independent archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

from anviltrace import __version__, source
from anviltrace.catalog import PROFILES
from anviltrace.ensemble import weight_path
from anviltrace.predict import asset

from . import freeze


def payload(folder):
    freeze.check(models=folder)
    contents = {
        "LICENSE": (freeze.ROOT / "LICENSE").read_bytes(),
        "study.json": asset("study.json").read_bytes(),
        "README.md": (
            f"""# AnvilTrace {__version__} study weights

These nine local Safetensors contain three families at three seeds. With the
matching Python wheel installed, run the following from this directory.

```sh
anviltrace --models . --model main-4357
anviltrace --models . --model direct-4357 --json
anviltrace --models . --model instant-4357 --json
anviltrace --models . --model mixture --json
```

Use the named loader. The direct family bypasses transport and the instant
family replaces untrained rank logits with a validation-fitted rate.
The mixture averages the three main path distributions with equal weights.
Any one of the nine fit names works in place of `main-4357`.

The library checks each selected archive against a catalog inside the wheel.
The adjacent `study.json` is a copy for inspection. For a separate check with
the source tree run `python -m study.freeze --models PATH_TO_THIS_FOLDER`.

Historical SEVIR radar research only. See the [versioned protocol](https://github.com/EeeEricxiao/anviltrace/blob/v{__version__}/study/PROTOCOL.md)
and [data attribution](https://github.com/EeeEricxiao/anviltrace/blob/v{__version__}/DATA.md).
"""
        ).encode(),
    }
    for name, profile in PROFILES.items():
        raw = weight_path(folder, name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != profile.sha256:
            raise ValueError(f"archive differs from installed catalog for {name}")
        contents[name + ".safetensors"] = raw
    contents["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {key}\n" for key, data in sorted(contents.items())
    ).encode("ascii")
    return contents


def archive(items):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        for name, data in sorted(items.items()):
            if name in ("", ".", "..") or any(c in name for c in "/\\:"):
                raise ValueError("expected a flat archive")
            item = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, data)
    with zipfile.ZipFile(buf) as z:
        if z.namelist() != sorted(items) or any(z.read(key) != raw for key, raw in items.items()):
            raise ValueError("ZIP integrity failure")
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = archive(payload(a.folder))
    source.write(a.output, data)
    print(a.output.name, len(data), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
