# Check the release against source

[Current files](https://github.com/EeeEricxiao/anviltrace/releases/tag/v0.2.0) · [Browser rebuild](../lab/README.md#rebuild) · [Research inputs](../study/peak/README.md)

Use a trusted checkout of the tag you want to verify. Keep all seven downloaded files together in a separate folder. The example below uses `scratch/download`. Python 3.11 or later with its standard library is sufficient. Run from the repository root before opening the HTML or installing the wheel.

```sh
python -S -m tools.release verify scratch/download --commit "$(git rev-parse HEAD)"
```

The commit option compares the recorded revision with an ID supplied by the reader. It can also take a full revision copied from the trusted source. Omitting it leaves the revision unchecked. A checksum shipped alongside a file detects accidental damage. It cannot establish the identity of its publisher. The comparison here also depends on the checkout being trustworthy.

| Download | Checks |
| --- | --- |
| `anviltrace-0.2.0-py3-none-any.whl` | Module and asset bytes, required metadata, entry point and every RECORD digest |
| `anviltrace-0.2.0.tar.gz` | Source file inventory and byte agreement with the checkout, including research receipts, scripts and tests |
| `anviltrace-0.2.0-models.zip` | Nine weight digests against the source catalog, license, instructions version, per-file checksums and a flat archive |
| `anviltrace-0.2.0-site.zip` | Compiled module and exported model, ten decoded clips, two decoded result tables and the complete rendered web page |
| `AnvilTrace.html` | Reconstructed offline page with all 14 assets inlined and network access disabled by the content security policy |
| `release-manifest.json` | Sizes, digests, repository, revision, tag, two study locks, peak fit and individual site files |
| `SHA256SUMS` | SHA-256 of the five payloads and the manifest, sorted by filename |

[The verifier](../tools/release.py) reads the expected files directly. It never installs a package, runs a released script or extracts archive paths to disk. The source and wheel build tools generate metadata. The contents check is distinct from a bitwise rebuild using the original toolchain.

## Rebuild locally

Use a clean checkout and the environment in [the study guide](../study/README.md#2-install-a-forecast-environment). Put the verified study weights in `scratch/models`. Build the full browser lab at `scratch/demo` using the [browser instructions](../lab/README.md#rebuild). Use `uv` 0.14.0 for the Python build. The release directory must be new.

```sh
uv build --no-sources --out-dir scratch/dist
python -S -m tools.release lab scratch/demo
python -m tools.release assemble scratch/rebuilt --commit "$(git rev-parse HEAD)" --dist scratch/dist --demo scratch/demo --models scratch/models
```

Compare `scratch/rebuilt/SHA256SUMS` with the downloaded copy. The Python distributions use a pinned Hatchling backend. The ZIPs use a fixed timestamp, permissions and order with no compression. The browser build fixes gzip time and the operating system byte. Different compressors may still produce different compressed bytes. The lab check compares decoded payloads to their [published digests](../lab/tables.json) and [clip records](../study/records/examples.json), then uses the source templates and actual compressed payloads to check both pages.

The assembly command creates local files only. It runs the same verification before reporting success. No GitHub credentials are required.
