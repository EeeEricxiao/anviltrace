# Reproduce the peak calibration study

This is the follow-up to [the original study](../README.md). The original network and splits remain fixed. Read the [study plan](PROTOCOL.md), [algorithm](../../docs/peak.md) and [data attribution](../../DATA.md) first.

[Read the findings](../../docs/peak-results.md) · [中文解读](../../docs/peak-results.zh-CN.md) · [Interactive comparison](https://EeeEricxiao.github.io/anviltrace/?lang=en#peak-study)

The history fit reduced the primary peak score by 0.586% [0.422%, 0.736%] relative to the original law. The May–August check reversed direction, with a 0.214% increase in error. The default predictor remains unchanged. There are 1,834 evaluation clips, 5,502 issues and 50,706,432 cell forecasts after the development sample.

## Chronology and scope

1. The [plan and population](https://github.com/EeeEricxiao/anviltrace/commit/8873892871442be74ceb7152509bb5b0a29fa90d) were committed locally before fitting. AnvilTrace v0.1.0 and the previous transfer measurements were already available.
2. We used 872 clips to fit each candidate and 387 December clips to select regularization separately for each method. Selection scores were 0.01915743 for the original, 0.01907559 for the global fit and 0.01900759 for the history fit. Both methods selected 0.0001 and refit on all 1,259 clips. Two complete GPU runs produced the same [fit record](records/fit.json) byte for byte.
3. The [second local checkpoint](https://github.com/EeeEricxiao/anviltrace/commit/48f17f6f44a1f93d86a22140498423b95e125c56) pinned 25 inputs in [freeze.json](records/freeze.json) before requesting January–August radar data or pooling the September subset. The September archive was in the earlier cache. No external registration or independent blinding was used.
4. After verifying the selected rows, we scored the three periods separately. Two CUDA runs agreed byte for byte on all 12 result files. A separate CPU replay of the first clip in each period began at the native scans. It exactly matched 81 counts and differed by at most `2.27e-8` across 405 score and probability entries. See [the recorded arrays](records/cpu.json). The [zero-support investigation](support.py), cross-runtime checks and threshold contributions are follow-up diagnostics. They do not change selection or the prespecified results.

## Three levels of replay

### Check the published numbers

Run from the repository root with Python 3.11 or newer and NumPy. The original experiment lock is checked before the new one. These commands need no network, deep learning framework or radar store. They verify files and replay the statistics without running inference.

```sh
python -m study.peak.cohort
python -m study.peak.lock
python -m study.peak.audit
python -m study.peak.support
python -m study.peak.readout
python -m study.peak.web
python -m study.peak.crosscheck
```

The audit reads ordered issue scores. It reconstructs clip losses, all comparison intervals and leave-one-block-out ranges. It checks the pairing keys, model selection rule, convergence, score bounds, calibration bin totals at every level including 219 and benchmark timings. A second bootstrap implementation uses adjacent gaps between sorted centers and directly indexes sampled block totals. The support diagnostic enumerates all 2,048 refresh patterns for one observed failure. The readout checks both languages against the same records. The [full browser replay](../../lab/README.md#replay-the-peak-evaluation) adds a third inference path. Its per-clip scores let you reconstruct both interval widths. The [CPU comparison](records/runtime.json) checks all 5,502 issues on both devices, including bin counts and paired intervals. The saved tables alone cannot reconstruct the network forecasts.

### Regenerate forecasts

Use the environment described in [the training guide](../README.md) with a matching PyTorch build and `study/requirements.txt`. The package must be installed from this checkout. For the CUDA kernels install the optional `cuda` dependencies. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python. Both backends use double precision for the posterior computations. We used batches of 16 for fitting and eight for scoring.

Set `DATA` to a **fresh cache outside this checkout**, separate from the original archive cache. Set `OUT` to a new output directory. Both can contain spaces. Examples below use shell variables. On PowerShell use `$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"` and set `$DATA` and `$OUT` as appropriate.

```sh
python -m study.peak.obtain fetch "$DATA" jan-apr
python -m study.peak.evaluate "$DATA" jan-apr "$OUT"
python -m study.peak.audit --results "$OUT" --split jan-apr
```

Repeat the first two commands with `may-aug` and `sep`, then run `python -m study.peak.audit --results "$OUT"` for all three. `--cpu` on the evaluation command uses the much slower band-state implementation. The shared input model is always the original bundled `main-4357`. Both corrections are in `records/fit.json`. A repeat uses those locked coefficients even if you also train locally. For a full CPU repeat use a separate empty output directory, add `--cpu` for each period and compare the new results with the published CUDA tables.

```sh
for split in jan-apr may-aug sep
do
    python -m study.peak.evaluate "$DATA" "$split" "$CPU_OUT" --cpu
done
python -m study.peak.crosscheck --reference "$CPU_OUT" --output scratch/my-comparison.json
```

Set `CPU_OUT` beforehand and create the parent of the comparison file. The command writes a new file and rejects an existing one. We used three CPU threads for this pass. Different hardware, library builds and reduction orders can change the last digits and the assignment of forecasts near a bin boundary. The [performance notes](../../docs/performance.md#replaying-the-three-periods-on-cpu) explain the comparison.

Each fetch uses only the selected rows in [four named SEVIR VIL objects](cohort.py). Object lengths, entity tags, byte ranges, dataset layout and all event IDs are checked. The cache holds compressed time-major records and pooled inputs. SHA-256 receipts refer to the original native byte order and the pooled bytes. The per-row checksums allow exact subset verification. Full-object multipart verification is part of the [earlier archive workflow](../README.md).

| Cache key | Year | Rows | Payload in decimal GB |
| --- | ---: | ---: | ---: |
| `development` | 2018 | 1,259 | 9.10 |
| `jan-apr` | 2019 | 1,153 | 8.33 |
| `may-aug` | 2019 | 385 | 2.78 |
| `sep` | 2019 | 296 | 2.14 |

The payload excludes headers, identifiers and retries. Use `inspect` in place of `fetch` to check the HDF5 metadata only. Repeat a fetch to resume after a connection failure. `verify` checks the cached native records without networking and recreates missing pooled files. With a verified v0.1.0 transfer archive, use `python -m study.peak.obtain verify "$DATA" sep --legacy "$ORIGINAL"` to avoid fetching those September rows again. This mode checks the native bytes against the previous full-object receipt.

With all four input caches, run `python -m study.peak.repool "$DATA"` to reconstruct every training, selection and scoring input from the native frames. Append `--legacy "$ORIGINAL"` if September came from the old cache. This pass checks the original byte order, reduces 4 × 4 tiles with a separate floating-point mean and compares the results directly against all pooled files. We verified 151,557 scans from 3,093 clips, covering 22,347,988,992 native bytes and 2,793,498,624 matching pooled bytes. Use `--panel jan-apr` for a smaller check.

After all three evaluation periods, start the independent replay with the original native records. Use `--legacy "$ORIGINAL"` on the replay command only when September came from that prior cache. The optional second command reruns the specific saturation diagnostic on CPU and CUDA.

```sh
python -m study.peak.replay "$DATA" --results "$OUT" --output "$OUT/cpu.json"
python -m study.peak.support --data "$DATA" --results "$OUT" --output "$OUT/support.json"
```

### Refit both adjustments

```sh
python -m study.peak.obtain fetch "$DATA" development
python -m study.peak.fit "$DATA" "$OUT/refit.json"
python -m study.peak.benchmark --output "$OUT/benchmark.json"
```

The first two commands need only the 2018 cache. `fit` accepts `--cpu`. `benchmark` needs the CUDA specialization and uses the published coefficients by default. Compare the candidate losses, winning penalties, residuals, ordered covariate and mass hashes, and final coefficient matrices to `records/fit.json`. Each training block stores float64 covariates and peak probabilities, plus one integer label per cell. The full development design has 34,808,832 cell-issues, so allow several GB for it in addition to model inference and temporary workspace.

To reconstruct the cohort from the original public catalog, use `python -m anviltrace.source catalog "$DATA"` followed by `python -m study.peak.cohort "$DATA/CATALOG.csv"`. This checks all 9,063 row assignments against the published inventory. It does not read any VIL pixels.

## Record format

- `cohort.csv` has one entry per source row, including exclusions. `nearest_prior_seconds` is the distance between four-hour midpoints before subtracting the duration of a clip.
- The four input receipts record the clip key, split and SHA-256 of the raw and pooled inputs. No raw training or evaluation images are required for the numeric audit.
- Each split has `cases.csv` with 55 measurements for each issue, plus its key, origin and timestamp. Count columns are integers. Scores and probabilities use 17 significant digits. `limited` counts cells where the log-weight span bound was active. `unsupported` counts observations with zero raw peak probability.
- `reliability.csv` holds counts, hits, probability sums and squared-error sums for every method, level and fixed terminal probability bin. The left edge is included and the last bin includes one. Empty bins are retained.
- `summary.json` gives means, uncertainty and clip-level wins, ties and losses. `run.json` binds each run to the frozen inputs, its panel receipt, case and calibration tables. The maximum checked probability error is the largest discrepancy over normalization, nesting, endpoint agreement and first-hit constraints.
