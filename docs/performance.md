# Timings and numerical agreement

[Study setup](../study/README.md) · [Browser build](../lab/README.md) · [Statistical results](results.md)

These measurements answer three questions. How much work is required to integrate the rank process on a GPU? How quickly can the offline engine recompute a map on a CPU? How closely do the deployed paths reproduce the recorded predictions and scores?

These timings come from one laptop. The first two benchmarks use twelve fixed histories. The last benchmark isolates peak reweighting on one of those histories. The [GPU](../study/records/benchmark.json) and [WebAssembly](../study/records/web-benchmark.json) records include raw samples and the same input digest. Four validation events each supply three different forecast origins. The browser wrapper returns a full single-issue prediction on the host. GPU operations use resident tensors. Their timings have different boundaries.

## WebAssembly SIMD128

The released [C engine](../lab/engine.c) evaluates four neighboring cells together in the first-hit recurrence. A single summed-area table supplies both pooled categorical histograms. The largest intermediate count is 9,216, exactly representable in float32. The table borrows convolution padding storage before the first layer runs. A vectorized finite-value check rejects NaNs and infinities without short-circuiting on normal inputs.

[Measure the two builds](../lab/benchmark.mjs) with the same float32 export and [worker wrapper](../lab/runtime.js). Node 24.22.3, Windows x64, Intel Core Ultra 9 275HX, one thread for inference. The earlier build is [c58b067](https://github.com/EeeEricxiao/anviltrace/commit/c58b067d7782a66db984954ceb381e45c0dfbe99). Both use Zig 0.14.1 with the same flags and 24 MiB of linear memory.

| Single-issue call | Earlier median | Release median | Release p10–p90 | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Full model with learned CDF | 36.980 ms | 33.273 ms | 32.717–33.852 ms | 48/48 |
| Recompute CDF with retention 0.68 | 4.836 ms | 1.400 ms | 1.376–2.120 ms | 48/48 |
| At least three hits and a run of three at level 133 | 2.453 ms | 2.434 ms | 2.365–2.635 ms | 21/48 |

Median latency fell by **10.0%** for the complete forecast and **71.1%** for recomputing a fixed-rate CDF. The duration code remained unchanged and its timings overlap. This comparison informed implementation choices. Hardware, thermal state, runtime tiering and garbage collection can change the speed. Mobile hardware was not profiled.

Each module processed twelve warmup histories followed by four rotations through all histories. The order of the two modules alternated, so each ran first twice for each history. Output comparisons run outside the timers. The full prediction includes input validation, copying observations, inference and copying 8,368,128 bytes of results out of WebAssembly. Timing excludes loading, compilation, decompression, worker messages and DOM updates. The static model export occupies 2,846,736 bytes. The import-free module occupies 21,242 bytes. Linear memory excludes JavaScript storage.

### Repeat the comparison

Build the [split site](../lab/README.md#rebuild) first. Run the first command by itself to measure just the current module. The remaining commands use Git history to compile the earlier C implementation. The example assumes Zig is on PATH.

```sh
node lab/benchmark.mjs scratch/demo/site scratch/clips scratch/current.json
git archive --format=zip --output=scratch/previous.zip c58b067d7782a66db984954ceb381e45c0dfbe99 lab
python -m zipfile -e scratch/previous.zip scratch/previous
python scratch/previous/lab/compile.py scratch/previous.wasm
node lab/benchmark.mjs scratch/demo/site scratch/clips scratch/paired.json scratch/previous.wasm
```

## Differentiable first passage on CUDA

The [GPU benchmark](../study/benchmark.py) compares [tensor operations](../src/anviltrace/arrival.py) with the [specialized kernel](../src/anviltrace/rank.cu) on arrays of 12 issues × 12 leads × 6 thresholds × 96 × 96 cells. The forward operation integrates the probability of at least one hit at every lead. The gradient measurement runs a fresh forward calculation and differentiates with respect to both exceedance probabilities and transition rates.

NVIDIA RTX 5070 Ti Laptop GPU, CUDA 12.8, PyTorch 2.11.0+cu128. Each operation has eight warmups, then 32 timed trials. CUDA events measure synchronized completion. The starting operation rotates between trials. Extra memory is the maximum increase in PyTorch allocated tensor bytes over the per-call baseline.

| Operation | p10 ms | Median ms | p90 ms | Extra MiB |
| --- | ---: | ---: | ---: | ---: |
| First-hit CDF, tensor | 5.204 | 6.016 | 7.340 | 89.2 |
| First-hit CDF, CUDA | 0.208 | 0.268 | 0.435 | 30.4 |
| CDF and gradients, tensor | 26.917 | 29.329 | 30.751 | 741.6 |
| CDF and gradients, CUDA | 0.649 | 0.866 | 1.167 | 93.4 |
| Count distribution, CUDA | 2.249 | 2.287 | 2.401 | 32.9 |
| Run of three, CUDA | 1.351 | 1.376 | 1.446 | 30.4 |
| Complete model, one issue | 2.875 | 3.200 | 3.893 | 26.7 |
| Complete model, twelve issues | 8.618 | 9.066 | 10.050 | 299.0 |

The first-hit operator alone took **22.5×** as long with tensor operations in the forward measurement and **33.9×** as long including gradients, by ratios of medians. These factors apply only to that operator. The complete model also evaluates the encoder, observed histogram transport and distribution heads. It returns the point and first-hit forecasts. Count and run queries are separate. These timings exclude compilation, disk reads and host transfers.

Maximum absolute differences for the measured array were 1.19 × 10⁻⁷ for the CDF, 2.86 × 10⁻⁶ for the probability gradient and 9.54 × 10⁻⁷ for the transition gradient. The [rank derivation](rank.md) discusses ties.

```sh
python -m study.benchmark scratch/clips --output scratch/gpu.json
```

## Checks at different levels

The following quantities use different units. Errors between probabilities at a single pixel can be larger than differences between scores averaged over a grid.

* **Cell integrals.** The [CDF test](../lab/check.mjs) compared the browser calculation against an independent JavaScript rank law. The largest absolute discrepancy was 1.76 × 10⁻⁷ or less. The [count and run tests](../lab/duration.test.mjs) checked 66,576 law evaluations with maximum absolute error 4.18 × 10⁻⁷ or less.
* **Maps.** The [parity record](../study/records/parity.json) compares WebAssembly with CPU PyTorch on 35 inputs including synthetic limits and real issues. The largest errors were 8.87 × 10⁻⁶ for single-scan probabilities, 8.29 × 10⁻⁶ for the learned CDF, 4.24 × 10⁻⁶ for retention and 3.14 × 10⁻⁴ pooled cells for backward displacements.
* **Named predictors.** The [installed CPU package](../study/records/deployment.json) evaluated 10 clips at 3 origins using 9 individual fits and their three-main-fit mixture. The worst absolute difference across the three primary scoring functions and all 300 predictions was below 2.36 × 10⁻⁸.
* **Training.** The [repeat fits](../study/records/reproduction.json) and [repeat evaluations](../study/records/rescore.json) use the original software and hardware setup. Their 27 regenerated result files matched byte for byte. [Full instructions](../study/README.md).

### CPU thread counts

For an exact local repeat of the original `lab.parity` and `study.deployment` receipts on this Windows laptop we used the CPU wheel of PyTorch 2.11.0 with `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1` before starting Python. We reproduced both JSON files byte for byte with the current package. With three PyTorch threads the largest absolute deployment score discrepancy was `2.4041e-8`, compared with `2.3519e-8` at two threads. The WebAssembly module, network and observations had the same digests. Floating-point reduction order can change with processor, library build and thread count. The follow-up full CPU evaluation used three PyTorch threads.

### Every recorded issue

Compare the original evaluation against two separate inference paths. The [CPU path](../study/cpu_replay.py) starts from native observations with independent pooling and computes six scores per issue. The [Node replay](../lab/replay.mjs) uses the pooled input, WebAssembly model and a separate scorer for nine scores per issue. Each entry below is a maximum absolute issue-score difference.

| Panel | Issues | CPU | WebAssembly |
| --- | ---: | ---: | ---: |
| [Validation](../study/records/validation) | 1,905 | 3.32 × 10⁻⁸ | 5.44 × 10⁻⁸ |
| [Storm test](../study/records/test) | 3,150 | 3.93 × 10⁻⁸ | 5.47 × 10⁻⁸ |
| [Transfer](../study/records/transfer) | 4,398 | 2.27 × 10⁻⁸ | 2.50 × 10⁻⁸ |

A separate byte comparison uses the earlier WebAssembly implementation as the reference. It streams the five prediction fields, three alternative CDFs and a pair of duration maps per issue through the same wrapper. For the last pair, the level, run length and rank policy rotate through 288 combinations. Each `web.json` holds the reference engine digest, byte count and digest of the ordered output stream. Across all three panels the two implementations agreed on 162,738,008,064 bytes. Only digests and summary statistics are stored.

With the [full cache](../study/README.md#3-prepare-the-full-data) and both compiled modules, run this command for `validation`, `test` and `transfer` using separate output files.

```sh
node lab/replay.mjs scratch/data scratch/demo/site/engine.wasm scratch/demo/site/network.avm test scratch/test-web.json scratch/previous.wasm
```

## Reweighting the peak distribution

The [paired measurement](../study/peak/records/benchmark.json) uses one history, `S770190` at origin 12. Both implementations process all 9,216 cells and both weight vectors together. They return single-scan exceedances, cumulative hits at every lead and a seven-category peak distribution. The [derivation](peak.md) gives the band recursion and the equivalent calculation with two threshold caps.

| Postprocessor | Median | Peak additional tensor allocation |
| --- | ---: | ---: |
| Float64 PyTorch operations on GPU | 566.401 ms | 83.55 MiB |
| Specialized float64 CUDA kernel | 20.715 ms | 90.35 MiB |

The ratio of medians was **27.34×** on the RTX 5070 Ti Laptop GPU, with PyTorch 2.11.0+cu128 and CUDA 12.8. The specialized path used 6.80 MiB more peak allocation. The input forecast, history features and coefficients were already on the GPU. The [measurement](../study/peak/benchmark.py) excludes inference, weight calculation, kernel compilation and data loading. It uses synchronized wall time, two warmups per method, then 12 pairs with alternating order. Each implementation repeated its own outputs exactly. The maximum absolute difference across implementations was below `1.56e-15`. The speed ratio applies only to these two simultaneous posterior queries on this one history.

```sh
python -m study.peak.benchmark --output scratch/posterior.json
```

### Browser agreement on the same cell inputs

[Python and JavaScript](../lab/peak_parity.py) started with identical WebAssembly single-scan maps and retention rates on 30 issues from ten clips. The comparison covers 240 cell-issues, six thresholds, the two fitted rules and one fixed illustrative rule. Each combination contributes 12 single-scan, 12 cumulative, 12 first-hit and 12 run probabilities, 13 count probabilities and seven peak masses. The run length varies by threshold. The largest absolute difference across [293,760 values](../study/peak/records/browser.json) was below `3.34e-15`. These figures isolate the double-precision probability calculation. End-to-end model differences are measured separately above.

```sh
python -m lab.peak_parity scratch/demo/site/engine.wasm scratch/demo/site/network.avm scratch/clips
```

### All 5,502 follow-up issues

The separate [Node replay](../lab/peak-replay.mjs) fed only past scans to the released WebAssembly network and JavaScript peak maps. It then scored the next hour from the two-channel pooled cache. All 33,012 observed hit counts matched the CUDA records. For each issue we compared the mean probability and Brier score at six thresholds under three rules, giving 198,072 pairs. Each comparison is a grid average. The complete pass covers terminal probabilities. Early leads and run distributions are checked in the smaller test above.

| Period in 2019 | Issues | Largest issue discrepancy | Largest peak score discrepancy per clip | History fit error reduction |
| --- | ---: | ---: | ---: | ---: |
| [Jan–Apr](../study/peak/records/jan-apr/web.json) | 3,459 | 1.44 × 10⁻⁷ | 4.33 × 10⁻⁹ | +0.586058% |
| [May–Aug](../study/peak/records/may-aug/web.json) | 1,155 | 1.15 × 10⁻⁷ | 8.02 × 10⁻⁹ | −0.214392% |
| [Sep](../study/peak/records/sep/web.json) | 888 | 1.07 × 10⁻⁷ | 6.65 × 10⁻⁹ | −0.399907% |

Values in the two discrepancy columns are rounded up. Rebuilding the paired intervals from the browser's per-clip scores changed the estimates and endpoints by less than 0.00000053 percentage points for both block widths. The browser also reported one zero-probability observation at the same September issue. Use `python -m study.peak.web` to verify the recorded bounds and reconstruct the intervals, or [repeat the inference](../lab/README.md#replay-the-peak-evaluation). These runs used Node with the same modules loaded by the web page.

### Replaying the three periods on CPU

We reran all 5,502 forecasts with PyTorch 2.11.0+cpu on Windows using three PyTorch threads, one OpenBLAS thread and batches of eight. This run used an installed development wheel from [3f92bbd](https://github.com/EeeEricxiao/anviltrace/commit/3f92bbd8c0cb06461c3a3e08e58b80e4b16c418a), still labeled 0.1.0. Its 18 package files covered by the two study locks, including the network weights, match the 0.2.0 release wheel byte for byte. Both runs used the same fitted coefficients and ordered input clips.

The [comparison](../study/peak/records/runtime.json) pairs 247,590 grid averages. For each rule and issue it checks six forecast rates, six threshold Brier scores and three scores for individual scans, cumulative hits and first arrivals. The table rounds the largest absolute differences up. They bound errors in these summaries only.

| Period in 2019 | Issues | Largest issue discrepancy | CPU history fit error reduction | Minimum bin changes |
| --- | ---: | ---: | ---: | ---: |
| [Jan–Apr](../study/peak/records/cpu-panels/jan-apr) | 3,459 | 1.21 × 10⁻⁷ | +0.586057% | 319 |
| [May–Aug](../study/peak/records/cpu-panels/may-aug) | 1,155 | 2.31 × 10⁻⁷ | −0.214392% | 162 |
| [Sep](../study/peak/records/cpu-panels/sep) | 888 | 1.94 × 10⁻⁷ | −0.399908% | 134 |

All 49,518 observation and clipping counts matched. Both devices reported one zero-probability observation in the same September issue. The signs of the history fit estimates and interval endpoints agreed at both block widths. The largest absolute change in those percentages was below 0.000000838 percentage points.

The [reliability tables](../study/peak/reliability.py) imply at least 615 changes of bin across 50,706,432 cell forecasts, each classified six times for each of three rules. Within each rule and threshold, count the positive differences in hit and miss counts separately across bins, then sum them. Two forecasts with the same outcome can swap bins without changing the counts, so the true number may be higher. Run `python -m study.peak.crosscheck` to verify the tables with NumPy or [repeat the CPU inference](../study/peak/README.md).
