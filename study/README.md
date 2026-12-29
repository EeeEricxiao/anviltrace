# Reproduce the radar study

[Design](PROTOCOL.md) · [Count and run supplement](EXTENSION.md) · [Illustration rule](CASES.md) · [Results](../docs/results.md) · [Data](../DATA.md)

Use the repository root for every command on this page. All reference scores are shipped in [records](records). The audit reads those files without downloading observations or importing PyTorch. The full experiment uses the seven SEVIR VIL objects described in the [archive receipts](records/archives.json).

The [peak calibration follow-up](peak/README.md) has its own plan, sample, frozen inputs, scores and reproduction commands. It uses the same released network.

## 1. Check the evidence on a laptop

Use a fresh Python environment. The examples here use Python 3.12.

```sh
python -m pip install numpy==2.4.6
python -m study.audit
python -m study.readout
```

The audit reconstructs the chronological groups, checks every paired comparison against the issue records, and cross-checks surfaces, probability bins, count forecasts and the selected cases. It also compares the recorded refit and runtime checks with the frozen inputs. The command verifies consistency. It cannot prove who ran the experiment, establish the provenance of radar observations by itself or execute a training job.

| Question | Relevant files |
| --- | --- |
| What was fixed before measuring either 2019 panel? | [32 input hashes](records/freeze.json), [training record](records/fit.json), [51-point grid](records/tuning.json) |
| Which records were excluded? | [All storm rows](records/events.csv), [all rows of the later random archive](records/transfer.csv) |
| How did the runs evolve? | [Loss curves](records/curves.csv), including a fixed 128-event monitor |
| Which issue, method and threshold contributed? | [Validation](records/validation), [storm test](records/test), [transfer](records/transfer) |
| Can I inspect the runs without the GPU? | [Repeated fits](records/reproduction.json), [exact rerun](records/rescore.json), [timing samples](records/benchmark.json), [installed API check](records/deployment.json) |

The second command recomputes the published [numerical appendix](../docs/tables.md) and [interval plot](../docs/figures/effects.svg) directly from the tables. It exits with an error if either file is stale. To regenerate both outputs after an intentional reporting change, use `python -m study.readout --write`.

Each split has five core files. `cases.csv` has one row per issue and one column per score. `comparison.csv` contains event-level contrasts at both cluster widths. `surfaces.csv` gives totals for all cells and for cells below threshold at issue. `reliability.csv` contains probability-bin totals. `summary.json` ties the files to their input hashes. Supplementary tables live under `duration/`. The `cpu.json` and `web.json` receipts compare separate inference and scoring paths with the recorded issue scores.

A score called `first` measures the CDF at each horizon. `time` instead measures the probability mass assigned to all 13 mutually exclusive outcomes. The `mean-main` contrasts average three **losses**. The `mixture` rows score the average of three **predictive distributions**. Those calculations generally disagree.

### Timing of design choices

1. The [matched schedules](https://github.com/EeeEricxiao/anviltrace/commit/0cc8e81374e42d9875369310384fd88b3c2d7f51) and [primary protocol](https://github.com/EeeEricxiao/anviltrace/commit/6001ac43226b515b7a9d391b625865b86cfa55f5) predate the nine study fits. The first two splits were available for development.
2. [Commit 9d27ccd](https://github.com/EeeEricxiao/anviltrace/commit/9d27ccd2c9d66867f7a10acf9d5060141169f72e) bound the nine weight digests, training and validation artifacts, optical-flow frequencies and measurement code before acquiring either 2019 VIL panel. Catalog metadata for all years were already available.
3. The [supplement](https://github.com/EeeEricxiao/anviltrace/commit/25354554ab499c3328b26576de5613f80e7bf609) followed the start of retrieval and preceded 2019 pooling. The [display rule](https://github.com/EeeEricxiao/anviltrace/commit/dd4a59df8649cc568314ecc70f120ae565bb6f04) followed the first 2019 pooling and preceded scoring. Both used development results to choose questions.

Development took place in a private repository. This history documents the order of decisions. There was no independent public preregistration. The two evaluation panels became available for inspection after the initial measurements. Any future changes informed by them need a new evaluation design.

## 2. Install a forecast environment

For the CPU path on Linux x86-64 or Windows, start with the CPU wheel. For a CUDA run, use the CUDA command in the next section in its place.

```sh
python -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r study/requirements.txt .
python -m pip check
python -m pytest -q
anviltrace --level 133 --cell 48 48
```

The main fit and one input are built into the package. For all fits, unpack the [model bundle](https://github.com/EeeEricxiao/anviltrace/releases/download/v0.2.0/anviltrace-0.2.0-models.zip). Its flat layout and a training directory produced by `study.plan` are both accepted.

```sh
python -m zipfile -e anviltrace-0.2.0-models.zip scratch/models
python -m study.freeze --models scratch/models
anviltrace --models scratch/models --model mixture --json
python -m lab.fetch scratch/clips
python -m study.deployment scratch/clips --models scratch/models
```

The last two commands request only ten pinned event ranges, about 72 MB in total, then evaluate all three origins. The check verifies the single-issue scores of nine fits and their three-member main mixture, including the fixed retention rule for the instant ablations. To avoid downloading these examples after obtaining the full cache, use `python -m lab.fetch scratch/clips --root scratch/data`.

## 3. Prepare the full data

The study used Python 3.12.14, PyTorch 2.11.0+cu128, CUDA 12.8, a GeForce RTX 5070 Ti Laptop GPU with 12 GB and the package versions in [requirements.txt](requirements.txt). Training uses bfloat16 convolutions, deterministic algorithms, CUDA graphs and NVRTC. The compiler and CUDA driver must support the local GPU. The CUDA specialization does not require a PyTorch extension build. On the measured Windows stack the bindings were `cuda-bindings==12.9.5` and `cuda-pathfinder==1.10.2`.

```sh
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install cuda-bindings==12.9.5 cuda-pathfinder==1.10.2 -r study/requirements.txt .
python -m pip check
python -m pytest -q
```

For the measured environment set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP_NUM_THREADS=3`, `MKL_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1` before starting Python. The full transfer is 44,428,748,330 bytes plus the catalog. The compressed cache with pooled arrays occupied about 19.9 GB locally. Allow additional space for the environment and outputs. Each acquisition command can resume verified cache entries. A changed existing artifact is an error. Use a new output directory for a different run.

```sh
python -m anviltrace.source fetch scratch/data --shards 1 2 3 4
python -m anviltrace.panel pool scratch/data --shards 1 2 3 4
```

At this point all development data are available. A fresh refit uses these four shards alone. To reproduce the later measurements with frozen weights continue with the following commands.

```sh
python -m anviltrace.source fetch scratch/data --shards 5 6 7
python -m anviltrace.panel pool scratch/data --shards 5 6
python -m anviltrace.panel pool scratch/data --shards 7
python -m anviltrace.source verify scratch/data --shards 1 2 3 4 5 6 7
python -m study.archives scratch/data
```

The last two commands reconstruct every source object byte for byte and compare archive receipts. Identifiers in the transfer file can repeat. Join on shard and row index, and retain both components of the displayed event tag.

## 4. Rescore all methods

```sh
python -m study.rescore scratch/data scratch/models scratch/redo
```

The [exact rerun](records/rescore.json) used `--exact` with the fresh refit directory, the original machine and the original default batch size. Its nine files for each of the three panels match byte for byte, including the supplementary duration analysis. The 72 score columns have zero discrepancy at the recorded precision across 9,453 issues. The supplement uses the bundled single-model weights, verified identical to the refit. This checks repeatability on one setup. The CPU and browser replays test separate inference paths.

This command writes fresh scores to a separate tree, recomputes the paired comparisons and reports the maximum discrepancy for every score column. For a shorter run add `--split validation`. Use `--cpu --batch 2 --core-only` to replay the core study without CUDA. The pure tensor count recurrence is expensive for full CPU panels. The optional `--exact` flag fails on any changed output file, including runtime metadata. Small numerical differences from hardware, math libraries or optical flow can move samples between bins. Investigate those differences before comparing independently generated tables.

For an additional check of the primary comparison, the CPU runner loads one native history at a time through the installed package. It independently pools the observations with strided reductions, constructs targets using a logical OR scan and scores the first hit using explicit classes. It shares the fitted networks, raw-record decoder and optical-flow control with the original evaluation.

```sh
python -m study.cpu_replay scratch/data validation
python -m study.cpu_replay scratch/data test
python -m study.cpu_replay scratch/data transfer
```

The [web build instructions](../lab/README.md) include the other replay path. It uses a separate implementation of the neural inference and temporal calculations and reads pooled scans. It has no implementation of the optical-flow control.

## 5. Train again

Use a fresh directory for each complete run. The official run fixed the training length and three seeds in advance. Training runs in separate Python processes. A completed fit is checked before reuse. An incomplete training directory is never resumed as a completed fit.

```sh
python -m study.flow scratch/data scratch/refit/flow.bin
python -m study.plan scratch/data scratch/refit
python -m study.tune scratch/data scratch/refit scratch/refit/tuning.json
python -m study.collect scratch/data scratch/refit scratch/refit/records
python -m study.reproduce scratch/data scratch/refit
```

`study.reproduce` verifies each model, recipe, result record, full loss-series digest and monitoring curve, then rebuilds four aggregate files. It expects the original environment and deterministic bytes. On a different platform use the training logs to characterize numerical variation. The frozen evaluator intentionally refuses to pass off different weights as the original experiment.

For the isolated kernel measurements, run `python -m study.benchmark scratch/clips --output scratch/benchmark.json` on an idle GPU. Read the [measurement notes](../docs/performance.md) before comparing latency.
