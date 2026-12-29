# AnvilTrace

[![Verify](https://github.com/EeeEricxiao/anviltrace/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/EeeEricxiao/anviltrace/actions/workflows/verify.yml) · [中文说明](README.zh-CN.md) · [Model card](docs/model.md) · [Results](docs/results.md) · [Reproduce](study/README.md)

**What is the chance that a radar echo reaches a threshold at least once in the next hour?** AnvilTrace learns how successive scans depend on one another. From 13 observed scans it predicts the first hit, hit count and consecutive runs over the next 12 scans.

**[Open the radar lab](https://EeeEricxiao.github.io/anviltrace/?lang=en#lab)** · [Download the offline HTML](https://github.com/EeeEricxiao/anviltrace/releases/download/v0.2.0/AnvilTrace.html) · [Explore the study](https://EeeEricxiao.github.io/anviltrace/?lang=en#study) · [Python and weights](https://github.com/EeeEricxiao/anviltrace/releases/tag/v0.2.0) · [Verify downloads](docs/release.md)

[![Two radar fields and a cell trace. In the initial example the forecast is 44.2% by one hour and 29.0% exactly at one hour.](docs/figures/lab.png)](https://EeeEricxiao.github.io/anviltrace/?lang=en#lab)

## One cell, four answers

In [the opening example](https://EeeEricxiao.github.io/anviltrace/?lang=en&event=S770190&origin=12&level=133&x=48&y=48#lab), the selected cell first reaches VIL ≥ 133 at +10 minutes. Four future scans reach that level, with a longest run of two. How much could the model have inferred from the history alone?

Keep all twelve individual scan probabilities fixed. Change only how successive forecasts share a random rank.

| Dependence | Any hit | Three in a row | Expected hits |
| --- | ---: | ---: | ---: |
| Independent | 74.91% | 1.84% | 1.258 |
| Learned | **44.21%** | **17.84%** | 1.258 |
| Fixed retention of 68% | 48.29% | 17.23% | 1.258 |
| One shared rank | 29.01% | 16.99% | 1.258 |

The expected count stays fixed because it is a sum of marginal probabilities. The first hit and runs depend on the ordering of hits and misses. [Run this comparison](examples/rank_policies.py) or use the controls below the maps. The browser model runs locally in a WebAssembly worker. The [offline file](lab/README.md) contains the weights, ten historical clips and evaluation tables.

## What the experiments show

The primary comparison uses one prespecified fit against advection with probabilities calibrated from training observations. Average the first-hit Brier score over cells, six thresholds, twelve leads and three origins per event.

| 2019 sample | Events | Model | Calibrated advection | Relative reduction (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| [Storm test](study/records/test) | 1,050 | 0.025487 | 0.030626 | **16.78%** (16.47–17.07%) |
| [Later transfer](study/records/transfer) | 1,466 | 0.015466 | 0.018673 | **17.18%** (16.62–17.76%) |

Intervals resample linked time blocks 9,999 times with the models fixed. The transfer check and secondary comparisons are exploratory.

* **Time dependence matters.** On the storm test the learned transitions reduce error by 12.19% against independent ranks and 1.02% against the validation-tuned fixed rate.
* **Transport is less clear.** Removing the transported histograms gives almost the same storm score. The relative difference is +0.006% with an interval spanning zero. [Inspect an event where the full model lost](https://EeeEricxiao.github.io/anviltrace/?lang=en&panel=test&reference=direct-4357&rank=low&focus=casebook#study). The three-fit mixture scores better than the primary model on both panels.
* **Rare hits expose a weakness.** At threshold 219 by +60 min, the mean transfer forecast is 2.14 times the observed rate. [Examine the bins](https://EeeEricxiao.github.io/anviltrace/?lang=en&panel=transfer&level=219&lead=60&expand=1&focus=calibration#study).

[Full analysis](docs/results.md) · [Generated tables](docs/tables.md) · [Protocol and timing of decisions](study/README.md#timing-of-design-choices)

## Can the peak correction transfer?

The new [peak explorer](https://EeeEricxiao.github.io/anviltrace/?lang=en#peak) lets you change the odds of a high peak and see what that implies for **all 12 scans**. Each possible future receives a weight based on its maximum category. An exact recursion recalculates first hits, counts and runs under the same adjusted distribution. You can also draw complete paths for one cell.

We fit two rules on 1,259 clips from 2018 and tested them on 1,834 other clips. The history-dependent rule reduced the mean Brier score for reaching six levels by 60 minutes by **0.586%** in January–April 2019. It **increased error by 0.214%** in May–August. Most of the early gain came from the lowest two thresholds. Both adjustments stay opt-in.

[![Relative error reduction by period and contribution of each threshold](docs/figures/peak-shift.svg)](https://EeeEricxiao.github.io/anviltrace/?lang=en#peak-study)

[Read the results](docs/peak-results.md) · [Explore all three periods](https://EeeEricxiao.github.io/anviltrace/?lang=en#peak-study) · [Derivation and CUDA implementation](docs/peak.md) · [Repeat the study](study/peak/README.md)

## Run it locally

From a checkout with Python 3.11+ and a fresh environment, run

```sh
python -m pip install .
anviltrace --cell 48 48 --level 133 --length 3
python examples/one_cell.py
anviltrace --peak-fit context --cell 48 48 --level 133 --length 3 --json
```

The [wheel](https://github.com/EeeEricxiao/anviltrace/releases/download/v0.2.0/anviltrace-0.2.0-py3-none-any.whl) also includes the primary fit and one history. Inference works on CPU without downloads.

```python
from anviltrace.predict import Predictor, example

forecast = Predictor()(example())
cell = forecast.cell(48, 48, level=133, length=3)
print(cell["point"][-1], cell["by"][-1], cell["run_by"][-1])
```

[Input formats, arrays and mixtures](docs/api.md) · [Browser build](lab/README.md) · [All nine weights](https://github.com/EeeEricxiao/anviltrace/releases/download/v0.2.0/anviltrace-0.2.0-models.zip)

## Inside the implementation

A 712,787-parameter [encoder and decoder](src/anviltrace/model.py) mixes a local categorical distribution with three scales of the last observed image sampled along learned paths. The [rank process](docs/rank.md) preserves the ordered threshold probabilities and gives exact first-hit probabilities without trajectory sampling. It models one cell at a time. It cannot give a joint probability over a region.

The [CUDA operator](src/anviltrace/rank.cu) differentiates the recurrence. The [browser engine](lab/engine.c) implements the model in C with SIMD128. [Timings and numerical checks](docs/performance.md) cover individual kernels, complete forecasts and independent replays of 9,453 original issues and [5,502 follow-up issues](docs/performance.md#replaying-the-three-periods-on-cpu).

To check the published study from the repository root using only NumPy, run

```sh
python -m pip install numpy==2.4.6
python -m study.audit
python -m study.readout
python -m study.peak.audit
python -m study.peak.readout
python -m study.peak.web
python -m study.peak.crosscheck
```

The audit checks internal consistency. The [reproduction guide](study/README.md) covers raw observations, training, the frozen evaluator and independent reruns.

## Scope and credit

Historical research only. No live forecasts or warnings. Samples are selected from [SEVIR](DATA.md) by Veillette, Samsi and Mattioli (2020). The six thresholds refer to encoded vertically integrated liquid values over 4 × 4 radar pixels. They do not measure surface rainfall or danger. Neither sample represents everyday weather at arbitrary locations.

[MIT license](LICENSE) for the code and original trained weights. [Source data and attribution](DATA.md).
