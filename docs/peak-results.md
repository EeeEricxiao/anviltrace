# A smaller average error can hide a reversal

[中文](peak-results.zh-CN.md) · [Explore the three periods](https://EeeEricxiao.github.io/anviltrace/?lang=en#peak-study) · [Numerical appendix](peak-tables.md) · [Reproduce](../study/peak/README.md)

**Keep the original forecast as the default.** A history-dependent adjustment reduced one-hour peak error by **0.586%** in the planned January–April comparison. In May–August it increased error by **0.214%**. The largest threshold accounts for much of the second change. This is a retrospective experiment on selected SEVIR radar records.

![Signed error reductions and six threshold contributions for the three time periods](figures/peak-shift.svg)

## What changed

The [earlier study](results.md) found that the original model forecast too many hits at encoded VIL 219 on its October–November 2019 transfer panel. We kept those observations outside the new panels. We also kept the same neural network, input features, issue times and scoring conventions.

The [new law](peak.md) multiplies each possible 12-scan path by a positive weight determined by its **highest category**. Normalization is over the whole hour. The global fit uses a single vector of seven weights shared by all cells. The history fit predicts weights from eight quantities available at issue time, including local intensity, changes in the area covered by echoes and the largest local value in the observed hour. It uses 56 coefficients. Within a given peak category the relative probabilities of timing patterns stay fixed.

We selected regularization on December 2018 after fitting on September–November, then refit on all 1,259 development clips. Both fits selected a penalty of 0.0001. The [plan and population](https://github.com/EeeEricxiao/anviltrace/commit/8873892871442be74ceb7152509bb5b0a29fa90d) and the later [scoring program and fitted coefficients](https://github.com/EeeEricxiao/anviltrace/commit/48f17f6f44a1f93d86a22140498423b95e125c56) were committed locally before fitting and before the new 2019 evaluation, respectively. This chronology has no external registration. The complete September archive was already on disk.

## The primary comparison

At each threshold ask whether the cell ever reaches it from +5 through +60 minutes. Average the Brier errors over all six thresholds. This is the ranked probability score of the maximum, divided by six. Each clip contributes three issues with equal weight. Lower is better.

| 2019 period | Clips | Original | History fit | Relative reduction, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| **Jan–Apr** | **1,153** | **0.01852573** | **0.01841716** | **+0.586% [+0.422%, +0.736%]** |
| May–Aug | 385 | 0.02781126 | 0.02787089 | −0.214% [−0.403%, −0.010%] |
| Sep | 296 | 0.02896857 | 0.02908442 | −0.400% [−0.822%, +0.128%] |

The January–April absolute reduction was **0.00010857** [0.00007671, 0.00013932]. The entire interval was positive under the planned eight-hour analysis. Combining nearby times into 16-hour blocks instead gave a relative reduction interval of [+0.416%, +0.745%]. Omitting any single eight-hour block left a positive absolute reduction between 0.00010154 and 0.00011443. Error fell on 778 clips and rose on 375.

This result concerns the average of all six levels. The two lowest contributed +0.231 and +0.197 percentage points, about 73% of the net improvement. The highest contributed only +0.001 percentage points. The chart decomposes the six prespecified losses arithmetically. It cannot identify a physical cause.

## The high threshold changes the interpretation

For a single threshold, mean predicted frequency and mean squared error answer different questions. A ratio near one can conceal substantial errors within forecast bins.

| VIL ≥ 219 by +60 min | Observed | Original | History fit | Relative reduction in Brier error |
| --- | ---: | ---: | ---: | ---: |
| Jan–Apr | 0.03347% | 0.10850% | 0.03689% | +0.471% [−4.309%, +6.785%] |
| May–Aug | 0.57711% | 0.74176% | 0.35768% | −6.968% [−9.739%, −3.075%] |
| Sep | 0.72244% | 0.87014% | 0.42108% | −8.164% [−11.385%, +8.082%] |

On the primary panel the forecast-to-observed ratio fell from 3.241 to 1.102. The interval for the level-specific score crosses zero. In May–August the observed rate was roughly 17 times as high as in January–April. The history fit then underpredicted it by about 38%. This threshold contributed −0.154 percentage points to the overall −0.214% result. [Inspect all bins](https://EeeEricxiao.github.io/anviltrace/?lang=en&period=may-aug&score=level&target=219&bin=context&expanded=1#peak-study).

The history fit beat the global adjustment on average in each of the three periods, yet both adjustments had higher peak error than the original on the two later panels. A similar reversal appeared in point, by-time and first-hit errors. See the [full comparisons](peak-tables.md) for both block widths.

## A forecast with zero support

One of **50,706,432** evaluated cell forecasts assigned zero probability to its observed peak. In September clip `R19092802137894-4-1473`, origin 12, cell (0, 40), the next 12 pooled values peaked at 11. At +5 minutes the model's lowest category retained about `1.206e-8` probability. Summing the other six categories in float32 gave exactly 1 for a hit at 16. Under the released rank process, avoiding a hit for the full hour was then impossible. Positive path weights cannot restore lost support. Absolute peak log loss is infinite on this panel.

A [post hoc diagnostic](../study/peak/support.py) recomputes the no-hit probability in two ways from the saved [CPU and CUDA outputs](../study/peak/records/support.json). For each of 2,048 refresh patterns, multiply the minimum below-threshold probability in each constant-rank segment, then average using the pattern probabilities. The actual exceedance inputs give zero. Using the normalized lowest-category mass directly gives about `1.122e-9`. The extremely low probability still describes a large forecast error. The comparison retains the original scores. All panels used Brier-based outcomes as planned.

## Limits

Only the January–April peak comparison was primary. The other levels, periods and metrics are exploratory. Paired intervals use 9,999 resamples of connected time blocks across locations, conditional on the trained models. September has just 15 eight-hour blocks. The original SEVIR location sampling, the need for complete clips and the exclusion of times near 4,992 earlier clips all change the population. Season, location and activity can change together. This experiment cannot separate their effects or evaluate operational warning quality. VIL levels refer to [encoded radar values](../DATA.md).
