# When does the temporal model help?

[Explore the scores](https://EeeEricxiao.github.io/anviltrace/?lang=en#study) · [Numerical appendix](tables.md) · [Protocol](../study/PROTOCOL.md) · [Reproduce](../study/README.md) · [Runtime checks](performance.md)

The learned dependence across scans improves first-hit estimates over three rules that hold every single-scan forecast fixed. There is little evidence that adding the transport branch improves the primary storm score over a matched neural network. A mixture of the three full fits scores better than the prespecified single fit in both 2019 samples.

## The primary comparison

For every cell, threshold and lead, the target is one if **any** future scan up to that lead reached the encoded level. The forecast is the probability of that event. Average their squared difference over 9,216 cells, 6 thresholds, 12 leads and 3 origins per event. Then average the event scores. The Brier score is smaller for a better prediction.

The [reference](../study/flow.py) estimates motion with DIS optical flow, advects the latest image and looks up conditional frequencies learned from the training data. The cumulative forecast uses running maxima of the transported signals. Thus the baseline already has calibrated probabilistic outputs and sees the recent motion. Raw advection and persistence are included in the full contrasts.

| Panel | Events | AnvilTrace | Calibrated advection | Relative reduction | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Validation](../study/records/validation/comparison.csv) | 635 | 0.026704 | 0.031845 | 16.14% | 15.77 to 16.44% |
| [Storm test](../study/records/test/comparison.csv) | 1,050 | 0.025487 | 0.030626 | **16.78%** | 16.47 to 17.07% |
| [Transfer](../study/records/transfer/comparison.csv) | 1,466 | 0.015466 | 0.018673 | 17.18% | 16.62 to 17.76% |

Only the storm test versus calibrated advection is the primary comparison. Its absolute reduction is 0.005139. AnvilTrace has lower error on 3,145 of 3,150 issues and on all 1,050 events after averaging the three origins. The transfer comparison favors AnvilTrace on 4,380 of 4,398 issues and 1,465 of 1,466 records. Wins count strict improvements. Small and large wins count equally.

**Persistence at issue time.** Each of the 72 threshold and lead combinations shows an aggregate improvement on both panels. Restricting to cells below the threshold at issue still gives 72 out of 72. On that subset the pooled reduction is 17.00% for storms and 17.76% for transfer. The denominator is the number of eligible cell forecasts. A single forecast cell, event or particular weather system can show the reverse.

**Two distinct scores.** For the probability of a hit at a particular lead, relative Brier reduction is 14.55% on storms and 13.63% on transfer. For the probability mass over first-hit time, with 12 time classes and a no-hit class, the reductions are 10.80% and 10.66%. This last quantity sums over all 13 classes. Its absolute scale differs from the binary scores.

## Which changes matter?

![Relative reduction of the primary model against seven controls. Both panels favor modeling temporal dependence. The transport contrast includes zero for the storm test.](figures/effects.svg)

Read a row as `100 × (reference − main) / reference`. The intervals describe sampling variation conditional on the fitted networks. The [appendix](tables.md) lists both block widths, losses and win counts.

* **Dependence.** With identical single-scan probabilities, the learned rank transitions reduce cumulative error against both extremes on the storm test. They also reduce it by 1.02% [0.86, 1.20] against a fixed 0.68 transition chosen on validation. At +5 min the future comprises only one scan. All of these policies must agree there.
* **Target.** Training with the cumulative loss and learning retention gives a 2.06% reduction versus training without that loss and using a validation-selected rate. That ablation changes both learning and the deployed temporal policy.
* **Transport.** At seed 4357 the storm estimate versus the matched direct model is **+0.006%** [−0.180, +0.256]. The full model wins 450 of 1,050 events, and the pooled contrast for initially inactive cells is −0.068%. Averaging the three seed-matched losses gives +0.127% [−0.053, +0.365]. The comparison on transfer is more favorable, +1.049% [0.755, 1.359] for the primary seed. It does not identify the reason for the difference between samples.
* **Mixture.** Averaging three complete predictive laws gives losses of 0.025208 and 0.015279. The mixture beats the single model on all 72 threshold and lead combinations in both panels, at the cost of running three models. Averaging the three losses would answer a different question. The lab uses the prespecified single fit. The [Python interface](api.md#load-a-matched-control-or-mixture) also exposes the mixture.

[Inspect the largest storm event loss against the direct model](https://EeeEricxiao.github.io/anviltrace/?panel=test&reference=direct-4357&rank=low&focus=casebook#study)

![Model with transport, model without transport and observed cumulative hit for the most unfavorable event, S850648.](figures/test-maps.png)

Event S850648 is ranked by the average difference over three issues, six levels and twelve leads. The display uses the issue closest to the event mean and shows just the VIL ≥ 133, +60 min slice. Maps are rounded to 1/255 for display. Brier scores use the original probabilities. This is a [retrospective illustration](../study/CASES.md).

## A high threshold under a sampling shift

[Open the expanded probability scale](https://EeeEricxiao.github.io/anviltrace/?lang=en&panel=transfer&level=219&lead=60&expand=1&focus=calibration#study)

![Transfer calibration at the highest threshold. Predicted frequencies exceed observations in the lower probability bins.](figures/rare.png)

At VIL ≥ 219 by +60 min the storm-test forecast mean is 2.533% and the observed rate is 2.696%. In transfer the model predicts 0.238% against an observed 0.111%, a **2.14×** ratio. That is 44,934 hits among 40,531,968 overlapping cell forecasts. In the lowest bin alone there are 32,881,935 observations. Their mean forecast is 0.0164% against an observed frequency of 0.0015%.

A low average score can coexist with substantial **relative** overprediction for rare hits. This example was chosen after inspecting the tables. It is descriptive. No recalibration or threshold choice using these outcomes enters the released model. The [probability tables](tables.md) report all six levels for this lead. The [interactive plot](https://EeeEricxiao.github.io/anviltrace/?panel=test&focus=calibration#study) and CSV files also cover +5 and +30 minutes.

## Counts and consecutive scans

A hit at any future scan, three hits with gaps and three hits in a row are different events. The [supplement](../study/EXTENSION.md) evaluates the latter types of questions from the same joint law. It was planned after development results and before scoring either 2019 panel.

Across the five count and run endpoints the learned retention scores better on average than its fixed-rate control, with smaller improvements than against independence. For a run of three at any point in the hour the storm reductions are 0.23% versus fixed and 11.21% versus independent. The corresponding transfer reductions are 0.34% and 10.98%. Longer runs refer to sampled instants. Nothing was observed continuously between scans.

## What the intervals cover

* **Sampling.** 1,841 events trained the model and 635 were used for validation. Storm tests use reported-event records from January through September 2019. The later 1,466 transfer records span October and November and favor locations near strong echoes. They cover just 184 distinct center times over 58 dates. Neither sample represents all weather at arbitrary locations.
* **Dependence.** The 95% intervals resample entire linked time blocks, retaining repeated forecasts and locations within a block. For storm tests there are 159 blocks under the eight-hour rule and 96 under the sixteen-hour rule. Transfer has 66 and 19. Largest transfer blocks contain 88 and 262 records respectively. The effective number of independent observations is unknown.
* **Sensitivity.** The wider grouping gives intervals for the calibrated advection contrast of 16.47 to 16.99% on storms and 16.44 to 17.84% on transfer. These are paired percentile estimates using 9,999 draws with the networks held fixed. Repeated training with different seeds, changed locations, season and other uncertainties can alter performance.
* **Scope.** The protocol and weights were committed in a private repository before acquiring the 2019 radar arrays. See the [chronology](../study/README.md#timing-of-design-choices) for the exact order. The other comparisons are exploratory and have no multiplicity correction. Lower aggregate loss on the later sample does not establish better operational performance.
