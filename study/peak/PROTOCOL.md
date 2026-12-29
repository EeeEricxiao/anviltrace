# Can a correction for the peak improve a whole forecast?

## Why another study

The [first study](../PROTOCOL.md) found excess probability of reaching encoded VIL 219 by 60 minutes on its October–November 2019 random-event panel. Those outcomes motivated this question. They have already been seen. The v0.1.0 model, cases, results and released defaults remain fixed.

Here we evaluate a **new postprocessor** on other SEVIR random-event clips. This is a retrospective follow-up with a locally committed plan. It has no independent registry. The catalog, previous outcomes and the entire last archive were available before design. September was outside the previous scoring window. The archive containing it was downloaded and verified for that study. No selected September pixels are used for fitting or selection.

## Population fixed from metadata

The [cohort](records/cohort.csv) has one row for every record in four public VIL objects, September 2018 through the last 2019 random-event archive. See [attribution and sampling](../../DATA.md). The [inventory builder](cohort.py) validates the same catalog digest as the first study. It uses filenames, indices, IDs, times, cadence, dimensions, completeness and coordinate duplication checks. It never uses per-clip intensity extrema. A key combines ID, one-based object number and zero-based row. IDs alone collide.

Apply exclusions in order to the 9,063 rows.

1. Exclude the 1,503 centers at or after 2019-10-01 UTC.
2. Exclude 666 with nonzero missing fraction, then 24 without exactly 49 offsets from −120 to +120 minutes at five-minute increments.
3. Exclude 3,777 whose four-hour midpoint is within **250 minutes inclusive** of any of the 4,992 previously modeled or scored clips across all locations. Use the midpoint of the *actual first and last scans* for the prior records. Some storm centers differ from this time by one or two minutes. This removes contact plus a ten-minute guard. The closest surviving scan windows are 700 seconds apart.

All retained place–time tuples are unique. Require more than 16 hours between centers on opposite sides of each split boundary. A missing pixel or any discrepancy in source layout, row order or timing stops processing for review. Keep all 3,093 remaining clips and the same three origins 12, 24 and 36. For each issue use only its 13 past and current scans. Verify the next 12 scans. [Pooling, thresholds and equality](../PROTOCOL.md) remain unchanged.

| Center in UTC | Role | Clips | Centers | Dates | 8 h blocks | 16 h blocks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sep–Nov 2018 | Fit | 872 | 109 | 55 | 64 | 40 |
| Dec 2018 | Select | 387 | 49 | 19 | 21 | 16 |
| Jan–Apr 2019 | Primary comparison | 1,153 | 145 | 60 | 63 | 49 |
| May–Aug 2019 | Seasonal check | 385 | 49 | 33 | 34 | 33 |
| Sep 2019 | Separate check in previously stored archive | 296 | 37 | 14 | 15 | 11 |

This exclusion samples periods away from the prior storm and transfer clips. It can exclude active weather even at distant locations. It changes the mix of seasons, regions and intensities. Completeness conditions on future availability. Shared weather systems may still induce dependence. These panels cannot estimate performance at arbitrary places or operational alert quality.

## What is allowed to change

Take the released `main-4357` network with SHA-256 `a354f1aae71c639a5b168c91764f9641e055755d60634fdc32684cb9826aa45d`. Use its per-scan ordered probabilities and rank retention, evaluated once per issue. Compute the reference probability law and both changes of measure in float64 from the same float32 network outputs.

Let each scan's category count the levels reached, from 0 to 6. For one cell write `M` for the largest future category, `q` for its seven probabilities under the original rank process and `Y` for the realized largest category. Obtain `q` by differencing terminal exceedance probabilities. Given issue information `x`, let `z = x B`. Multiply each **entire path** by `exp(z[M])` and divide by `sum(q exp(z))`. This keeps the conditional distribution given the peak and never adds a path the base law rules out. It generally changes even the first scan. Use the full-hour normalizer for every shorter-horizon query. Continue to model one cell at a time, with no joint spatial distribution.

Compare three forecasts.

- **Raw** uses a zero vector of logits.
- **Global** uses just an intercept with seven coefficients.
- **Context** is the primary candidate. Use eight features and seven outputs, with no added trainable parameters.

In order, context features are a constant 1, current local peak, current local mean, largest local peak over the 13 scans, current counts of cells reaching 133 and 181, count of cells reaching 219 at least once in the 13 scans, and the difference in the transformed 133 counts between the current and oldest scans. Divide local intensities by 254. Map each field count `n` to `log(1+n) / log(1+9216)` before taking any difference. Counts use pooled peaks. These features use no dates, locations, issue indices, future outputs or event metadata.

## Fit and lock

Before fitting, commit this plan and the population. Download and verify the 2018 development rows only. For each fitted method, minimize

```text
mean(log(sum_m q[m] exp(z[m])) − z[Y]) + (lambda / 2) sum_ij B[i,j]^2
```

over the fit clips with equal weight per cell and issue. This convex contrast equals the change in peak log loss on supported observations. The stated formula also defines its finite continuous extension when the raw model assigns zero probability to the observed class. Count these cases. Do not report finite absolute log loss for impossible outcomes. Use the symmetric penalty on all seven columns, including the intercept, with lambda in `{0.000001, 0.00001, 0.0001, 0.001}`. Verify the maximum absolute component of the penalized gradient is at most `1e-8`.

At prediction time subtract the maximum logit per cell and clip from below at −6 to bound the relative weights. Count any cells affected. Select the lambda separately for each method with the lowest December primary score, favoring stronger regularization on an exact tie. Refit each selected configuration on both 2018 splits. No further selection of methods, seeds or thresholds. Freeze the final coefficients, inputs, implementation and evaluation program before requesting any VIL rows for January–August 2019 or pooling September. Generate separate checksums and record any deviations. A validation loss higher than raw does not cancel evaluation.

## Outcomes and uncertainty

The single **primary comparison** is context versus raw on January–April 2019. The primary score is the mean Brier score at +60 minutes for reaching each of the six thresholds at least once, equivalently the ranked probability score of the peak divided by six. Weight levels, 9,216 cells, three issues and clips equally. Lower is better. Skill is `100 × (raw − candidate) / raw`. Report paired absolute differences as well.

Secondary summaries include the global fit, context versus global, the separate later panels, and all of the following.

- Report Brier scores, forecast and observed frequencies at +60 for each level. Show the ratio when the observed rate is positive. Include 219 even if rare or unfavorable.
- Report Brier scores for the point probabilities and the by-time probabilities averaged over 12 leads and six levels. Measure first-time error by the sum of squared errors over 13 categories including no hit, then average over levels, cells, issues and clips.
- Give the number of clips and time blocks containing any observed 219 hit. A ratio close to one does not establish conditional calibration.

Use [the original time-block method](../compare.py) on each split separately with 9,999 paired PCG64 draws, seed 61937, first at eight hours then 16 hours. Average the three issues within a clip and resample connected time blocks across locations, keeping equal weights per sampled clip. Use percentile endpoints 2.5% and 97.5%. Do not treat cells, issues or nearby centers as independent. These descriptive intervals condition on the trained and selected models. The small number of September blocks warrants particular caution.

Call the primary result positive only if the eight-hour interval for paired improvement lies entirely above zero. Show the 16-hour sensitivity regardless. Keep all other estimates exploratory. Report adverse changes explicitly. A positive primary result alone does not replace the released model or justify an operational recommendation.
