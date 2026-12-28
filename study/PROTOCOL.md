# Historical first-passage study

## Fixed population

We ask when a cell will first reach or exceed a VIL threshold in the **next** hour. Each cell is a 4 × 4 square of native SEVIR pixels. Data are retrospective and centered on storm reports. This is a conditional benchmark. It cannot estimate how often an arbitrary location will have severe weather.

Only catalog metadata were needed to construct [the complete panel](records/events.csv). Keep all 3,910 VIL entries in the six [storm archives](../DATA.md) in the inventory. Assign 374 records with nonzero missing fraction to `missing` first. Assign 10 additional records with irregular time increments to `cadence`. Do not fill missing frames. All remaining records contain 49 scans on a five-minute grid. A missing pixel in one of these records stops the study for review.

| Split by catalog center in UTC | Events | Distinct episode IDs |
| --- | ---: | ---: |
| Before 2018-07-23 | 1,841 | 1,709 |
| 2018-07-23 through 2018-12-31 | 635 | 588 |
| 2019 | 1,050 | 978 |

We chose July 23 from the timestamps because a simple August 1 boundary allowed scans to overlap. After accounting for the full four hours of every record, the actual train-to-validation gap is 30 h 35 min and the validation-to-test gap is 94 h 55 min. No NOAA episode identifier is shared across splits. The test covers January to September 2019. It is not a complete calendar year.

## Information and targets

Use the first 13 scans visible at an origin, from 60 minutes ago through the present, to predict each of the next 12 scans. Score origins 12, 24 and 36 in the zero-based sequence. Each target scan appears exactly once per event. The next forecast may use a previous target as new history. Score the three forecasts as repeated measurements within an event. Training can draw any integer origin in [12,36].

For each input scan, compute the maximum and half-up rounded arithmetic mean of the encoded VIL values in every nonoverlapping 4 × 4 tile. Use the future maximum alone for verification. This is a peak over an area, not a prediction for its center pixel. We make no conversion from VIL to rain rate. Use all six SEVIR thresholds. A hit includes equality. Exclude the current scan from the future running maximum even if its intensity already exceeds the threshold.

Event type, coordinates, timestamps, episode IDs, future metadata and derived future features do not enter the model. The selection on completeness uses the catalog for the full sequence, which would not be available at forecast time.

## Separation of development and measurement

Architecture, optimization, operating choices and controls are developed on the first two splits. Freeze the final study protocol, model and measurement programs before downloading the 2019 VIL scans. Report deviations, if any, separately. The public catalog already contains metadata on all three splits. Its per-event minima and maxima are not used to design the test population.

## A second population

The [transfer inventory](records/transfer.csv) covers the last random-event VIL object in the same SEVIR release. Exclude 736 September records by center time to separate this panel from the storm test set. Of the remaining 1,503 entries, 37 have nonzero missing fraction. All 1,466 complete sequences have regular nominal five-minute offsets. They span October and November 2019, 184 distinct center timestamps and 58 UTC dates. The file's name ends in `1231` but the catalog lists no December rows in this object.

Each scored location and time is distinct. There are only 1,455 distinct string IDs in these 1,466 records. Key samples by HDF5 file and index, retain duplicate labels, and cluster scores by time. The catalog time for a random record may include seconds. Interpret relative lead time instead of treating the listed center as an exact radar acquisition timestamp.

Apply the same models, thresholds, origins and measures with **no new fitting**. Report separately. This is a shift in season and selection policy together. Random locations in SEVIR favor high VIL and the benchmark cannot attribute a difference to either factor in isolation.


## Models and tuning

Use a single forecast initialized with seed **4357** for the primary comparison. The [committed training plan](plan.py) also fits seeds 6691 and 8821. Each uses 12,000 updates of 16 cases, starting with shuffled event epochs. One of eight square symmetries and one of 25 valid origins is drawn per example. All three architectures within a seed share the sample, augmentation and learning-rate sequences. Evaluate the last exponential moving average, with no selection across checkpoints or seeds. The 128-record validation monitor observes only origin 12 and does not steer training.

* **main** uses backward trajectories, a multiscale categorical mixture and the [learned rank process](../docs/rank.md). It trains on seven-class log loss, pointwise Brier loss and cumulative Brier loss. The latter two use fixed intensity weights to emphasize higher codes. Evaluation gives all thresholds equal weight.
* **direct** bypasses transport entirely. It learns the seven local class probabilities and the rank transitions from the same convolutional trunk. The matching output layer still allocates unused motion and blend channels.
* **instant** keeps transport but removes the cumulative objective. Discard its untrained retention logits. Fit a single retention rate on validation for this run.
* **mixture** averages the three main predictive distributions with equal weights. In a separate sensitivity analysis, average the three *scores* within each family before paired comparisons. This estimates performance for a uniformly sampled fit among the three. It is a different estimand from scoring the mixture.

Given the identical marginal probabilities from the primary model, score independent ranks (`r = 0`), a shared rank (`r = 1`) and a constant retention probability chosen on validation. Fit the constant for **each** main and instant model on all 635 validation events and all three origins. Minimize average cumulative Brier score on the 51-point grid `0, 0.02, …, 1`, choosing the smallest rate in a tie. Keep one rate across all levels, cells and transitions. The validation improvement of a fitted constant is in-sample.

## Reference forecasts

**Persistence** repeats the latest peak as a deterministic forecast. **Advection** uses backward dense inverse search (DIS) flow between the latest and third-latest pooled scans, with equal contributions of peak and mean, Gaussian smoothing, and a speed cap of 3.5 cells per step. Follow this stationary field for up to 12 steps and bilinearly sample the latest peak at each position. Use zero outside. Neither baseline sees future frames.

**Calibrated advection** uses [empirical conditional frequencies](flow.py) from the three origins in the training events. Keys include the lead, current intensity class, a fine bin of the advected peak, and a second bin from a smoothed field whose radius grows with lead. For the cumulative outcome, use running maxima of the two signals. Distinguish trajectories outside the image. Shrink each histogram with 128 pseudo-observations from its parent without the current class, then use the same smoothing weight for the parent towards the global lead-specific distribution with a half count per category. Report the global forecast separately as **climate**. These global frequencies are specific to the selected event panel.

Sort the calibrated cumulative forecasts along time, then clamp the next CDF value to the interval from `max(previous, current point probability)` to `min(1, previous + current point probability)`. The starting value is zero. This retains ordered thresholds and valid first-time masses. No joint law across thresholds and time is asserted for this control. The rank model supplies such a law for a single cell.

## Outcomes

The **primary outcome** is the event-weighted mean squared error of the cumulative probabilities compared with **calibrated advection** on the storm test panel. Give equal weight to all 9,216 cells, six thresholds, 12 leads, three issue times and then events. Each event has the same size. Define improvement as reference loss minus candidate loss and skill as 100 times the improvement divided by reference loss. Smaller loss and higher skill are better.

Secondary outcomes use the same weighting.

1. The Brier score for exceeding a level at a specified scan.
2. The sum of squared errors over 13 mutually exclusive first-time categories, including no exceedance. Average over thresholds, cells and issues. The score ranges from 0 to 2.
3. Scores by threshold and lead for the full panel and for cells **below** the level at issue time. For this latter summary, divide by the count of eligible cells across issues. It describes new future hits among currently inactive cells.
4. Reliability counts and probability sums at 5, 30 and 60 minutes for the primary, mixture, calibrated and same-marginal controls. Use all cells at these leads. The [fixed bins](metrics.py) are closed on the left and open on the right, except that the last contains one.

The primary comparison uses the full test panel and one prespecified fit. Treat the other outcomes, ablations, seed checks and transfer estimates as diagnostics, without multiplicity-adjusted inference. Report unfavorable comparisons as well as favorable ones. Illustrative maps must identify their panel and selection rule.

## Uncertainty and audit

Estimate paired percentile intervals with 9,999 resamples using NumPy PCG64 seed 61937. First average the three issue scores within each event. Cluster events chronologically across locations. Intervals from first scan to eight hours after that scan are linked on overlap or contact. Extend each interval to include the final interval of the same nonzero NOAA episode. Take connected components, so a chain of events may span several days. This preserves all four-hour records, repeated locations within a time and all events from an episode in a block. The zero placeholders in the transfer set do not link episodes.

Each draw samples the original number of blocks with replacement. Use the same multiplicities for all methods and weight every event in a sampled block equally. Recompute both losses and their relative skill on that draw. Report the 2.5 and 97.5 percentiles. Also repeat with 16-hour intervals.

| Split | Blocks, 8 h | Largest | Blocks, 16 h | Largest |
| --- | ---: | ---: | ---: | ---: |
| Validation | 103 | 134 | 51 | 212 |
| Test | 159 | 115 | 96 | 222 |
| Transfer | 66 | 88 | 19 | 262 |

These are intervals for sampling variation conditional on the fitted models, split and clustering assumptions. They cannot account for all long-range weather dependence, seasonal drift or training randomness. Large blocks can dominate a resample, particularly in transfer. A pixel or a scan is never treated as an independent event for these intervals.
