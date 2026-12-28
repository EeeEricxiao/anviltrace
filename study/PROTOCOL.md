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
