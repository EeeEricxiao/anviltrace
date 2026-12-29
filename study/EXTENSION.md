# Additional checks of count and run forecasts

**Status of these questions.** The [primary protocol](PROTOCOL.md) and
[forecast freeze](records/freeze.json) stand as written. We specified this
supplement after seeing the development results. Retrieval of the 2019
archives had started, but no 2019 sequences had yet been pooled for inference
or scored. These are exploratory checks. They do not change the primary
outcome, the training objective or the deployed fit.

## Does the fitted path law generalize to other questions?

The browser also answers a question about consecutive scans. Low error for
the first hit alone cannot validate this answer. Check two families of
events using the [same cell-level probability law](../docs/rank.md).

* **Count.** How often is the threshold reached in the next 12 scans? For
  the integer count $N$, score $P(N\ge j)$ at every $j=1,\ldots,12$.
  The mean of the 12 binary Brier scores is a normalized ranked probability
  score. Also report the 13-class Brier score, summed over counts 0 to 12.
* **Run.** Does the next hour include at least $L$ consecutive scans
  at or above the threshold? Use $L=2,3,6$, corresponding to spans
  of 5, 10 and 25 minutes from first to last sample. Require the complete
  run inside the future window. Score each binary probability at +60 min.
  These questions concern sampled instants. An echo can disappear and
  reappear between them.

Use the primary model (seed 4357) for the marginal probabilities throughout.
Compare its learned transitions to three controls that change only the
transition law. Use independent ranks, a single shared rank, and the **same**
constant retention already selected on the validation first-hit objective
(0.68). There is no additional fitting or rate search. None of these
diagnostics was a separate training target. The calibrated advection control
does not define the joint distribution required to answer the questions.

## Scope and checks

Keep all three issues, six inclusive thresholds and all cells for each
event in validation, test and transfer. Report the three populations
separately. Average within event as in the original protocol, and use the
same paired time-block resampling procedure and both block widths. Report
all five scores against all three controls, regardless of the sign of the
difference. Treat intervals as descriptive, without multiplicity correction.

For each level and count or run cutoff, retain the number of forecasts, hits,
sum of predicted probabilities and sum of squared errors. Verify the
following invariants against independently computed quantities.

* At least one hit by +60 min is the same event as $N\ge 1$. Its hit count
  and Brier score must agree with the original lead-by-level tables.
* Count probabilities sum to one. The sum of count survival probabilities
  equals the sum of the 12 single-scan probabilities.
* A streak of length $L$ implies at least $L$ hits. Longer streaks are
  nested within shorter ones.
* Check the optimized implementation against the rank-band tensor reference
  on random and tied inputs, degenerate probabilities, fixed retention
  endpoints and real examples before using it for scoring.
