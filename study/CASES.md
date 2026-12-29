# Which forecasts should we inspect?

## Starting examples

The lab opens on the [four validation clips](records/examples.json) chosen
before measurement. Within each of the hail, flash flood, thunderstorm wind
and lightning strata, rank the current number of cells at VIL ≥ 160 at
origin 12. Break ties by event tag. Select zero-based rank
`floor(0.75 × (n − 1))`. The [selection code](examples.py) uses no future score.
The initial threshold is 133 and the initial cell is (48, 48).

## Held-out illustrations

This display rule was written after validation and before scoring the two
2019 panels. It deliberately uses the outcomes to show model disagreements.
It does not affect the forecasts, the primary reference or any aggregate.

The direct network was close to the full network on validation. Can the
two architectures still behave quite differently on individual storms?
For **each** of the test and transfer panels, use the following deterministic
rule. Work from the published issue losses, including their rounding.

1. Subtract the primary cumulative Brier loss from the loss of the direct
   network trained with the same seed, 4357. Positive favors the full model.
   Average the three differences for each event.
2. Sort by that event difference, breaking ties by event tag. Take the first,
   lower median and last record. These are examples at three ranks, including
   both extremes. They cannot estimate how frequently either model wins.
3. Within each selected event take the issue whose difference is closest to
   its event mean. Break ties by earliest origin.
4. Show the cumulative forecast through +60 minutes for encoded VIL ≥ 133 and
   whether any of those 12 future scans reached that threshold. Retain the
   full grid. No selection of a favorable tile, cutoff or lead.

The displayed slice can favor a different forecast than the event average,
which includes all six thresholds, all 12 leads and all three issues.
Transport is trained jointly with the rest of each network. These comparisons
do not isolate a physical causal effect of advection.
