# Changing a forecast by its maximum

Suppose the model predicts too many strong peaks. Changing just the last entry of a probability curve can leave its values at earlier leads larger than the probability of *ever* seeing a hit. It also leaves open what to do with the count distribution. AnvilTrace can instead adjust the probability of every complete path.

## A concrete example

Run `python examples/tilted_paths.py` on the bundled S770190 history. At cell (48, 48), multiply the relative weight of every future path reaching 219 by the factor shown. Leave every other path at unit weight. The example uses illustrative values chosen for clarity. They are unrelated to the fitted corrections in the [follow-up experiment](../study/peak/PROTOCOL.md).

| Factor | Reach 219 | Reach 133 | At least 3 consecutive scans ≥133 | Expected scans ≥133 |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 | 2.312% | 40.344% | 14.416% | 1.0285 |
| 1 | 8.648% | 44.214% | 17.843% | 1.2580 |
| 4 | 27.466% | 55.706% | 28.019% | 1.9394 |

Why does 133 change too? Every path reaching 219 also reaches 133. If the old probabilities of reaching those two levels are $a$ and $b$ respectively, a factor $f$ on 219 changes the probability at 133 to $(b+(f-1)a)/(1+(f-1)a)$. The run column also depends on **when** those peaks occur.

## Definition

Let $C_t$ count the ordered thresholds exceeded or equaled at future scan $t$, and $M=\max_t C_t$. Use all $K$ levels and all $T$ future scans. Given the input history, pick finite positive weights $w_0,\ldots,w_K$. Write $q_m=P(M=m)$ for the unadjusted peak probabilities. Under the adjusted law,

$$
P_w(C_{1:T}=c)=P(C_{1:T}=c)\frac{w_{\max_t c_t}}{Z}, \qquad
Z=\sum_{m=0}^K q_m w_m.
$$

The peak itself has probability $q_m w_m/Z$. Within paths having the same peak, all probability ratios are unchanged. This limits what can be repaired. A timing mistake *conditional on that peak* persists. A path with zero support stays impossible.

The weight is fixed by the issue history. No future observation is supplied to the model. Even a five-minute query uses the full forecast window. For two independent scans each with hit probability 1/2, the four paths are equally likely. Giving three times as much weight to paths with a hit produces masses $(1,3,3,3)/10$ for paths 00, 01, 10, 11. The probability of a hit at scan one becomes 0.6. Tilting the one-scan forecast in isolation would give 0.75.

## Torch algorithm

The [base process](rank.md) uses a uniform rank retained between adjacent times with probability $r_t$ and redrawn otherwise. Split the unit interval at all $TK$ forecast cutoffs. Band $j$ has width $d_j$ and defines a deterministic category $c_t(j)$ for every scan. Repeated endpoints create zero-width bands and never create extra probability.

Track the current band and running maximum $m$. Before moving to the next scan, form the backward expectation $V_t(j,m)$ of the final weight given this state. Start with $V_T(j,m)=w_m$. For a transition into scan $t$ define $A_t(j,m)=V_t(j,\max(m,c_t(j)))$. Then

$$
V_{t-1}(j,m)=r_t A_t(j,m)+(1-r_t)\sum_i d_i A_t(i,m).
$$

The normalizer is $\sum_j d_j A_1(j,0)$. In the forward pass, carry ordinary probability mass $F_t(j,m)$ by retaining bands or redistributing mass by width, then collecting maxima up to $c_t(j)$ into that bin. The posterior probability of the state at any scan is $F_t(j,m)V_t(j,m)/Z$. Sum over states with the requested current category or maximum to obtain point or cumulative probabilities.

A hit counter can travel with each state. For a run query, absorb the mass that first completes the run at each scan, multiply by the suffix expectation there, and sum over completion times. Simply stopping the recurrence when a run completes would omit the contribution of later peaks.

**Sampling.** Conditional on the previous state $(j,m)$, assign mass $r_t A_t(j,m)$ to retention and $(1-r_t)d_i A_t(i,m)$ to a refresh into band $i$. Normalize, sample and update the maximum. This draws exactly from the weighted categorical law without a rejection loop. The returned batch describes separate cell laws. It does not define a spatial movie.

## CUDA algorithm

For each threshold $k=1,\ldots,K$ and bound $m=k,\ldots,K$, integrate the joint mass of a point hit or a first hit with $M\le m$. There are 21 pairs at six levels. A pair only needs the cutoffs for a hit at $k$ and a forbidden hit at $m+1$. With 12 scans, the union fits in a warp. The final cap is unrestricted.

Each warp sorts rank boundaries, computes backward cap survival, then propagates both all surviving mass and the portion without prior hits. For a hit event $E$ let $J_m=P(E,M\le m)$. Summation by parts gives

$$
P_w(E)=\frac{w_K J_K+\sum_{m=k}^{K-1}(w_m-w_{m+1})J_m}{Z}.
$$

The same 21 joint queries serve many different weights. `peak.compare_weights` shares this work on CUDA. Summing first-hit masses over time yields the by-time curve. The signed differences can amplify roundoff, so this specialization accepts a largest-to-smallest weight ratio of at most 4096. The experiment bounds it by $\exp(6)$.

## API notes

- `peak.peak_pmf(p, keep)` gives the original maximum distribution. `peak.reweight(p, keep, weight)` returns `point`, `cdf` and `peak` under the changed measure. Inputs are [batch, time, level, …], [batch, time−1, …] and [batch, level+1, …]. Weights are positive factors. A common scale per cell cancels out.
- `peak.count_pmf`, `peak.streak_cdf`, `peak.path_probability` and `peak.sample_cell` take selected cells with no spatial dimensions. Keep all levels even when asking about only one. Use `arrival.first_mass(result.cdf)` for first-hit times and the no-hit atom.
- Use the original inputs and weights for every query. Feeding adjusted point probabilities back through the old retention process generally describes a different law.
- All probability calculations use float64. The Torch implementation supports differentiation away from ties. The CUDA path supports inference only. For large CPU batches, process cells in chunks.
- [Tests](../tests/test_peak.py) enumerate rational paths and all refresh masks, check posterior identities and gradients, and compare the two algorithms across ties, extreme retention and noncontiguous inputs.
