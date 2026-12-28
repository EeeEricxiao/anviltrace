# What is the chance of at least one hit?

Suppose the exceedance probabilities for three successive scans are all 0.4. A forecaster who reuses one rank at all three times gives a probability of 0.4 for seeing any exceedance. A forecaster who draws three independent ranks gives $1-0.6^3=0.784$. The pointwise probabilities alone do not decide between these answers.

## A law for one forecast cell

For each lead $t$ let $p_{t,k}$ be the probability that the VIL category reaches threshold $k$. The thresholds increase in intensity and $p_{t,k}$ is non-increasing in $k$. Let $r_2,\ldots,r_T$ be numbers in $[0,1]$. The model fixes these probabilities using only the observed frames.

1. Draw $U_1$ uniformly on $[0,1)$.
2. At lead $t>1$, keep $U_{t-1}$ with probability $r_t$. Otherwise draw a fresh independent uniform rank. All refresh decisions are independent conditional on the model output.
3. Reach threshold $k$ at lead $t$ if $U_t < p_{t,k}$.

Each $U_t$ is uniform. The one-step marginals are therefore unchanged by any choice of $r$. Because a lead uses a single rank for all thresholds, exceeding a higher level implies exceeding every lower level. Consequently the cumulative probabilities increase with available time and decrease with threshold. This remains true when the probabilities fluctuate as an echo enters and leaves a tile.

The process describes **one cell at a time**. It does not specify joint spatial scenarios or the chance of a hit anywhere along a route. It allows positive association and independence. It cannot express negative dependence, and a single retention probability per transition may fit weak and strong echoes differently.

## Exact first passage

Fix $k$ and suppress its index. Write $F_t$ for the probability of at least one hit in the first $t$ leads, with $F_0=0$. Conditional on the last fresh draw being step $s$, the chance of a hit in the run ending at $t$ is $M_{s,t}=\max_{j=s}^t p_j$. The prefix before the fresh draw is independent of that run. Set

$$
A_{s,t}=F_{s-1}+(1-F_{s-1})M_{s,t}.
$$

The probability of that last draw position is $(1-r_s)\prod_{i=s+1}^t r_i$, with $r_1=0$. Sum $A_{s,t}$ using those weights. In code, sweep backward from $t$ to build the suffix maxima and evaluate the weighted sum with the following forward recursion.

$$
v_1=M_{1,t}, \qquad
v_s=A_{s,t}+r_s(v_{s-1}-A_{s,t}), \qquad F_t=v_t.
$$

This uses $O(T^2)$ work to obtain **all** prefixes, with $O(T)$ scratch per cell and threshold. It never divides by a probability. The boundaries $r=0$ and $r=1$ recover independent ranks and the running maximum. The mass of first arrival at $t$ is $F_t-F_{t-1}$. The remaining mass $1-F_T$ means no hit. For any interval, start the calculation at its left end with a fresh uniform rank. That gives an unconditional interval query given the observed history. Given no earlier hit through $a$, the conditional probability through $b$ is $(F_b-F_a)/(1-F_a)$ when $F_a<1$.

## Reverse pass

The [CUDA implementation](../src/anviltrace/rank.cu) works backward over $t$. It replays the short $v$ recursion within one thread, avoiding storage of the full triangle. If the incoming adjoint of $v_s$ is $g$, add $g(v_{s-1}-A_{s,t})$ to the retention derivative. Send $gr_s$ to $v_{s-1}$ and $g(1-r_s)$ to $A_{s,t}$. The two outgoing factors from $A_{s,t}$ are $(1-M_{s,t})$ for the earlier arrival and $(1-F_{s-1})$ for the suffix maximum.

A forward sweep routes suffix derivatives to the earliest occurrence of each peak. The [PyTorch implementation](../src/anviltrace/arrival.py) chooses the same subgradient for ties. A final sum reduces the six retention derivatives, avoiding global scatter atomics. The CUDA specialization supports first derivatives at 12 leads and 6 levels. The reference supports arbitrary positive lengths and level counts.

## How long is the echo present?

Let $N$ count future scans at or above one level. Its mean is $\sum_t p_t$. For $i<j$, the two ranks are equal with probability $R_{ij}=\prod_{t=i+1}^j r_t$ and otherwise independent. Thus

$$
\mathrm{Var}(N)=\sum_t p_t(1-p_t)+2\sum_{i<j} R_{ij}\left(\min(p_i,p_j)-p_i p_j\right).
$$

This counts sampled instants, including gaps. It is not a continuous storm duration.

## Tests

[Independent enumeration](../tests/test_arrival.py) integrates the uniform ranks for every one of the $2^{11}$ refresh patterns in a 12-step example. It checks all prefix probabilities, counts and second moments. Other tests cover Monte Carlo paths, finite differences, endpoints, shape validation and ordered levels. [Device tests](../tests/test_cuda.py) compare values and first derivatives, including flat segments, zero and unit probabilities, unusual strides and a nondefault CUDA stream.


## Counts and consecutive runs without sampling

A cell can exceed a threshold three times with two gaps, or for three consecutive scans. [Both queries](../src/anviltrace/spells.py) can be evaluated under the same rank process without drawing paths.

For one threshold, sort all $T$ values $p_t$ and insert 0 and 1. These cut points split the possible ranks into $T+1$ bands. Keep zero-width bands on ties. For each scan $t$, every rank in a given nonempty band yields the same hit indicator. Write $w_b$ for the width of band $b$ and $D_{b,j}$ for the joint mass of band $b$ and a discrete state $j$. Begin in state 0 with mass $w_b$. Before applying the next hit indicator, propagate

$$
D'_{b,j}=r_t D_{b,j}+(1-r_t)w_b\sum_c D_{c,j}.
$$

For counts, increment $j$ on hits and leave it unchanged on misses. After the final scan, sum out the rank bands to get the probability of each possible count. For an uninterrupted run of length $L$, increment $j$ on hits and reset to zero on misses. Record and remove mass as soon as it reaches state $L$. Its cumulative sum gives the chance of having completed such a run by each lead. Only future scans within the chosen window count.

The computation costs $O(T^3)$ for the full count distribution and $O(T^2 L)$ for a run query after sorting. The code targets selected cells. The dedicated $O(T^2)$ arrival computation used over whole grids is the special case $L=1$. Compact implementations agree with enumeration of all combinations of resets and per-segment rank intervals on [small examples](../tests/test_spells.py). Away from ties, the sorted-width representation also supports derivatives.

These are probabilities implied by the fitted process. The training objective and primary study address single scans and first hits. A good score on those outcomes alone does not establish calibration for runs.
