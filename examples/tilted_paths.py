"""Change one peak category's odds and query the resulting one-cell forecasts."""

from __future__ import annotations

import torch

from anviltrace import peak
from anviltrace.arrival import first_mass
from anviltrace.formats import CUTS
from anviltrace.predict import Predictor, example


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    base = Predictor()(example())
    # Keep all six levels. Even an adjustment to category 6 can change the
    # probability of reaching level 133. The factors here are illustrative.
    p = base.point[None, :, :, 48, 48]
    keep = base.keep[None, :, 48, 48]
    k = CUTS.index(133)
    print("peak factor   P(by 60)   P(run >= 3)   expected hits   P(peak >= 219)")
    for factor in (0.25, 1.0, 4.0):
        weights = torch.ones((1, 7), dtype=torch.float64)
        weights[0, -1] = factor
        law = peak.reweight(p, keep, weights)
        count = peak.count_pmf(p, keep, weights)[0, :, k]
        run = peak.streak_cdf(p, keep, weights, 3)[0, -1, k]
        by = law.cdf[0, -1, k]
        first = first_mass(law.cdf)[0, :, k]
        expected = count @ torch.arange(13, dtype=torch.float64)
        torch.testing.assert_close(by, 1 - count[0])
        torch.testing.assert_close(first[-1], count[0])
        torch.testing.assert_close(expected, law.point[0, :, k].sum())
        print(f"{factor:11.2f}  {by:9.3%}  {run:12.3%}  {expected:14.4f}  {law.peak[0, -1]:15.4%}")

    paths = peak.sample_cell(p, keep, weights, 3, generator=torch.Generator().manual_seed(42))[0]
    likelihood = peak.path_probability(
        p.expand(3, -1, -1), keep.expand(3, -1), weights.expand(3, -1), paths
    )
    print("Sampled category sequences under the last setting and their exact probabilities")
    for row, prob in zip(paths, likelihood, strict=True):
        print(" ".join(map(str, row.tolist())), f"{prob:.8g}")


if __name__ == "__main__":
    main()
