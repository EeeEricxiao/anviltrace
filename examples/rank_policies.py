"""Check the temporal dependence assumption for identical single-scan forecasts."""

import torch

from anviltrace.arrival import arrival
from anviltrace.predict import Predictor, example
from anviltrace.spells import count_pmf, streak_cdf


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    forecast = Predictor()(example())
    # One batch entry, twelve leads and one threshold.
    p = forecast.point[None, :, 2:3, 48, 48].double()
    r = forecast.keep[None, :, 48, 48].double()
    independent = 1 - (1 - p).prod(dim=1)
    shared = p.amax(dim=1)
    print("rank policy      any hit    3 in a row   mean count")
    for name, rate in [
        ("independent", torch.zeros_like(r)),
        ("learned", r),
        ("fixed 0.68", torch.full_like(r, 0.68)),
        ("shared", torch.ones_like(r)),
    ]:
        any_hit = arrival(p, rate)[:, -1]
        run = streak_cdf(p, rate, 3)[:, -1]
        count = count_pmf(p, rate)
        mean = (count * torch.arange(13).reshape(1, -1, 1)).sum(dim=1)
        torch.testing.assert_close(mean, p.sum(dim=1))
        torch.testing.assert_close(count[:, 0], 1 - any_hit)
        if name in {"independent", "shared"}:
            torch.testing.assert_close(any_hit, independent if name == "independent" else shared)
        print(f"{name:14} {any_hit.item():9.4%} {run.item():13.4%} {mean.item():11.4f}")


if __name__ == "__main__":
    main()
