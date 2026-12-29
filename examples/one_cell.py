"""Compare at-time probability, first arrival and runs without external data."""

import argparse

import numpy as np
import torch

from anviltrace.ensemble import load_study
from anviltrace.predict import Predictor, example, read_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", nargs="?", help="optional .avh or .npy input")
    parser.add_argument("--models", help="average three main fits from this directory")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    history = example() if args.history is None else read_history(args.history)
    model = Predictor() if not args.models else load_study(args.models, "mixture")
    forecast = model(history)
    row = forecast.cell(48, 48, 133, length=3)

    # A first-hit mass and a hit count give two ways to ask about an empty hour.
    np.testing.assert_allclose(np.cumsum(row["first"]), row["by"], atol=1e-9)
    np.testing.assert_allclose(row["count"][0], row["none"], atol=1e-9)
    np.testing.assert_allclose(row["count"] @ np.arange(13), row["expected_hits"], atol=1e-9)
    np.testing.assert_allclose(forecast.cdf[:, 2, 48, 48], row["by"], atol=2e-6)

    print(f"Model {forecast.name}   cell (48, 48)   encoded VIL >= 133")
    print(f"Hit at +60 min             {row['point'][-1]:.4%}")
    print(f"Any hit within the hour    {row['by'][-1]:.4%}")
    print(f"At least three hits        {sum(row['count'][3:]):.4%}")
    print(f"Three consecutive hits     {row['run_by'][-1]:.4%}")
    print(f"Expected number of hits    {row['expected_hits']:.4f}")
    if row["by"][-1] > 0:
        print(f"Mean count given any hit   {row['expected_hits'] / row['by'][-1]:.4f}")


if __name__ == "__main__":
    main()
