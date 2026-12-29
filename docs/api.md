# Offline Python and command line

[Browser](../lab/README.md) · [Model](model.md) · [Probability law](rank.md) · [Reproduce the scores](../study/README.md)

Use Python 3.11 or later in a fresh environment. The [release](https://github.com/EeeEricxiao/anviltrace/releases/tag/v0.2.0) includes a wheel with the primary model and one observed history. To install it after downloading, run

```sh
python -m pip install ./anviltrace-0.2.0-py3-none-any.whl
anviltrace --cell 48 48 --level 133 --length 3
```

With a source checkout, use `python -m pip install .` instead. To choose a CPU-only PyTorch distribution first, see the [tested environments](../study/README.md#2-install-a-forecast-environment). Inference requires no account and makes no network requests. Start from the repository root for the scripts in `examples/`.

## One history, several questions

```python
from anviltrace.predict import Predictor, example

predict = Predictor()
forecast = predict(example())
query = forecast.cell(48, 48, level=133, length=3)
print(f"At the last scan    {query['point'][-1]:.3%}")
print(f"By the last scan    {query['by'][-1]:.3%}")
print(f"Run of three scans  {query['run_by'][-1]:.3%}")
```

On the bundled example the three answers are approximately 29.015%, 44.214% and 17.843%. The [complete example](../examples/one_cell.py) also calculates the expected count conditional on at least one hit. [Compare four rank policies](../examples/rank_policies.py) to change the dependence across time while keeping the point forecasts fixed.

```sh
python examples/one_cell.py
python examples/rank_policies.py
anviltrace --export-example input.avh
anviltrace input.avh --json --output maps.npz
```

Output paths must be new. `--json` prints the full cell result plus model and input digests to standard output. Omitting the input selects validation clip `S770190` at 2018-07-29 20:40 UTC. The example has 13 observed scans only. The [lab](../lab/README.md) carries subsequent scans separately for scoring.

## Input contract

Pass a NumPy array directly to the predictor. For a file use `read_history`, which returns pooled observations.

```python
from anviltrace.predict import Predictor, read_history

predict = Predictor()
forecast = predict(read_history("input.avh"))
```

| Input | Layout | Values |
| --- | --- | --- |
| Native NPY | `[13,384,384]` | Time, row, column |
| Pooled NPY | `[13,2,96,96]` | Time, feature, row, column |
| AVH | Headerless pooled history, C order | 239,616 bytes |

Inputs are chronological uint8 SEVIR VIL codes, sampled every five minutes. The final input frame is time zero. The native reader pools non-overlapping 4 × 4 tiles. Feature 0 is the maximum. Feature 1 is `floor((sum + 8) / 16)`. The predictor rejects code 255 and pooled means larger than their peak. Files do not carry timestamps or evidence of the encoding. The caller is responsible for order, cadence and sensor compatibility. NPY versions 1 and 2 support C and Fortran layouts. Payload size must match the shape exactly. Object arrays, archives, extra frames, and trailing bytes are rejected.

The digest covers the canonical pooled input in C order. Two native files with the same pooled values give the same digest. To export data for the browser use `numpy.save("input.npy", array, allow_pickle=False)` or `array.tobytes(order="C")` for an already pooled AVH history.

## Coordinates, thresholds and cell queries

Use Python integers for `x` (column) and `y` (row), each between 0 and 95 from the upper left. A tensor index uses the opposite order, `[..., y, x]`. Level choices are 16, 74, 133, 160, 181 and 219. Equality counts as a hit. These are encoded VIL thresholds. The 12 output instants start at +5 minutes and end at +60. Every event excludes the observed input, even if it ends above the threshold.

| `forecast.cell(x, y, level=133, length=3)` field | Meaning |
| --- | --- |
| `point[t]` | Probability of a hit on scan `t + 1` |
| `by[t]` | Probability of any hit through that scan |
| `first[t]` | Probability the first future hit is on that scan |
| `none` | Probability of no hit during the next hour |
| `count[j]` | Probability of exactly `j` hits over 12 scans, including gaps, for `j = 0…12` |
| `expected_hits` | Sum of point probabilities |
| `run_by[t]` | Probability a run of at least `length` consecutive hits is complete by that scan |
| `retention` | Eleven transition probabilities, from the first future scan onward |
| `cell`, `level`, `minutes`, `length` | Query metadata |

Run lengths range from 1 to 12. Three consecutive hits span ten minutes between the first and last sample. Cell calculations re-evaluate the rank law in float64 using the inferred float32 marginals. Last digits can differ from the float32 grid. The method gives the distribution of events **at a single cell**. It cannot support a joint probability for a region or route.

## Inspect a complete forecast

The `Prediction` returned by `Predictor()(history)` exposes contiguous float32 CPU tensors, even after GPU inference. `forecast.arrays()` gives NumPy arrays for the same fields, together with `minutes`, `level`, `input_sha256` and `model_sha256`. This is also the schema of `--output`.

| Array | Shape | Axes following time |
| --- | --- | --- |
| `point` | 12 × 6 × 96 × 96 | Threshold, row, column |
| `cdf` | 12 × 6 × 96 × 96 | Threshold, row, column |
| `keep` | 11 × 96 × 96 | Row, column for each transition |
| `offset` | 12 × 2 × 96 × 96 | Backward displacement in x and y, row, column |
| `weights` | 12 × 4 × 96 × 96 | Blend channel, row, column |

Offsets are measured in pooled cells. Add them to destination coordinates to locate the source in the observed frame. The blend channels select the local distribution followed by observed 1 × 1, 3 × 3 and 7 × 7 category histograms. Any off-grid interpolation weight returns to the local distribution. See the [model card](model.md).

```python
import numpy as np

with np.load("maps.npz", allow_pickle=False) as a:
    k = a["level"].tolist().index(133)
    p = a["point"][:, k, 48, 48]
    f = a["cdf"][:, k, 48, 48]
    assert (f >= p - 2e-6).all()
    assert (np.diff(f) >= -2e-6).all()
    print(a["minutes"][-1], f[-1])
```

## Apply a research peak fit

A peak fit reweights complete paths by the largest category reached during all 12 future scans. It changes the distribution even for early leads. The [algorithm](peak.md) gives the equations. See the [follow-up study](../study/peak/README.md) for sampling restrictions and results. The default forecast keeps its original law.

```sh
anviltrace --peak-fit context --cell 48 48 --level 133 --length 3 --json
anviltrace --peak-fit global --output global.npz
```

`context` uses eight features available at issue time. `global` applies the same seven weights everywhere. Both fits were trained on 2018 development data for `main-4357`. They cannot be applied to an ablation, a different seed or a mixture. The installed wheel includes both sets of coefficients.

```python
import torch

from anviltrace import adjust
from anviltrace.predict import Predictor, example

history = example()
base = Predictor()(history)
fit = adjust.apply(base, history, method="context")
cell = fit.cell(48, 48, level=133, length=3)
print(base.cell(48, 48)["by"][-1], cell["by"][-1])  # about 0.4421, 0.4501
paths = fit.sample_cell(48, 48, 128, generator=torch.Generator().manual_seed(7))
print(paths.shape)  # [128, 12]
```

`apply` checks the identity of the network and the pooled history. A cell query reuses the existing prediction and computes the weighted process only for that location. Sampled categories count the thresholds reached, so values 0 and 6 denote VIL below 16 and at least 219 respectively. The posterior generally has a different transition law from the original uniform-rank process. The adjusted cell report omits `retention`. It includes `peak_pmf`, `path_weight`, `peak_fit` and the digest of [the fitting record](../study/peak/records/fit.json).

Use `fit.arrays()` for full maps or `fit.arrays(device="cuda", backend="cuda")` for the optional CUDA calculation. CLI exports use the chosen device and kernel. The adjusted NPZ has the following fields, all loadable with `allow_pickle=False`.

| Field | Shape | Meaning |
| --- | --- | --- |
| `point`, `cdf` | 12 × 6 × 96 × 96 | Adjusted probabilities at and by each lead |
| `peak_pmf`, `path_weight` | 7 × 96 × 96 | Adjusted maximum distribution and positive relative weights |
| `base_point` | 12 × 6 × 96 × 96 | Original per-scan probabilities |
| `base_keep` | 11 × 96 × 96 | Original rank retention |
| `minutes`, `level` | 12, 6 | Lead and threshold axes |
| `model_sha256`, `input_sha256`, `fit_sha256`, `peak_fit` | scalar strings | Network, pooled history, fitting record and adjustment identity |

Replay a run query from those arrays without the original scans or a second network call.

```python
import numpy as np
import torch
from anviltrace import peak

with np.load("global.npz", allow_pickle=False) as a:
    inputs = [
        torch.from_numpy(a[key][None, ..., 48, 48])
        for key in ("base_point", "base_keep", "path_weight")
    ]
    print(peak.streak_cdf(*inputs, 3)[0, -1, 2].item())
```

Use the **base** probabilities and all six thresholds for this calculation. Supplying the already weighted point probabilities would apply the change twice and lose information about the original law. The high-level API removes roundoff at ordering and probability boundaries and rejects corrections exceeding `5e-12`. The underlying float64 kernels expose their direct outputs for numerical comparisons.

## Load a matched control or mixture

Extract the [model archive](https://github.com/EeeEricxiao/anviltrace/releases/download/v0.2.0/anviltrace-0.2.0-models.zip). The [catalog](../src/anviltrace/assets/study.json) pins all nine weight digests. A study identifier also determines how to apply those tensors. A direct fit bypasses the transported histograms, and a point-only fit needs the fixed 0.68 retention rule.

```sh
python -m zipfile -e anviltrace-0.2.0-models.zip scratch/models
anviltrace --models scratch/models --model direct-4357
anviltrace --models scratch/models --model mixture --json
python examples/one_cell.py --models scratch/models
```

```python
from anviltrace.ensemble import load_study
from anviltrace.predict import example

predict = load_study("scratch/models", "mixture")
mix = predict(example())
print(mix.cell(48, 48, 133)["by"][-1])  # about 0.49890
```

The equal-weight mixture averages the three main predictive laws **after** computing the requested probabilities. A single averaged transition rate would generally give a different law. The query returns `members` and `member_retention`. The map archive holds `point` and `cdf` for the mixture plus `member_point`, `member_keep`, `member_offset`, `member_weights`, `members` and `member_sha256` in member order. Names, level, time and input digest remain available. Each member can also be queried as a separate `Prediction` via `mix.members`.

## Devices

CPU and `kernel="torch"` are the default. A CUDA build of PyTorch supports `Predictor(device="cuda")` using tensor operations. To select the specialized kernels, install the CUDA extras in a compatible environment, then use `Predictor(device="cuda", kernel="cuda")` or `anviltrace --device cuda --kernel cuda`. Startup includes runtime compilation. The CLI caps PyTorch CPU threads at four. Library users control their own thread budget. [Benchmarks and precision](performance.md)

For a compatible custom full-model Safetensors file, specify `Predictor(weights=path, sha256=expected)`. The optional checksum guards against selecting an unintended file. Unknown weights use the transport architecture and have no study metrics.
