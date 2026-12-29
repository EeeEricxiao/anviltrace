# The local browser lab

[Open the lab](https://EeeEricxiao.github.io/anviltrace/) · [Download a self-contained HTML file](https://github.com/EeeEricxiao/anviltrace/releases/download/v0.2.0/AnvilTrace.html) · [中文](../README.zh-CN.md)

The site runs `main-4357` in a dedicated worker. The offline build embeds the same assets, including the model, ten historical clips and study tables. Modern browser support for WebAssembly SIMD, Web Crypto and gzip decompression is required. Open the downloaded HTML in a browser. GitHub's source preview cannot run it.

## Explore the original model

1. **When or by when?** Keep cell (48, 48) and VIL ≥ 133 in [the initial example](https://EeeEricxiao.github.io/anviltrace/?event=S770190&origin=12&level=133&x=48&y=48#lab). Compare **At** with **By** at +60 min. **Actual** shows the single observed scan at the chosen lead. A hit can occur earlier and be absent from this scan.
2. **How much does temporal dependence matter?** Switch between learned, fixed, independent and shared ranks. The single-scan probabilities stay fixed. Open **Hits and runs**. The count includes gaps. A run requires consecutive scans inside the selected window. The default example has four observed hits in the coming hour with a longest run of two scans.
3. **Where can the model be wrong?** Open [Study](https://EeeEricxiao.github.io/anviltrace/#study). Pick a population and compare the primary model with calibrated flow, no transport and the three-fit mixture. The separate case section always compares two same-seed architectures. Click one map or use arrow keys to probe all three. **Replay this issue** transfers the exact issue and cell to the worker. These illustrations were [chosen using outcomes](../study/CASES.md).
4. **Can low average error hide a bias?** Open the [transfer calibration plot](https://EeeEricxiao.github.io/anviltrace/?panel=transfer&level=219&lead=60&expand=1&focus=calibration#study). At the highest threshold by +60 min, the forecast mean is 2.14 times the observed rate. Switch to the storm test and the ratio is 0.94. Select the reference in the legend, click a point or tab through the rows to see which bins contribute. Compare the ordinary and expanded axes. Both plot the same original frequencies.

The plot averages over all grid cells, including those already above the threshold. The **below at issue** filter applies only to the score surface. For each bin let `s` be the sum of forecasts and `h` the number of hits. The mean absolute bin gap in percentage points is `100 × sum(abs(s − h)) / total observations`. Opposite errors in different bins do not cancel. Its magnitude depends on bin edges. With expansion on, the horizontal and vertical position of probability `p` is `log(1 + 100000 p) / log(100001)` on a unit axis. The origin remains visible.

The **Method** tab explains the assumptions. A cell inspection displays three source scales, sample coordinates and the contribution of the locally generated distribution. The inverse path is a fitted sampling rule. There is no observed velocity field against which to verify it.

## Explore peak calibration

1. Open [the peak explorer](https://EeeEricxiao.github.io/anviltrace/?lang=en#peak). With a historical clip, pick a cell and compare the original probability curve with the history-dependent rule. Switch to the manual setting, adjust the multiplier and inspect a few sampled paths. Changing the random draw affects the illustrations only. The curves come from an exact recursion. The multiplier changes the odds of reaching 219 by +60 minutes, even when you display a lower threshold. It applies to complete paths before normalization.
2. Open [the follow-up results](https://EeeEricxiao.github.io/anviltrace/?lang=en#peak-study). Compare the primary January–April estimate with the later panels. Change the block gap from 8 to 16 hours to see how grouping changes uncertainty. In [May–August at level 219](https://EeeEricxiao.github.io/anviltrace/?lang=en&period=may-aug&score=level&target=219&bin=context&expanded=1#peak-study), inspect the forecast and observed rates within each bin. The study tab reads saved aggregates. These 1,834 clips differ from the ten interactive illustrations.
3. Read [how the rule was fitted](../study/peak/README.md) and [where it fails](../docs/peak-results.md). The original forecast remains the default. A research adjustment in the peak view leaves the main map exports unchanged.

The six bars split the reduction in the all-level peak score into percentage points. Each bar equals 100 times the difference in that level's Brier scores divided by six times the reference model's mean peak score. The bars use one scale across the three periods for each model pair. Select a bar to inspect the **single-level** interval, which uses that level's own reference error as the denominator. Return to the combined interval with the link below the bars. The CSV includes the unrounded contributions as `peak_contribution_pp`. A clip counts once if any cell in any of its three forecasts reached the selected level. The block count is the number of time groups containing at least one such clip.

## Local data and exports

The [file reader](codec.js) accepts exactly 13 native frames or pooled frames in chronological order. The two NPY shapes are `[13,384,384]` and `[13,2,96,96]`. Use NumPy's standard header v1 or v2, C or Fortran layout and `uint8` values. The native grid is pooled on the device. AVH is exactly 239,616 bytes in C order, peak then rounded mean for each frame. Code 255 and inconsistent peak/mean pairs are rejected. [Python interface and examples](../docs/api.md)

| Export | Contents |
| --- | --- |
| Cell curves · CSV | Probabilities for every lead, run length, selected rate policy, historical indicators if available and model digest |
| Probability maps · NPY | Little-endian float32 `[2,12,6,96,96]` in C order, point then cumulative, for the current policy |
| Model input · AVH | Only the 13 observed pooled frames, suitable for the Python CLI |
| Map pair · PNG | Current view, timing, scale and attribution |
| Link to this view | Online examples only. Transfers public event ID, origin, coordinates, lead, level, mode, dependence choice and language |
| Peak · CSV | 69 data rows for one cell, with both laws, the expected count, category weights and source identifiers |
| Peak study · CSV | Paired comparisons across periods or every probability bin in the selected period |
| Study · CSV | Selected threshold-by-lead surface or calibration bins with counts |
| Study links | Open the online comparison, a [ranked example](https://EeeEricxiao.github.io/anviltrace/?panel=test&reference=direct-4357&rank=low&focus=casebook#study), tile or calibration chart. Unknown settings are discarded. Invalid selections restore defaults with a visible notice |

[Start with no event](https://EeeEricxiao.github.io/anviltrace/?sample=0#lab) to load a local history. The site requests its own static assets. A study-only visit requests the page and compressed tables. Local inputs stay in memory and have no share link. There is no analysis server, telemetry or third-party script. Downloads are ordinary files on your device. The split site still makes ordinary HTTP requests to its host. Use the self-contained file to run without a network.

## Rebuild

Use the [forecast environment](../study/README.md), Node 24, Zig 0.14.1 and a directory named `scratch`. No JavaScript dependencies are needed at runtime. Pass `--zig PATH` to `lab.compile` if the executable is outside PATH.

```sh
python -m lab.fetch scratch/clips
python -m lab.compile scratch/engine.wasm
python -m lab.build scratch/engine.wasm scratch/clips scratch/demo
python -S -m tools.release lab scratch/demo
python -m lab.parity scratch/demo/site/engine.wasm scratch/demo/site/network.avm --examples scratch/clips
node lab/check.mjs scratch/demo/site/engine.wasm scratch/demo/site/network.avm src/anviltrace/assets/S770190.avh
node lab/duration.test.mjs scratch/demo/site/engine.wasm scratch/demo/site/network.avm src/anviltrace/assets/S770190.avh
python -m lab.peak_parity scratch/demo/site/engine.wasm scratch/demo/site/network.avm scratch/clips
node lab/links.test.mjs
node lab/peak.test.mjs
node lab/peak-stats.test.mjs
node lab/codec.test.mjs
node lab/replay.test.mjs
```

Fetching ten records reads approximately 72 MB in three parallel requests at a time. Set `--workers 1` for a serial download. Repeat a failed command in the same directory. Each completed clip, history and future is checked against the public inventory before reuse. A missing history is reconstructed from its clip. Add `--refresh` to reread the source for all clips. A conflicting file stops the build and is left intact. With a verified raw cache use `--root scratch/data` to avoid network requests.

Open `scratch/demo/AnvilTrace.html` or run `python -m http.server 8765 --bind 127.0.0.1 --directory scratch/demo/site`. The split build needs an HTTP origin. Use new output directories when changing code or assets. Add `--development` to both fetch and build to restrict the page to the four validation clips and validation tables.

### Independent checks

[Runtime measurements and numerical precision](../docs/performance.md) include commands for comparing this build against the earlier WebAssembly implementation. The comparison inspects the returned arrays byte for byte.

* [export.py](export.py) folds inference-time batch normalization into 27 convolutions and packs the weights in eight-output-channel groups. [engine.c](engine.c) is a freestanding, import-free module. The worker runs the entire network, transport and temporal calculation. The main thread reconstructs the selected cell's contributions and probability curves independently.
* [parity.py](parity.py) compares point, first-hit, retention, trajectory, blend and counterfactual maps against PyTorch. The five fixed inputs are the embedded example, all zeros, all 254, seeded noise and intensities near the cutoffs. Add the three issues of each of the ten historical clips. The [parity receipt](../study/records/parity.json) gives maximum and mean absolute differences.
* [replay.mjs](replay.mjs) reads the [full pooled cache](../study/README.md) and independently scores the single model and three temporal controls at every issue. Repeat the following command for `validation` and `transfer` as well.

```sh
node lab/replay.mjs scratch/data scratch/demo/site/engine.wasm scratch/demo/site/network.avm test scratch/replayed-test.json
```

Test the offline and split-site experiences with external requests blocked.

```sh
python -m pip install playwright==1.66.1
python -m playwright install chromium firefox webkit
python -m lab.browser_check scratch/demo --engine chromium firefox webkit
```

The browser suite checks malformed inputs, corrupted assets and retries, rapid changes, URLs, keyboard navigation, English and Chinese, local uploads, downloads, and forecasts reconstructed from the selected study illustrations. The split-site tests use a temporary server bound to loopback.

### Replay the peak evaluation

After the [three evaluation caches](../study/peak/README.md#regenerate-forecasts) are available, set `DATA` to their shared root. Use the same site build for every panel. Run the example for `jan-apr`, `may-aug` and `sep`, substituting each name in the first two commands. Then run the last command once.

```sh
mkdir -p scratch/replay/jan-apr
node lab/peak-replay.mjs "$DATA" scratch/demo/site jan-apr scratch/replay/jan-apr/web.json
python -m study.peak.web --folder scratch/replay
```

The Node program checks the compiled engine, weights, coefficients and every input clip. It computes terminal maps using the browser's `prepare` and `surface` functions, then independently reads future peak channels to score the results. A record holds 36 maximum absolute differences across issues and one row per clip with three peak scores. The NumPy reader checks the clip order, code and data digests, error bounds and paired intervals. [Measured differences](../docs/performance.md#all-5502-follow-up-issues)
