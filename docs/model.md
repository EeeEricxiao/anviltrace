# AnvilTrace model card

## Scope

The bundled model forecasts a local history of SEVIR radar imagery. It estimates probabilities for the next twelve scans, five minutes apart. Every spatial unit is a 4 × 4 tile of original pixels. The target is the maximum encoded vertically integrated liquid (VIL) value inside the tile. The model does not estimate surface rain rate, probability of hail, damage or risk to a person. Use it for historical experiments only. It has no live feed, quality-control procedure for current radar products or operational validation.

**Primary fit** · `main-4357` · 712,787 parameters · float32 at inference · [weights and digest](../src/anviltrace/assets/manifest.json) · [matched fits](../src/anviltrace/assets/study.json)

## What the model sees

The native input is a `uint8` array of shape `[13,384,384]` in chronological order. A pooled input has shape `[13,2,96,96]`. Channel 0 is the peak and channel 1 the mean rounded half up. The missing code 255 is rejected. The current scan ends the input. The six inclusive VIL cutoffs are 16, 74, 133, 160, 181 and 219.

The [encoder](../src/anviltrace/model.py) flattens the 13 pairs of maps, divides the resulting 26 channels by 127 and appends six indicators from the last peak. It receives no clock, event type or location. Three reference histograms come from the latest observed categorical image, averaged over valid pixels in windows of 1 × 1, 3 × 3 and 7 × 7 cells.

```mermaid
flowchart LR
  A["13 scans · peak and mean"] --> B["Residual encoder and decoder"]
  A --> C["Latest scan · category histograms"]
  B --> D["Trajectory and blend weights"]
  B --> E["Local categorical distribution"]
  C --> F["Bilinear sampling"]
  D --> F
  F --> G["Seven intensity categories per lead"]
  E --> G
  G --> H["Six ordered exceedance tails"]
  B --> I["Eleven retention probabilities"]
  H --> J["Temporal rank process"]
  I --> J
  J --> K["First hits, counts and runs"]
```

The backbone uses 27 convolutions with four resolutions of 96, 48, 24 and 12 cells per side. Widths are 24, 40, 64 and 96. Nearest-neighbor upsampling and additive skips restore the output grid. A final 1 × 1 convolution emits 147 channels per tile.

| Channels | Interpretation |
| ---: | --- |
| 4 | Two velocity-like coordinates and two curvature terms |
| 84 | Twelve seven-class local distributions |
| 48 | Twelve four-way mixtures of local and transported components |
| 11 | Retention from the previous future instant to the next |

## Backward sampling and coherence

For future scan $t$ use displacement $d_t=t(2.5\tanh v+(t/12)\tanh c)$ in grid cells. Sample each of the three observed histograms at the **destination plus displacement**. The sign points back into the observed scan. Each missing bilinear corner contributes its weight to the local distribution. The resulting seven-class probabilities stay normalized. Tail sums give ordered exceedances across the six thresholds. The offsets are fitted sampling coordinates. There is no velocity target or assertion that these paths follow a physical air parcel.

A uniform latent rank tests all thresholds at the same tile. At each transition the model chooses a probability of keeping that rank. A refresh draws an independent uniform rank. The [rank derivation](rank.md) shows how to integrate all possible refresh schedules without sampling. At each level this gives an ordered cumulative distribution, nonnegative first-hit masses up to floating-point error, and a separate no-hit outcome. The model has no joint spatial law. The marginals cannot answer the probability that **any** cell on a route is hit. A single retention coefficient per transition covers every level and only permits nonnegative rank dependence.

## Why fit three families?

| Fit | Spatial model | Temporal rule |
| --- | --- | --- |
| `main-*` | Learned transport plus local probabilities | Learned with the cumulative loss |
| `direct-*` | Local probabilities only | Learned with the same loss |
| `instant-*` | Same spatial architecture as main | Fixed at 0.68 after tuning on validation |

The instant run has no cumulative loss. Its retention logits receive no learning signal. All three families have compatible tensor shapes, so a plain weight loader could silently use the wrong computation. The [public loader](../src/anviltrace/ensemble.py) checks the archive digest and applies the matching rule. Unknown custom weights passed to `Predictor` use the full architecture. The named study loader accepts only the nine archived fits.

For the `mixture` draw one main member uniformly for the entire forecast path. The probability of each event is the average of its probabilities under those three laws. In general, averaging logits or averaging retention parameters changes the law. The mixture exposes the three sets of transition parameters separately. It is a secondary model. The browser and default Python command use the prespecified single fit.

## Fitting and evaluation

The [training objective](../src/anviltrace/train.py) is $0.35$ times the categorical negative log likelihood plus the weighted sum of per-level point Brier scores and, for main and direct, the same sum for cumulative hits. The weights are $(1,1,1.5,2,2.5,4)$ in ascending order. The reported Brier scores give equal weight to every threshold.

Each of three seeds uses 12,000 AdamW updates of 16 cases, with $\beta=(0.9,0.99)$, weight decay 0.01 and global gradient clipping at 1. The learning rate reaches 0.002 after 500 steps and decays by cosine to 4% of that value. An exponential moving average incorporates 1% of each update. Minibatches draw a training event, a valid origin and a rotation or reflection of the square. Each seed shares its schedule across the three model families. See the [protocol](../study/PROTOCOL.md), [training receipts](../study/records/fit.json) and [results](results.md).

**Limits on use.** Missing sequences were excluded. Storm-centered selection, intensity-biased sampling of the later archive, nominal scan timing and tile maxima all affect the base rates. Smaller average Brier error can coexist with large errors on an individual event, region or rare bin. The published uncertainty intervals are conditional on fitted models and block construction. No prospective live deployment, spatial generalization guarantee or out-of-domain calibration is claimed.

**License and provenance.** The software and original model weights use the [MIT license](../LICENSE). Source observations follow the [SEVIR attribution](../DATA.md).
