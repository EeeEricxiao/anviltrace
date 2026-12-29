# Observations and attribution

Storm EVent ImageRy (SEVIR) was accessed on 2026-12-28 and 2026-12-29 from the [Registry of Open Data on AWS](https://registry.opendata.aws/sevir/). Mark Veillette, Siddharth Samsi and Chris Mattioli describe the collection in [SEVIR, NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html). The registry lists no usage restrictions. The MIT license covers our software and original trained weights. Credit for the source observations belongs to their providers.

We use the NEXRAD vertically integrated liquid (VIL) channel and the SEVIR events linked to the NOAA Storm Events Database. Each sequence has 49 scans of 384 × 384 pixels. The nominal spacing is 1 km and five minutes. The [SEVIR supplement](https://proceedings.neurips.cc/paper/2020/file/fa78a16157fed00d7a80515818432169-Supplemental.pdf) defines the nonlinear byte encoding, its missing code of 255 and the six intensity levels used here. The thresholds 16, 74, 133, 160, 181 and 219 are **encoded VIL values**. They do not measure surface rain rate, damage or the chance of a reported storm.

The [catalog](https://sevir.s3.us-west-2.amazonaws.com/CATALOG.csv) has SHA-256 `3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57`. We use the six `data/vil/*/*STORMEVENTS*` objects. The [reader](src/anviltrace/source.py) pins the exact object keys, lengths and multipart entity tags and verifies both HDF5 datasets. It reads ranges only from the named public bucket. The local cache stores a Zstandard frame per event in time-major order, plus the unchanged HDF5 bookends. Verification restores the original byte order and checks the multipart tag, the byte length, event identifiers and SHA-256 receipts. No account or AWS credentials are needed.

[Archive receipts](study/records/archives.json) contain the original byte count and SHA-256 for each object plus checksums of the native and pooled record inventories. [Instructions for restoring the inputs](study/README.md) cover a small ten-clip path and a complete replay. The Python wheel includes the first 13 scans of one pooled example. The downloadable lab includes ten pooled 49-scan clips. Only each issue's 13 past scans enter the model. Six examples were selected retrospectively by a [score-based ranking](study/CASES.md).

The primary comparison uses only the storm-event subset. The sampling procedure places reported events near the center of a sequence. Conditioning on complete observations also changes the population, especially in early 2019. A model can exploit these selection effects without using explicit metadata. Performance here must not be generalized to an arbitrary place and time or compared directly to the original full SEVIR benchmark.

## Transfer data

The separate transfer check reads `data/vil/2019/SEVIR_VIL_RANDOMEVENTS_2019_0901_1231.h5`. Its October and November rows give a later sample with a different location selection process, described in [the protocol](study/PROTOCOL.md). As the SEVIR paper explains, random-event centers are more likely near high radar intensities. This is not a uniform draw over land. The same credit and terms apply.

## Peak calibration study

The [follow-up inventory](study/peak/records/cohort.csv) uses four RANDOMEVENTS objects with the same attribution and encoding. The [reader](study/peak/obtain.py) checks the four versions listed in [cohort.py](study/peak/cohort.py). Public object keys follow `data/vil/<year>/SEVIR_VIL_RANDOMEVENTS_<year>_<dates>.h5`.

| Year and dates | Role | Available rows | Used | Row digests |
| --- | --- | ---: | ---: | --- |
| 2018 · 0901_1231 | Fitting and selection | 2,244 | 1,259 | [Development](study/peak/records/development.csv) |
| 2019 · 0101_0430 | Primary comparison | 2,256 | 1,153 | [January–April](study/peak/records/jan-apr.csv) |
| 2019 · 0501_0831 | Later check | 2,324 | 385 | [May–August](study/peak/records/may-aug.csv) |
| 2019 · 0901_1231 | September check | 2,239 | 296 | [September](study/peak/records/sep.csv) |

Event IDs can repeat. Each key includes the archive number and zero-based record index. The [plan](study/peak/PROTOCOL.md) excludes centers from October 2019 onward, missing scans, irregular cadence and centers within 250 minutes of any of the 4,992 earlier study centers. That last rule removes 3,777 rows. The remaining sample favors times away from those earlier clips. Months, weather and sampling conditions change together. A difference between panels does not isolate a seasonal effect.

The [replay guide](study/peak/README.md) explains how to fetch just the selected byte ranges and check their SHA-256 receipts. Each row digest covers one complete native clip in the archive's storage order. The paired pooled digest covers all 49 scans after spatial aggregation. The original transfer archive also has a full-object receipt.
