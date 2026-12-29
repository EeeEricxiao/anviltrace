# Peak calibration experiment

This branch records a new retrospective comparison within AnvilTrace. It does not change the published v0.1.0 scores or the default predictor. The [plan](PROTOCOL.md) was committed with the population in [8873892](https://github.com/EeeEricxiao/anviltrace/commit/8873892871442be74ceb7152509bb5b0a29fa90d) before fitting.

The 2018 development sample contains 1,259 clips. Both the global and history-dependent corrections selected a ridge of 0.0001 on December 2018. On that selection panel the mean terminal Brier scores were 0.01915743 for raw, 0.01907559 for global and 0.01900759 for context. Selection performance does not measure generalization. The fitted coefficients and all candidate traces are in [fit.json](records/fit.json).

Run `python -m study.peak.cohort` and `python -m study.peak.lock` from the source root with NumPy to audit the fixed inputs. For the numerical derivation see [the path law](../../docs/peak.md). The [runnable example](../../examples/tilted_paths.py) uses illustrative factors. The January–April, May–August and September 2019 outcomes are pending at this checkpoint.

[Source data and attribution](../../DATA.md) · [MIT license](../../LICENSE)
