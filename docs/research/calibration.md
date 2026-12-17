# Can two bad forecasts cancel out?

[Change the bins](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/calibration-gap.html) ·
[Rust notebook](../../notebooks/calibration-gap.ipynb) ·
[Recorded results and margins](calibration-816abd0.json) · [Rust](../../benchmarks/examples/calibration_lab.rs) ·
[Independent metric check](../../benchmarks/calibration_lab.py)

It rains on the 10% day and stays dry on the 90% day. Together, the
forecasts and outcomes both average 50%. Separate them at 50% and **each
forecast misses by 90 percentage points**. Expected calibration error
(ECE) jumps from zero to 0.9. Brier loss stays at 0.81.

## Which model would you choose?

Would you choose the raw model from the one-bin column? It looks nearly
perfect there, but has the worst Brier loss on these 360 test images.

| Probability of digit ≥5 | ECE, 1 bin | 10 equal widths | 10 equal frequencies | Brier | Log loss (nats) |
|---|---:|---:|---:|---:|---:|
| Doubled logistic score | 0.00284 | 0.06394 | 0.06012 | 0.08413 | 0.32943 |
| Sigmoid | 0.01470 | 0.03011 | 0.02848 | 0.07884 | 0.25655 |
| Isotonic | 0.01068 | 0.03240 | 0.02853 | 0.07987 | 0.35882 |

Isotonic improved Brier loss but worsened log loss. It assigned probability
**zero** to image 766, a 5. After clipping to `f64::EPSILON`, that one
mistake adds `−ln(ε) / 360 = 0.10012` to the average log loss. The sigmoid
fit had the lowest Brier and log loss on this split.

The [experiment](../../benchmarks/calibration_lab.py) stratified the digits
by the binary target using seeds 42 and 43. It trained a scaler and logistic
model on 1,078 images and deliberately doubled its decision margins. Both
Rust calibration maps learned from the **same 359 other images**. A third
fold of 360 supplied the scores above. The scikit-learn 1.10.0 controls fit
their own maps to the same margins. Interpolating between probabilities
instead of margins would change the isotonic fit.

## What counts as a bin?

`metrics::expected_calibration_error` measures **class-1 probability**,
not multiclass confidence. Each row has weight one. For bin *b*, multiply
its share of observations by `abs(mean(p) − mean(y))`; sum across bins.
Skip empty bins. Include zero and one, assigning internal ties to the lower
bin. `CalibrationBins::EqualFrequency(k)` uses rank `ceil(j × n / k)`
for edge `j`, counting from one. Equal scores stay together, so tied
isotonic forecasts can leave bins empty. These cutoffs depend on the
batch. For fixed widths, merge `BinaryCalibration` states before calling
`mean_absolute_gap`; averaging shard gaps misses cross-shard cancellation.

## When does the last digit change the score?

The [original scores](calibration-4925c21.json) passed a check against
Python using Rust's own probabilities. [Fitting both maps independently](calibration-4bd44f1.json)
uncovered a difference. In order of increasing margin, calibration rows
138–145 (zero-based) have outcomes `1, 0, 0, 1, 0, 0, 0, 0`. The pooled
event rate is exactly `2 / 8`. Combining rounded averages produced
`0.25000000000000006`. With 20 equal-width bins those two numbers are
on opposite sides of a boundary.

| Isotonic on the same 360 margins | Rows in (0.20, 0.25] | Rows in (0.25, 0.30] | 20-bin ECE |
|---|---:|---:|---:|
| [Rounded averages](calibration-4bd44f1.json) | 0 | 6 | 0.03487094 |
| [Event counts](calibration-816abd0.json) | 4 | 2 | 0.03781307 |
| Independent scikit-learn fit | 4 | 2 | 0.03781307 |

Images **1789, 19, 1126 and 1217** (digits 8, 9, 1 and 3) moved together.
They had two positives and expected one. The two remaining forecasts in
the next bin expected 0.52958 positives and saw none. Putting all six in a
single bin let these errors partially cancel. The [pooling fix](../../src/isotonic.rs)
keeps event counts for binary targets with unit weights. It does not round
predictions to bin edges. The absolute 20-bin ECE difference dropped from
`0.00294213` to `1.18e-16`; the **larger** Rust score is the correct one.

On the corrected run the largest absolute probability differences were
`1.39e-17` for isotonic and `1.68e-12` for sigmoid. All three forecasts
agreed on every uniform bin assignment for 1, 2, 5, 10 and 20 bins.
This compares one fixed split. See the [stream replay](../streams/README.md)
for forecasts with delayed labels.

## Reproduce the result

From the repository root in a Python 3.12 environment, replay the exact
recorded margins. The runner builds the Rust worker, verifies the data
and partition hashes, and checks six forecasts and 72 scores. It compares
the three held-out predictions per row separately from the metric check.

```sh
python -m pip install -r benchmarks/requirements.txt
cargo test --locked --test calibration_bins --test isotonic --test online_probability
python benchmarks/calibration_lab.py --replay docs/research/calibration-816abd0.json
cargo xtask notebooks
```

For a fresh base fit use `python benchmarks/calibration_lab.py --record
target/calibration.json` with a new output path and committed sources.
Solver differences can change the exact margin bytes. To replay the four
crossings, copy `calibration-4bd44f1.json` outside the checkout and pass
its absolute path to `--replay` at [4bd44f1](https://github.com/dmoliveira/scikit-learn-in-rust/tree/4bd44f1).
Both records use the same payload (`791ba4fa…`). The earlier
`4925c21` summary predates the saved margins.
