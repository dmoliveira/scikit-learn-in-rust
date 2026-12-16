# Which forecast looks best depends on the score

[Try one vs two bins](../../notebooks/calibration-gap.ipynb) ·
[Raw results](calibration-4925c21.json) · [Rust](../../benchmarks/examples/calibration_lab.rs) ·
[Independent metric check](../../benchmarks/calibration_lab.py)

Would you choose the raw model from the one-bin column? It looks nearly
perfect there, but has the worst Brier loss on these 360 test images.

| Probability of digit ≥5 | ECE, 1 bin | 10 equal widths | 10 equal frequencies | Brier | Log loss (nats) |
|---|---:|---:|---:|---:|---:|
| Doubled logistic score | 0.00284 | 0.06394 | 0.06012 | 0.08413 | 0.32943 |
| Sigmoid | 0.01470 | 0.03011 | 0.02848 | 0.07884 | 0.25655 |
| Isotonic | 0.01068 | 0.03240 | 0.02853 | 0.07987 | 0.35882 |

Isotonic improved Brier loss yet worsened log loss: confident mistakes
cost much more on the logarithmic scale. This is one split, not a ranking
of calibration methods. Prediction margins were deliberately multiplied by
two. A scaler and logistic model trained on 1,078 digits, each Rust
calibration map learned from the same disjoint 359-row calibration fold,
and all scores used a third fold. Stratified splits used seeds 42 and 43.
No calibration model was fitted on the scored labels.

`metrics::expected_calibration_error` measures **class-1 probability**,
not multiclass confidence. Each row has weight one. For bin *b*, multiply
its share of observations by `abs(mean(p) − mean(y))`; sum across bins.
Skip empty bins. Include zero and one, assigning internal ties to the lower
bin. `CalibrationBins::EqualFrequency(k)` uses rank `ceil(j × n / k)`
for edge `j`, counting from one. Equal scores stay together, so tied
isotonic forecasts can leave bins empty. These cutoffs depend on the
batch. For fixed widths, merge `BinaryCalibration` states before calling
`mean_absolute_gap`; averaging shard gaps misses cross-shard cancellation.

The [stream probability replay](../streams/README.md) answers a different
question about delayed observations. This exercise checks binary ECE, log
loss and Brier loss on the same Rust probabilities against NumPy and
scikit-learn, including opposite, perfect and constant forecasts. To
reproduce with Python 3.12 at `4925c21`:

```sh
python -m pip install -r benchmarks/requirements.txt
cargo test --locked --test calibration_bins --test online_probability
cargo build --release --locked -p sklearn-bench --example calibration_lab
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/calibration_lab.py
```

Run `cargo xtask notebooks` at the revision containing the notebook to
check the saved charts. The payload hash covers the calibration and test
labels and margins; tiny solver differences can change its exact bytes.
