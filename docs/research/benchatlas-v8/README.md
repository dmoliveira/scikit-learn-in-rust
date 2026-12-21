# BenchAtlas v8: one fit, how many predictions?

[Explore 71 cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8#results)
· [Interactive charts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v8)
· [Report](report.md)
· [Raw trials](screen.jsonl)
· [Version 7](../benchatlas-v7/README.md)
· [All studies](../../../BENCHMARKS.md)

Rust matched or beat scikit-learn’s primary score on **58 of 71 cases**.
On **29** it also trained faster, answered faster and used less peak
memory. That fell from 33 in v7. All three engines reproduced their v7
outputs. The changes in the count came from time and memory.

The 21 December 2026 run covered 36 datasets on an Apple M5 Pro. Each
case is a dataset, model and variant, fold or seed. The original 70
exclude NYC Taxi. The last column adds one condition at a time: equal
or better quality at six decimals, then strictly lower elapsed times for
both phases, then strictly lower peak worker RSS. The conditions apply
to the same case against the same reference.

| Reference | Cases | Quality better / tied / worse | Faster fit | Faster response | Lower RSS | Joint counts |
|---|---:|---:|---:|---:|---:|---:|
| scikit-learn | 71 | 14 / 44 / 13 | 45 | 53 | 65 | 58 → 30 → 29 |
| scikit-learn | 70 | 14 / 43 / 13 | 44 | 53 | 64 | 57 → 30 → 29 |
| Historical Rust | 71 | 0 / 70 / 1 | 59 | 56 | 40 | 70 → 46 → 29 |
| Historical Rust | 70 | 0 / 69 / 1 | 58 | 56 | 39 | 69 → 46 → 29 |

Against scikit-learn, [27 joint wins repeated](report.md#which-joint-wins-repeated).
Energy fold 5 and Veterans fold 4 joined them. Bike Extra Trees, Bike
histogram boosting, CIFAR, Fashion-MNIST, Fraud histogram boosting and
HAR histogram boosting dropped out. For CIFAR, just **0.031 ms** separated
the median responses. Against historical Rust, 16 of 19 wins repeated,
13 joined and three dropped out. Two peak RSS readings tied.

## When does the cost of prediction outweigh training?

[Compare reuse estimates](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8&case=arxiv-ridge_class#reuse)
for **one fit + N full held-out batches**. We add the recorded median
fit time to N times the median response time, separately on each clock.
For each of the 69 batch cases, Rust must match or beat the score and
have a strictly smaller total in both elapsed and process CPU time.
Memory is a separate decision here.

| Full batches | vs. scikit-learn: v7 / v8 / both | vs. historical Rust: v7 / v8 / both |
|---:|---:|---:|
| 1 | 33 / 38 / 31 | 54 / 60 / 52 |
| 10 | 33 / 39 / 31 | 52 / 61 / 50 |
| 100 | 39 / 41 / 35 | 46 / 60 / 44 |

The increase from 38 to 41 hides **eight additions and five departures**.
Arxiv’s shorter Rust fit saves about 17 ms, but each 48,603-paper batch
costs an extra 2.23 ms elapsed. Fraud shows the reverse: boosting takes
367 ms longer to train, then saves about 14 ms per 56,962 transactions.
The scores tie in both examples.

These are **projected totals in ms, Rust / scikit-learn**. They assume
fixed batch size and cost. We did not run 100 consecutive batches,
measure sustained throughput or extrapolate to single requests.

| Case | Batches | Elapsed | CPU |
|---|---:|---:|---:|
| [Arxiv RidgeClassifier](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8&case=arxiv-ridge_class#reuse) | 1 | 39.01 / 54.22 | 38.30 / 54.17 |
| Arxiv | 10 | 114.44 / 109.54 | 112.58 / 109.64 |
| Arxiv | 100 | 868.72 / 662.74 | 855.44 / 664.31 |
| [Fraud histogram boosting](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8&case=fraud-hist#reuse) | 1 | 1,218.08 / 865.04 | 1,211.43 / 850.99 |
| Fraud | 10 | 1,391.17 / 1,164.05 | 1,383.37 / 1,145.76 |
| Fraud | 100 | 3,122.10 / 4,154.22 | 3,102.78 / 4,093.44 |

## Where does scikit-learn still lead?

Across v7 and v8, **16 training gaps and nine response gaps** persisted
against scikit-learn. A [recurring gap](report.md#which-time-gaps-persisted-on-both-clocks)
means Rust took longer on both clocks in each version, for the same
case, phase and reference. Each screen used one round. These comparisons
identify work for repeated trials with reversed engine order.

| Reference | Phase | Faster elapsed | Less CPU | Won both in v8 | Trailed on both in v7 and v8 |
|---|---|---:|---:|---:|---:|
| scikit-learn | Fit | 43 | 45 | 43 | 16 |
| scikit-learn | Response | 51 | 51 | 51 | 9 |
| Historical Rust | Fit | 58 | 58 | 57 | 5 |
| Historical Rust | Response | 54 | 55 | 53 | 8 |

Here are the **measured medians** for selected cases, Rust / scikit-learn.
Times are ms per fit or full response. Peak RSS is in MiB. The
[full report](report.md) includes the same measurements for historical Rust.

| Case | Score | Fit elapsed | Fit CPU | Response elapsed | Response CPU | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| [MNIST pixels](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8&case=mnist-cluster-pixels#results) | ARI ↑ 0.403808 / 0.403808 | 2,100.28 / 920.96 | 2,046.16 / 911.20 | 19.50 / 5.62 | 18.98 / 5.55 | 903.3 / 911.4 |
| [IEEE-CIS logistic](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8&case=ieee-linear#results) | ROC AUC ↑ 0.768767 / 0.770620 | 1,995.03 / 887.73 | 1,862.33 / 867.08 | 2.53 / 1.69 | 2.63 / 1.71 | 376.6 / 297.3 |
| [HAR logistic](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8&case=har-linear#results) | Macro F1 ↑ 0.954473 / 0.954675 | 834.36 / 311.30 | 827.71 / 310.77 | 1.76 / 0.96 | 1.79 / 0.97 | 143.7 / 165.6 |
| [Taxi Ridge](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8&case=taxi-ridge#results) | MAE ↓ 7.808419 / 7.808419 | 42.23 / 31,368.14 | 41.12 / 28,506.43 | 8.57 / 2.86 | 8.48 / 2.83 | 342.4 / 406.5 |
| [Arxiv RidgeClassifier](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8&case=arxiv-ridge_class#results) | Accuracy ↑ 0.468695 / 0.468695 | 30.63 / 48.07 | 30.04 / 48.01 | 8.38 / 6.15 | 8.25 / 6.16 | 323.7 / 522.6 |
| [IMDb counts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v8&case=imdb-nb#results) | Accuracy ↑ 0.818960 / 0.818960 | 31.17 / 20.46 | 12.32 / 13.10 | 26.79 / 44.55 | 14.16 / 22.45 | 196.1 / 191.2 |

**Training.** [MNIST pixels](https://github.com/dmoliveira/scikit-learn-in-rust/issues/714)
had the largest recurring CPU gap. The two Rust fits used 1,901 and
2,191 ms of CPU, compared with 903 and 920 ms for scikit-learn. Both
Rust builds agreed on the centers, assignments and stopping step. The
next two gaps were IEEE-CIS and HAR. The [ordered gradient study](../ordered-gradients.md)
found mixed results on IEEE-CIS. Even when Rust beat its predecessor
on warmed refits, scikit-learn still won every pair.

**Prediction.** The largest recurring CPU gap was [Taxi](https://github.com/dmoliveira/scikit-learn-in-rust/issues/700)
at 5.65 ms for 707,156 trips. Rust also needed 1.75 ms more CPU than
historical Rust. The high-precision `sparse_cg` control took far longer
to fit. Arxiv still trailed scikit-learn despite [faster class selection](../first-maximum.md).
IMDb no longer trailed on response. In the separate [paired study](../binary-counts.md)
it beat scikit-learn in six of six response rounds, while multiclass
News won just one.

**Memory.** Five of the six higher Rust peaks came from logistic
regression. The largest differences were Santander (+194.56 MiB), Porto
(+159.39 MiB) and CoverType (+90.97 MiB). The [training copy](../logistic-snapshot.md)
remains open. Rust had a smaller [increase above starting RSS](report.md#memory-above-the-start-of-each-phase)
on only 21 of 69 fits and five responses. On Fashion-MNIST, prediction
added 0.31 MiB in Rust vs 0.05 MiB in scikit-learn. The [controlled
wrapper comparison](../ridge-query.md) isolates the effect of blocking.

**Quality.** Five logistic, five Extra Trees and three Isolation Forest
cases [scored lower](report.md#lower-quality-than-scikit-learn). Fraud
Extra Trees used less CPU to predict (49.00 vs 90.69 ms) but achieved
lower average precision (0.785131 vs 0.795105). The only loss against
historical Rust was Energy fold 3. RMSE rose from 1.834645 to 1.835323
while the maximum error against an independent solve fell from 0.01365
to `8.17e-14`.

## Measurement and checks

One fresh process per engine and case received the same float64 inputs
and a one-thread budget. Shared transformations used only training data.
Each worker warmed up and ran two timed calls per phase. Timing includes
the public API and input copies. It excludes imports, shared preprocessing,
scoring and RSS sampling. The process CPU clock brackets each elapsed
interval and counts all worker threads. Its 1 µs resolution and overhead
matter for short calls. Host load varied: on Veterans fold 4 a scikit-learn
fit took 66.80 ms elapsed for 7.39 ms CPU at the median.

Peak RSS is the larger sampled peak during fit and query warm-up, including
the interpreter, input buffers and fitted model. Short peaks can escape
sampling. Memory retained from training contributes to the query baseline.
Both Electricity cases interleave predictions and updates. Each has
separate elapsed totals but a single replay CPU interval and memory peak.
They contribute to the 71-case table and are excluded from batch projections
and recurring phase comparisons.

We checked all 213 workers, 852 elapsed and 840 CPU measurements, input
and output hashes, engine order, fitted diagnostics and zero warnings.
The Rust builds matched output hashes on 63 cases. On the other eight,
Ridge, the largest new Rust errors were `3.02e-10` against six dense
augmented solves and `5.25e-10` against two sparse normal-equation solves.
All three engines agreed on all 70,603 RidgeClassifier labels.

## Reproduce

From the repository root, use Python’s standard library to validate the
recording against v7 and export 213 rows to a new CSV. The explorer also
offers this download. Keep the original JSONL order: trial keys record
the sequence in which the engines ran.

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/benchatlas-v8/screen.jsonl \
  --verify-replay docs/research/benchatlas-v7/screen.jsonl \
  --csv atlas-v8.csv > atlas-v8.md
cmp atlas-v8.md docs/research/benchatlas-v8/report.md
```

| File | SHA-256 |
|---|---|
| [Recording](screen.jsonl) | `13b8ebf9a59b5dd5f857a85634083eb548c765339331c335b3b69601f5c3a917` |
| [Report](report.md) | `dc3a148f4350efdc755edf3ff2268aeef9b439160d772d13fca399dbfa249398` |
| CSV from the command above | `ab62c9c20bc4128d90be634ffe38b6e8f0b43e70fdd0bc5532545e36bb4e0158` |

### Measure the wheels

Follow the [environment and build instructions](../benchatlas-v2/README.md#rerun-from-source)
with Python 3.12.16, rustc 1.100.1, maturin 1.16.0, NumPy 2.3.5,
SciPy 1.18.1, scikit-learn 1.10.0, pandas 2.2.3, PyArrow 23.0.1 and
psutil 7.2.2. Build default-feature release wheels in separate Cargo
targets at [`fdfa4413`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/fdfa44132d8e16ef243500d90043070a6d5f2d42)
and [`164035a9`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/164035a9ec2fdfcbc6fab03e30f535e1496f9d63).
Install with `uv pip install --no-deps --target` into empty directories
`OLD` and `NEW`. Use absolute paths. Set `ATLAS` to the verified dataset
checkout. Use the [pinned recorder](https://github.com/dmoliveira/scikit-learn-in-rust/tree/533116f0638946382943286b223008fa7ffe1178/benchmarks).
It checks source, extension and [bytecode](../benchatlas-v5/bytecode.md)
identities outside the timed calls.

```sh
python -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
  --suite local --tol 1e-4 --three-way --baseline "$OLD" \
  --check-bytecode --check-ridge --rounds 1 --repeats 2 \
  --old-revision fdfa44132d8e16ef243500d90043070a6d5f2d42 \
  --new-revision 164035a9ec2fdfcbc6fab03e30f535e1496f9d63 \
  --verify-screen docs/research/benchatlas-v7/screen.jsonl \
  --output target/benchatlas-v8.jsonl
```
