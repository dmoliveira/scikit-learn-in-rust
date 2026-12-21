# BenchAtlas v4: when did Rust win on the same case?

[Explore all 71 cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v4#results)
· [Interactive charts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v4)
· [Full report](report.md)
· [Raw trials](screen.jsonl)
· [Version 3](../benchatlas-v3/README.md)
· [Version 2](../benchatlas-v2/README.md)
· [Original study](../benchatlas-746357ff/README.md)

Rust matched or beat scikit-learn’s primary score on **58 of 71 cases**.
On 24 of those it also trained faster and answered faster. All 24 used
less peak worker memory. Against historical Rust, 70 matched or beat its
score, 47 of those won both timings and 32 of the 47 used less memory.
The [breakdown by estimator](report.md#which-cases-met-all-four-conditions)
counts each dataset, estimator and split, seed or variant once. The 71
cases cover 36 datasets.

This is a **one-round screen**. All three engines reproduced every v3
output hash, but timing differences changed which cases qualified.
Of the 25 cases that met all four conditions against scikit-learn in
v3, 20 did so again. Four others joined them. For example, the two
Amazon response times were 0.543 and 0.510 ms for Rust and 0.552 and
0.506 ms for scikit-learn. Rust’s median was lower by just 0.002 ms.
Use repeated, order-balanced trials to judge an optimization.

## Individual measures

Each cell counts **better / tied / worse** for new Rust. Quality uses the
metric direction at six decimal places. Costs use unrounded measurements.
Only a quality tie qualifies in the four-condition comparison.

| Measure | vs. scikit-learn 1.10.0 | vs. historical Rust |
|---|---:|---:|
| Prediction quality | 14 / 44 / 13 | 0 / 70 / 1 |
| Fit time | 39 / 0 / 32 | 58 / 0 / 13 |
| Full response time | 45 / 0 / 26 | 55 / 0 / 16 |
| Peak worker RSS | 64 / 0 / 7 | 44 / 1 / 26 |

Rust won both timings on 31 cases against scikit-learn and 48 against
historical Rust. On the [original 70 cases without Taxi](report.md#how-often-did-new-rust-win),
Rust beat scikit-learn on 38 fits, 45 responses and 63 memory peaks.
The quality counts were 14 / 43 / 13.

## What should we improve next?

The [gap tables](report.md#lower-quality-than-scikit-learn) list every
lower score and the five largest absolute cost gaps per measure.
Each pair below is **new Rust / scikit-learn** for the same inputs.

| Case | Primary score | Fit ms | Response ms | Peak MiB |
|---|---:|---:|---:|---:|
| CoverType · logistic | Accuracy ↑ 0.723579 / 0.723458 | 17,744.945 / 15,218.455 | 23.377 / 12.851 | 571.3 / 437.0 |
| HAR · logistic | Macro F1 ↑ 0.954473 / 0.954675 | 757.557 / 243.553 | 1.727 / 0.640 | 150.3 / 164.8 |
| MNIST · pixel K-means | ARI ↑ 0.403808 / 0.403808 | 1,766.862 / 584.823 | 9.857 / 2.706 | 900.1 / 910.8 |
| Santander · logistic | ROC AUC ↑ 0.859873 / 0.859862 | 163.952 / 82.849 | 5.113 / 2.581 | 687.5 / 435.6 |
| Taxi · sparse Ridge | MAE ↓ 7.808419 / 7.808419 | 39.704 / 34,883.425 | 7.500 / 2.853 | 340.3 / 405.9 |

- **Multiclass logistic regression.** [CoverType](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v4&case=cover-linear#results)
  had the largest fit and response gaps. Rust took 188 steps to
  scikit-learn’s 227. Its accuracy was slightly higher, but log loss was
  also higher (0.631277 vs 0.631170). On HAR, Rust took 123 steps to
  scikit-learn’s 111. [Six paired rounds](../softmax-tiles.md) tested
  faster scoring on the same two holdouts.
- **Memory.** Logistic regression accounted for six of the seven higher
  Rust peaks. The largest differences were Santander (252 MiB) and
  Porto Seguro (206 MiB). Rust owns a dense copy before releasing the
  Python GIL. RSS includes the interpreter and original input as well.
  [Bounding query copies](../logistic-query.md) later reduced the extra
  memory for prediction by about 90% on both datasets. Training still
  takes a full snapshot.
- **Quality.** Five logistic, five Extra Trees and three Isolation Forest
  cases scored lower. The same random seed does not imply identical
  trees. Even matching scikit-learn can leave room for improvement:
  all three [Taxi](../benchatlas-v2/README.md#additional-dataset-nyc-yellow-taxi)
  Ridge models lost to the training-only median by pickup zone, hour
  and weekend (7.413559 minutes).
- **Training and response.** Scikit-learn won both timings on all five
  K-means cases. It trained faster on five of seven histogram boosting
  cases, but Rust answered faster on all seven. The [K-means](../lloyd-tiles.md)
  and [histogram](../histogram-training.md) studies compare the changes
  directly with their previous Rust versions over repeated rounds.

Version 4 keeps the v3 workloads fixed. The [SciFact index](../scifact-postings.md)
changes how documents are ranked, while the [Bike interval forecasts](../bike-losses.md)
use different losses. Their paired results are separate. SciFact here
still sorts all 5,183 document scores per query.

## What reproduced?

All 71 cases matched v3 on training and query buffers, holdout targets,
dataset metadata, seeds and settings. Each engine reproduced its own
scores and prediction hashes, all 16 logistic step counts and all five
K-means center hashes, inertias and step counts. There were **213 fresh
workers, 852 timed calls and no warnings**.

Against historical Rust, 63 output hashes matched. All 70,603
RidgeClassifier labels agreed across engines. The largest old/new
margin difference was `1.02e-10`. The other eight cases were Ridge
regressions. New Rust’s maximum absolute error was `3.02e-10` against
six dense augmented least-squares solves and `5.25e-10` against two
sparse normal-equation solves. Scikit-learn’s maxima were `3.02e-10`
and `3.75e-8`. On Energy fold 3, the only lower primary score against
historical Rust, mean load RMSE rose from 1.834645 to 1.835323 while
the maximum solve error fell from 0.01365 to `8.17e-14`.

## Reproduce

From the repository root, use Python’s standard library and a fresh CSV
path to check the recording against v3, export all 213 measurements and
rebuild the report. The [recording](screen.jsonl) has SHA-256
`88664f5866980041319db1f53a29189d010e8a56e19d4f7918f1f707131a3680`.

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/benchatlas-v4/screen.jsonl \
  --verify-replay docs/research/benchatlas-v3/screen.jsonl \
  --csv atlas-v4.csv > atlas-v4.md
cmp atlas-v4.md docs/research/benchatlas-v4/report.md
```

### Measure the wheels

Build default-feature release wheels in separate checkouts and Cargo
targets at [`fdfa4413`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/fdfa44132d8e16ef243500d90043070a6d5f2d42)
and [`66cd9b51`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/66cd9b51909798451890e42ff91f0d57c58b7b59).
The candidate’s package sources, manifests and lockfile match merged
[`7ed105ee`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/7ed105ee55f729ee2b65be669b2e6a37d112b76c).
The [runner](https://github.com/dmoliveira/scikit-learn-in-rust/tree/e967d85ef70a7710cebf568006746568c8b434a1/benchmarks)
records its own source digest and the installed Rust extension hashes.

Follow the [environment and build guide](../benchatlas-v2/README.md#rerun-from-source)
with Python 3.12.16, rustc 1.100.1, maturin 1.16.0 and psutil 7.2.2.
Set `ATLAS` to a local BenchAtlas checkout with verified inputs and
`OLD` to the historical installation. With the new wheel active, run:

```sh
python benchmarks/benchatlas.py "$ATLAS" --suite local --tol 1e-4 \
  --three-way --baseline "$OLD" --check-ridge --rounds 1 --repeats 2 \
  --old-revision fdfa44132d8e16ef243500d90043070a6d5f2d42 \
  --new-revision 66cd9b51909798451890e42ff91f0d57c58b7b59 \
  --verify-screen docs/research/benchatlas-v3/screen.jsonl \
  --output target/benchatlas-v4.jsonl
```

Each engine requested one thread on an Apple M5 Pro. Workers received
identical float64 buffers. Shared transformations used training rows only.
Imports, shared preparation and scoring were outside timed calls. The
worker sampled RSS during a separate warm-up, including inputs, runtime,
fitted state and temporary storage. Sampling may miss brief peaks.
Two fresh fits and two full query batches followed. Electricity predicts
before each update and sums each phase over the stream. The published
recording contains measurements and hashes only.
