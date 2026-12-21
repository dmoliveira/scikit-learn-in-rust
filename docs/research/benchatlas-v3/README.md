# BenchAtlas v3: 71 cases against scikit-learn

[Explore the cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v3#results)
· [Interactive charts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v3)
· [Full report](report.md)
· [Raw trials](screen.jsonl)
· [Version 2](../benchatlas-v2/README.md)
· [Original study](../benchatlas-746357ff/README.md)

On 36 datasets, Rust trained faster than scikit-learn in **41 of 71**
cases, returned the full batch faster in **42**, and did both in **31**.
Its peak worker memory was lower in **64**. Primary scores tied in 44
cases. A case is a dataset, estimator and particular split, seed or
variant. Repeated folds and seeds count separately.

This is a **one-round screen**. The median of two calls can shift with
host load, especially for short queries. Use the [paired studies](#what-changed-since-v2)
to assess a particular optimization. Each count below is **better /
tied / worse** for the new Rust build. Scores use six decimal places
and the direction of each metric. Costs use unrounded values.

| Measure | vs. scikit-learn 1.10.0 | vs. historical Rust |
|---|---:|---:|
| Prediction quality | 14 / 44 / 13 | 0 / 70 / 1 |
| Full response time | 42 / 0 / 29 | 47 / 0 / 24 |
| Fit time | 41 / 0 / 30 | 52 / 0 / 19 |
| Peak worker RSS | 64 / 0 / 7 | 46 / 1 / 24 |

On the [original 70 cases](report.md#how-often-did-new-rust-win), Rust
beat scikit-learn on 40 fits, 42 responses and 63 memory peaks. Quality
was 14 / 43 / 13. The additional case was NYC Yellow Taxi.

## Where does scikit-learn still lead?

The [loss tables](report.md#lower-quality-than-scikit-learn) list all
13 lower primary scores and rank costs by the extra time or memory for
the full workload. Five quality losses were on Extra Trees, five on
logistic regression and three on Isolation Forest. Matching the seed
and row sampling policy does not make the two libraries draw the same trees.

| Case | Score · Rust / scikit-learn | Fit ms | Response ms | Peak MiB |
|---|---:|---:|---:|---:|
| CoverType · logistic | Accuracy ↑ 0.723579 / 0.723458 | 21,245 / 16,618 | 17.74 / 15.83 | 570.8 / 436.2 |
| MNIST · pixel K-means | ARI ↑ 0.403808 / 0.403808 | 2,850 / 748 | 19.02 / 4.46 | 900.5 / 911.3 |
| SciFact · retrieval | NDCG@10 ↑ 0.628553 / 0.628553 | 8.67 / 6.78 | 107.82 / 91.56 | 146.0 / 183.2 |
| Santander · logistic | ROC AUC ↑ 0.859873 / 0.859862 | 101.53 / 79.12 | 3.41 / 2.48 | 680.6 / 434.7 |
| Taxi · sparse Ridge | MAE ↓ 7.808419 / 7.808419 | 36.60 / 37,866.78 | 7.03 / 2.40 | 340.5 / 404.4 |

- **Training.** CoverType had the largest absolute gap. Rust took 188
  L-BFGS steps and scikit-learn 227. The two Rust calls took 23.16 and
  19.33 seconds. On MNIST both engines ran all 30 Lloyd iterations.
  Histogram boosting trained more slowly on the same five of seven
  datasets as in v2, despite faster responses on all seven in v3.
  [Follow the paired investigation](https://github.com/dmoliveira/scikit-learn-in-rust/issues/626).
- **Response.** SciFact and pixel K-means had the two largest gaps.
  SciFact includes ranking 5,183 documents for each of 300 queries.
  Pixel K-means assigns 10,000 images with 784 features. Both scores
  matched scikit-learn.
- **Memory.** Six of the seven higher peaks were logistic fits. On
  Santander and Porto the gaps were 246 and 206 MiB. The bindings copy
  dense inputs before releasing the Python GIL. The [paired memory
  measurements](../binary-logistic.md#did-the-gains-repeat) include
  runtime and model storage as well.
- **Quality.** A fast solve can still miss a useful baseline. On the
  [January Taxi holdout](../benchatlas-v2/README.md#additional-dataset-nyc-yellow-taxi)
  all three Ridge fits had higher error than the training-only pickup
  zone median (7.640380 minutes) and the zone, hour and weekend median
  (7.413559). Only training trips completed before January 25 supplied
  labels. The 707,156 queries cover January 25–31.

## What changed since v2?

Both screens use the same 71 cases. Against scikit-learn the count
of faster fits went from 39 to 41, faster responses from 35 to 42 and
lower memory peaks from 62 to 64. The quality counts stayed at 14 /
44 / 13. Both screens timed all three engines afresh, so a change in
the count alone cannot establish a speedup.

The v3 wheel includes the [CSR buffer](../csr-input-buffers.md),
[RidgeClassifier response](../dense-ridge-response.md),
[Extra Trees](../extra-trees.md), [binary logistic](../binary-logistic.md)
and [multi-output Ridge](../ridge-products.md) changes. The
[Bike](../bike-calendar.md) and [Housing](../housing-neighborhood.md)
recipe experiments use different features and stay separate. The
[Bike loss comparison](../bike-losses.md) held the histogram features
fixed and tested medians and prediction intervals after v3.

## What reproduced?

- All 71 input and holdout hashes, dataset metadata, seeds and settings
  matched v2. Historical Rust and scikit-learn each repeated every output
  hash and score. All 16 logistic cases repeated their step counts,
  and all five K-means cases repeated center hashes, inertia and steps.
  There were no worker warnings.
- The new Rust wheel matched the v2 candidate's output hashes on **70
  of 71** cases. M5 changed by `4.44e-15` in WRMSSE. Its largest
  prediction error against independent augmented least squares was `3.02e-10`.
- Against **historical Rust**, 63 output hashes matched. All 70,603
  RidgeClassifier labels matched; the largest absolute margin difference
  was `1.02e-10`. The other eight cases were Ridge regressions. Six
  dense multi-output cases used augmented least squares, and Rossmann
  and Taxi used independent sparse normal-equation solves. New Rust's
  maximum errors were `3.02e-10` dense and `5.26e-10` sparse, below
  `1e-8`. Scikit-learn passed the `1e-8` dense and `1e-7` sparse limits.
  The only lower score against historical Rust was Energy fold 3: mean
  load RMSE rose from 1.834645 to 1.835323 while the maximum independent
  solve error fell from 0.01365 to `8.17e-14`.

## Reproduce

From the repository root, validate the replay and rebuild all 213
measurements as a CSV and Markdown report with Python's standard library.
Use a fresh CSV path. The [recording](screen.jsonl) has SHA-256
`4f8b78441008ddd37d72a221be524bbacda45b9df69e3a1858b2c176efbb667e`.

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/benchatlas-v3/screen.jsonl \
  --verify-replay docs/research/benchatlas-v2/screen.jsonl \
  --csv atlas-v3.csv > atlas-v3.md
cmp atlas-v3.md docs/research/benchatlas-v3/report.md
```

### Measure the wheels

The historical and new default-feature wheels came from
[`fdfa4413`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/fdfa44132d8e16ef243500d90043070a6d5f2d42)
and [`0403547d`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/0403547d5b772e81ac3c0ea5f0fc847f0280a9fb).
The latter's package sources and lockfile match `main` at
[`4ce5b472`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/4ce5b472612f498a692be0dbdb4ab3e8595fd0ab).
The [runner](https://github.com/dmoliveira/scikit-learn-in-rust/tree/d1f48b26146fea516abeb27e49804e2ff4bb67f3/benchmarks)
records its source digest and the installed native extension hashes.

Use separate checkouts and Cargo targets for each build. Follow the
[v2 environment and build steps](../benchatlas-v2/README.md#rerun-from-source)
with Python 3.12.16, rustc 1.100.1 and maturin 1.16.0. Set `ATLAS` to
the local BenchAtlas checkout with verified inputs and `OLD` to the
historical wheel installation. With the new wheel active, run once:

```sh
python benchmarks/benchatlas.py "$ATLAS" --suite local --tol 1e-4 \
  --three-way --baseline "$OLD" --check-ridge --rounds 1 --repeats 2 \
  --old-revision fdfa44132d8e16ef243500d90043070a6d5f2d42 \
  --new-revision 0403547d5b772e81ac3c0ea5f0fc847f0280a9fb \
  --verify-screen docs/research/benchatlas-v2/screen.jsonl \
  --output target/benchatlas-v3.jsonl
```

The benchmark requests one thread per engine on an Apple M5 Pro.
Fresh workers receive identical float64 buffers. Shared preparation
uses training rows only; imports, preparation and scoring are outside
the timed calls. Peak resident memory is sampled during warm-up and
includes inputs, runtime, fitted state and temporary storage. Sampling
can miss brief peaks. Two fresh fits and two full responses follow.
Electricity instead predicts before each update and sums each phase
over the stream. The recording contains measurements and hashes only.
