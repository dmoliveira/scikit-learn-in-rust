# BenchAtlas v5: what costs memory, training or prediction?

[Explore all 71 cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v5#results)
· [Interactive charts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v5)
· [Full report](report.md)
· [Raw trials](screen.jsonl)
· [Import controls](bytecode.md)
· [Version 4](../benchatlas-v4/README.md)
· [Version 3](../benchatlas-v3/README.md)
· [Version 2](../benchatlas-v2/README.md)
· [Original study](../benchatlas-746357ff/README.md)

Rust matched or beat scikit-learn’s primary score on **58 of 71 cases**.
On 28 of those it also trained faster, answered faster and used less
peak memory. [Twenty-one of v4’s 24 joint wins](report.md#which-joint-wins-repeated)
repeated. Seven other cases qualified this time. All three engines
reproduced their v4 predictions, so changes in these counts came from
timings and memory.

| Measure | vs. scikit-learn 1.10.0 | vs. historical Rust |
|---|---:|---:|
| Quality, better / tied / worse | 14 / 44 / 13 | 0 / 70 / 1 |
| Faster fit | 46 | 63 |
| Faster full response | 45 | 59 |
| Lower peak worker RSS | 66 | 45 |
| Faster on both timings | 35 | 56 |
| Also equal or better quality | 28 | 55 |
| Also lower peak RSS | 28 | 38 |

Against historical Rust, 19 of v4’s 32 joint wins repeated. On the
original 70 cases without Taxi, Rust beat scikit-learn on 45 fits,
45 responses and 65 memory peaks. All 28 joint wins remained.

## Where did memory go?

Across the 69 batch cases, Rust had a lower peak than scikit-learn
in 64, but a smaller **increase** in only 22 fits and four responses.
These measures answer different questions. The peak includes the
memory the worker already held when it started a call.

For example, here is [Santander logistic regression](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v5&case=santander-linear#results)
in MiB, with 160,000 training rows and 40,000 queries:

| Worker | Before fit | Fit peak | Before query | Query peak | Query increase |
|---|---:|---:|---:|---:|---:|
| New Rust | 369.28 | 621.05 | 621.12 | 625.94 | 4.81 |
| scikit-learn | 426.14 | 434.50 | 436.47 | 437.16 | 0.69 |

New Rust used **188.78 MiB more** at peak. Most of that difference
was present before prediction. Rust takes an owned snapshot of the
dense training matrix before releasing the Python GIL. The
[six-round query study](../logistic-query.md) showed that copying
queries in blocks saves memory, but it cannot remove that training cost.
Logistic fits on Porto, CoverType and IEEE-CIS account for three other
higher peaks. IMDb MultinomialNB was the fifth.

The median difference in starting RSS between Rust workers was
−0.016 MiB. Santander was an outlier: historical Rust started at
208.73 MiB, below the 244.14 MiB size of its training matrix alone.
Resident memory can exclude pages of an allocated buffer. We kept the
observation and would not interpret its 389.02 MiB fit increase as
an allocation count.

## Where does scikit-learn still lead?

Each entry is **new Rust / scikit-learn** on the same split.
The [gap tables](report.md#lower-quality-than-scikit-learn) list all
13 lower scores and the five largest cost differences per measure.

| Case | Primary score | Fit ms | Response ms | Peak MiB |
|---|---:|---:|---:|---:|
| CoverType · logistic | Accuracy ↑ 0.723579 / 0.723458 | 14,477.514 / 11,480.395 | 16.511 / 9.918 | 528.4 / 436.8 |
| HAR · histogram boosting | Macro F1 ↑ 0.928265 / 0.927594 | 4,925.915 / 3,571.508 | 13.261 / 44.409 | 158.2 / 202.7 |
| MNIST · pixel K-means | ARI ↑ 0.403808 / 0.403808 | 1,538.120 / 1,018.101 | 12.309 / 4.239 | 903.7 / 912.4 |
| Shuttle · Isolation Forest, seed 42 | AP ↑ 0.977413 / 0.984915 | 1.569 / 57.111 | 36.456 / 28.177 | 69.8 / 135.9 |
| Taxi · sparse Ridge | MAE ↓ 7.808419 / 7.808419 | 29.933 / 28,919.191 | 6.267 / 2.317 | 342.1 / 406.2 |

- **Training.** CoverType had the largest gap, but the
  [paired study](../softmax-tiles.md) split the fit wins 3–3.
  Scikit-learn trained faster on five of seven histogram cases. Rust
  answered faster on all seven. [Histogram training](../histogram-training.md)
  compares the earlier change directly with its predecessor.
- **Response.** Shuttle seed 42 had the largest gap, 8.28 ms.
  Scikit-learn also won both timings on every K-means case. The
  [Lloyd study](../lloyd-bounds.md) isolates the improvement over
  previous Rust while keeping every cluster assignment fixed.
- **Quality.** Five logistic, five Extra Trees and three Isolation
  Forest cases scored lower. The [feature sampling study](../isolation-sampling.md)
  changes which columns each tree sees. The frozen screen keeps all
  features. On Taxi, all three Ridge models lost to the training-only
  pickup median by zone, hour and weekday/weekend (7.413559 minutes).

## What reproduced?

All **213 fresh workers** finished with **852 timed calls and no
warnings**. All v4 input and target hashes, splits, settings and
per-engine output hashes matched, as did all 16 logistic step counts
and five K-means center hashes, inertias and iteration counts.

Historical and new Rust had identical output hashes on 63 cases.
All 70,603 RidgeClassifier labels matched across engines. The maximum
old/new margin difference was `1.02e-10`. The other eight cases were
Ridge regressions. New Rust’s maximum absolute deviation was `3.02e-10`
against six independent dense augmented solves and `5.25e-10` against
two sparse normal-equation solves. Scikit-learn’s maxima were `3.02e-10`
and `3.75e-8`. Energy fold 3 had the only lower score against historical
Rust: RMSE rose from 1.834645 to 1.835323 while maximum solve error
fell from 0.01365 to `8.17e-14`.

## How we measured

Each case is a dataset, estimator and split, seed or variant. These
71 cases cover 36 datasets. The [original 70](report.md#how-often-did-new-rust-win)
exclude the January Taxi holdout. Scores use each metric’s direction
and six decimal places. A joint win requires an equal or better score,
strictly faster training and response, and strictly lower peak memory
against the same comparator on the same case. Costs use unrounded values.

This is a **one-round screen** on an Apple M5 Pro. Each fresh worker
received identical float64 buffers and a one-thread budget. Shared
transformations used training rows only. Imports, shared preparation
and scoring were outside the timers. After a warm-up, we timed two
fresh fits and two full query batches. We report their medians. Use
the repeated paired studies to judge changes to individual algorithms.

The [memory table](report.md#memory-above-the-start-of-each-phase)
shows the peak resident set size (RSS) sampled during each warm-up
and the increase from the start of that phase. Peak RSS includes the
interpreter, inputs, fitted state and temporary storage. Sampling can
miss short peaks. Query measurements start after training, so retained
memory can make the query increase look small. **Do not add the two
peaks.** The explorer and CSV also show starting RSS. Electricity scores
each observation before updating the model, so the two online cases
have one shared replay peak and blank phase fields.

We kept the [first full recording](uncached-candidate.jsonl) for
diagnosis. Only the historical Rust installation had precompiled
Python wrappers. In a [paired control](bytecode.md), compiling wrappers
at startup raised pre-fit RSS by about 4 MiB on both builds. We repeated
the entire screen with checked-hash bytecode for all 45 Python sources
in each installation. The reported measurements use that second run.

## Reproduce

Use Python’s standard library from the repository root. The command
checks the recording against v4, exports one row per case and engine
to a fresh CSV path and regenerates the report. The recording’s SHA-256 is
`760635a9f89dcb78dc7bf0f187411c8ba343963a24293542ec99e9578d119769`.

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/benchatlas-v5/screen.jsonl \
  --verify-replay docs/research/benchatlas-v4/screen.jsonl \
  --csv atlas-v5.csv > atlas-v5.md
cmp atlas-v5.md docs/research/benchatlas-v5/report.md
```

### Measure the wheels

Use the [environment and build guide](../benchatlas-v2/README.md#rerun-from-source)
with Python 3.12.16, rustc 1.100.1, maturin 1.16.0, NumPy 2.3.5,
SciPy 1.18.1, scikit-learn 1.10.0, pandas 2.2.3, PyArrow 23.0.1 and
psutil 7.2.2. Build default-feature release wheels in separate Cargo
targets at [`fdfa4413`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/fdfa44132d8e16ef243500d90043070a6d5f2d42)
and [`58fdd635`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/58fdd63583d8acd680381343c1a6b5de8916e24d).
The latter’s library, bindings, Python sources, manifests and lockfile
match merged [`0748c430`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/0748c43002471f5af26942b6d1e84d94f1f1aa12).

Use [runner `fc8d266d`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/fc8d266d5869f55ab57a582cb8edfbddf4bfdc0a/benchmarks).
Set `ATLAS` to the verified BenchAtlas checkout. Install the wheels
with `uv pip install --no-deps --target` in separate, empty directories
`OLD` and `NEW`. Both paths should be absolute and contain `sklearn_rust`.
The runner records its own source digest and each Rust installation’s
native extension and Python source digests. Workers run with `-B` and
check the bytecode headers outside the timings and RSS samples.

```sh
python -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
  --suite local --tol 1e-4 --three-way --baseline "$OLD" \
  --check-bytecode --check-ridge --rounds 1 --repeats 2 \
  --old-revision fdfa44132d8e16ef243500d90043070a6d5f2d42 \
  --new-revision 58fdd63583d8acd680381343c1a6b5de8916e24d \
  --verify-screen docs/research/benchatlas-v4/screen.jsonl \
  --output target/benchatlas-v5.jsonl
```
