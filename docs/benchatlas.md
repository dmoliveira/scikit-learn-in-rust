# Comparing two Rust builds with scikit-learn

## Replay the saved measurements

Use Python's standard library to regenerate the full table and spreadsheet
without installing either estimator or obtaining any data:

```sh
python3 benchmarks/benchatlas_report.py docs/research/benchatlas-746357ff/screen.jsonl \
  --old fdfa4413 --new 746357ff --csv atlas.csv > atlas.md
```

Choose one recording at a time. These files contain aggregate scores,
timings, memory samples and hashes. They contain no dataset rows, fitted
models or individual predictions.

| Recording | What it covers |
|---|---|
| [screen.jsonl](research/benchatlas-746357ff/screen.jsonl) | 35 datasets, 70 cases, one round. Includes the original Isolation Forest defaults. |
| [quality.jsonl](research/benchatlas-746357ff/quality.jsonl) | 13 follow-up cases on the same ECG, Thyroid and Shuttle rows, with matched row sampling for Isolation Forest. |
| [paired.jsonl](research/benchatlas-746357ff/paired.jsonl) | Four cases in four rounds, reversing worker order within each pair. |

## Measure your own builds

Use a local [BenchAtlas](https://github.com/dmoliveira/bench-atlas) checkout.
The [commands in BENCHMARKS.md](../BENCHMARKS.md#local-benchatlas-splits)
compare installed release wheels from two independent builds. Set `OLD_REV`
and `NEW_REV` to the revisions you built. The names label the table; the
JSONL also records the actual extension hashes. The default run uses five
small numeric datasets. `--suite prepared` adds the other seven prepared
splits; `--suite local` adds 23 raw archives. To rerun just one case:

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets bank --models extra \
  --baseline target/previous --three-way --rounds 4 --output target/bank.jsonl
python benchmarks/benchatlas_report.py target/bank.jsonl \
  --old "$OLD_REV" --new "$NEW_REV" > target/bank.md
```

The reporter accepts multiple JSONL files with the same runner, engines,
environment, rounds and repeats. It rejects duplicate cases and mixed
binaries. Add `--csv target/results.csv` to keep each engine, fold
and seed on its own spreadsheet row. Use fresh output paths. To compare
just the installed Rust package with scikit-learn, omit `--baseline` and
`--three-way` and read the console or JSONL results.

### Compare two forest sizes

`--trees` overrides the number of trees in Extra Trees (default 32)
and Isolation Forest (default 64). The reporter keeps both sizes in the
table and rejects a changed input, holdout or other estimator setting for
the same split. Use the same two wheels for both commands:

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets ecg thyroid shuttle \
  --baseline target/previous --three-way --output target/standard.jsonl
python benchmarks/benchatlas.py "$ATLAS" --datasets thyroid shuttle --trees 256 \
  --baseline target/previous --three-way --output target/more-trees.jsonl
python benchmarks/benchatlas_report.py target/standard.jsonl target/more-trees.jsonl \
  --old "$OLD_REV" --new "$NEW_REV" --csv target/trees.csv > target/trees.md
```

## What the optimization changed

On Fashion-MNIST, `RidgeClassifier` fit **13.69× faster** and used
706 MiB less peak worker memory. Responses took 1.68 ms longer per 10,000
images. Scikit-learn was still faster at both steps. On Fraud, Extra Trees
fit faster than scikit-learn but scored lower on average precision.

Each cell reads **Rust `fdfa4413` / Rust `746357ff` / scikit-learn 1.10.0**.
One local screen on an Apple M5 Pro with macOS 26.4.1, rustc 1.100.1,
Python 3.12.16, NumPy 2.3.5 and SciPy 1.18.1. One thread, three timed
calls in one round, logistic tolerance `1e-4`. Times are medians. For
Energy the table shows mean error, median times and maximum RSS across
five geometry folds. Response time covers the full query set.

| Dataset, estimator | Quality | Fit ms | Response ms | Peak MiB |
|---|---|---:|---:|---:|
| Bike, Extra Trees | MAE ↓ 71.516 / 71.516 / 71.676 | 184 / 179 / 160 | 12.54 / 3.45 / 3.90 | 83.2 / 87.6 / 157.1 |
| Bank, Extra Trees | AP ↑ .42864 / .42864 / .42902 | 986 / 512 / 412 | 28.52 / 9.69 / 18.42 | 108.4 / 106.1 / 169.0 |
| Fraud, Extra Trees | AP ↑ .78513 / .78513 / .79510 | 4,997 / 1,553 / 2,765 | 173.43 / 58.94 / 61.01 | 213.1 / 209.7 / 264.0 |
| HAR, logistic | Macro F1 ↑ .95447 / .95447 / .95468 | 2,433 / 757 / 226 | 6.59 / 1.81 / .57 | 148.4 / 148.5 / 163.3 |
| Cover, logistic | Accuracy ↑ .72358 / .72358 / .72346 | 29,611 / 12,922 / 16,743 | 36.45 / 18.33 / 12.91 | 569.1 / 569.6 / 436.9 |
| Fashion-MNIST, Ridge classifier | Accuracy ↑ .81120 / .81120 / .81120 | 33,488 / 2,446 / 270 | 11.25 / 12.92 / 4.60 | 1,635.2 / 929.3 / 1,292.2 |
| CIFAR-10, Ridge classifier | Accuracy ↑ .40710 / .40710 / .40710 | 1,327 / 92 / 24 | 1.60 / 1.56 / .70 | 393.1 / 246.5 / 365.9 |
| Energy, Ridge | Load RMSE ↓ 4.40839 / 4.40852 / 4.40852 | .054 / .026 / .225 | .003 / .002 / .036 | 59.5 / 59.1 / 118.3 |
| M5, Ridge | WRMSSE ↓ .74908 / .74908 / .74908 | 92.49 / 12.14 / 3.79 | 2.48 / 2.60 / 1.01 | 144.5 / 118.3 / 176.6 |
| MNIST, K-means on pixels | ARI ↑ .40381 / .40381 / .40381 | 7,289 / 2,602 / 520 | 38.10 / 16.68 / 2.89 | 899.1 / 898.8 / 910.6 |

The full screen covered 35 datasets and 70 cases. The Rust builds
returned identical prediction hashes on 64. The other six passed
the [independent Ridge check](#how-to-read-a-run) for the new build.
Across the eight Ridge classifier cases, the largest old/new margin
difference was 1.1 × 10⁻¹². No worker reported a solver warning.

The three new Rust fits ranged from 1,520 to 1,579 ms on Fraud and
2,316 to 2,502 ms on Fashion-MNIST. Machine load matters: an earlier
screen with the same inputs timed scikit-learn's Cover fit at 8,737 ms,
reversing the comparison with Rust. Use `--rounds 4` or more for
paired measurements before choosing an engine.

The [split search](../src/tree/split.rs) counts left-hand rows and positives
for unit-weight binary Gini splits. Up to 2²⁶ rows the squared counts are
exact in float64. A [regression test](../tests/forest.rs) forces the general
weighted path by doubling every weight and checks the resulting leaves.
At prediction time the [forest](../src/tree/forest.rs) walks four independent
queries together. Bike benefited mainly at prediction time; Fraud benefited
in both phases. [K-means](../src/cluster/centroid.rs) computes distances
to blocks of eight centers, preserving the order of additions within a
distance. The two Rust builds agreed on every center, assignment, iteration
count and inertia for both MNIST variants and all three Digits runs.

**Why did Energy RMSE increase?** On fold 3 the old model happened to
score slightly better on held-out buildings, but its slopes did not solve
the training problem. The largest prediction difference from an independent
augmented least-squares fit fell from 0.01365 to 8.2 × 10⁻¹⁴. The corrected
RMSE matches scikit-learn's. On all five folds and M5, the largest new Rust
prediction error against the independent fit was below 2 × 10⁻¹¹.

**What changed the predictions on Electricity?** With the same online
Gaussian NB in all three engines, accuracy rose from 72.49% on raw features
to 89.91% with recent price changes and the previous label. Repeating the
last label scored 85.32%. The worst rolling 1,000-row accuracy went from
51.0% to 83.0%. This was a feature experiment on one stream.

### Which slowdowns repeated?

Rossmann had the largest absolute fit slowdown. News and IMDb had the
largest offline response slowdowns. We repeated them alongside Bank
Extra Trees, using the same input, holdout and extension hashes. Every
engine reproduced its first prediction hash. The numbers below are the
medians of four round medians, **old Rust / new Rust / scikit-learn**.

| Case | Fit ms | Response ms | Rounds where new Rust beat old Rust, fit / response |
|---|---:|---:|---:|
| Bank, Extra Trees | 1,126.97 / 516.28 / 462.88 | 27.97 / 10.77 / 19.50 | 4 / 4 |
| News, multinomial NB | 4.75 / 4.58 / 8.78 | 14.83 / 15.42 / 5.22 | 3 / 0 |
| IMDb, multinomial NB | 6.80 / 6.30 / 4.31 | 15.70 / 15.38 / 9.30 | 3 / 2 |
| Rossmann, sparse Ridge | 919.90 / 981.63 / 285.69 | .643 / .613 / .227 | 0 / 2 |

The Rossmann fit and News response remained slower in all four rounds.
This comparison measures the whole installed build and does not isolate
the cause. To repeat it, use `--datasets bank news imdb rossmann --models
extra --rounds 4 --three-way --baseline target/previous`. The model
override applies only to Bank in this group.

### Rare classes and larger forests

The original screen used runner `1e40a523`. The [follow-up](#compare-two-forest-sizes)
at `a6061a71` used the same wheels and verified the same input and holdout
hashes. The following changes affect the benchmark protocol. They apply
equally to the old and new Rust models.

**ECG5000.** The 500 training beats include only two from class 5. Both
libraries missed all 22 held-out examples of that class. Dividing the
votes for each class by the square root of its training count before
taking the argmax changed the results as follows:

| Decision on the same probabilities | Rust macro F1 ↑ | Python macro F1 ↑ | Rust class 5 hits | Python class 5 hits |
|---|---:|---:|---:|---:|
| Largest vote | .54178 | .55871 | 0 / 22 | 0 / 22 |
| Count-adjusted vote | .58737 | .60121 | 5 / 22 | 6 / 22 |

This cost some recall on class 2 (Rust: 95.09% to 88.74%). The original
low recall prompted the experiment. We selected the rule on training
beats using stratified two-fold splits at seeds 42–46. We compared
count exponents 0, ¼, ½, ¾ and 1 with and without balanced training
weights. Unweighted trees with exponent ½ had the highest mean out-of-fold
macro F1 across splits and libraries. The reporter shows both decisions;
the alternative is outside the prediction timer. Log loss still uses the
unmodified probabilities.

**Isolation Forest.** The Rust binding draws rows with replacement.
Scikit-learn defaults to drawing without replacement. The follow-up
sets `bootstrap=True` in scikit-learn. Its 64-tree mean AP changed from
.33255 to .33377 on Thyroid and .96934 to .97007 on Shuttle. The Rust
scores repeated exactly. Here are the matched sampling results, with
mean AP, median times and maximum peak RSS over three splits. Each
cell reads **old Rust / new Rust / scikit-learn**.

| Dataset, trees | AP ↑ | Fit ms | Response ms | Peak MiB |
|---|---|---:|---:|---:|
| Thyroid, 64 | .30767 / .30767 / .33377 | .64 / .59 / 25.85 | 2.43 / 2.53 / 4.10 | 59.5 / 59.7 / 128.2 |
| Thyroid, 256 | .32826 / .32826 / .33920 | 2.48 / 2.42 / 92.40 | 11.14 / 11.18 / 13.95 | 60.3 / 60.5 / 131.5 |
| Shuttle, 64 | .97556 / .97556 / .97007 | .76 / .83 / 27.74 | 16.60 / 16.94 / 16.95 | 66.2 / 66.0 / 133.2 |
| Shuttle, 256 | .97894 / .97894 / .97917 | 2.95 / 2.70 / 108.57 | 83.92 / 76.22 / 62.80 | 67.1 / 67.6 / 137.3 |

Larger forests helped on average but reduced Rust AP on seed 44 in both
datasets. On Shuttle, an improvement of .00337 in mean AP cost about
59 ms per query batch. Labels were used for scoring only.

## How to read a run

- Each triple is **old Rust / new Rust / scikit-learn**. A speedup is
  old Rust time divided by new Rust time. Compare the individual columns
  to see whether the candidate also beats scikit-learn.
- Each worker sees the same float64 values and class encoding, in a new
  process with a one-thread budget. Each phase has an untimed warm-up
  with RSS sampling, followed by three timed calls by default. Every fit
  constructs a fresh estimator. Response time is one full query batch;
  µs/query is its amortized cost, not single-request latency. Imports,
  decoding, shared feature construction and scoring are outside the clocks.
- Peak MiB includes Python, libraries, inputs and the estimator in the
  worker. It excludes the coordinator and may miss brief allocations.
  The raw report also records growth above each phase's starting RSS.
- By default the two builds must return bit-identical predictions,
  rankings or probabilities. `KMeans` also checks the centers, inertia
  and iteration count. `RidgeClassifier` compares every signed margin
  (`atol=rtol=1e-7`) and rejects even one changed label.
- `--check-ridge` changes the check only for dense multi-output `Ridge`
  in a three-way run. For Energy and M5 the parent centers the training
  features and responses and appends `sqrt(alpha) I` and zero target rows.
  It solves this system with NumPy `lstsq` and rejects the run if **any**
  prediction from either new Rust or scikit-learn differs by more than
  `1e-8` in absolute value. Old Rust's errors and all three output hashes
  remain in the report. The independent solve runs outside timing.
- Tall dense Ridge models can use one penalized Cholesky factor for
  all targets when the penalty bounds the condition number. Weak
  penalties and wide dense designs use the SVD. If the SVD detects
  dependent features and the slopes fail the normal equations, the
  [solver](../src/linear_model/least_squares.rs) first removes redundant
  directions with pivoted QR. The [four-row regression test](../tests/least_squares.rs)
  checks both stationarity and the minimum-norm solution.
- scikit-learn is an independent quality reference. Different forest random
  draws, clustering assignments and convergence rules can move scores.
  `--rounds` repeats the same inputs, not independent holdouts. Read the
  per-fold or per-seed rows and solver warnings before drawing conclusions.

## Workloads

The numeric [prepared splits](../BENCHMARKS.md#local-benchatlas-splits)
cover Cancer, Concrete, Bike, Housing, Bank, Fraud, HAR and Cover. Models
are `linear`, `extra` and `hist`; Cover defaults to `linear` because of its
size. Use `--tol 1e-4` for the broader screen. The stricter `1e-7` default
can exhaust both solvers' 500 steps on HAR. The other cases use task-specific
models. `--models` applies only to the eight numeric splits.

| ID | What gets fit and scored | Split or control |
|---|---|---|
| `fashion` | Ridge classifier, accuracy | Official 60k/10k, all pixels divided by 255 |
| `movies` | Ridge, RMSE | Official u1; train-only user/item indicators; compare with training item means and global fallback |
| `news`, `imdb` | Multinomial NB, macro F1 / accuracy | Prepared cleaned posts or labelled reviews; training TF-IDF, sublinear counts, min DF 2, at most 50k terms |
| `adult` | Logistic, ROC AUC, Brier score, error and counts by sex | Official holdout; trim labels and encode missing categories separately |
| `ames` | Ridge on log prices, log RMSE | Labelled train.csv only, remove Id, shuffled 80/20 |
| `ecg` | Extra Trees, macro F1 and recall by class | Official beats, no claim of patient separation. Also score a decision weighted by inverse square root of training counts. |
| `energy` | Joint Ridge, mean and individual heating/cooling RMSE | Five grouped folds on the first five geometry fields |
| `thyroid`, `shuttle` | Isolation Forest, average precision (AP) | Three 80/20 splits by distinct feature vector; training includes unlabelled anomalies. Sample 256 rows with replacement per tree, use auto contamination and rank by negative `score_samples`. |
| `veterans` | Pairwise logistic ranking, concordance | Five event-stratified folds. Train on mirrored differences where an observed death precedes another follow-up. Exclude tied times, count tied risks as half. Training size counts pairs in both directions. |
| `electricity` | Online Gaussian NB, accuracy and rolling 1,000-row diagnostics | Warm up on 1,000 rows. Predict before every update. Compare the eight raw inputs with the previous label and relative changes in the quoted NSW price against the previous quote and a trailing average (four-hour half-life). Control: repeat the last label. |
| `digits` | K-means, adjusted Rand index (ARI) | Standardize the full set, three initializations, labels for scoring only |
| `mnist` | K-means, held-out ARI | Official split, raw pixels vs shared training-only PCA with 32 components. Same initial row indices and 30-step budget. Report shared PCA time and reconstruction MSE separately. |
| `cifar` | Ridge classifier, accuracy | Official CIFAR-10 batches; pool each RGB plane into 8×8 block averages |
| `esc` | Ridge classifier, accuracy | Mean and deviation of 64 log-power bands, all five official query folds. Exclude any matching recording ID from training. |
| `mol`, `arxiv` | Extra Trees on atom counts, ROC AUC / Ridge classifier on node features, accuracy | Official scaffold / temporal indices, validation unused. No graph edges or message passing. |
| `beir` | TF-IDF transformer and cosine ranking, NDCG@10 | Zero-shot SciFact, all abstracts with titles. Shared default word counts, stable corpus-order ties. BM25 control, k1=1.2 and b=0.75. |
| `credit` | Logistic, ROC AUC | Stratified by outcome, application-only fields, one row per ID |
| `ieee` | Logistic, ROC AUC | Later 20% by transaction time, left-join selected identity fields one-to-one |
| `porto` | Logistic, normalized Gini | Stratified 80/20, −1 missing, training frequencies for categorical codes, original row order breaks ties |
| `santander` | Logistic, ROC AUC | Stratified 80/20, 200 numeric predictors, ID removed |
| `olist` | Logistic, late-delivery AP | Purchase-time 80/10/10, middle interval unused. Aggregate items and payments before joining. Train only on deliveries completed before cutoff, score completed orders only. |
| `rossmann` | Sparse Ridge on log sales, RMSPE | Last six weeks. Calendar, stores, promotions and known closures only. Exclude zero sales from RMSPE. |
| `amazon` | Ridge popularity forecast, mean user NDCG@10 | All_Beauty, 90 days from June 1, 2023 UTC. Train on preceding 90 days using earlier counts. Same ranking for every user, all previous parent products, no sampled negatives. Repeats count, unseen products are ineligible, users with no eligible hits contribute zero. Compare with all-time popularity. |
| `m5` | Joint Ridge, weighted root mean squared scaled error | Forecast days 1914–1941 from the previous 56 days. Train on the preceding 28-day origin. Sum nonnegative forecasts across all 12 levels, scale from first sale and weight by the last 28 training days' revenue. Control repeats the last week. |

These are estimator comparisons, not attempts to reproduce competition
leaderboards. Blind competition files and unlabelled test targets are never
used. The local preset favors full tasks under about 750 MiB compressed and
roughly one million training examples, with bounded feature representations.
It never downloads data. The other 15 entries in the 50-task handoff need
different budgets or inputs:

| IDs | Reason for exclusion |
|---|---|
| `cam`, `coco`, `mslr`, `mvtec`, `speech` | No complete local archive. Small samples cannot substitute for the benchmark. |
| `click` | Only one shard; the proposed train/test days are unavailable. |
| `higgs`, `otto`, `rel`, `uplift` | Multi-gigabyte sources or more than ten million records. |
| `rocket`, `taxi` | Over 2.7 million events per source. |
| `glove`, `sift` | Ten billion query–candidate distances each for exact retrieval. |
| `rcv1` | More than 80 million topic decisions; needs a sparse multilabel evaluation track. |

## Adding a case

1. Register an ID in [the runner](../benchmarks/benchatlas.py) and implement
   a generator in a [dataset adapter](../benchmarks/atlas). Use a prepared
   split when available; otherwise verify the single-archive receipt with
   `raw`. Fit all learned preprocessing inside the training split.
2. Yield one [Case](../benchmarks/atlas/case.py) per fold, seed or variant.
   Use a unique `tag`, record the split, and pass `y=None` for unsupervised
   tasks. The optional evaluator runs in the parent. Keep source identifiers,
   rows and predictions out of the JSON metadata.
3. Reuse the estimator settings and [worker](../benchmarks/atlas/worker.py)
   where possible. The same binary transport handles dense and CSR matrices.
   For a new metric, specify its direction in the reporter. Add a small
   leakage or scoring control to `benchmarks/test_benchatlas.py`.

Run `python -m pytest -q benchmarks/test_benchatlas.py` with the benchmark
requirements, `psutil` and `pandas` installed. The tests need no local data.
