# Comparing two Rust builds with scikit-learn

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

The reporter accepts multiple **disjoint** JSONL files with the same runner,
engines, environment, rounds and repeats. It rejects duplicate cases and
mixed binaries. Add `--csv target/results.csv` to keep each engine, fold
and seed on its own spreadsheet row. Use fresh output paths. To compare just the installed
Rust package with scikit-learn, omit `--baseline` and `--three-way` and
read the console or JSONL results.

## What the optimization changed

One local screen on an Apple M5 Pro, Python 3.12.16, NumPy 2.3.5 and
SciPy 1.18.1. Each cell reads **Rust `fdfa4413` / Rust `4fb736c9` /
scikit-learn 1.10.0**. These are medians of three calls in one round,
with logistic tolerance `1e-4`. The two Rust builds produced identical
outputs on these queries. The timing ratios are specific to this machine.

| Dataset, estimator | Quality | Fit ms | Response ms | Peak MiB |
|---|---|---:|---:|---:|
| Bike, Extra Trees | MAE ↓ 71.516 / 71.516 / 71.676 | 177.7 / 171.5 / 144.1 | 11.41 / 2.95 / 3.25 | 83.5 / 82.8 / 155.0 |
| Bank, Extra Trees | AP ↑ .42864 / .42864 / .42902 | 1,032 / 430 / 415 | 30.22 / 8.89 / 18.36 | 107.3 / 105.4 / 169.3 |
| Fraud, Extra Trees | AP ↑ .78513 / .78513 / .79510 | 5,258 / 1,531 / 2,738 | 146.72 / 56.20 / 61.63 | 213.3 / 207.7 / 266.3 |
| HAR, logistic | Macro F1 ↑ .95447 / .95447 / .95468 | 2,439 / 749 / 223 | 6.94 / 1.86 / .60 | 149.4 / 148.1 / 164.0 |
| Cover, logistic | Accuracy ↑ .72358 / .72358 / .72346 | 29,584 / 11,317 / 8,737 | 36.79 / 13.01 / 8.37 | 568.9 / 567.7 / 435.5 |

The [split search](../src/tree/split.rs) counts left-hand rows and positives
for unit-weight binary Gini splits. Up to 2²⁶ rows the squared counts are
exact in float64. A [regression test](../tests/forest.rs) forces the general
weighted path by doubling every weight and checks the resulting leaves.
At prediction time the [forest](../src/tree/forest.rs) walks four independent
queries together. Bike benefited mainly at prediction time; Fraud benefited
in both phases. On HAR and Cover scikit-learn remained faster.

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
| `ecg` | Extra Trees, macro F1 and recall by class | Official beats, no claim of patient separation |
| `energy` | Joint Ridge, mean and individual heating/cooling RMSE | Five grouped folds on the first five geometry fields |
| `thyroid`, `shuttle` | Isolation Forest, average precision (AP) | Three 80/20 splits by distinct feature vector; training includes unlabelled anomalies, auto contamination, negative score_samples |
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
