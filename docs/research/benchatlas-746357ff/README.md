# BenchAtlas · 18 December 2026

[Interactive v1 report](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v1&vs=baseline) ·
[Markdown](report.md) ·
[Recorded measurements](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v1&vs=baseline#results) ·
[35 workload definitions and 15 exclusions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/adf5de1c76ff855ed762b6352bdaeb1e5bb89e7a/docs/benchatlas.md#workloads) ·
[BenchAtlas source catalog](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets)

Did the candidate reduce fit or response time on the same inputs, and did
it still solve the same problem? We compared the release Python extensions
from [baseline `fdfa4413`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/fdfa44132d8e16ef243500d90043070a6d5f2d42)
and [candidate `746357ff`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/746357ff5d2c89526159cd8992f02e01809f7c1a)
against scikit-learn 1.10.0. The candidate is an experimental build. These
times describe one Apple M5 Pro, not the current release or another host.

## Replay without datasets

From the repository root, use Python 3's standard library. Pick one recording
at a time and a fresh CSV path. The [reporter](../../../benchmarks/benchatlas_report.py)
checks the archived measurements, including medians, memory samples, build
identity and output agreement. Replaying does not run an estimator.

```sh
python3 benchmarks/benchatlas_report.py docs/research/benchatlas-746357ff/screen.jsonl \
  --old fdfa4413 --new 746357ff --csv atlas.csv > atlas.md
```

| Recording | Cases | What to check |
|---|---:|---|
| [screen.jsonl](screen.jsonl) | 70 | One round on 35 datasets. 64 identical Rust output hashes. On five Energy folds and M5, check `ridge_errors` against an independent augmented least-squares fit instead. |
| [paired.jsonl](paired.jsonl) | 4 | Four rounds on the original inputs with process order reversed in each pair. Bank improved in both phases in every round. Rossmann fit and News response were slower in every round. IMDb response split 2–2. |
| [quality.jsonl](quality.jsonl) | 13 | One ECG decision experiment and 2 anomaly datasets × 3 splits × 2 tree counts. Here scikit-learn samples rows with replacement to match the Rust binding. In the original screen it used its default without replacement. |
| [ecg-training.json](ecg-training.json) | Training only | Five shuffled stratified two-fold splits, two training weights and five class-count powers. `pooled_f1` averages the out-of-fold macro F1 over seeds and both libraries. |

Each JSONL starts with the environment, runner digest and timing settings.
Each subsequent line is one dataset, estimator and variant, fold or seed.
`shape` gives training rows, feature count and query rows, in that order.
`sha256` covers the worker inputs; `truth_sha256` covers scoring targets.
`quality` holds per-engine scores and output hashes. Each `trials` entry is
one round with separate fit and response calls and sampled worker RSS.
`baseline`, `rust` and `sklearn` identify engines regardless of order.

Within one case, compare medians of round medians, the range of **all**
timed calls and the maximum sampled peak across phases and rounds. Each
response covers all queries. For Electricity, add up time spent predicting
and updating separately; both phases share a replay peak. For SciFact,
include indexing and ranking. Shared preprocessing, including the recorded
MNIST PCA time, is outside the estimator clocks. The CSV keeps each fold
and seed separate. The Markdown summary averages their scores, takes
medians of their times and speedups and reports the largest peak.

## Replay the ECG training decision

From the repository root, run the [training replay](../../../benchmarks/benchatlas_ecg_replay.py)
and its offline tests with Python 3's standard library:

```sh
python3 benchmarks/benchatlas_ecg_replay.py docs/research/benchatlas-746357ff/ecg-training.json
python3 -m unittest discover -s benchmarks -p test_benchatlas_ecg_replay.py
```

The replay averages the five recorded out-of-fold macro F1 vectors within
each library and weight choice, then averages the two libraries. It prints
the ten scores and checks the saved means, pooled grid and chosen rule, using
an absolute tolerance of 1e-12 for scores. The winning unweighted rule uses
power 0.5 (macro F1 0.61221809). The replay checks aggregation from archived
scores. It neither refits models nor revalidates their predictions or
establishes generalization to new patients. It does not read holdout scores
or change the probability and log-loss measurements.

## Measure again

Build each wheel from its revision in a separate checkout. Follow the
[installation and environment instructions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/adf5de1c76ff855ed762b6352bdaeb1e5bb89e7a/BENCHMARKS.md#local-benchatlas-splits).
Install the candidate into the active environment, and set `OLD` to the
absolute path of a separate directory containing the installed baseline.
Set `ATLAS` to a local BenchAtlas checkout with the required data and
receipts. The recordings contain no dataset rows, models or predictions.

Run the following with the [screen runner at `1e40a523`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/1e40a523da9cf184c29ee0d6e46957fd6651f44e/benchmarks).
The original two invocations reset worker ordering between groups.

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets cancer concrete bike housing bank fraud har cover fashion news imdb movies adult ames ecg thyroid shuttle veterans cifar esc mol arxiv beir credit ieee porto santander olist rossmann amazon \
  --tol 1e-4 --three-way --baseline "$OLD" --check-ridge --output target/screen.jsonl
python benchmarks/benchatlas.py "$ATLAS" --datasets energy m5 digits mnist electricity \
  --tol 1e-4 --three-way --baseline "$OLD" --check-ridge --output target/solvers.jsonl
```

Use the [follow-up runner at `a6061a71`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a6061a71cf60e601c82bd15afcad27a843e848d0/benchmarks)
with the same installed wheels. This runner adds the adjusted ECG decision
and changes the Isolation Forest reference settings.

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets bank news imdb rossmann --models extra \
  --tol 1e-4 --three-way --baseline "$OLD" --check-ridge --rounds 4 --output target/paired.jsonl
python benchmarks/benchatlas.py "$ATLAS" --datasets ecg thyroid shuttle \
  --tol 1e-4 --three-way --baseline "$OLD" --check-ridge --output target/standard.jsonl
python benchmarks/benchatlas.py "$ATLAS" --datasets thyroid shuttle --trees 256 \
  --tol 1e-4 --three-way --baseline "$OLD" --check-ridge --output target/more-trees.jsonl
```

The ECG decision was exploratory. Low recall on the original holdout
prompted the question. For each training split (seeds 42–46) we fitted
32 trees, depth 16, seed 42, with either no weights or balanced class
weights. For each held-out training fold, divide each predicted probability
by its class count **in the fitting fold** raised to 0, ¼, ½, ¾ or 1, then
take the largest. Pool both folds before scoring. The highest average,
0.61222, used no weights and power ½. The official test split contains
beats from the same recording. It does not test generalization to new patients.
