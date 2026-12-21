# BenchAtlas v6: elapsed time and CPU time on the same calls

[Explore all 71 cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v6#results)
· [Interactive charts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v6)
· [Full report](report.md)
· [Raw trials](screen.jsonl)
· [Version 5](../benchatlas-v5/README.md)
· [Version 4](../benchatlas-v4/README.md)
· [Version 3](../benchatlas-v3/README.md)
· [Version 2](../benchatlas-v2/README.md)
· [Original study](../benchatlas-746357ff/README.md)

Rust matched or beat scikit-learn’s primary score in **58 of 71 cases**.
In **29** of those it also trained faster, answered faster and used
less peak memory. [Twenty-five of the 28 joint wins from v5](report.md#which-joint-wins-repeated)
repeated. All three engines reproduced their previous outputs on all
36 datasets. Only time and memory changed the membership of this group.

| Measure | vs. scikit-learn 1.10.0 | vs. historical Rust |
|---|---:|---:|
| Quality, better / tied / worse | 14 / 44 / 13 | 0 / 70 / 1 |
| Faster fit | 44 | 54 |
| Faster full response | 50 | 57 |
| Lower peak worker RSS | 65 | 35 |
| Faster on both timings | 34 | 45 |
| Also equal or better quality | 29 | 45 |
| Also lower peak RSS | 29 | 29 |

Against historical Rust, 25 of v5’s 38 joint wins repeated. Two
memory peaks tied. Without Taxi, Rust beat scikit-learn on 43 fits,
50 responses and 64 memory peaks. All 29 joint wins remained.

## When did the clocks disagree?

For the 69 batch cases, these counts compare **the same calls** on
[two clocks](report.md#worker-cpu-time). “Both” requires a win on
both clocks for the same case and phase.

| Reference | Phase | Lower elapsed | Lower CPU | Both |
|---|---|---:|---:|---:|
| scikit-learn | Fit | 42 | 41 | 39 |
| scikit-learn | Response | 48 | 50 | 47 |
| Historical Rust | Fit | 53 | 54 | 53 |
| Historical Rust | Response | 56 | 60 | 55 |

On [Bank Marketing · Extra Trees](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v6&case=bank-extra#results),
the two Rust fits took **1,803 and 2,756 ms** of elapsed time but
**908 and 940 ms** of CPU. Scikit-learn recorded 1,923 and 1,062 ms
elapsed and 940 and 946 ms of CPU. Comparing medians, the caller waited
787 ms longer for Rust even though it used 19 ms less CPU.

The reverse happened on [CoverType · logistic regression](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v6&case=cover-linear#results).
Rust finished 1.36 seconds sooner but used 386 ms more CPU. The earlier
[six-round comparison](../softmax-tiles.md) split the fit wins 3–3.
Neither screen establishes a training speedup over scikit-learn.

Of the 29 joint wins against scikit-learn, two were Electricity
replays. Of the remaining 27, **26** also used less CPU for both fit
and response. The exception was Veterans fold 3: Rust’s fit took
1.706 vs. 1.715 ms elapsed and 1.725 vs. 1.717 ms of CPU.

## Where does scikit-learn still lead?

Each cell is **new Rust / scikit-learn**. The [gap tables](report.md#largest-cost-gaps-behind-scikit-learn)
rank the five largest absolute differences for each cost.

| Case | Quality | Fit ms | Response ms | Peak MiB |
|---|---:|---:|---:|---:|
| Fraud · histogram boosting | AP ↑ 0.722263 / 0.722263 | 1,884.36 / 1,054.42 | 27.39 / 37.15 | 236.6 / 280.6 |
| Fraud · Extra Trees | AP ↑ 0.785131 / 0.795105 | 2,513.13 / 5,524.00 | 185.26 / 110.72 | 225.0 / 276.1 |
| HAR · logistic regression | Macro F1 ↑ 0.954473 / 0.954675 | 916.93 / 422.85 | 1.86 / 1.28 | 144.5 / 168.2 |
| MNIST · pixel K-means | ARI ↑ 0.403808 / 0.403808 | 1,084.78 / 649.58 | 9.73 / 2.83 | 901.9 / 911.4 |
| Santander · logistic regression | ROC AUC ↑ 0.859873 / 0.859862 | 128.75 / 64.63 | 3.49 / 1.67 | 631.8 / 432.7 |

- **Training.** Fraud histogram boosting had the largest gap on both
  clocks: 830 ms elapsed and 791 ms CPU. [Shorter split scans](../histogram-scans.md)
  improved training over previous Rust, but scikit-learn still led here.
- **Response.** Fraud Extra Trees had the largest elapsed gap, 74.54 ms.
  The CPU gap was 6.32 ms. MNIST had the largest CPU gap, 6.89 ms.
  [Batched Isolation Forest paths](../isolation-paths.md) address a
  different bottleneck: on Shuttle seed 42 Rust now returned the batch
  in 4.01 ms vs. 17.11 ms for scikit-learn.
- **Peak memory.** The six higher peaks were logistic regression on
  Santander (+199.1 MiB), Porto (+159.5), CoverType (+91.9), IEEE
  (+78.7) and Home Credit (+4.2), plus IMDb MultinomialNB (+5.1).
  Rust had a lower peak in 63 of 69 batch cases but a smaller increase
  during only 22 fits and four queries. [Blocking logistic queries](../logistic-query.md)
  leaves the owned training copy in place.
- **Quality.** Five logistic, five Extra Trees and three Isolation Forest
  cases [scored lower](report.md#lower-quality-than-scikit-learn).
  The frozen recipes retain their original settings. The [Taxi median
  model](../disjoint-quantiles.md) and [Isolation Forest feature sampling](../isolation-sampling.md)
  are separate experiments.

## What reproduced?

All **213 fresh workers** completed without warnings. We recorded
852 elapsed and 840 CPU intervals. Input and target hashes, splits,
per-engine output hashes, logistic step counts, K-means center hashes,
inertias and iteration counts agreed with v5.

The two Rust builds matched output hashes on 63 cases. All 70,603
RidgeClassifier labels matched across engines. The other eight Rust
comparisons were Ridge regressions, checked against six independent
dense augmented solves and two sparse normal-equation solves. New Rust
deviated by at most `3.02e-10` and `5.25e-10` respectively. Energy fold 3
was the only lower score than historical Rust. Its RMSE rose from
1.834645 to 1.835323 while the maximum solve error fell from 0.01365
to `8.17e-14`.

## How to read the measurements

Each case is a dataset, estimator and split, seed or variant. The
[original 70](report.md#how-often-did-new-rust-win) exclude the January
NYC Taxi holdout. Several cases can come from the same dataset.
Scores use the direction of each metric and six decimal places.
A joint win requires equal or better quality, strictly faster training
and response, and strictly lower peak resident memory against the
same comparator on the same case. The timing comparisons use unrounded
elapsed times. A microsecond counts as much as a second.

This is a **one-round screen** on an Apple M5 Pro. All engines received
the same float64 buffers and a one-thread budget. Shared transforms
were fitted on training data only. Each fresh worker warmed up once
per phase, then timed two fresh fits and two full query batches. We
report their medians. Reading the data, imports, shared preprocessing,
scoring and RSS sampling were outside the timed calls.

**Elapsed time** measures the wait for a result. **Process CPU time**
counts work across all threads of the worker. We read `process_time_ns`
just before and after the elapsed interval, so those reads do not
lengthen the measured response. CPU time includes the elapsed clock
reads. Its resolution was 1 µs. Clock overhead can be appreciable for
very short calls. CPU time can exceed elapsed time, and the difference
between the clocks does not identify the cause of a slowdown.

**Peak RSS** is the larger of the sampled fit and query peaks during
warm-up. It includes the interpreter, inputs, fitted state and temporary
storage. Sampling can miss short peaks. The [phase breakdown](report.md#memory-above-the-start-of-each-phase)
also reports the increase from each phase’s starting RSS. Training
memory still resident at prediction time is part of that starting
value. An increase in RSS is not a count of allocated bytes.

**Electricity** predicts one row before revealing its label and updating
the model. We keep the elapsed totals for predictions and updates
separate. One CPU interval and one memory peak cover the whole replay.
The CSV leaves the separate CPU and memory fields empty for these runs.

## Reproduce

From the repository root, Python’s standard library suffices to check
the 71 cases against v5, export a CSV to a fresh path and recreate the
report. The recording’s SHA-256 is
`c61803df3509fe35822d01e78011bc091ade23b7088f6ece69461c90b8250bc0`.

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/benchatlas-v6/screen.jsonl \
  --verify-replay docs/research/benchatlas-v5/screen.jsonl \
  --csv atlas-v6.csv > atlas-v6.md
cmp atlas-v6.md docs/research/benchatlas-v6/report.md
```

### Measure the wheels

Use the [environment and build guide](../benchatlas-v2/README.md#rerun-from-source)
with Python 3.12.16, rustc 1.100.1, maturin 1.16.0, NumPy 2.3.5,
SciPy 1.18.1, scikit-learn 1.10.0, pandas 2.2.3, PyArrow 23.0.1 and
psutil 7.2.2. Build default-feature release wheels in separate Cargo
targets at [`fdfa4413`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/fdfa44132d8e16ef243500d90043070a6d5f2d42)
and [`bf95fd5e`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/bf95fd5ee4d76bdcd886e33f48d98c1356fe587f).

Install the wheels with `uv pip install --no-deps --target` into
empty directories `OLD` and `NEW`. Both variables should be absolute
paths to directories containing `sklearn_rust`. Set `ATLAS` to the
verified BenchAtlas checkout. Run the [recording scripts at `eec6f8b8`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/eec6f8b87e7c5030e3f9c457bc1a65015bda85a0/benchmarks).
They record the source digest of the runner, the native extension
and Python source digests of both installations, and verify checked-hash
bytecode for every Python source. The [v5 import controls](../benchatlas-v5/bytecode.md)
show why cache state matters for memory comparisons.

```sh
python -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
  --suite local --tol 1e-4 --three-way --baseline "$OLD" \
  --check-bytecode --check-ridge --rounds 1 --repeats 2 \
  --old-revision fdfa44132d8e16ef243500d90043070a6d5f2d42 \
  --new-revision bf95fd5ee4d76bdcd886e33f48d98c1356fe587f \
  --verify-screen docs/research/benchatlas-v5/screen.jsonl \
  --output target/benchatlas-v6.jsonl
```
