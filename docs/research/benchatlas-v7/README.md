# BenchAtlas v7: which training and response gaps repeated?

[Explore all 71 cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v7#results)
· [Interactive charts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v7)
· [Full report](report.md)
· [Raw trials](screen.jsonl)
· [Version 6](../benchatlas-v6/README.md)
· [Version 5](../benchatlas-v5/README.md)
· [Version 4](../benchatlas-v4/README.md)
· [Version 3](../benchatlas-v3/README.md)
· [Version 2](../benchatlas-v2/README.md)
· [Original study](../benchatlas-746357ff/README.md)

Rust matched or beat scikit-learn’s primary score on **58 of 71 cases**.
On **33** of those cases it also trained faster, answered faster and
used less peak memory. **24** of the 29 joint wins in v6 repeated.
For 21 of those 24, both training and prediction also used less CPU
in both versions. All three engines reproduced their v6 outputs.

The 20–21 December 2026 run covered 36 datasets on an Apple M5 Pro.
Host load varied enough for one fit to take ten times its CPU time.
The comparison below uses elapsed time. The last column adds one
requirement at a time: equal or better score → also faster at both
tasks → also lower peak RSS.

| Reference | Cases | Quality better / tied / worse | Faster fit | Faster response | Lower RSS | Joint counts |
|---|---:|---:|---:|---:|---:|---:|
| scikit-learn | 71 | 14 / 44 / 13 | 45 | 54 | 63 | 58 → 33 → 33 |
| scikit-learn | 70 | 14 / 43 / 13 | 44 | 54 | 62 | 57 → 33 → 33 |
| Historical Rust | 71 | 0 / 70 / 1 | 51 | 44 | 39 | 70 → 34 → 19 |
| Historical Rust | 70 | 0 / 69 / 1 | 50 | 44 | 38 | 69 → 34 → 19 |

Against historical Rust, [13 of 29 joint wins repeated](report.md#which-joint-wins-repeated).
Six cases joined that set and 16 dropped out. The only score below
historical Rust was Energy fold 3. Its RMSE rose from 1.834645 to
1.835323, even as the maximum error against an independent Ridge solve
fell from 0.01365 to `8.17e-14`.

## Where does scikit-learn still lead?

Across 69 batch cases, **17 fit gaps and 10 response gaps** persisted
on both clocks in both versions. IEEE-CIS logistic regression cost an
extra 787 ms of training CPU in v7, followed by MNIST pixel clustering
(621 ms) and HAR logistic regression (594 ms). On prediction the largest
recurring CPU gaps were IMDb (27.45 ms), Arxiv (6.97 ms) and NYC Taxi
(5.96 ms). Each response covers the entire query split.

These examples show **Rust / scikit-learn**. All times are in ms,
peak worker RSS in MiB. Follow the case links for the old Rust timings,
individual calls and fitted diagnostics.

| Case | Score | Fit elapsed | Fit CPU | Response elapsed | Response CPU | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| [IEEE-CIS logistic](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v7&case=ieee-linear#results) | ROC AUC ↑ 0.768767 / 0.770620 | 7,662.27 / 4,660.92 | 2,507.85 / 1,720.40 | 20.34 / 4.61 | 5.80 / 3.83 | 357.3 / 295.2 |
| [MNIST pixels](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v7&case=mnist-cluster-pixels#results) | ARI ↑ 0.403808 / 0.403808 | 7,821.27 / 5,026.52 | 2,724.90 / 2,104.05 | 40.00 / 118.38 | 26.83 / 10.66 | 871.8 / 910.4 |
| [HAR logistic](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v7&case=har-linear#results) | Macro F1 ↑ 0.954473 / 0.954675 | 2,330.40 / 686.96 | 1,170.50 / 576.23 | 6.07 / 1.79 | 2.78 / 1.69 | 144.4 / 166.3 |
| [IMDb counts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v7&case=imdb-nb#results) | Accuracy ↑ 0.818960 / 0.818960 | 39.88 / 11.83 | 23.03 / 11.84 | 56.16 / 20.74 | 47.37 / 19.92 | 195.9 / 161.1 |
| [Arxiv RidgeClassifier](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v7&case=arxiv-ridge_class#results) | Accuracy ↑ 0.468695 / 0.468695 | 368.03 / 404.07 | 96.56 / 137.82 | 32.25 / 18.60 | 25.24 / 18.27 | 324.8 / 525.8 |
| [Taxi Ridge](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v7&case=taxi-ridge#results) | MAE ↓ 7.808419 / 7.808419 | 57.55 / 40,595.88 | 48.47 / 32,104.72 | 19.19 / 3.52 | 9.09 / 3.12 | 342.2 / 404.9 |

The two largest recurring response CPU gaps are targets for paired studies:
[binary count scoring](https://github.com/dmoliveira/scikit-learn-in-rust/issues/696)
and [RidgeClassifier query copies](https://github.com/dmoliveira/scikit-learn-in-rust/issues/682).
Taxi illustrates the importance of separating the phases. The sparse
Ridge fit finished far sooner than the high-precision `sparse_cg`
control, yet predicting 707,156 trip durations took longer on both clocks.

**Memory.** Logistic regression accounted for seven of eight higher
peaks. The largest excesses were Santander (+223.52 MiB), Porto
(+146.59 MiB) and IEEE-CIS (+62.11 MiB). On Santander, the query
added only 4.33 MiB above its starting RSS. The
[training copy](../logistic-snapshot.md) remains a target. Across
the batch cases, Rust had a smaller RSS increase during just 22 fits
and 8 responses. A lower process peak often reflects a lower starting
point rather than smaller temporary buffers.

**Quality.** Five logistic, five Extra Trees and three Isolation Forest
cases [scored lower](report.md#lower-quality-than-scikit-learn).
Fraud Extra Trees used less response CPU (82.76 vs 132.93 ms) but
delivered lower average precision (0.785131 vs 0.795105). On IEEE-CIS,
[selecting logistic penalties on earlier transactions](../fraud-selection.md)
raised Rust ROC AUC to 0.770500 but also increased log loss. The table
keeps the original settings so future runs can reproduce the comparison.

## How to read a recurring gap

Choose **Python · scikit-learn** or **Old Rust** in the explorer. Open
the table for gaps on both clocks and select **Fit** or **Response**.
Each entry links to the same case in v7 and v6. The first entry has
the largest extra CPU time in v7, measured in milliseconds per complete
fit or query batch. The [full table](report.md#which-time-gaps-persisted-on-both-clocks)
lists both comparisons.

A recurring gap needs four positive differences: Rust took longer on
the elapsed and process CPU clocks in **each** recording. We match the
dataset, model, variant, phase and comparator. Ties do not qualify.
The two Electricity cases predict a row before each update. They have
separate elapsed totals for prediction and training but one CPU interval
and one RSS peak for the replay, so the gap table covers 69 batch cases.

| Reference | Phase | Faster elapsed | Less CPU | Won both in v7 | Trailed on both in v6 and v7 |
|---|---|---:|---:|---:|---:|
| scikit-learn | Fit | 43 | 42 | 38 | 17 |
| scikit-learn | Response | 52 | 53 | 49 | 10 |
| Historical Rust | Fit | 51 | 53 | 49 | 6 |
| Historical Rust | Response | 44 | 49 | 41 | 3 |

These are two single-round screens, with different candidate builds.
They help decide what to investigate. For a speedup claim we compare
builds in repeated rounds with reversed engine order. The
[histogram cut study](../histogram-bins.md) shows why this matters:
the candidate used less training CPU on Fraud in six of six rounds
but finished sooner in only three. We withdrew it after rechecking
predictions on Concrete and HAR.

### Why keep both clocks?

Host load varied considerably during v7. For example, scikit-learn’s
two [HAR histogram fits](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v7&case=har-hist#results)
took **65.93 and 29.23 seconds elapsed** but **4.53 and 4.83 seconds
of process CPU**, respectively. The shorter wait used more CPU.
Comparing elapsed time alone would also hide the extra work on Fraud:
the Rust histogram fit took 5.53 seconds against 12.00 for scikit-learn,
yet used 2.26 seconds of CPU against 1.35. Every timed call is retained.

The [CoverType logistic case](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v7&case=cover-linear#results)
illustrates what the filter leaves out. Rust used more CPU than
scikit-learn for both phases in both runs. But it finished training
sooner in v6 and answered sooner in v7. Neither phase qualifies as a
recurring gap on both clocks. The scores and iteration counts repeated:
Rust had higher accuracy (0.723579 vs 0.723458), while scikit-learn
had lower log loss (0.631170 vs 0.631277).

| CoverType | Fit elapsed, s | Fit CPU, s | Response elapsed, ms | Response CPU, ms | Peak RSS, MiB |
|---|---:|---:|---:|---:|---:|
| v6 Rust | 15.84 | 15.27 | 18.23 | 17.46 | 528.45 |
| v6 scikit-learn | 17.20 | 14.88 | 11.98 | 11.79 | 436.59 |
| v7 Rust | 113.22 | 23.22 | 40.37 | 22.50 | 344.30 |
| v7 scikit-learn | 101.09 | 22.97 | 141.11 | 17.23 | 339.61 |

The [Extra Trees study](../forest-lanes.md) compares the eight-row walk
with its immediate predecessor. It used less response CPU in 51 of 54
pairs against previous Rust and all 54 against scikit-learn. Elapsed
wins were 42 and 45 respectively. The historical Rust comparator here
predates several other optimizations, so the full screen cannot isolate
the effect of that change.

## What the totals count

A case is one dataset, model and split, seed or variant. The
[original 70](report.md#how-often-did-new-rust-win) exclude NYC Taxi.
Multiple cases on a dataset are related. The score comparison uses
six decimal places and the metric’s direction. A joint win requires
equal or better quality, strictly faster training and response on
the elapsed clock, and strictly lower peak RSS, all on the same case
against the same engine. Time and memory comparisons use unrounded
measurements. A microsecond counts as much as a second.

All workers received identical float64 inputs and a one-thread budget.
Preprocessing used training rows only. Each fresh process ran a warm-up
and two timed calls per phase. We report the median of the two calls.
Loading, imports, shared preprocessing, scoring and memory sampling
were outside the timed intervals. Process CPU time covers all threads
in the worker. We read `process_time_ns` just outside each elapsed
interval. Its 1 µs resolution and clock overhead matter for short calls.
CPU time can exceed elapsed time. Neither clock identifies the cause
of a difference.

Peak RSS is the higher sampled peak from the fit and query warm-ups.
It includes the interpreter, inputs, fitted state and temporary storage.
Sampling can miss short peaks. The [phase table](report.md#memory-above-the-start-of-each-phase)
also reports the increase over each phase’s starting RSS. That baseline
can include memory retained from training. An increase in RSS does not
measure all allocated bytes.

### What reproduced?

All 213 recorded workers completed without warnings. We checked 852 elapsed
and 840 CPU measurements, the input and output hashes, and
the order in which the engines ran. The fitted logistic iteration counts,
K-means centers, inertias and iteration counts matched v6. The shared
MNIST PCA preprocessing time changed; the transformed data and
reconstruction error matched.

Both Rust builds returned identical output hashes on 63 cases. The
other eight were Ridge regressions with independent numerical controls.
The largest new Rust errors were `3.02e-10` against six dense augmented
solves and `5.25e-10` against two sparse normal-equation solves.
All three engines agreed on all 70,603 RidgeClassifier labels.

### Where the run stopped

The coordinator hit a 4,600-second time limit during the MNIST pixel
case. It had written 51 complete cases through Digits seed 44. We
kept those rows, discarded the unfinished case and resumed with MNIST.
The recovery step replayed the seeded worker ordering for the saved
cases, checked the builds and required a byte-for-byte match of the
header and all 51 rows. The SHA-256 of those first 52 lines, including
newlines, is `4a5c05ea70ae69f9dbdbbcc35765a9e9e99fb1bd5a4e0ea942c1125e3d2b73f8`.
This is one observation per case across two sessions, with no choice
between competing timings for any completed case.

## Reproduce

Use Python’s standard library to validate the recording against v6
and export the CSV to a new path. Read the original JSONL directly:
the order of the engine keys in each round records the order in which
the workers ran. Sorting the keys changes that evidence. The verifier
also checks the CPU timer and its resolution, and requires identical
memory readings for the two parts of an interleaved replay.

| File | SHA-256 |
|---|---|
| [Recording](screen.jsonl) | `39450da4bf8f742f85f2cbf0dcecd4ea42b88089f5279a9919825c67cb185b85` |
| [Report](report.md) | `f76e43bbe28d665755d92f15be62350a5332e16fa754e96f6f66f0904eb04e5c` |
| CSV from the command below | `60a30aa54f5706c3fed0c2bf2116b193887ac7e79764b0e637f99368def092fd` |

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/benchatlas-v7/screen.jsonl \
  --verify-replay docs/research/benchatlas-v6/screen.jsonl \
  --csv atlas-v7.csv > atlas-v7.md
cmp atlas-v7.md docs/research/benchatlas-v7/report.md
```

### Measure the wheels

Follow the [environment and build instructions](../benchatlas-v2/README.md#rerun-from-source)
with Python 3.12.16, rustc 1.100.1, maturin 1.16.0, NumPy 2.3.5,
SciPy 1.18.1, scikit-learn 1.10.0, pandas 2.2.3, PyArrow 23.0.1 and
psutil 7.2.2. Build default-feature release wheels in separate Cargo
targets at [`fdfa4413`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/fdfa44132d8e16ef243500d90043070a6d5f2d42)
and [`bb63a3ca`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/bb63a3cafebbc47f8062961d001f1bbe1bc48ede).
Install with `uv pip install --no-deps --target` into
empty directories `OLD` and `NEW`. Use absolute paths. Set `ATLAS`
to the verified dataset checkout.

Use the [v7 recorder](https://github.com/dmoliveira/scikit-learn-in-rust/tree/9c42d9e04f5aceb3212a1e6e979750249af60c7e/benchmarks).
It records source and extension digests and checks the bytecode of
all 45 Python sources in both installations. The [v5 import controls](../benchatlas-v5/bytecode.md)
show how cache state affects the memory measurement.

```sh
python -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
  --suite local --tol 1e-4 --three-way --baseline "$OLD" \
  --check-bytecode --check-ridge --rounds 1 --repeats 2 \
  --old-revision fdfa44132d8e16ef243500d90043070a6d5f2d42 \
  --new-revision bb63a3cafebbc47f8062961d001f1bbe1bc48ede \
  --verify-screen docs/research/benchatlas-v6/screen.jsonl \
  --output target/benchatlas-v7.jsonl
```
