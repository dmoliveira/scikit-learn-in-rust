# How much K-means work fits in four seconds?

This study follows [the v9 screen](benchatlas-v9/README.md) and
[#688](https://github.com/dmoliveira/scikit-learn-in-rust/issues/688).
The screen found a faster fit but a slower response on MNIST pixels. Measure
whether that trade-off changes how many experiments finish within a deadline.

## Protocol

1. **Measure the released builds first.** Use the default Rust v0.14.0 wheel
   and scikit-learn 1.10.0, with the v9 Python, NumPy and SciPy versions.
   Verify the official MNIST 60,000 / 10,000 split and byte hashes against
   v9. A trial fits ten clusters for up to 30 Lloyd iterations from the
   same explicit starting rows, then predicts either once or 100 times
   on the same resident 10,000-row batch. Use seeds 42–57 in order, with
   one thread and four elapsed seconds per worker. Allow a call to finish
   after the deadline and count only complete trials within it. Prepare
   inputs, choose starting rows and warm up outside the deadline.
   Score completed trials on the official holdout afterwards; its labels
   never affect the sequence. Report ARI across matched seeds, the
   completed-trial count, process CPU, elapsed time and worker peak RSS.
2. **Test bounded prediction buffers.** First protect whole-query overflow,
   a non-finite value in a late block, first-center ties and a short
   final block. Reuse the v9 Digits seeds and both MNIST feature sets for six
   fresh-worker rounds, reversing engine order in each pair. Require exact
   Rust output and fit diagnostics, at least a 75% reduction in median
   pixel-query RSS increase, and no repeatable prediction slowdown. Flag
   a slowdown above 5% at the median on both clocks with five of six
   rounds slower on either clock. Replay the same fixed-budget workflow
   with the candidate, Rust v0.14.0 and scikit-learn.
3. **Draw the paper figure from the new recordings.** Show round-level
   counts and report quality and memory alongside them. Use only
   protocol-compatible matched cases for numerical v1/v9 context.
4. **Diagnose HAR separately.** Reproduce the v9 logistic default on the
   supplied participant split (`tol=1e-4`, 500 steps). Compare both engines
   at `tol=1e-6` and `1e-8` with a common 2,000-step cap. At unchanged L2
   penalty, intercept and preprocessing, evaluate an independent training
   objective and gradient and check whether both engines reach a gradient
   infinity norm of `1e-6` in the same normalization. Record convergence
   warnings and held-out macro F1, log loss, per-class recall, decision and
   probability disagreements, and both fit clocks
   ([#689](https://github.com/dmoliveira/scikit-learn-in-rust/issues/689)).

The [HAR results](har-stopping.md) report the separate diagnostic.

The fixed-budget comparisons use six fresh workers per engine and workload,
in reversed-order pairs. Scoring, imports and data loading are outside the
elapsed deadline. Total worker peak RSS includes warm-up and a trial that
straddles the deadline; the separate phase profile samples fit and query
RSS during warm-up so its sampler does not interfere with the timed calls.

## Released-build baseline

[Phase measurements](kmeans-query-baseline.jsonl) reproduced all five
archived clustering cases, including every label hash and each ARI. In
the six fresh MNIST pixel rounds, median fit CPU was **621 ms** for Rust
v0.14.0 and **653 ms** for scikit-learn. Median prediction CPU was
**11.44 vs. 2.97 ms**. Starting from each query's own baseline, median
sampled RSS rose **60.12 vs. 0.03 MiB**.

[Deadline measurements](iteration-budget-baseline.jsonl) show that
the count depends on reuse. At one query per fit both engines had a
median of **3** complete trials in four seconds (range 2–5 for Rust,
2–4 for scikit-learn). At 100 queries the medians were **1 vs. 2.5**
(ranges 0–2 and 1–4). ARI for seed 42 was **0.403808** in both engines.
Later seeds give different ARIs, but completed runs for the same seed
agreed across engines. The host was in use and the spread is substantial.

Both [v1](benchatlas-746357ff/README.md) and [v9](benchatlas-v9/README.md)
recorded the same MNIST pixel input, initial seed and label hashes. The
original 70-case screen used three calls per phase and had no process
CPU clock; v9 covered 71 cases, used two calls and reported CPU alongside
elapsed time. The new paired measurements are the basis for the timing
comparison here.

## What did the bounded copy change?

In the [three-way phase comparison](kmeans-query-paired.jsonl), the
candidate saved **86.3%** of the median sampled pixel-query RSS increase
and preserved all **25,391** assignments across the five test cases.
Fit inertia, center hashes and iteration counts matched the released Rust
wheel. The differences on the main pixel workload were:

| Median across six rounds | Rust v0.14.0 | Bounded copies | scikit-learn 1.10.0 |
|---|---:|---:|---:|
| Fit CPU, ms | 741.26 | 666.02 | 607.82 |
| Prediction elapsed, ms | 12.31 | 13.48 | 3.21 |
| Prediction CPU, ms | 12.31 | 13.13 | 3.19 |
| Query RSS increase, MiB | 60.05 | 8.23 | 0.03 |
| Peak worker RSS, MiB | 884.38 | 832.45 | 934.62 |

The pixel query used less additional RSS in all six pairs. Prediction was
slower in three of six on each clock; the **median within-pair** changes
were +1.64% elapsed (range −26.90% to +36.86%) and +0.81% CPU
(−26.79% to +26.16%). The candidate passed the predeclared memory and
timing criteria. The fit implementation was the same, and these timings
do not establish a fit-speed change. Peak worker RSS is the median of
each worker's largest fit or prediction sample.

For a row-major `float64` query occupying at least 16 MiB and with at
least 256 features, Python sends the array to the fitted Lloyd model
without copying it first. The binding reuses at most 8 MiB of owned input
storage (or one row if wider) and releases the interpreter only after
copying the current rows. The Rust search still reduces distances in the
same partitions and input order as one call. Calling `predict` on each
block independently would miss a case where both block totals are
finite and their sum overflows. The tests also check a NaN in the final
row and a restored model's decisions on ties, sparse and strided inputs.

The isolated [released](kmeans-query-stages-released.jsonl) and
[candidate](kmeans-query-stages-candidate.jsonl) profiles also cover
1- and 32-row controls. On pixels, the released build's median CPU
was 1.71 ms for the owned input copy and 17.45 ms for a resident
search. The isolated NumPy finiteness scan took 1.54 ms; it is a
control, not a separate pass in K-means prediction.

## Figure 1 · What fits in the budget?

![Six MNIST pixel rounds per engine, with the completed-trial count for one or 100 queries per fit and the memory each query adds.](iteration-budget.svg)

**a.** Six fresh-worker rounds per engine and reuse setting. Each point
counts complete trials in four elapsed seconds; the bar marks the
median. A trial is a fresh fit followed by all its query calls.
**b.** Sampled resident memory above the start of a single prediction
in the six separate, paired phase rounds; the vertical bar marks the
median. Seeds completed by all three engines (42–44) returned identical
label hashes and adjusted Rand indices from 0.387261 to 0.403808.
Across all five completed seeds, ARI ranged from 0.369834 to 0.403808.

| Workload | Rust v0.14.0 | Bounded copies | scikit-learn 1.10.0 |
|---|---:|---:|---:|
| 1 batch per fit: complete trials, median (range) | 2 (1–5) | 2 (0–3) | 2 (1–3) |
| 100 batches per fit: complete trials, median (range) | 1 (1–2) | 1 (0–2) | 3 (1–3) |
| 1 batch per fit: median worker peak, MiB | 965.44 | 907.18 | 935.12 |
| 100 batches per fit: median worker peak, MiB | 966.46 | 905.29 | 935.15 |

Bounded copies reduced peak worker RSS in the [deadline replay](iteration-budget-paired.jsonl)
but did not increase the median number of trials. The released and
candidate wheels both completed fewer trials than scikit-learn when each
fit served 100 batches. Counts varied between rounds and between the
baseline and replay; these are single-host, one-thread measurements at
one deadline. Data loading and preprocessing are outside the deadline.

## Reproduce

The study used an Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, Python
3.12.16, NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.10.0 and psutil
7.2.2. The baseline wheel uses `19ceb163` (the estimator sources and
lockfile match the v0.14.0 tag); the candidate uses the same base with
this change. The JSONL records the loaded extensions and Python wrapper
digests. Use [the v9 build instructions](benchatlas-v9/README.md#measure-the-wheels)
to install each default-feature release wheel into a separate directory
and prepare checked-hash bytecode. `ATLAS` points to a local verified
BenchAtlas checkout; no data or fitted models are in the recordings.

With the release wheel in `OLD` and the candidate in `NEW`, use fresh
output paths:

```sh
PYTHONPATH="$OLD" python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets digits mnist --rounds 6 --repeats 3 --check-bytecode \
  --new-revision 19ceb1634f6d590695d2fc98608a6b8229e14ae7 \
  --verify-screen docs/research/benchatlas-v9/screen.jsonl \
  --output target/kmeans-query-baseline.jsonl
python -B benchmarks/benchatlas_iteration.py "$ATLAS" --baseline "$OLD" \
  --output target/iteration-budget-baseline.jsonl
PYTHONPATH="$NEW" python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets digits mnist --rounds 6 --repeats 3 --check-bytecode \
  --baseline "$OLD" --old-revision 19ceb1634f6d590695d2fc98608a6b8229e14ae7 \
  --three-way --verify-screen docs/research/benchatlas-v9/screen.jsonl \
  --output target/kmeans-query-paired.jsonl
python -B benchmarks/benchatlas_iteration.py "$ATLAS" --baseline "$OLD" \
  --candidate "$NEW" --output target/iteration-budget-paired.jsonl
```

To inspect isolated copy, scan and search times, run the profile with
each wheel on `PYTHONPATH`. The stages reuse pages and cache lines, so
their times do not add up to public prediction time. To render Figure 1
from the archived results, use Matplotlib 3.11.2:

```sh
PYTHONPATH="$OLD" python -B benchmarks/benchatlas_kmeans_queries.py "$ATLAS" \
  --output target/kmeans-query-stages-released.jsonl
PYTHONPATH="$NEW" python -B benchmarks/benchatlas_kmeans_queries.py "$ATLAS" \
  --output target/kmeans-query-stages-candidate.jsonl
MPLBACKEND=Agg python -B benchmarks/benchatlas_iteration_figure.py \
  docs/research/iteration-budget-paired.jsonl docs/research/kmeans-query-paired.jsonl \
  --svg target/iteration-budget.svg --pdf target/iteration-budget.pdf
```
