# BenchAtlas v9: did the call use less memory?

[Explore 71 cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v9#results)
· [Interactive charts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/atlas-v9.html)
· [Findings by case](https://github.com/dmoliveira/scikit-learn-in-rust/issues/724)
· [Compare memory](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v9#memory)
· [Report](report.md)
· [Raw trials](screen.jsonl)
· [Version 8](../benchatlas-v8/README.md)
· [All studies](../../../BENCHMARKS.md)

The Rust 0.14.0 candidate used less peak memory than scikit-learn on
**64 of 71 cases**. On **58** cases the Rust worker peaked lower
even though prediction added more memory than it did in scikit-learn.
That combination held in both v8 and v9.

Rust matched or beat scikit-learn’s primary score on **58 cases**.
On **31** it also trained faster, responded faster and used less peak
memory. Of those, 26 met all four conditions in v8 too. Against
historical Rust, 35 met all four conditions and 23 did so twice.
All three engines reproduced their own v8 outputs.

## How large were the differences?

On the [training chart](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/atlas-v9.html),
47 cases were faster than scikit-learn. The median elapsed time ratio
(scikit-learn ÷ Rust) was **1.28×**. The middle half ranged from
**0.81× to 4.46×**, crossing the 1× parity line. Each case has equal
weight, including each fold and seed. The boxplot describes the spread
across workloads, not uncertainty in an individual timing.

Select a point or outlier to inspect the measurements. The ranked line
shows relative cost; the bars beside it show the largest absolute gaps.
For example, [IEEE-CIS](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/atlas-v9.html?case=ieee-linear#detail)
had the largest elapsed training gap, but [HAR histogram boosting](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/atlas-v9.html?clock=cpu&case=har-hist#detail)
had the largest CPU gap. Switch to quality to see each primary score in
its own units. The case numbers match the data rows after the JSONL header
and the [issue ledger](https://github.com/dmoliveira/scikit-learn-in-rust/issues/724).

## The full comparison

The 21 December 2026 run covered 36 datasets on an Apple M5 Pro.
A case is a dataset, model and variant, fold or seed. The original 70
exclude NYC Taxi. The last column applies three filters in order:
equal or better primary score at six decimals, then both elapsed times
strictly lower, then peak RSS strictly lower, all against the same
reference on the same case.

| Reference | Cases | Quality better / tied / worse | Faster fit | Faster response | Lower peak | Joint counts |
|---|---:|---:|---:|---:|---:|---:|
| scikit-learn | 71 | 14 / 44 / 13 | 47 | 51 | 64 | 58 / 32 / 31 |
| scikit-learn | 70 | 14 / 43 / 13 | 46 | 51 | 63 | 57 / 32 / 31 |
| Old Rust | 71 | 0 / 70 / 1 | 61 | 59 | 39 | 70 / 52 / 35 |
| Old Rust | 70 | 0 / 69 / 1 | 60 | 58 | 38 | 69 / 51 / 34 |

The [13 score losses](report.md#lower-quality-than-scikit-learn)
against scikit-learn came from five logistic, five Extra Trees and
three Isolation Forest cases. The only loss against historical Rust
was Energy fold 3. RMSE rose from 1.834645 to 1.835323 after the Ridge
fix, but the largest difference from an independent solution fell from
0.01365 to `8.17e-14`.

## Where the memory went

Compare the larger of the fit and query peaks with the **increase**
above each phase’s own starting RSS. Inputs, the interpreter and the
model all count toward the worker peak. Allocations retained after
training can raise the query baseline. A phase increase measures
additional resident memory, not the number of bytes allocated.

Each row counts cases where Rust used strictly more memory than the
reference. “Both” matches the case and measure across runs. The last
column counts those repeated phase gaps where Rust still had the lower
whole-worker peak in both versions. Each peak comparison covers 71
cases. The two interleaved Electricity replays share one peak each,
so each phase comparison covers 69.

| Reference | Measure | v8 | v9 | Both | Despite lower peaks |
|---|---|---:|---:|---:|---:|
| scikit-learn | Worker peak | 6 | 7 | 6 | — |
| scikit-learn | Fit increase | 48 | 45 | 45 | 38 |
| scikit-learn | Query increase | 63 | 66 | 63 | 58 |
| Old Rust | Worker peak | 29 | 30 | 22 | — |
| Old Rust | Fit increase | 35 | 37 | 25 | 5 |
| Old Rust | Query increase | 26 | 29 | 13 | 5 |

### Four examples

Triples are **historical Rust / 0.14.0 candidate / scikit-learn 1.10.0**.
Time is process CPU for one fit or one full held-out batch. See the
[phase measurements](report.md#memory-above-the-start-of-each-phase)
for each peak and increase. The CSV also lists starting RSS.

| Case | Fit ms ↓ | Query ms ↓ | Worker peak MiB ↓ | Query increase MiB ↓ |
|---|---:|---:|---:|---:|
| MNIST pixels | 10,628.73 / 735.48 / 907.12 | 41.69 / 12.85 / 4.41 | 873.30 / 876.75 / 911.48 | 120.27 / 60.12 / 0.03 |
| Fashion-MNIST | 47,706.22 / 199.61 / 249.28 | 14.32 / 4.12 / 3.80 | 1,637.55 / 860.17 / 1,293.56 | 60.06 / 0.23 / 0.05 |
| Santander | 417.07 / 126.05 / 69.97 | 8.76 / 3.60 / 2.29 | 676.22 / 626.42 / 438.48 | 61.36 / 4.70 / 0.08 |
| NYC Taxi | 22,782.24 / 27.91 / 25,254.90 | 7.13 / 5.19 / 1.77 | 445.77 / 341.73 / 407.02 | 10.95 / 10.98 / 0.03 |

For [MNIST pixels](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v9&case=mnist-cluster-pixels#results),
training can omit blank coordinates but prediction still accepts
all 784. In a [separate six-round comparison](../lloyd-products.md)
against the **v8** wheel, the new fit saved 52.18% CPU at the median
pair and reduced additional fit RSS by 25–27 MiB in every round.
The 10,000 labels matched, at ARI 0.403808. Scikit-learn used less
prediction CPU in all six pairs. The [wide RidgeClassifier study](../ridge-query.md)
and [logistic query study](../logistic-query.md) isolate the effect
of bounding input copies for Fashion-MNIST and Santander.

Six of the seven higher worker peaks against scikit-learn came from
logistic regression. The largest was Santander: fitting added 251.95 MiB
in Rust and 9.58 MiB in scikit-learn. The [training copy study](../logistic-snapshot.md)
found that each lower-memory design slowed at least one workload.

Taxi uses a high-precision scikit-learn `sparse_cg` reference with
`tol=1e-12`. Its fit time is specific to that solver and tolerance.
On the 707,156 held-out trips both engines achieved MAE 7.808419.
Rust used 3.42 ms more CPU to return the predictions.

## Which time differences persisted?

One round gives a snapshot. Among 69 batch cases in v9, these are
the counts with lower elapsed time, lower process CPU time and both.

| Reference | Phase | Lower elapsed | Lower CPU | Both |
|---|---|---:|---:|---:|
| scikit-learn | Fit | 45 | 45 | 45 |
| scikit-learn | Response | 49 | 50 | 49 |
| Old Rust | Fit | 59 | 60 | 59 |
| Old Rust | Response | 57 | 59 | 56 |

Against scikit-learn, 18 fit gaps and 15 response gaps persisted
on **both clocks** in both versions. The largest recurring CPU gaps
in v9 were HAR histogram boosting (+899 ms per fit) and MNIST pixels
(+8.44 ms per query batch). [See each gap](report.md#which-time-gaps-persisted-on-both-clocks).

The final three columns below ask a different question: after one fit,
how often was the primary score at least as good and the projected
total time strictly lower on both clocks? Each triple counts qualifying
cases in **v8 / v9 / both**.

| Reference | Repeated fit gaps | Repeated response gaps | 1 batch | 10 batches | 100 batches |
|---|---:|---:|---:|---:|---:|
| scikit-learn | 18 | 15 | 38 / 39 / 34 | 39 / 40 / 37 | 41 / 39 / 36 |
| Old Rust | 5 | 4 | 60 / 61 / 55 | 61 / 59 / 54 | 60 / 59 / 54 |

[Try one fit and repeated predictions](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v9&case=taxi-ridge#reuse).
The estimate uses the same cost for every full batch, with no memory
requirement. It does not measure sustained throughput.

## Measurement and checks

Each case used fresh processes with the same float64 inputs and one
thread requested per engine. Shared transformations used training
rows only. After sampling RSS during a separate warm-up, each worker
ran two timed public calls per phase. We report the median, including
input copies but excluding imports, shared preprocessing and scoring.
Process CPU time brackets the elapsed interval; resolution is 1 µs.
Short memory peaks can escape sampling. Electricity has separate
elapsed totals but a single CPU interval per replay. We exclude its
two cases from phase CPU comparisons and projections.

We checked all 213 workers, 852 elapsed and 840 CPU readings, the
execution order, inputs, fitted diagnostics and zero warnings. The
Rust builds matched output hashes on 63 cases. The other eight Ridge
cases passed independent checks: maximum error `3.02e-10` against
six dense augmented solves and `5.25e-10` against two sparse normal
equation solves. All three engines agreed on all 70,603 RidgeClassifier
labels. Use the paired studies to judge speedups; a single screen
cannot separate a change in runtime from variation in host load.

## Reproduce

From the repository root, use Python’s standard library to validate the
recording against v8 and export 213 rows to a new CSV. The explorer also
offers this download. Keep the original JSONL order: trial keys record
the sequence in which the engines ran.

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/benchatlas-v9/screen.jsonl \
  --verify-replay docs/research/benchatlas-v8/screen.jsonl \
  --csv atlas-v9.csv > atlas-v9.md
cmp atlas-v9.md docs/research/benchatlas-v9/report.md
```

| File | SHA-256 |
|---|---|
| [Recording](screen.jsonl) | `7c37f7c25c96fce7853a3c61e073c51c1a88eaad6de10b6dad453c9f9cd8c68e` |
| [Report](report.md) | `d601323a439bebd77981a7b412f7cd7ed10e468539c5d84ee9b8181510d3a6dc` |
| CSV from the command above | `c431b7e59ba87e45005898c3971d6d233e86d8ea1f7dc91f4446a2e6ce8ab0d9` |

### Measure the wheels

Follow the [environment and build instructions](../benchatlas-v2/README.md#rerun-from-source)
with Python 3.12.16, rustc 1.100.1, maturin 1.16.0, NumPy 2.3.5,
SciPy 1.18.1, scikit-learn 1.10.0, pandas 2.2.3, PyArrow 23.0.1 and
psutil 7.2.2. Build default-feature release wheels in separate Cargo
targets at [`fdfa4413`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/fdfa44132d8e16ef243500d90043070a6d5f2d42)
and [`c0b779a6`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/c0b779a6cea0121199a13d6cd1c3d761cd74dbd0).
Install with `uv pip install --no-deps --target` into empty directories
`OLD` and `NEW`. Use absolute paths. Set `ATLAS` to the verified dataset
checkout. Use the [pinned recorder](https://github.com/dmoliveira/scikit-learn-in-rust/tree/e727e1b67eca9b11e5446cc908ebafa619ff432e/benchmarks).
It checks source, extension and [bytecode](../benchatlas-v5/bytecode.md)
identities outside the timed calls.

```sh
python -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
  --suite local --tol 1e-4 --three-way --baseline "$OLD" \
  --check-bytecode --check-ridge --rounds 1 --repeats 2 \
  --old-revision fdfa44132d8e16ef243500d90043070a6d5f2d42 \
  --new-revision c0b779a6cea0121199a13d6cd1c3d761cd74dbd0 \
  --verify-screen docs/research/benchatlas-v8/screen.jsonl \
  --output target/benchatlas-v9.jsonl
```
