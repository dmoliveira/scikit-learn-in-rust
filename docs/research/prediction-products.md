# Can faster K-means prediction preserve the whole-query checks?

[Protocol](model-search.md#protocol) · [M1 phase recording](prediction-products.jsonl)
· [First experiment: bounding the copy](iteration-budget.md)
· [Issue #688](https://github.com/dmoliveira/scikit-learn-in-rust/issues/688)

**Keep the revised search for eligible macOS queries.** On the M1, the
10,000-image batch took 4.43 ms instead of 11.49 ms. In the six paired
rounds the median savings were **61.49% elapsed** (45.73–61.79%) and
**61.87% CPU** (46.47–62.15%). Every round exceeded the 20% target.
The trade-off was a larger median query RSS increase: **11.55 MiB**
instead of **8.20 MiB**. Both use the same 8 MiB input buffer limit;
the limit does not include matrix-product workspace. The reference here
already includes the bounded copy from #744.

## One thread, five fixed cases

Each timing or memory cell reads **bounded copy / revised search /
scikit-learn 1.10.0**. Six fresh-process rounds reverse engine order
within each pair. We report the median of six medians of five public
calls per phase. Query time covers the full holdout, or all 1,797 rows
for each Digits seed. The shared inputs, imports and scoring are outside
the timed calls. All three engines returned identical assignments for
all 25,391 queries. Each Rust fit also matched the v9 center hash,
iteration count and inertia.

| Case · ARI | Fit elapsed ms | Fit CPU ms | Query elapsed ms | Query CPU ms |
|---|---:|---:|---:|---:|
| Digits 42 · .515027 | 5.465 / 5.483 / 3.573 | 5.588 / 5.602 / 3.576 | .1945 / .1918 / .1441 | .1955 / .1940 / .1450 |
| Digits 43 · .472154 | 3.727 / 3.723 / 2.562 | 3.814 / 3.809 / 2.564 | .1922 / .1896 / .1449 | .1940 / .1905 / .1455 |
| Digits 44 · .533373 | 4.882 / 4.888 / 3.234 | 4.997 / 4.993 / 3.236 | .1921 / .1917 / .1419 | .1925 / .1925 / .1420 |
| MNIST pixels · .403808 | 1057.81 / 1056.04 / 988.93 | 1057.18 / 1054.88 / 988.16 | 11.493 / 4.430 / 4.971 | 11.605 / 4.431 / 4.973 |
| MNIST PCA32 · .399322 | 116.31 / 116.36 / 72.21 | 116.83 / 116.86 / 72.22 | .5772 / .5772 / .3885 | .5860 / .5855 / .3890 |

Sampled warm-up RSS in MiB. Each column has its own median, so
subtracting two displayed medians need not give the median increase.
The query peak was the worker peak on these cases.

| Case | Fit increase | Query start | Query peak | Query increase |
|---|---:|---:|---:|---:|
| Digits 42 | 1.82 / 1.84 / .32 | 72.75 / 73.00 / 147.30 | 72.92 / 73.16 / 147.34 | .17 / .16 / .03 |
| Digits 43 | 1.83 / 1.84 / .33 | 72.88 / 72.81 / 147.20 | 73.05 / 72.98 / 147.23 | .17 / .16 / .03 |
| Digits 44 | 1.81 / 1.84 / .33 | 72.83 / 72.89 / 147.45 | 73.00 / 73.05 / 147.48 | .17 / .16 / .03 |
| MNIST pixels | 334.42 / 334.38 / 361.27 | 823.67 / 823.27 / 926.78 | 831.84 / 834.82 / 926.81 | 8.20 / 11.55 / .03 |
| MNIST PCA32 | 16.38 / 16.41 / 15.00 | 103.43 / 103.45 / 179.06 | 106.16 / 106.16 / 179.10 | 2.73 / 2.72 / .03 |

The other four queries take the ordinary path. Their median paired
elapsed savings ranged from −0.12% to 1.44%, and CPU savings from 0.00%
to 0.77%. No fit or response met the regression rule. On pixels, the
revised wheel beat scikit-learn on both query clocks in four of six
rounds. Scikit-learn fit faster at the median and used much less
additional prediction memory. These comparisons concern one computer.

## Why the second version worked

The [first attempt](https://github.com/dmoliveira/scikit-learn-in-rust/commit/386cd9ae)
used a matrix product to find the nearest center, then recomputed each
winning squared distance in feature order to check the total inertia.
On the [M1 pilot](prediction-products-m1-pilot.jsonl) this was slower in
all six pixel rounds (6.90% elapsed, 5.99% CPU at the paired median).
The [interrupted M5 Pro run](prediction-products-interrupted.jsonl)
completed only the three Digits cases with two timed calls per phase
before its time limit. On seed 43, both fit and prediction met the
regression rule, even though the product path does not run on Digits.
We retained both recordings separately and rejected the first version.

The [second version](../../src/cluster/centroid/products.rs) uses
`‖c‖² − 2 xᵀc` because `‖x‖²` cancels between centers. It checks every
row norm and computes a conservative rounding allowance from the
feature count and the largest squared row and center norms. When the
first two scores are close, ordered differences decide the winner,
including first-center ties. A short tail can use direct assignment.
The principal change is that the [binding](../../bindings/src/centroid.rs)
can return labels without a second reduction if **every block** is safe:
`‖x − c‖² ≤ 2(‖x‖² + ‖c‖²)`. Capping the sum of the squared norms at
`1e200` leaves ample headroom for even `2^64` rows in binary64.

An extreme or nonfinite block discards the tentative labels. The full
query then runs through the original ordered reduction, preserving
validation precedence and detecting overflow across block boundaries.
The [tests](../../tests/test_cluster.py) cover a late unsafe block,
ties one representable value apart, a one-row tail, sparse and strided
inputs, pickling, and 1- and 32-row controls. The fast path needs
one Rayon thread, 8–64 centers within the packing limit and a large
row-major float64 Lloyd query (at least 16 MiB and 256 features).
Other platforms retain the bounded-copy path.

## Does faster prediction buy another completed trial?

We reran the [four-second protocol](iteration-budget.md#protocol) on
the M1 with the same two wheels as in the phase study. At 100 batches
per fit, the revised search completed **two trials instead of one in
all six rounds**, matching scikit-learn. With one batch per fit both
Rust wheels completed three trials and scikit-learn completed four.
Counts were identical across all six rounds in each cell.

The [deadline recording](prediction-budget-peer.jsonl) retains the
original runner's field names: here `released` denotes the bounded-copy
baseline (`4d7cb7a8`), and `candidate` is the revised search (`ca9f09df`).
The ordered triples use the same engine order as the phase tables.
Times are median worker totals including a call crossing the deadline.
RSS is the median process high-water mark from startup through that
last call. Only trials entirely inside the four seconds count.

| Batches per fit | Trials | Elapsed s | CPU s | Peak RSS MiB |
|---|---:|---:|---:|---:|
| 1 | 3 / 3 / 4 | 4.273 / 4.236 / 4.935 | 4.269 / 4.233 / 4.932 | 902.41 / 905.71 / 926.57 |
| 100 | 1 / 2 / 2 | 4.011 / 4.079 / 4.001 | 4.025 / 4.077 / 3.997 | 902.55 / 905.70 / 926.88 |

Assignments agreed for all shared seeds. Seeds 42–44 completed by
all three engines in the one-batch study gave ARI .403808, .387261
and .391197. Only scikit-learn reached seed 45 (.369834). This gain
depends on reuse and the deadline. The one-batch result illustrates how
fit time can still determine the count.

The [prior](prediction-stages-prior.jsonl) and
[revised](prediction-stages-revised.jsonl) seven-call profiles agreed on
every label for 1, 32 and 10,000 rows. Median public CPU was .010, .042
and 11.615 ms before and .010, .042 and 4.323 ms after. For 10,000
rows the isolated copy took 2.071 / 2.073 ms and the finite scan took
1.195 / 1.201 ms. The resident search on an already-owned native input
bypasses the new binding path (10.196 / 10.402 ms). The isolated costs
overlap and the profiles are diagnostics, separate from the paired rounds.

## Reproduce

Use the [release environment](iteration-budget.md#reproduce) with
`RIDGE` built from `4d7cb7a8` and `FAST` from `ca9f09df`. The first
pilot used the candidate wheel built at `c16985d7`; its estimator
sources match `386cd9ae`, the revision recorded by that pilot.

The M1 rejected the locally recomputed randomized PCA projection after
four cases because its input hash differed from v9. We regenerated the
two projected arrays on the M5 Pro, verified the packed case, and used
the same bytes on the M1. Training used only the 60,000 official
training images. The M1 loaded the raw images independently for the
pixel case and labels. The recorder still verifies input, truth, split
and source hashes. The `.npz` contains derived data; keep it local to
the study machines.

```sh
# On a host that reproduces the v9 projection:
python -B benchmarks/benchatlas_projection.py "$ATLAS" --save target/pca.npz
# Make that file available on the measurement host, then:
PYTHONPATH="$FAST" python -B benchmarks/benchatlas_projection.py "$ATLAS" \
  --use target/pca.npz --baseline "$RIDGE" --three-way --check-bytecode \
  --old-revision 4d7cb7a82c4330d8997de9270c2d7b8d232cb9c3 \
  --new-revision ca9f09df3a9c05c349cdb04e6ca01e020d3e9607 \
  --rounds 6 --repeats 5 --output target/prediction-products.jsonl
python -B benchmarks/benchatlas_iteration_report.py docs/research \
  docs/research/prediction-products.jsonl
python -B benchmarks/benchatlas_iteration.py "$ATLAS" --baseline "$RIDGE" \
  --candidate "$FAST" --output target/prediction-budget-peer.jsonl
PYTHONPATH="$RIDGE" python -B benchmarks/benchatlas_kmeans_queries.py "$ATLAS" \
  --output target/prediction-stages-prior.jsonl
PYTHONPATH="$FAST" python -B benchmarks/benchatlas_kmeans_queries.py "$ATLAS" \
  --output target/prediction-stages-revised.jsonl
```
