# Which pixels can K-means skip?

[Compare five cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=products#results)
· [Six paired rounds](lloyd-products.jsonl)
· [Resident queries](lloyd-products-resident.jsonl)
· [Earlier distance bounds](lloyd-bounds.md)

On 60,000 MNIST images, the new Rust wheel took **751 ms of CPU**
to fit ten centers, down from **1,548 ms** in the v8 wheel. All six
pairs favored the new fit. Scikit-learn took **735 ms** and won three
pairs. Predicting 10,000 labels still cost Rust about four times as
much as scikit-learn. All three returned exactly the same labels.

## Where the time went

The [v8 probe](lloyd-products-probes.jsonl) spent 39 ms on the stopping
threshold, 46 ms on the first assignments, 194 ms updating centers and
763 ms assigning the rows again. Even with movement bounds, it attempted
1,161,016 winner-distance refreshes and 534,711 full scans. On this
input a different calculation can often settle the whole step.

For an image `x` and a center `c`, compare `c·c − 2 x·c`. The omitted
`x·x` is the same for every center. On macOS, Rust computes the dot
products for blocks of 2,048 images with Accelerate, joining short
tails. It checks the gap between the best two scores against a
[rounding allowance](../../src/cluster/centroid/products.rs) based on
width and squared row norms. One uncertain winner, unsafe scale or
empty cluster discards the entire proposed step. The ordinary Lloyd
loop resumes at the last accepted centers. Accepted steps sum each
center’s rows in input order. The final assignment uses ordered
distances to compute inertia.

This path requires at least 1,024 unweighted rows, 256 features,
8–64 centers and contiguous dense input. The pixel case qualifies.
Digits and PCA32 exercise the ordinary path.

The [Python training copy](../../src/cluster/centroid/dense.rs)
also checks every training row **and every supplied starting center**.
Of 784 pixels, 67 were always positive zero. Omitting 64 kept the
working width a multiple of 16. The variance threshold still uses
784 features. Rust restores the full center width before returning,
so a query can light up a previously blank pixel. The native snapshot
owns its data before releasing the Python lock.

## Matched comparisons

Triples are **Rust v8 / new Rust / scikit-learn 1.10.0**. Times in ms
are medians of six round medians, each from three timed public calls.
Every pair of rounds reverses engine order. All 25,391 query labels
agreed across engines. The adjusted Rand index (ARI) is higher for
better agreement with the dataset labels.

| Case · train / query | ARI ↑ | Fit CPU ↓ | Query CPU ↓ | Fit elapsed ↓ | Query elapsed ↓ |
|---|---:|---:|---:|---:|---:|
| Digits 42 · 1,797 / 1,797 | 0.515027 | 9.349 / 9.277 / 6.261 | 0.363 / 0.326 / 0.305 | 11.133 / 11.156 / 6.441 | 0.375 / 0.322 / 0.304 |
| Digits 43 · 1,797 / 1,797 | 0.472154 | 6.276 / 6.356 / 5.175 | 0.358 / 0.348 / 0.398 | 7.346 / 8.684 / 6.243 | 0.409 / 0.359 / 0.389 |
| Digits 44 · 1,797 / 1,797 | 0.533373 | 8.152 / 8.166 / 5.448 | 0.345 / 0.341 / 0.282 | 8.747 / 8.930 / 5.483 | 0.334 / 0.331 / 0.288 |
| Pixels · 60,000 / 10,000 | 0.403808 | 1,548.229 / 750.830 / 734.895 | 12.852 / 13.852 / 3.433 | 1,557.480 / 764.806 / 742.119 | 13.255 / 13.902 / 3.502 |
| PCA32 · 60,000 / 10,000 | 0.399322 | 94.606 / 97.716 / 76.805 | 0.521 / 0.516 / 0.412 | 95.220 / 98.107 / 77.362 | 0.507 / 0.500 / 0.421 |

The pixel fit saved **52.18% CPU** and **51.99% elapsed** against v8
at the median of `1 − new / old` within each pair. Fit CPU ranged
from 1,438–2,213 / 632–854 / 664–760 ms across rounds. Against
scikit-learn the median pair used 1.20% more CPU and 1.99% more
elapsed time. The narrower controls split 13/24 CPU fits against v8;
PCA32 used 1.10% more CPU at the median pair. We draw no speed
conclusion for narrow inputs.

### Does prediction take longer?

On pixels, Rust lost five of six fresh-worker response pairs against
v8 (4.30% more CPU, 4.46% more elapsed). To check whether that persisted,
we kept a fitted model for each engine alive and alternated workers
over 12 rounds, reversing each pair and rotating the first engine.
After three warm-ups each round timed 11 full batches per engine.
The [396 calls](lloyd-products-resident.jsonl) reproduced all label
hashes. Rust split both clocks 6–6 with v8: the paired median saved
0.01% CPU and cost 0.15% elapsed. Scikit-learn won all 12 pairs on
both clocks, at 3.85 ms median CPU against 13.94 ms. The fit change
does not address [prediction memory](https://github.com/dmoliveira/scikit-learn-in-rust/issues/688).

### Memory

MiB, median across workers. Each increase subtracts that phase’s own
starting RSS from its sampled peak during warm-up. Retained allocations
can raise the query baseline. The explorer and exported CSV instead
show the **largest** worker peak across rounds.

| Case | Worker peak ↓ | Fit increase ↓ | Query increase ↓ |
|---|---:|---:|---:|
| Digits 42 | 66.30 / 66.36 / 129.80 | 1.76 / 1.86 / 1.05 | 0.19 / 0.14 / 0.03 |
| Digits 43 | 66.45 / 66.52 / 129.92 | 1.66 / 1.83 / 1.31 | 0.19 / 0.14 / 0.03 |
| Digits 44 | 66.36 / 66.63 / 130.15 | 1.73 / 1.84 / 1.30 | 0.19 / 0.15 / 0.03 |
| Pixels | 902.80 / 876.48 / 911.45 | 361.74 / 335.32 / 364.09 | 60.02 / 60.09 / 0.03 |
| PCA32 | 98.86 / 98.84 / 160.44 | 16.92 / 17.01 / 15.12 | 2.70 / 2.70 / 0.03 |

The fit increase fell by 25.31–27.27 MiB in all six pixel pairs.
The whole worker peaked lower in five. In the first pair v8 peaked
at 873.02 MiB during prediction against 876.08 MiB. Maximum peaks
were 903.80 / 877.02 / 911.95 MiB. On the four narrow controls
the median fit increase rose by 0.09–0.16 MiB and whole-worker peak
comparisons were mixed. Sampling can miss brief peaks.

## Why two earlier builds were rejected

- The [first build](lloyd-products-initial.jsonl) saved 48.58% fit CPU
  on pixels but raised median peak RSS from 901.99 to 905.21 MiB.
  It lost all six memory pairs.
- The [second build](lloyd-products-explicit.jsonl) could skip blank
  columns only when it chose its own starting centers. The benchmark
  supplies identical initial rows to every engine. Peak RSS again
  rose in all six pairs, from 902.23 to 905.84 MiB at the median.
  The final version checks the initial rows too.
- The [18 native probes](lloyd-products-probes.jsonl) cover narrower
  movement bounds, deferred distances, lane and row grouping, sparse
  dot products and dense products. Each `start` pair is threshold and
  first scan in CPU ns. Step fields are iteration, update ns, search ns,
  scan/refresh/early-test counters (instrumented run), label checksum,
  inertia and squared shift. Deferred runs can have provisional inertia.
  `totals` are CPU ms. Each is a single observation.
- The [native pairs](lloyd-products-native.jsonl) record executable
  hashes and four rounds per completed study. `fused` lost at all
  three block sizes with strided sums. `slices` used flat row slices;
  2,048 rows saved 49.53% CPU against v8. Triples give threshold, first
  scan or product loop, and total CPU ms. `padding` stopped before
  timing because the center layout was unsuitable. `trim` checked the
  layout and measured copying, products and total CPU ms. Its 720-column,
  2,048-row variant saved 18.47% against the full-width product pilot.

## Verify and reproduce

The 30-step native differential check matched 1,800,000 assignments
and 235,200 expanded center coordinates. Both Rust wheels ended at
inertia `2361337.8880309844`, with the same center hash and iteration
count. At one and four threads each, another 411 controls reproduced
22,490 query assignments per setting, including ties, weights,
noncontiguous arrays and extreme scales.

Use the [v8 build instructions](benchatlas-v8/README.md#measure-the-wheels)
on macOS with an Apple M5 Pro. Use the v8 recorder at `533116f0`, the
[v8 wheel](https://github.com/dmoliveira/scikit-learn-in-rust/commit/164035a9ec2fdfcbc6fab03e30f535e1496f9d63)
as `OLD` and [the candidate](https://github.com/dmoliveira/scikit-learn-in-rust/commit/04b2f95edb8cdadd98d32b6c10a6f0bb4a27c6e3)
as `NEW`. Set the same one-thread limits and checked-hash bytecode.
Digits uses the full set; MNIST uses the official split and training-only
PCA. Labels enter scoring only. The worker chooses ten starts without
replacement from the training rows with the recorded seed.

```sh
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets digits mnist --tol 1e-4 --rounds 6 --repeats 3 --three-way \
  --check-bytecode --baseline "$OLD" \
  --old-revision 164035a9ec2fdfcbc6fab03e30f535e1496f9d63 \
  --new-revision 04b2f95edb8cdadd98d32b6c10a6f0bb4a27c6e3 \
  --verify-screen docs/research/benchatlas-v8/screen.jsonl \
  --output target/lloyd-products.jsonl
```

From a checkout containing the published files, export the 15 rows
without datasets or third-party Python packages:

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/lloyd-products.jsonl \
  --csv target/lloyd-products.csv
```
