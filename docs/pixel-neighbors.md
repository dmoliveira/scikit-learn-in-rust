# Can an integer tie change the nearest neighbor?

Ask for five neighbors of an all-black image. The first twelve training
images start with `129, 1, 1`; image 12 starts with `1, 1, 129`. All
remaining pixels are zero. Who wins after dividing the pixels by 255?

In integer units, all thirteen squared distances are **16,643**. Taking
the five lowest row IDs would discard image 12. But the order of addition
matters after normalization:

```python
from math import sqrt

for pixels in [(129, 1, 1), (1, 1, 129)]:
    s = 0.0
    for p in pixels:
        s += (p / 255.0) ** 2
    print(sqrt(s).hex())
# 0x1.0306ff0716b78p-1
# 0x1.0306ff0716b77p-1
```

Image **12 wins by one floating-point step**. The ordered result must be
`12, 0, 1, 2, 3`. The [regression test](../tests/byte_neighbors.rs)
puts the winner just beyond the first partition of `2 × (5 + 1)` rows.

## Why keep a sixth neighbor?

The [scan](../src/neighbors/search/bytes.rs) checks that every value on
both sides equals `f64::from(byte) / 255.` for its recovered byte. If a
single entry fails, use the original floating-point search. For exact
grid inputs, use integer dot products to find `k + 1` rows, ordered by
squared distance and then training ID.

* If positions `k` and `k + 1` have different integer distances, all
  members of the first `k` are known. Recompute their distances in the
  original feature order and sort again. Ties **within** the first `k`
  can still change their order.
* If the boundary is tied, scan again and evaluate **every** row at or
  inside it with the original floating-point calculation. Keep only a
  bounded top-k buffer. This extra pass can be expensive on repeated data.
* A boundary at zero needs no second pass: every coordinate matches.
  When searching the training rows themselves, exclude only the query's ID.

This path requires a contiguous training matrix with 1,024–131,072 rows,
64–1,024 columns, at most 48 MiB of packed pixels, at least 32 queries
and `k ≤ 16`. Squared norms add at most 512 KiB. The buffers are shared
for one prediction call and are absent from the fitted state. The
[raw-byte path](byte-neighbors.md) takes priority for eligible integers.

### Could distinct squared distances cross?

With round-to-nearest binary64, let `u = 2⁻⁵³`. Each stored pixel differs
from its exact value by at most `u` in normalized units. A nonzero exact
gap is at least `1/255`, so rounding the two inputs changes that gap by
at most `510u` **relative**. Allow another rounding for subtraction,
two copies of the gap error when squaring, one rounding for the product
and at most 1,024 additions of nonnegative terms. Identical bytes have
an exactly zero gap. No nonzero term approaches overflow or underflow.

Even allowing the final rounded square root, the squared returned norm
in pixel units differs from the integer sum by less than
`4096u × 1024 × 255² < 0.001`. For example, the upper factor is bounded
by `(1 + 510u)² (1 + u)^(2 + 1 + 1024 + 2) < 1 + 4096u`, with the
analogous lower bound. This is far below half a squared pixel unit.
[Lean](../proofs/Neighbors.lean) checks `separated_pixel_shells` given
the half-unit bounds. The numerical argument supplies the hypotheses;
the theorem does not model the processor. The Rust tests also repeat
every distinct byte gap for 1,024 columns and challenge the ordering with
a one-unit difference near the largest sum.

## Did the extra neighbor pay for itself?

The [first attempt](profiles/pixels/m5/pixel-pass1-probe.json) recomputed
the floating-point distance of every row that could still make the cut.
On 32 MNIST queries against 1,437 rows it **lost**, 14.49 ms versus
8.09 ms for the original scan. The [second attempt](profiles/pixels/m5/pixel-pass2-probe.json)
deferred those calculations: 2.30 ms versus 6.88 ms. These exploratory
runs used one worker per build and case, three calls per worker. Load
varied considerably. For instance, on all 60,000 training rows the first
attempt appeared to win by 12× at 256 queries; the baseline alone varied
from 3.05 to 5.86 seconds. Use the balanced comparisons below instead.

### Apple M5 Pro

On one thread, use 1,437 training rows for all three datasets. Each entry
shows **original Rust time / revised Rust time** and a 95% block-bootstrap
interval. Above one favors the revision. The original here already has
the raw-byte optimization, so digits is a control. A single query also
bypasses the new path.

| Queries | [Digits](profiles/pixels/m5/digits-matched-1.json) | [MNIST](profiles/pixels/m5/mnist-matched-1.json) | [Fashion-MNIST](profiles/pixels/m5/fashion-mnist-matched-1.json) |
|---:|---:|---:|---:|
| 1 | 1.03 [1.01, 1.05] | 1.04 [0.98, 1.19] | 1.04 [0.93, 1.07] |
| 32 | 1.04 [0.99, 1.08] | 3.05 [2.91, 3.24] | 3.23 [3.08, 3.26] |
| 360 | 1.02 [0.98, 1.03] | 5.26 [5.10, 5.38] | 5.47 [5.30, 5.61] |
| 4,096 | 1.01 [1.01, 1.02] | 5.59 [5.41, 5.65] | 5.70 [5.58, 5.80] |

At 360 queries the median times fell from 86.70 to 16.36 ms for MNIST
and 54.69 to 9.38 ms for Fashion-MNIST. Each build got 306 and 282
labels right respectively, versus 351 on digits. Dividing the digits
values by 16 bypassed both byte paths: the 360-query ratio was 1.001.

Now use all **60,000** training rows. Did the cost of packing 47,040,000
pixels on each call wipe out the gain?

| Data | Threads | 32 queries | 256 queries | Median ms at 256, original → revised |
|---|---:|---:|---:|---:|
| [MNIST](profiles/pixels/m5/mnist-full-1.json) | 1 | 3.65 [3.48, 3.72] | 5.80 [5.36, 6.57] | 1,329.89 → 253.57 |
| [Fashion-MNIST](profiles/pixels/m5/fashion-mnist-full-1.json) | 1 | 3.02 [3.00, 3.38] | 6.03 [5.93, 6.12] | 1,915.74 → 311.14 |
| [MNIST](profiles/pixels/m5/mnist-full-8.json) | 8 | 6.97 [6.48, 7.33] | 8.59 [6.77, 9.99] | 471.19 → 52.27 |
| [Fashion-MNIST](profiles/pixels/m5/fashion-mnist-full-8.json) | 8 | 5.56 [4.58, 6.12] | 6.53 [5.11, 6.53] | 561.74 → 101.64 |

The revision won all ten pairs in each of these eight cases. At 256
queries both builds got 251 MNIST and 228 Fashion-MNIST labels right.
All **420 fresh workers**, including the controls, passed the full-sort
check. These are matching results on short test prefixes.

**Memory:** On the 360-query MNIST prefix the median prediction peak
rose from 80.99 to 81.92 MiB, growth from 0.28 to 1.13 MiB. On all
60,000 rows with 256 queries and one thread, the new worker started at
782.44 MiB and peaked at 782.61 MiB, growth 0.16 MiB. This does **not**
mean the packed array took 0.16 MiB: live allocations can reuse resident
pages. RSS is sampled during warm-up, and each column has its own median.

The 16 December 2026 runs used macOS 26.4.1 arm64, rustc 1.100.1 release,
`315bc82` versus `251c328` (`fae97f5` for the first attempt). All seven
balanced reports name the same two executable hashes. `pmset -g therm`
reported no thermal or performance warnings before and after each run.
The machine was shared; small movements in controls are not evidence for
the new kernel.

### Does revised Rust beat scikit-learn on the full test sets?

**No for both 784-pixel datasets on this Mac.** A separate comparison
scored every test image, using a new process per engine. Here the ratio
is **scikit-learn time / revised Rust time**. The numerator has changed.
Every predicted label agreed: 351/360 correct on digits, 9,688/10,000
on MNIST and 8,554/10,000 on Fashion-MNIST at both thread counts.

| Data | Threads | Rust ms | scikit-learn ms | Python / Rust |
|---|---:|---:|---:|---:|
| [Digits](profiles/pixels/m5/reference-digits-1.json) | 1 | 2.93 | 2.98 | 1.02 |
| [MNIST](profiles/pixels/m5/reference-mnist-1.json) | 1 | 15,504 | 7,365 | 0.48 |
| [Fashion-MNIST](profiles/pixels/m5/reference-fashion-mnist-1.json) | 1 | 16,329 | 14,277 | 0.87 |
| [Digits](profiles/pixels/m5/reference-digits-8.json) | 8 | 0.63 | 5.45 | 8.62 |
| [MNIST](profiles/pixels/m5/reference-mnist-8.json) | 8 | 4,734 | 3,879 | 0.82 |
| [Fashion-MNIST](profiles/pixels/m5/reference-fashion-mnist-8.json) | 8 | 4,455 | 4,151 | 0.93 |

These are medians of three calls in **one** Rust-first comparison per
setting, not paired intervals. Python's one-thread Fashion-MNIST calls
ranged from 7.43 to 15.77 seconds. The historical eight-thread ratios
([0.222](reliability/runs/mnist-knn.json) and
[0.238](reliability/runs/fashion-mnist-knn.json)) came from a different
run. Compare old and new Rust using the paired experiments above.

The full passes also show why a low sampled RSS increase in the prefix
experiment can mislead. On one-thread MNIST the Rust process started at
726.89 MiB, peaked at 775.97 MiB and grew by 49.08 MiB. The Python
figures were 485.22, 492.17 and 6.95 MiB. Each full batch pays for
packing again; the final 16 queries fall back to the direct scan.

The reference runs used `246fd8735bb05330bda1db3125d85441a761648e`,
CPython 3.12.16, scikit-learn 1.10.0, NumPy 2.3.5 and SciPy 1.18.1
(Apple Accelerate). The runner sets the same thread limits for Rayon,
OpenMP and BLAS. Scikit-learn used its default on digits and explicit
brute force on the two official image splits. These full passes check
labels; the ordered distance checks use the shorter batches above.

### Linux x86-64 on AMD EPYC 9V45

On [one hosted runner](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49744235937)
we repeated the one-thread experiment. All 340 workers passed the full
sort. All 17 cases matched the Mac's input hashes, ordered neighbor and
vote hashes, and correct-label counts. First compare the two Rust builds
on 1,437 training rows, again **original / revised**:

| Queries | [Digits](profiles/pixels/epyc/digits-matched-1.json) | [MNIST](profiles/pixels/epyc/mnist-matched-1.json) | [Fashion-MNIST](profiles/pixels/epyc/fashion-mnist-matched-1.json) |
|---:|---:|---:|---:|
| 1 | 1.00 [1.00, 1.01] | 1.02 [1.00, 1.16] | 1.02 [0.92, 1.13] |
| 32 | 1.01 [1.01, 1.02] | 1.65 [1.63, 1.69] | 1.65 [1.64, 1.67] |
| 360 | 1.04 [1.03, 1.04] | 2.32 [2.32, 2.35] | 2.37 [2.35, 2.41] |
| 4,096 | 1.05 [1.05, 1.06] | 2.43 [2.40, 2.45] | 2.39 [2.34, 2.46] |

The largest digits control moved by 5% even though both builds use
the same raw-byte calculation. On **60,000** training rows, the change
on the normalized images was much larger:

| Data | 32 queries | 256 queries | Median ms at 256, original → revised |
|---|---:|---:|---:|
| [MNIST](profiles/pixels/epyc/mnist-full-1.json) | 1.94 [1.82, 1.96] | 3.08 [2.92, 3.11] | 1,979.58 → 626.97 |
| [Fashion-MNIST](profiles/pixels/epyc/fashion-mnist-full-1.json) | 1.94 [1.91, 1.97] | 3.18 [3.16, 3.22] | 1,954.93 → 614.44 |

The revised scan won all ten pairs for **every** normalized case at
32 or more queries on both hosts. That is the first batch size tested
with the new path enabled. We did not locate a break-even point below
32. Packing costs memory: at 256 MNIST queries the median starting RSS,
peak and growth in MiB were 726.88, 727.06 and 0.18 for the original,
versus 726.78, 771.79 and 45.02 for the revision.

For the separate **scikit-learn / revised Rust** comparison on the full
test sets, scikit-learn was faster in all three Linux runs. All 20,360
predicted labels agreed, with the same accuracies as on the Mac.

| Data | Rust ms | scikit-learn ms | Python / Rust |
|---|---:|---:|---:|
| [Digits](profiles/pixels/epyc/reference-digits-1.json) | 2.31 | 1.63 | 0.71 |
| [MNIST](profiles/pixels/epyc/reference-mnist-1.json) | 24,669 | 11,704 | 0.47 |
| [Fashion-MNIST](profiles/pixels/epyc/reference-fashion-mnist-1.json) | 24,835 | 11,473 | 0.46 |

These three-call comparisons show no crossover in favor of Rust on
either full 784-pixel workload. A faster scan does not necessarily
make the whole classifier faster than another library. The paired
intervals above describe the Rust change only.

The runner had Ubuntu 26.04, four available CPUs, 15.6 GiB RAM and
rustc 1.100.1 in release mode. It compared `315bc82` with `ba7922e`
on 16 December 2026. It used the same reference versions as the Mac,
with [one thread per library](profiles/pixels/epyc/libraries.json)
(libgomp and OpenBLAS 0.3.30 / 0.3.31.dev). Thermal data was unavailable.

## Reproduce the comparison

The [paired worker](../benchmarks/examples/digits_scan.rs) uses the
[pinned IDX files and original authors' terms](../BENCHMARKS.md#mnist-and-fashion-mnist-how-does-the-same-classifier-handle-different-images).
Use separate target directories for two checkouts, and new output paths.

```sh
# From the candidate checkout, with PANEL pointing at a checkout of
# 315bc8205a74be4bb4b18315568bff171d8931fd (IDX worker, original f64 scan).
cargo run --locked --release --manifest-path "$PANEL/Cargo.toml" \
  --target-dir target/panel-build -p sklearn-bench --example digits_scan -- \
  --save-worker target/original
cargo build --locked --release -p sklearn-bench --example digits_scan
cargo xtask dataset fetch mnist
cargo xtask dataset fetch fashion-mnist
cargo xtask benchmark digits --threads 1 --repeats 3 --output target/pixels/digits

compare() {
  name=$1
  shift
  target/release/examples/digits_scan --baseline target/original --threads 1 \
    --order-seed 729 --rounds 10 --repeats 3 --output "target/pixels/$name.json" "$@"
}
compare digits-matched-1
for data in mnist fashion-mnist; do
  compare "$data-matched-1" --images "$data"
  compare "$data-full-1" --images "$data" --full
  cargo xtask benchmark "$data-knn" --threads 1 --repeats 3 --output "target/pixels/$data"
done
```

On GitHub, choose **Reproduce the digits scan** and enable `images`.
The [workflow](../.github/workflows/digits-scan.yml) saves the run
revisions, library thread settings and reports. No dataset is uploaded.
For the eight-thread comparison, change `--threads 1` to `--threads 8`
and select fresh output names. To inspect the recorded
intervals without running the models:

```sh
for host in m5 epyc; do
  cargo xtask profile-summary docs/profiles/pixels/"$host"/*-matched-1.json \
    docs/profiles/pixels/"$host"/*-full-*.json
done
```

The matched sweep uses 1,437 training rows and 1, 32, 360 or 4,096 queries.
Digits uses its seed-42 split. The two larger datasets use the first
training rows and first 360 official test images. Batches cycle through
the same held-out rows. `--full` uses 60,000 training rows and the first
32 or 256 test rows. The **separate** reference command scores all
10,000 test images in batches of 256, including the last 16.

Measure a warm-up with RSS sampling, then three timed calls. Check every
ordered top-five ID, distance and vote against a direct full sort outside
the timer. The [paired design](byte-neighbors.md#reproduce) balances build
order in blocks of two rounds; a round contributes one ratio of worker
medians. The interval resamples the five blocks, not individual calls or
repeated images. Comparisons across datasets change the data, not just
the feature count.
