# Can we speed up k-NN without changing a single neighbor?

Start with the [published digits split](benchmarks/README.md): 1,437
training images, 360 held-out images, 64 pixels per row, `k=5`, uniform
Euclidean voting and seed 42. Compare the original eight-query `f64` panel
with a build that can pack exact byte values at prediction time. Both
builds must match a full sort of **every neighbor ID and distance in the
top five**, as well as the vote. Comparing accuracy alone could miss two
different neighbors with the same label.

**At 360 queries**, the final scan beat the original Rust panel in all
ten paired rounds on each of three hosts: **3.19×** on the M5 Pro,
**1.92×** on an EPYC 9V74 and **2.11×** on a Xeon 6973P-C. In separate
comparisons scikit-learn still predicted faster on all three. The
[same-host experiment](#did-the-instructions-or-the-host-make-the-difference)
shows why the first Linux result led to a code change.

## Which change makes the speedup disappear?

Divide all pixels by 16. Distances shrink by an exact power of two, so
the ordering, ties and votes stay the same. Now many coordinates are
fractional. The new build uses the original floating-point path. At 360
queries both variants classified **351 of 360** images correctly.

### First implementation: Apple M5 Pro

Median milliseconds per `predict` call, one thread. Ratios use **paired**
rounds; above 1 favors the new build. Brackets are 95% bootstrap intervals.

| Queries | Original | New | Original / new |
|---|---:|---:|---:|
| 1 | 0.1052 | 0.1119 | 0.98 [0.95, 1.01] |
| 32 | 0.6392 | 0.2754 | 2.20 [2.14, 2.27] |
| 360 | 7.1268 | 2.1882 | 3.19 [3.11, 3.42] |
| 4,096 | 85.7779 | 24.9966 | 3.39 [3.39, 3.47] |
| 360, divided by 16 | 7.0849 | 7.5095 | 1.00 [0.95, 1.00] |

The [paired run](profiles/digits-scan-m5.json) includes conversion, top-k
selection, voting and output allocation. At 360 raw queries, median
prediction peak RSS was **9.20 → 9.27 MiB**; growth from the phase baseline
was **0.17 → 0.20 MiB**. The 4,096-query case cycles through held-out rows
to measure throughput. It supplies no additional independent observations.

In a [separate comparison](profiles/digits-reference-m5.json) of the new
build with scikit-learn 1.10.0, all 360 labels agreed. Rust still took
**2.1753 ms** versus **1.8742 ms** in Python. A win against the old Rust
build need not be a win against another library. Both timings come from
a shared machine with variable load. Use comparisons within the same
run, not timings from different publications.

### Did it transfer to Linux?

Only at larger batch sizes. With the same integer loop on a hosted
**AMD EPYC 7763** runner, **32 queries got slower**. Keeping the row
checks and packing in the timed call matters here.

| Queries | Original ms | Byte loop ms | Original / byte loop |
|---|---:|---:|---:|
| 1 | 0.1057 | 0.1057 | 1.000 [0.999, 1.002] |
| 32 | 0.6549 | 0.7199 | 0.909 [0.904, 0.912] |
| 360 | 7.2606 | 6.1639 | 1.180 [1.178, 1.180] |
| 4,096 | 82.2126 | 67.7052 | 1.215 [1.213, 1.218] |
| 360, divided by 16 | 7.2480 | 7.2603 | 0.999 [0.997, 1.001] |

[Raw pairs](profiles/digits-scan-epyc-pilot.json) ·
[Reference run](profiles/digits-reference-epyc-pilot.json) ·
[Linux job](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49736587037)

At 360 queries prediction peak RSS was **5.45 → 5.43 MiB** and growth
**0.10 → 0.16 MiB**. The separate 360-label comparison gave **6.1515 ms**
for Rust versus **3.0033 ms** for scikit-learn, with all labels matching.
Across both hosts the input and ordered graph hashes matched in every case.
The Linux job tested merge `b81a6ad684a5bc50ea41d80c685a67df24a09e0f`
from head `bca357d` on Ubuntu 26.04 x86-64, rustc 1.100.1, with the same
Python pins and one thread each for OpenMP and OpenBLAS (NumPy 0.3.30,
SciPy 0.3.31.dev). Hosted runner thermal data was unavailable.
An [earlier attempt](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49735394277)
reused the baseline executable from a shared Cargo target and failed before
the paired run. Its reference timing is excluded.

### What changed on x86-64?

The revised scan widens groups of 16 bytes to **nonnegative** 16-bit
values, then uses SSE2 paired multiply-adds via `wide`. Each result
lane is 32 bits: even `255² + 255²` fits. The last 0–15 products use the
ordinary loop. Other architectures retain the first byte loop.

On a second Linux runner (**AMD EPYC 9V74**), the revised scan beat the
original panel even at 32 queries. The two controls bypass packing and
moved by about 1% in opposite directions.

| Queries | Original ms | Revised ms | Original / revised |
|---|---:|---:|---:|
| 1 | 0.0844 | 0.0854 | 0.988 [0.985, 0.997] |
| 32 | 0.5551 | 0.4305 | 1.292 [1.278, 1.308] |
| 360 | 6.2244 | 3.2466 | 1.921 [1.912, 1.928] |
| 4,096 | 70.4940 | 34.8112 | 2.025 [2.023, 2.033] |
| 360, divided by 16 | 6.2223 | 6.1641 | 1.009 [1.007, 1.011] |

[Raw pairs](profiles/digits-scan-9v74.json) ·
[Reference run](profiles/digits-reference-9v74.json) ·
[Linux job](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49739084667)

At 360 queries peak RSS was **5.51 → 5.45 MiB**, growth **0.10 → 0.16 MiB**.
The separate Rust / scikit-learn comparison was **3.2025 / 2.5052 ms**.
Again, all labels agreed. This run used merge
`d6bd61cafbee2b0dd94ab26001c94e3c47f6c401` from head `b72e873`, the same
Ubuntu, compiler and Python versions and thread limits, with OpenBLAS
selecting SkylakeX rather than Haswell. The CPU changed between jobs.
Comparing their absolute times cannot isolate the effect of the new loop.

### Did the instructions or the host make the difference?

Run **all three builds on the same CPU**. On one Intel Xeon 6973P-C the
first loop lost to the panel in **all ten** 32-query pairs; the revised
scan won **all ten** against each of them. This reproduces the reversal
without switching machines. At 360 queries the revised scan was 1.71×
faster than the first loop. Both check and pack the same inputs.

| Queries | Panel / first loop | First loop / revised | Panel / revised |
|---|---:|---:|---:|
| 1 | 0.976 [0.963, 0.992] | 1.033 [1.029, 1.041] | 1.007 [0.996, 1.009] |
| 32 | 0.942 [0.939, 0.954] | 1.467 [1.416, 1.492] | 1.384 [1.352, 1.392] |
| 360 | 1.271 [1.259, 1.279] | 1.706 [1.693, 1.708] | 2.107 [2.102, 2.123] |
| 4,096 | 1.262 [1.254, 1.271] | 1.744 [1.736, 1.760] | 2.223 [2.211, 2.231] |
| 360, divided by 16 | 0.994 [0.988, 1.007] | 1.002 [0.992, 1.013] | 1.002 [0.998, 1.018] |

Raw comparisons: [panel / first](profiles/digits-scan-xeon-first.json) ·
[first / revised](profiles/digits-scan-xeon-kernels.json) ·
[panel / revised](profiles/digits-scan-xeon.json) ·
[scikit-learn](profiles/digits-reference-xeon.json)

Each column is a separate paired experiment, so ratios need not multiply.
The last column's 360-query medians were **6.0880 → 2.8860 ms**, with
peak RSS **5.48 → 5.46 MiB**, growth **0.10 → 0.16 MiB**. The reference
run gave **2.8676 / 2.1874 ms** for Rust / scikit-learn. All 360 labels
matched. The one-query control bypasses both byte loops yet moved by up
to 3.3% between builds. Don't attribute such small movements to the kernel.

The [Linux job](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49740565923)
used merge `94247b59b7d94343a57726c8851197426c9e2831` from head
`6b0a164`, the same software versions and thread limits as the 9V74 run
and SkylakeX OpenBLAS. No hosted thermal data was available. Each of the
three distinct executable hashes appears in two comparisons. Across all
six archives, **600 fresh workers** agreed on the input and ordered graph
digests for every corresponding case.

## Why is the shortcut exact?

The [scan](../src/neighbors/search/bytes.rs) checks that **every** value in
both matrices round-trips through `u8`. There is no quantization. With
at most 1,024 features, each squared norm is bounded by `1024 × 255²`.
Even the sum of two norms fits below `2²⁷`. Thus

```text
sum((q − x)²) = sum(q²) + sum(x²) − 2 × sum(q × x)
```

is exact in `u32`, and the direct `f64` sum on the left is exact too.
Distinct integer squared distances here have roots separated by at least
`1 / (2 × sqrt(1024 × 255²))`, much larger than one `f64` spacing.
Taking square roots only for the final neighbors preserves ties.

The scan visits rows in increasing ID order. Once `k` earlier rows are
within the cutoff, a later row **at** the cutoff loses. This is the
hypothesis in [`cutoff_safe`](../proofs/Neighbors.lean). Reverse the visit
order and the rule can fail: at `k=1` and equal distances, visiting ID 1
first and skipping ID 0 would discard the winner. Tree search must retain
that boundary. The [Rust tests](../tests/byte_neighbors.rs) check full
sorting with repeated rows, tied shells, strided queries, self-exclusion
and single values just outside the byte domain. The proof concerns ranks;
it does not verify floating-point code.

Raw-byte packing is limited to contiguous training matrices with at least 128 rows,
64–1,024 columns and at most 8,388,608 values. It needs at least 32
queries and `k ≤ 128`. Packed rows cost at most 8 MiB, plus 512 KiB of
shared squared norms. These buffers live for one call. Single queries
and radius searches retain the existing paths. Pixels divided by 255
have a [separate filter](pixel-neighbors.md): an integer tie can hide
two different rounded distances.

## Reproduce

Use a clean checkout with `uv` and Rust. The [worker](../benchmarks/examples/digits_scan.rs)
uses the digits file in the pinned scikit-learn wheel. The following
commands save the original worker once, then use it after switching commits.
Choose new paths for each run. [Keep the build directories separate](../BENCHMARKS.md#comparing-two-native-builds)
so Cargo cannot reuse the other checkout's library. These commands assume
Cargo's default of keeping intermediate files in the selected target.

The [Linux workflow](../.github/workflows/digits-scan.yml) also saves a
worker at `5cf0d4b43aff4621a0c269190199d8bd10557bb1` for the first byte
loop. Repeat the paired command with that executable as the baseline to
isolate the kernel change, or as the runner to reproduce the initial loss.

```sh
# At 011c6ad8d01d7cb7fa30378f3afbd7a1f8d1d96b
cargo run --locked --release --target-dir target/panel-build \
  -p sklearn-bench --example digits_scan -- \
  --save-worker target/original
# At 5a83bdd48aa031630def1733ead012cc350d032f for the original M5 run
# or b72e873d15cadca3eb9b496fef7a96b47220451c for the revised scan
CARGO_TARGET_DIR=target/scan-build cargo xtask benchmark digits --output target/digits/reference
cargo run --locked --release --target-dir target/scan-build \
  -p sklearn-bench --example digits_scan -- \
  --baseline target/original --threads 1 --order-seed 729 --rounds 10 \
  --repeats 7 --output target/digits/paired.json
```

The M5 run used macOS 26.4.1, rustc 1.100.1 (release, default features),
CPython 3.12.16 and NumPy 2.3.5 with Accelerate. `pmset -g therm` reported
no thermal or performance warning at the start or end. The integer loop
does not call BLAS.

Each case has ten fresh processes **per build**. Each worker profiles
memory on a warm-up, then times seven calls and keeps the median. RSS is
sampled every 0.5 ms and at the end; short peaks may be missed. Cases are
shuffled each round. The seeded order randomizes the first build in each
pair of rounds and reverses it in the second. The JSON preserves execution
order and hashes the workers, inputs, ordered edges and labels.

For each case, take the median of ten **within-round ratios**, not the
ratio of the two medians. Resample the five two-round blocks together
to keep order balanced. Enumerating all `5⁵` resamples gives this
descriptive percentile interval. Only five blocks were observed; the
interval does not cover changes in machine, data or thread count.

Back on current `main`, summarize your file or read the six archived
comparisons directly. Both commands run in Rust without loading Python:

```sh
cargo xtask profile-summary target/digits/paired.json
cargo xtask profile-summary docs/profiles/digits-scan-m5.json \
  docs/profiles/digits-scan-epyc-pilot.json docs/profiles/digits-scan-9v74.json \
  docs/profiles/digits-scan-xeon-first.json docs/profiles/digits-scan-xeon-kernels.json \
  docs/profiles/digits-scan-xeon.json
```

Before reading the times, check for **100 workers**, **10 rounds**, seed
**729** and five cases with **identical non-timing fields**, including
the ordered graph and label hash. A changed graph invalidates the exact
comparison. If the order cannot be verified, the command omits the interval.
For a quick check, find the 32-query case in the last three files. The
paired ratios are 0.9423, 1.4668 and 1.3835, in that order.
