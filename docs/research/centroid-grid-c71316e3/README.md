# Can six word counts replace a scan of 2,048 columns?

**Yes, for these batches of counts.** On the same 512 queries, median
`NearestCentroid` prediction time fell from **8.111 to 0.193 ms** on
Linux and **9.828 to 0.408 ms** on a virtual Apple M1. The new path won
19 of 20 rounds against the original Rust scan. Against scikit-learn it
won all ten Linux rounds but only **five** on the M1.

Change one count from 2 to 1/3 in every nonempty query. No label
changes, but the shortcut can no longer guarantee exact sums. Rust
falls back to the scan and scikit-learn wins all 20 wide rounds.

[Linux trials](x86_64/centroid-grid.json) · [macOS trials](arm64/centroid-grid.json) ·
[Supplementary run](m5/centroid-grid.json) · [Plan](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162#issuecomment-7799207856) ·
[Hosted jobs](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/50007284965)

## Replay the measurements

Run the [Rust replay](../../../tools/src/profile_summary/centroid/grid.rs)
from the repository root. Both commands work offline:

```sh
cargo xtask centroid-summary --grid
cargo xtask centroid-summary --grid --details
```

Start with **batch**. In each row the denominator is the new Rust build
(`grid`). Values above 1 favor that build. On Linux the direct scan took
42.158 times as long, while scikit-learn took 3.585 times as long.
Now read **off_grid**. With the same labels but a fractional count,
scikit-learn took only 0.083 times as long. **Single** uses just the
first query. Neither control enters the hosted decision.

Both views verify the ten published files, all six input cases and all
6,000 timed calls. `--details` also shows the narrower input, same-build
repeat slots, CPU and memory. Look for the extra 44.123 µs to fit on
Linux. The **Grid wins incl. fit** column asks whether the first batch
already repays that cost. **First cheaper scikit-learn batch** asks a
different question: when does the reference catch up?

For a fresh run, append a JSON filename or a directory containing
`centroid-grid.json` and `builds.jsonl`. A directory also checks the
wheel log against the reported extensions. Each input gets its own
summary. Only the two pinned hosted archives decide the result. The
[original checker](../../../benchmarks/studies/check_centroid_grid.py)
is available for an independent comparison.

## Try the arithmetic first

For a center `c = [1.5, 2, 0]`, start with its squared distance to an
empty document: `2.25 + 4 = 6.25`. A query `[0, 3, 0]` changes only
the middle term. Subtract `2²`, then add `(2 − 3)²`: the answer is
`3.25`. The final distance is `sqrt(3.25)`.

The [original prediction](../centroid.md) visits 8,388,608 coordinates
(`512 × 8 × 2,048`). The [new path](../../../src/neighbors/centroid.rs)
checks all 2,880 stored query values and 16,384 center coordinates,
computes eight norms once per batch, then makes `2,880 × 8 = 23,040`
replacements. A stored zero replaces a term with itself. An absent
entry needs no replacement. The fitted model stores no extra table.

**What can go wrong?** Suppose two centers are `[2³⁶, 0]` and
`[2³⁶, 1]`, and the query is the second center. In binary64, adding 1
to `2⁷²` loses the 1. Subtracting the shared square later can make
both distances zero. Direct subtraction gives distances 1 and 0.

The shortcut checks for a power of two `S ≤ 2⁵²` such that **all**
center and query coordinates become integers after multiplication by
`S`. If `M` is the largest absolute scaled coordinate and `w` the
width, it also requires `w × (2M)² ≤ 2⁵³`. Why?

1. Even a difference between opposite signs is at most `2M` in
   magnitude. Every square and every sum of at most `w` such squares
   is then exactly representable in units of `1/S²`.
2. [CSR columns are unique within each row](../../../src/csr.rs).
   Removing a square that is still present and inserting its replacement
   keeps both intermediate sums nonnegative and within the bound.
   The scale cap keeps every nonzero square normal.
   [`centroid_replacements`](../../../proofs/Neighbors.lean) proves the
   integer update: given a budget for the untouched sum and all possible
   replacements, each subtraction is safe and the final sum equals
   direct addition. The proof assumes the scaled squares are exact.
3. Compare **rounded square roots**. The exactly representable integers
   `8,866,461,766,385,664` and `8,866,461,766,385,665` have the same
   binary64 square root. Comparing squares instead would change the
   [tie winner](../../../tests/neighbors.rs) from class 7 to 99.

The implementation checks the scale without rounding the data onto a
grid. It tries the shortcut for at least 32 rows and 32 columns when
`floor(stored / rows) ≤ floor(width / 8)`. A single unsuitable value
in either input sends the entire batch to the direct scan. The nearest
binary64 value to 1/3 needs denominator `2⁵⁴`; the count fixture needs
at most 512. Small batches also use the original scan.

## Does the two-batch crossover survive?

No. The [earlier M5 Pro study](../centroid.md) projected a cheaper
scikit-learn total by the second wide batch in every round. Here are
the first whole batch counts for which `fit + batches × predict` is
strictly cheaper with scikit-learn, using the two worker medians in
each round. A dash means it never catches up at those rates. These
are projections; we did not time 217 consecutive batches.

| Host, 2,048 columns | Direct scan | New build, counts | New build, 1/3 |
|---|---|---|---|
| Linux EPYC | 5 every round | — every round | 5 every round |
| Virtual M1 | 4, 3, 5, 6, 6, 4, 6, 4, 6, 5 | —, 16, 5, —, 217, 5, —, 24, —, — | 6, 5, 3, 7, 5, 3, 6, 5, 4, 5 |
| Shared M5 Pro | 2, 2, 2, 2, 2, 3, 2, 2, 2, 3 | —, —, —, —, 19, —, —, —, —, — | 2 every round |

All three engines saw the same 4,096 six-term training documents, eight
balanced classes and 512 queries. Only the first eight columns can
favor one class. The modified column belongs to the context shared
by every class. The [offline checker](../../../benchmarks/studies/check_centroid_grid.py)
rebuilds the typed CSR buffers and integer class totals, checks context
equality and compares the eight topic coordinates in units of 1/512.
All centers and predictions agreed, including the 32 empty documents
that tie across all eight classes and must return 7. This tests
arithmetic and cost on a constructed input, not language accuracy.

## Timing and controls

A is the [direct Rust binding](https://github.com/dmoliveira/scikit-learn-in-rust/tree/8b1845d5d7c8888a80cfe6926ce8ad9001879102),
B the [guarded binding](https://github.com/dmoliveira/scikit-learn-in-rust/tree/8796afd1d62d045a202b5e1761853ccebaa04e09).
All inputs are CSR. Times are median wall milliseconds. Each ratio
is a median of **within-round** ratios, with a 95% paired interval.
Above one favors B. Wins count rounds where B was strictly faster.

| Host | Columns | Operation | A | B | scikit-learn | A / B [95%] | Wins | scikit-learn / B [95%] | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| EPYC | 128 | Fit | 0.316 | 0.303 | 7.521 | 1.030 [0.999, 1.074] | 6 | 24.829 [23.663, 25.294] | 10 |
| EPYC | 128 | Counts | 0.724 | 0.108 | 0.655 | 6.699 [6.663, 6.810] | 10 | 6.021 [5.959, 6.075] | 10 |
| EPYC | 128 | 1/3 | 0.724 | 0.721 | 0.648 | 0.996 [0.991, 1.005] | 3 | 0.897 [0.875, 0.900] | 0 |
| EPYC | 128 | One query | 0.011 | 0.011 | 0.587 | 1.008 [0.964, 1.048] | 5 | 53.533 [53.178, 54.167] | 10 |
| EPYC | 2,048 | Fit | 0.367 | 0.405 | 35.854 | 0.893 [0.868, 0.939] | 2 | 88.698 [88.042, 89.911] | 10 |
| EPYC | 2,048 | Counts | 8.111 | 0.193 | 0.689 | 42.158 [41.885, 43.503] | 10 | 3.585 [3.552, 3.611] | 10 |
| EPYC | 2,048 | 1/3 | 8.111 | 8.105 | 0.676 | 1.001 [0.999, 1.005] | 6 | 0.083 [0.082, 0.084] | 0 |
| EPYC | 2,048 | One query | 0.032 | 0.032 | 0.611 | 1.029 [1.013, 1.399] | 8 | 19.428 [18.692, 20.394] | 10 |
| M1 | 128 | Fit | 0.245 | 0.512 | 6.796 | 0.649 [0.344, 1.049] | 3 | 13.091 [10.597, 22.391] | 10 |
| M1 | 128 | Counts | 0.805 | 0.197 | 0.409 | 3.665 [2.452, 7.229] | 8 | 1.640 [1.423, 3.618] | 9 |
| M1 | 128 | 1/3 | 0.739 | 0.745 | 0.504 | 1.050 [0.871, 1.456] | 6 | 0.398 [0.299, 0.870] | 3 |
| M1 | 128 | One query | 0.008 | 0.007 | 0.343 | 0.977 [0.931, 1.083] | 4 | 41.404 [34.735, 51.156] | 10 |
| M1 | 2,048 | Fit | 0.328 | 0.331 | 44.016 | 0.995 [0.872, 2.127] | 5 | 132.997 [120.027, 158.084] | 10 |
| M1 | 2,048 | Counts | 9.828 | 0.408 | 0.297 | 23.422 [11.531, 49.060] | 9 | 0.825 [0.353, 1.215] | 5 |
| M1 | 2,048 | 1/3 | 11.138 | 10.513 | 0.389 | 0.997 [0.856, 1.284] | 5 | 0.040 [0.032, 0.086] | 0 |
| M1 | 2,048 | One query | 0.035 | 0.025 | 0.333 | 1.047 [0.999, 1.526] | 7 | 12.410 [10.731, 16.814] | 10 |

**Decision: keep the guarded path.** Only the 2,048-column count batch
had a speed criterion. Both hosted A/B lower bounds exceed one. The
first batch including fit also cost less with B in 19/20 rounds.
**Fit regressed on Linux**: B cost a paired median 44.123 µs more.
Two additional workers, A′ and B′, use the same binaries as A and B.
Even those slots gave 35.968 µs more for B′ against A′. Fitting has
the same source in both builds. The timings do not establish a cause.

The [repeat slots](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162#issuecomment-7799277821)
also expose noise. The supplementary M5 Pro run had a wide A/B of
50.762 [46.681, 59.243] on counts, but 0.720 [0.599, 0.843] for fit,
0.825 [0.749, 0.886] for 1/3 and 0.789 [0.709, 0.874] for one query.
On 1/3 the same-binary ratios were 1.100 [1.057, 1.191] for A′/A and
0.870 [0.813, 0.925] for B′/B. Comparing the two repeat slots instead
gives 1.089 for 1/3, reversing the apparent loss. This last comparison
is descriptive. Neither the repeat slots nor the M5 decide the result.

### Wide count batches: CPU time and resident memory

| Host | Engine | CPU ms | RSS before MiB | Peak MiB | Growth MiB |
|---|---|---:|---:|---:|---:|
| EPYC | A | 8.130 | 147.764 | 148.467 | 0.703 |
| EPYC | B | 0.201 | 144.812 | 145.215 | 0.402 |
| EPYC | scikit-learn | 0.686 | 142.027 | 142.518 | 0.484 |
| M1 | A | 9.732 | 149.781 | 150.234 | 0.453 |
| M1 | B | 0.192 | 121.508 | 121.867 | 0.359 |
| M1 | scikit-learn | 0.294 | 312.820 | 312.992 | 0.172 |
| M5 Pro | A | 6.563 | 152.531 | 153.086 | 0.578 |
| M5 Pro | B | 0.130 | 153.305 | 153.750 | 0.461 |
| M5 Pro | scikit-learn | 0.411 | 344.391 | 344.570 | 0.172 |

These are separate medians. Each process measures growth during the
first call after preparing inputs and fitting. Sampling every 0.5 ms
can miss short peaks. The baseline includes resident allocations from
earlier stages. Process CPU can exceed wall time across threads.
On M1, 23 of B's 50 wide count predictions took more than twice
their process CPU time. One took 10.062 ms wall and 0.171 ms CPU.
All trials are included.

## Repeat the comparison

The [workflow](../../../.github/workflows/centroid-grid.yml) builds
isolated release wheels, checks the source differences and runs the
[measurement checkout](https://github.com/dmoliveira/scikit-learn-in-rust/tree/c71316e369020dc22d575d6cf1628f4a1c7d8593).
For a fresh run, use a checkout with history, Rust 1.100.1 and `uv`.
The first two commands create sibling worktrees. Each gets its own
Python environment and Cargo build directories:

```sh
(
  set -eu
  git worktree add --detach ../grid-before 8b1845d5d7c8888a80cfe6926ce8ad9001879102
  git worktree add --detach ../grid-study c71316e369020dc22d575d6cf1628f4a1c7d8593
  for tree in ../grid-before ../grid-study; do
    (
      cd "$tree"
      uv venv --python 3.12 .venv
      py="$PWD/.venv/bin/python"
      uv pip install --python "$py" -r benchmarks/requirements.txt psutil==7.2.2 maturin==1.16.0
      export CARGO_TARGET_DIR="$PWD/target" CARGO_BUILD_BUILD_DIR="$PWD/target/build"
      .venv/bin/maturin build --locked --release -i "$py" --out target/wheels
      uv pip install --python "$py" --no-deps target/wheels/*.whl
    )
  done
  (
    cd ../grid-study
    .venv/bin/python benchmarks/studies/centroid_grid.py \
      --before-python "$PWD/../grid-before/.venv/bin/python" --output target/fresh.json
  )
  cargo xtask centroid-summary --grid --details ../grid-study/target/fresh.json
)
```

All three hosts used rustc 1.100.1 and the same scikit-learn 1.10.0,
NumPy 2.3.5 and SciPy 1.18.1 pins with one thread per engine. Seed 42
shuffles five rotations and their reverses. Every engine occupies each
launch position twice. Each of 300 fresh processes measures fit, counts,
1/3 and the first query alone, in that order, five times after a warm-up.
The runner checks every call outside timing. Each report retains 2,000
wall times and 2,000 CPU times. The 95% intervals interpolate the
2.5th and 97.5th percentiles of the median ratios over all 3,125 ordered
resamples of the five forward/reverse pairs. They quantify within-run
variation only.

* [EPYC 7763](x86_64/toolchain.txt), Python 3.12.16: [two OpenBLAS libraries](x86_64/libraries.json),
  load 3.71 → 1.10, no temperature sensors exposed.
* [Virtual M1](arm64/toolchain.txt), Python 3.12.10:
  [only OpenMP reported](arm64/libraries.json), load 29.90 → 12.35.
* M5 Pro, Python 3.12.16: OpenMP reported, load 25.77 → 20.51.
  Neither Mac recorded a thermal warning. This is not a CPU temperature.

The checker pins the raw reports and [Linux](x86_64/builds.jsonl),
[macOS](arm64/builds.jsonl) and [local](m5/builds.jsonl) wheel and
extension digests. It checks compiler and library logs for the two
hosted jobs. A fresh report gets its own summary.

| Original artifact | ID | ZIP SHA-256 |
|---|---:|---|
| Linux x86-64 | 17094107833 | `84df530c0256821a31ff24c1e4f20f11814b454a03e91651f3729503e06e5165` |
| macOS arm64 | 17094812967 | `ebb6fe4a98b1f8813ba0fa5693868abab8f30f69ebe1966f8169766d802b8677` |
