# When do three sparse flags cost more than a dense array?

Take 32,768 rows and 256 numeric features. Store four readings per row,
including explicit zeros and NaNs. Would you keep just the missingness
flags sparse too?

| Buffer | Dense bytes | Sparse bytes |
|---|---:|---:|
| Input, 256 features | 67,108,864 | 1,703,940 |
| Imputed values and flags, 258 columns | 67,633,152 | 1,721,356 |
| Boolean flags alone, 3 columns | 98,304 | 225,296 |

The **three flags** are almost half full. A dense Boolean occupies one
byte. In the measured CSC output, each of the 45,056 true entries occupies
one byte **plus four for its row index**. Add four 32-bit column offsets:
`45,056 × 5 + 16 = 225,296`. For the combined output, each stored value
instead costs eight bytes plus four. Its 143,360 entries and 259 offsets
still take much less space than a dense matrix. These are array buffer
sizes. They exclude Python object headers, fitted state and temporary copies.

Run **`cargo xtask impute-summary`** from the repository root to check
the [recorded trials](impute-213963e0.json) offline. The Rust command
reconstructs the input and all nine output hashes before showing timings.
It streams one dense row at a time.

## Which readings count?

Column 0 repeats `[1, NaN, 1, 4]`. Its mean is **2** and its median is
**1**. Columns 1–253 take turns storing an integer from
−2 to 2. The absent entries count as zeros, so each median is zero.
Column 254 stores one NaN per eight rows and otherwise stores zeros.
Column 255 is always missing. It loses its value column but keeps its
flag: **255 + 3 = 258**. Try [the four-column version](../fitted-state.md#what-does-a-blank-sparse-reading-mean).

The [runner](../../benchmarks/studies/impute_storage.py) constructs the
expected entries by output coordinate. It checks the learned statistics,
three original column IDs, every dense result in 256-row blocks and the
exact sparse offsets, indices and values, including stored zeros. The
absolute tolerance for dense values and statistics is `1e-12`. The two
sparse implementations produced identical output buffer hashes in each
case. This is a numeric NaN exercise; a duplicate coordinate is a sum,
not a second row.

**Why check separate hashes for dense and sparse values?** The published
dense fit updated a running mean for 24,576 observations. It filled the
8,192 gaps in column 0 with `1.9999999999999742`. The sparse fits divided
the sum once and filled them with `2`. The difference is below `1e-12`,
but rounding either value before hashing would hide which calculation ran.
The [corrected dense fit](../fitted-state.md#can-the-choice-of-storage-change-a-mean)
fills with `2`. The checker selects the original calculation for the
published `src/impute.rs` digest and expects exactly `2` from a changed
dense source. A report cannot substitute one hash for the other.

## What did the process use?

One Apple M5 Pro, Rust release extension, one thread per engine,
scikit-learn 1.10.0. Each row measures `fit_transform`, including conversion
from the indicated input and return to Python. **Flags** means standalone
`MissingIndicator`; mean and median include `add_indicator=True`.

| Operation | Python call | ms | RSS before (MiB) | Peak (MiB) | Growth (MiB) |
|---|---|---:|---:|---:|---:|
| Mean | Rust, dense | 68.829 | 192.938 | 321.961 | 129.008 |
| Mean | Rust, CSR | 1.852 | 129.266 | 136.445 | 6.969 |
| Mean | scikit-learn, CSR | 16.588 | 129.227 | 133.219 | 3.539 |
| Median | Rust, dense | 75.570 | 193.109 | 322.219 | 129.148 |
| Median | Rust, CSR | 1.921 | 128.789 | 136.859 | 7.922 |
| Median | scikit-learn, CSR | 14.925 | 128.977 | 133.477 | 4.078 |
| Flags | Rust, dense | 103.122 | 193.055 | 257.547 | 64.484 |
| Flags | Rust, CSR | 1.312 | 129.023 | 132.719 | 3.727 |
| Flags | scikit-learn, CSR | 1.189 | 129.383 | 129.961 | 0.523 |

Rust used more additional memory than scikit-learn for all three CSR
inputs. The binding owns a copy while working outside Python and converts
its output to CSC. The time comparison changed direction: the Rust CSR
call finished sooner for both imputers in all six rounds but for flags
alone in **one of six**.

| Operation | Dense Rust / CSR Rust time | CSR scikit-learn / CSR Rust time |
|---|---:|---:|
| Mean | 37.94 [35.24, 41.51] | 8.99 [8.53, 10.20] |
| Median | 40.81 [37.67, 44.28] | 7.17 [6.57, 7.92] |
| Flags | 76.14 [70.58, 84.19] | 0.88 [0.85, 0.88] |

Each round uses one of the six possible launch orders, with the reverse
immediately after each forward order. The [measurement helper](../../benchmarks/workload_curve.py)
samples resident memory during the first call at a requested 0.5 ms
interval. Very short peaks can be missed. Input preparation precedes the
baseline. The next five calls supply one worker median. Tables show
medians across rounds, calculating growth and ratios **before** taking
medians. Brackets are the 2.5th and 97.5th percentiles over all 27
resamples of three forward/reverse pairs. These describe one busy host
and one sparsity pattern. They cannot predict a crossover on a different
machine or with more columns reporting gaps.

## Check another report

Pass a report from the [original 54-worker experiment](https://github.com/dmoliveira/scikit-learn-in-rust/blob/200d05f2392bbb89ecf43cdbee38280ee4223416/docs/research/impute-storage.md#reproduce).
The command accepts multiple paths and prints a separate table for each.

```sh
cargo xtask impute-summary docs/research/impute-213963e0.json target/impute-storage.json
```

The checker pins the published file by SHA-256, compares the study
sources and reference versions, and checks the declared thread limit.
It rebuilds the CSR input and the expected dense and CSC buffers, including
stored zeros. Only after checking all six launch permutations in reversed
pairs does it recompute the 54 worker medians and 12 range endpoints.
The clocks and RSS samples are observations from the original host.
The report also records its extension digest, compiler, load and thermal
diagnostics.

## Compare native fits across builds

How much does the corrected mean cost? The
[original Rust example](https://github.com/dmoliveira/scikit-learn-in-rust/blob/7094813e7469dc7ab24855769d9453a53faf6af6/benchmarks/examples/impute_mean.rs) times **fit**
and **transform** separately. The storage study runs as dense values and
as CSR with four stored entries per row. A second input has 32,768 rows,
64 integer features and one gap in every 17 readings per feature.
Compare that input in row-major and column-major order.

**The new fit was faster in all 132 dense pairs but slower in 43 of 44
CSR pairs.** The largest gain was on the 256-column dense input. The new
fit visits packed rows once to accumulate all the columns, skipping zero
additions. The old fit updated a running mean down each column. The CSR
fit already visited only stored entries and used compensated sums. Its
paired median cost rose by **48–67 µs**. [Follow the CSR investigation](https://github.com/dmoliveira/scikit-learn-in-rust/issues/465).

The [hosted comparison](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49986895447)
used Rust 1.100.1, one thread, Ubuntu on AMD EPYC and macOS on a virtual
Apple M1. Each time is the median of seven calls in a fresh worker, then
the median across rounds. Times below are milliseconds from the 10-round
schedule. **Ratio** is the median of old / new *within* rounds. Above
one favors the new build. The last column repeats the comparison with
12 rounds and another launch order.

| Host · fit | Old → new (ms) | Ratio, seed 460 | Ratio, seed 457 |
|---|---:|---:|---:|
| Linux · study dense | 42.636 → 7.639 | 5.58 [5.48, 5.69] | 5.67 [5.58, 5.73] |
| Linux · study CSR | 0.121 → 0.189 | 0.64 [0.63, 0.68] | 0.65 [0.53, 0.66] |
| Linux · rows | 5.263 → 3.581 | 1.46 [1.44, 1.47] | 1.66 [1.64, 1.69] |
| Linux · columns | 8.051 → 4.060 | 1.94 [1.87, 2.09] | 1.96 [1.95, 2.00] |
| macOS · study dense | 38.329 → 8.660 | 4.32 [4.12, 4.62] | 4.32 [4.02, 4.69] |
| macOS · study CSR | 0.217 → 0.268 | 0.81 [0.78, 0.83] | 0.82 [0.79, 0.89] |
| macOS · rows | 8.288 → 3.536 | 2.41 [2.28, 2.55] | 2.20 [1.90, 2.35] |
| macOS · columns | 11.644 → 4.001 | 2.93 [2.88, 2.98] | 2.93 [2.87, 3.09] |

| Host · transform | Old → new (ms) | Ratio, seed 460 | Ratio, seed 457 |
|---|---:|---:|---:|
| Linux · study dense | 39.008 → 37.752 | 1.021 [1.001, 1.035] | 1.005 [1.002, 1.018] |
| Linux · study CSR | 2.223 → 2.200 | 1.002 [0.986, 1.007] | 0.988 [0.976, 1.000] |
| Linux · rows | 17.657 → 17.692 | 0.992 [0.989, 1.003] | 1.006 [0.992, 1.016] |
| Linux · columns | 24.401 → 20.788 | 1.176 [1.164, 1.192] | 1.181 [1.176, 1.202] |
| macOS · study dense | 24.140 → 22.719 | 1.079 [1.066, 1.088] | 1.069 [1.021, 1.154] |
| macOS · study CSR | 1.155 → 1.269 | 0.855 [0.821, 1.021] | 1.012 [0.998, 1.036] |
| macOS · rows | 11.529 → 10.893 | 1.048 [1.017, 1.124] | 1.025 [0.995, 1.041] |
| macOS · columns | 19.764 → 13.451 | 1.529 [1.443, 1.650] | 1.466 [1.453, 1.535] |

The brackets describe these runs. Consecutive rounds reverse the launch
order. Resample whole two-round blocks, then take the 2.5th and 97.5th
percentiles over all 3,125 or 46,656 draws. All four CSR transform ranges
include one. On macOS the apparent slowdown at seed 460 reversed at 457.
The two schedules share a machine per host.

**Memory.** On Linux at seed 460, median starting / peak / extra RSS
in MiB for dense study fit went from `67.072 / 67.143 / 0.070` to
`67.074 / 67.152 / 0.078`. CSR fit went from `5.301 / 5.480 / 0.199`
to `5.344 / 5.486 / 0.199`. Transform added 64.504 MiB dense and 2.578
MiB CSR in both builds. Each worker measures growth during a separate
first call. The 0.5 ms sampler can miss brief peaks, especially in CSR fit.

**Answers.** Across 352 workers, the largest absolute error against an
integer sum divided once fell from `2.576e-14` to zero on the dense study
and from `3.589e-17` to zero in both 64-column layouts. CSR was already
exact on this fixture. The new dense and CSR results matched byte for byte
after expanding the sparse output. The old and new *dense* output hashes
should differ. These are native values in row order, separate from the
Python buffer hashes above.

### Replay the four reports

Read the [Linux 460](../profiles/impute-mean-ubuntu-460.json),
[Linux 457](../profiles/impute-mean-ubuntu-457.json),
[macOS 460](../profiles/impute-mean-macos-460.json) and
[macOS 457](../profiles/impute-mean-macos-457.json) records offline:

```sh
cargo xtask profile-summary docs/profiles/impute-mean-*.json
```

The records include timings, RSS and the worker digests. Both hosts used
the same runner sources (`cd7f8ce0ee81…`) and logical inputs (`6bb0ea45ed81…`
for the study, `291ca6028261…` for the 64-column matrix).

### Repeat the measurements

Freeze the original worker at
[`78d4fcb2`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/78d4fcb2698a44e7e7e6fcd867592d1ff2b31e89),
then the [corrected build](https://github.com/dmoliveira/scikit-learn-in-rust/tree/7094813e7469dc7ab24855769d9453a53faf6af6),
using [separate Cargo directories](../../CONTRIBUTING.md#local-checks).
Use the same absolute path for `--save-worker` and `--baseline` across
checkouts. The [original workflow](https://github.com/dmoliveira/scikit-learn-in-rust/blob/7094813e7469dc7ab24855769d9453a53faf6af6/.github/workflows/impute-mean.yml)
also runs a second schedule with seed 457 and 12 rounds.

```sh
cargo run --release --locked -p sklearn-bench --example impute_mean -- --save-worker target/mean-before
cargo run --release --locked -p sklearn-bench --example impute_mean -- --baseline target/mean-before --threads 1 --order-seed 460 --rounds 10 --repeats 7 --output target/mean.json
cargo xtask profile-summary target/mean.json
```

Each worker checks its fitted means against integer totals, then checks
every output cell and flag outside the measured calls. Input and runner
hashes must agree across builds. Output hashes must repeat **within**
each build: the old dense fills can differ by less than `1e-12` and still
change the bytes. The native phases exclude Python and CSC conversion.
Compare them within a run, separately from the `fit_transform` table above.

## What happens when CSR stores more readings?

The [six-layout runner](../../benchmarks/examples/impute_mean.rs) starts
with the same corrected mean in both builds. It checks statistics and
projected values **across builds** as well as across storage layouts.
Try three densities, each with 32,768 rows:

| CSR input | Stored per row | Columns | Stored entries | What to look for |
|---|---:|---:|---:|---|
| `StudyCsr` | 4 | 256 | 131,072 | Three columns appear in every row. One is entirely missing. |
| `SpreadCsr` | 32 | 256 | 1,048,576 | Row `i` stores columns congruent to `i` modulo 8. |
| `FullCsr` | 64 | 64 | 2,097,152 | Store even the zeros in the row-major and column-major control input. |

The last case is a stress test. Storing a column index alongside every
value costs more than a dense array. The two new cases use NaN when
`(row + 3 × column)` is a multiple of 17. Otherwise they store an
integer between −15 and 15. In `SpreadCsr`, the seven omitted positions
in each group of eight count as zeros in the mean. Only a **stored** NaN
removes a row from the divisor.

### Can a compiler hint help without changing the mean?

**The new build won 130 of 132 paired CSR fits.** All 12 CSR fit
ranges were above one, including both schedules on both hosts for
each density. The new fit won 66/66 when the baseline ran first
and 64/66 when the new build ran first. The largest relative gain came on the sparsest input.
The largest time saving came on the fully stored input.

The CSR fitting loop is generic, so Rust can compile it in the calling
crate. Marking `Mean::observe` with `#[inline]` makes the addition and
its rounding correction available there. On both hosts the original
loop called `observe` for each stored entry. In the new executables
the loop contains the arithmetic itself. The sums still visit
the same values in the same order.

**Why keep the dense controls?** A [discarded local version](https://github.com/dmoliveira/scikit-learn-in-rust/issues/465#issuecomment-7797259384)
also marked the overflow helper `#[cold]`. It won most sparse fits but
lost all ten column-major fits (3.33 → 14.96 ms). Only `#[inline]`
went into the [hosted study](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49992827209).
The [dense row-major fit](https://github.com/dmoliveira/scikit-learn-in-rust/issues/472)
still lost 15 of 22 macOS pairs. Its paired
median cost rose by 79 and 47 µs; only the second range excludes one.
Both column-major fit ranges on that host include one.

The tables use the same reversed-pair calculation as above. Times are
worker medians across the ten rounds at seed 460. Ratios are medians
of **before / after within each round**, with both schedules shown.
Wins count strictly faster pairs across the two schedules. Compare
within each row: the harness changed and Linux ran on a different
EPYC model from the four-layout study.

| Host · fit | Before → after (ms) | Ratio, seed 460 | Ratio, seed 457 | Wins |
|---|---:|---:|---:|---:|
| Linux · study CSR | 0.291 → 0.155 | 1.874 [1.862, 1.880] | 1.871 [1.866, 1.875] | 22/22 |
| Linux · spread CSR | 2.770 → 2.113 | 1.305 [1.294, 1.309] | 1.309 [1.301, 1.312] | 22/22 |
| Linux · full CSR | 5.298 → 4.072 | 1.301 [1.297, 1.315] | 1.310 [1.301, 1.316] | 22/22 |
| Linux · study dense | 9.576 → 9.600 | 0.999 [0.994, 1.002] | 1.001 [0.998, 1.005] | 11/22 |
| Linux · rows | 3.978 → 3.981 | 1.002 [0.996, 1.006] | 1.004 [0.994, 1.007] | 14/22 |
| Linux · columns | 4.413 → 4.417 | 1.001 [0.999, 1.002] | 0.999 [0.998, 1.002] | 11/22 |
| macOS · study CSR | 0.252 → 0.140 | 1.791 [1.774, 1.800] | 1.806 [1.785, 1.835] | 22/22 |
| macOS · spread CSR | 2.112 → 1.680 | 1.227 [1.130, 1.269] | 1.254 [1.233, 1.268] | 20/22 |
| macOS · full CSR | 4.195 → 3.125 | 1.318 [1.307, 1.327] | 1.330 [1.313, 1.353] | 22/22 |
| macOS · study dense | 8.705 → 8.627 | 1.006 [0.994, 1.048] | 1.006 [0.995, 1.049] | 13/22 |
| macOS · rows | 3.621 → 3.715 | 0.979 [0.890, 1.015] | 0.987 [0.932, 0.997] | 7/22 |
| macOS · columns | 4.004 → 4.040 | 0.992 [0.947, 1.021] | 0.972 [0.950, 1.005] | 8/22 |

**Try predicting the transform result first.** Transform uses the saved
means. It never calls `observe`. No CSR transform gain repeated across
both schedules. Linux spread CSR was slower at seed 457; macOS rows
were slower at 460. Linux column-major transform won 22/22 despite
having the same source. These controls show why a timing change alone
cannot identify the responsible instruction.

| Host · transform | Before → after (ms) | Ratio, seed 460 | Ratio, seed 457 | Wins |
|---|---:|---:|---:|---:|
| Linux · study CSR | 2.406 → 2.398 | 1.002 [0.998, 1.003] | 1.005 [1.001, 1.017] | 15/22 |
| Linux · spread CSR | 16.727 → 16.696 | 1.002 [0.987, 1.014] | 0.994 [0.992, 0.999] | 9/22 |
| Linux · full CSR | 19.671 → 19.576 | 1.002 [0.998, 1.011] | 1.001 [0.999, 1.015] | 13/22 |
| Linux · study dense | 42.705 → 42.447 | 1.000 [0.995, 1.012] | 1.005 [1.001, 1.005] | 13/22 |
| Linux · rows | 19.689 → 19.656 | 1.001 [0.993, 1.007] | 1.001 [0.996, 1.003] | 12/22 |
| Linux · columns | 24.492 → 23.738 | 1.029 [1.022, 1.044] | 1.029 [1.023, 1.033] | 22/22 |
| macOS · study CSR | 1.294 → 1.277 | 1.060 [0.976, 1.106] | 0.947 [0.925, 1.013] | 11/22 |
| macOS · spread CSR | 8.791 → 8.825 | 1.002 [0.938, 1.142] | 1.004 [0.987, 1.027] | 11/22 |
| macOS · full CSR | 18.339 → 18.325 | 1.000 [1.000, 1.003] | 0.992 [0.964, 1.038] | 10/22 |
| macOS · study dense | 23.619 → 23.593 | 1.006 [0.992, 1.021] | 1.013 [0.991, 1.082] | 16/22 |
| macOS · rows | 11.065 → 11.404 | 0.966 [0.949, 0.990] | 1.012 [0.998, 1.015] | 9/22 |
| macOS · columns | 14.011 → 13.850 | 1.004 [0.995, 1.028] | 1.012 [0.999, 1.042] | 14/22 |

**Memory.** At seed 460, study CSR fit started / peaked / grew in MiB
as follows: Linux `5.348 / 5.523 / 0.199 → 5.324 / 5.484 / 0.199`;
macOS `5.406 / 5.500 / 0.094 → 5.375 / 5.484 / 0.109`. At both seeds
the median extra RSS for all three CSR fits was unchanged on Linux and
increased by at most 0.024 MiB on macOS. A sub-millisecond fit can
finish between samples. The full CSR transform added 34.137 MiB on
Linux and 66.203 MiB on macOS in both builds at seed 460.

### Replay the six layouts

All 528 workers matched the integer oracle and the expected input,
statistic and output hashes. They used the same runner (`883d06fb0eb6…`)
and one thread. The extra input hash starts `45463406ca89…` for spread
CSR. Full CSR shares `291ca6028261…` with the dense controls.
Recompute the timing and RSS tables for [Linux 460](../profiles/impute-csr-ubuntu-460.json),
[Linux 457](../profiles/impute-csr-ubuntu-457.json),
[macOS 460](../profiles/impute-csr-macos-460.json) and
[macOS 457](../profiles/impute-csr-macos-457.json):

```sh
cargo xtask profile-summary docs/profiles/impute-csr-*.json
```

To repeat the measurements, use the commands above with
[the extended baseline](https://github.com/dmoliveira/scikit-learn-in-rust/tree/b361afbcb0039a021ad460809eb727ed0132158b)
and [the measured change](https://github.com/dmoliveira/scikit-learn-in-rust/tree/23dffc72c3e319f8005d2e137e00959c7f6b58aa).
The [workflow](../../.github/workflows/impute-mean.yml) freezes both
workers with the same runner sources. The earlier four-layout worker
cannot supply the two extra cases.

### Is a small change larger than the controls?

**No row-major fit cleared the rule in four comparisons.** The direction
persisted: all four paired medians favored A, by 16–39 µs. But all four
descriptive ranges included one. B won 19/44 pairs. These measurements
cannot rule out a small cost. We kept the inline hint: the CSR fits
again won **130/132** pairs and all 12 CSR fit ranges were above one.

The original row-major fit lost both macOS schedules by median time.
Could the same binary also lose to itself? In the
[repeat workflow](../../.github/workflows/impute-controls.yml), each of two
fresh macOS runners builds A and B independently. After the two A/B runs,
replay each launch log twice. Start a new process for every slot, first
using only A, then only B. Reverse the order of these controls at seed 457.

**Decision before measuring:** for the row-major fit, take the upper
endpoint of the A/B range. It must be strictly below one **and** below
the lower endpoints of both control ranges, using the unrounded values.
Require that result on both schedules on both runners before changing
the solver. Check the [rule](https://github.com/dmoliveira/scikit-learn-in-rust/issues/472#issuecomment-7798555896)
separately from the other layouts, transform timings and memory.

#### Compare a worker with itself

Run `cargo xtask impute-repeat --check` offline. It pins all 12 raw files
and checks the four comparisons. For each row below, read the two slots
left to right. Time is the median per slot. Change and ratio are medians
**within pairs**. First / second ignores the slot names and uses launch
order. Brackets use the reversed two-round blocks described above.

| Runner · seed · slots | Fit ms | Right faster | Left / right [range] | First / second | Change ms |
|---|---:|---:|---:|---:|---:|
| [1 · 460 · A/B](../profiles/impute-control-1-ab-460.json) | 3.6440 → 3.6400 | 5/10 | 0.9954 [0.9855, 1.0196] | 0.9901 | +0.0168 |
| [1 · 460 · A/A](../profiles/impute-control-1-aa-460.json) | 3.7377 → 3.6848 | 6/10 | 1.0562 [1.0100, 1.3377] | 1.0069 | −0.2111 |
| [1 · 460 · B/B](../profiles/impute-control-1-bb-460.json) | 4.4153 → 4.0041 | 6/10 | 1.0678 [0.7893, 1.1458] | 1.0385 | −0.2586 |
| [1 · 457 · A/B](../profiles/impute-control-1-ab-457.json) | 3.5517 → 3.6220 | 5/12 | 0.9955 [0.9767, 1.0005] | 1.0027 | +0.0163 |
| [1 · 457 · A/A](../profiles/impute-control-1-aa-457.json) | 3.7400 → 3.7092 | 6/12 | 0.9986 [0.7731, 1.0525] | 0.9777 | +0.0063 |
| [1 · 457 · B/B](../profiles/impute-control-1-bb-457.json) | 3.6808 → 3.6028 | 7/12 | 1.0240 [0.9882, 1.1072] | 0.9859 | −0.0901 |
| [2 · 460 · A/B](../profiles/impute-control-2-ab-460.json) | 3.5350 → 3.6109 | 4/10 | 0.9923 [0.9613, 1.0266] | 1.0191 | +0.0275 |
| [2 · 460 · A/A](../profiles/impute-control-2-aa-460.json) | 3.6399 → 3.6262 | 6/10 | 1.0052 [0.9937, 1.0146] | 1.0025 | −0.0184 |
| [2 · 460 · B/B](../profiles/impute-control-2-bb-460.json) | 3.6274 → 3.6336 | 7/10 | 1.0126 [0.9989, 1.0246] | 0.9876 | −0.0444 |
| [2 · 457 · A/B](../profiles/impute-control-2-ab-457.json) | 3.6687 → 3.6848 | 5/12 | 0.9898 [0.9702, 1.0086] | 0.9942 | +0.0389 |
| [2 · 457 · A/A](../profiles/impute-control-2-aa-457.json) | 3.8025 → 3.9036 | 7/12 | 1.0415 [0.9925, 1.0768] | 0.9811 | −0.1499 |
| [2 · 457 · B/B](../profiles/impute-control-2-bb-457.json) | 3.9927 → 4.6258 | 4/12 | 0.8788 [0.7823, 1.0100] | 1.0030 | +0.5278 |

Two traps in the first three rows:

1. Subtract the first row's two medians and B looks **4 µs faster**.
   Subtract within rounds first and B costs **16.8 µs more**.
2. The A/A range excludes one even though the code is identical. The
   controls ran later than A/B. They show how much the slots can differ
   on this machine; they cannot correct individual A/B timings.

**Row-major fit RSS in MiB.** Starting memory includes prepared inputs.
Each worker samples growth in a separate call before the timed trials.

| Runner · seed | Start A → B | Peak A → B | Extra A → B |
|---|---:|---:|---:|
| 1 · 460 | 19.109 → 19.062 | 19.219 → 19.188 | 0.109 → 0.125 |
| 1 · 457 | 19.109 → 19.148 | 19.234 → 19.297 | 0.109 → 0.125 |
| 2 · 460 | 19.109 → 19.062 | 19.234 → 19.188 | 0.109 → 0.125 |
| 2 · 457 | 19.109 → 19.062 | 19.266 → 19.203 | 0.117 → 0.125 |

**Other layouts.** The median A/B fit ratios spanned 1.767–1.796 for
study CSR (44/44 wins), 1.243–1.284 for spread CSR (43/44) and
1.310–1.346 for full CSR (43/44). All column-major and study dense
fit ranges included one. Transform showed no consistent advantage:
study dense slowed on runner 1 at seed 457 and rows sped up on runner 2
at 460, but neither repeated. Inspect every phase and RSS row with
`cargo xtask profile-summary docs/profiles/impute-control-*.json`.

**What actually changed?** The [two allocations](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/50002281410)
reported virtual Apple M1, macOS 15.8.3 and Rust 1.100.1. They independently
built identical executable pairs (`bbacca9bae36…` and `ece39267181b…`).
Those hashes differ from the original pair, but the 1,036 instruction
words in `SimpleImputer::fit_with_options` matched the original build
of each respective revision. The row loop at byte offsets `[0x6c4, 0x7c8)`
has the same 65 instructions in all six files (SHA-256
`11bbb47728004d0e7e9c24007d5b877113fca560efeeaea65df477b25263e4bc`).
Its address moves by 64 bytes between A and B. Other instructions outside
the loop differ. This comparison alone cannot identify the cause of a
timing difference. The runners need not represent distinct physical CPUs.

All 1,584 workers matched the original inputs, means and filled values.
The 22,176 timed calls give **one** median per worker per phase. For a
fresh seed-460 schedule measured with `target/original` and `target/selected`:

```sh
cargo xtask impute-repeat target/ab-460.json target/original target/aa-460.json
cargo xtask impute-repeat target/ab-460.json target/selected target/bb-460.json
cargo xtask impute-repeat --check target/ab-460.json target/aa-460.json target/bb-460.json
cargo xtask profile-summary target/ab-460.json target/aa-460.json target/bb-460.json
```

The command checks the measured executable digest and the launch order
of the archived six layouts, including the shuffle within each round.
It requires the original runner, input, statistic and output hashes.
Each control records the SHA-256 of its exact source report. The two
slots refer to positions in the schedule; only A/B compares builds.

Run both controls on the same host as their source. A file records the
source host, not independent proof of which machine replayed it.
