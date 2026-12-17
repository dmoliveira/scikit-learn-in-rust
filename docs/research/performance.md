# Where does prediction overtake fit?

[Raw image calls](images-curve-aa2865e.jsonl) · [Kernel probes](profile-neighbors-aa2865e.txt) ·
[Linear calls](linear-curve-aa2865e.jsonl) · [Forest controls](forest-gap-aa2865e.json)

Try the [batch-size experiment](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/curves.html?model=digits).
Choose one query, then 32. Hold the batch size at 32 and change the number
of predictions after one fit from zero to one. A fit can be cheaper at
first yet lose its advantage on the very first batch. The viewer verifies
the two timing archives and computes the projected time difference from
their paired observations. A shared setting pins the revision, input digest,
model, comparison and batch count.

Reproduction at `aa2865e902922ef3594bfa13e823998745826284`, 16 Dec 2026.
These measurements come from **one shared Apple M5 Pro** running macOS
26.4.1, rustc 1.100.1 release, CPython 3.12.16, NumPy 2.3.5 (Accelerate)
and scikit-learn 1.10.0. No thermal warning was recorded at launch; load
was high and variable. Use the paired comparisons within a row. Neither
absolute times nor differences between datasets isolate a CPU effect.
The [ten-round replication on Linux and macOS](curves-d9d3ceb/README.md)
matched all 31 original inputs on a newer build. At 32 queries against
60,000 MNIST images, Rust predicted faster on the virtual M1 but slower
on the EPYC. On both machines the answer for logistic regression changed
with the batch size. [A second pair of runners](curves-e3e5f13/README.md#did-the-timing-reversals-repeat)
reproduced both reversals. The tables below retain the original M5 results.

## Exact k-NN: ask one question or a whole class?

At **one** digits query native Rust was quicker; by **32** queries it was
slower. The sweep brackets the change, without estimating an exact crossing.
Neither 784-pixel dataset crossed over. `k=5`, uniform Euclidean voting.
Rust selects its exact scan above 12 columns. Scikit-learn selected `brute`
by default in **every** case. We ran the explicit brute setting separately;
differences between those two columns illustrate timing noise.

| Data | Train | Queries | Rust ms | Brute ms | Default ms | Default/Rust [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Digits | 1437 | 1 | 0.114 | 0.281 | 0.208 | 1.828 [1.770, 2.432] |
| | 1437 | 32 | 1.134 | 0.473 | 0.444 | 0.439 [0.248, 0.543] |
| | 1437 | 360 | 10.862 | 2.651 | 2.648 | 0.270 [0.190, 0.293] |
| | 1437 | 4096 | 98.661 | 25.861 | 24.075 | 0.252 [0.236, 0.297] |
| MNIST | 1437 | 1 | 1.264 | 0.678 | 0.681 | 0.579 [0.511, 0.588] |
| | 1437 | 32 | 9.911 | 1.990 | 1.836 | 0.185 [0.120, 0.194] |
| | 1437 | 360 | 94.316 | 12.492 | 12.500 | 0.123 [0.117, 0.165] |
| | 1437 | 4096 | 902.501 | 131.815 | 49.236 | 0.055 [0.050, 0.095] |
| | 60000 | 32 | 240.263 | 35.345 | 34.725 | 0.143 [0.123, 0.145] |
| Fashion-MNIST | 1437 | 1 | 0.958 | 0.348 | 0.377 | 0.375 [0.362, 0.392] |
| | 1437 | 32 | 5.240 | 0.825 | 0.791 | 0.141 [0.136, 0.151] |
| | 1437 | 360 | 64.234 | 4.638 | 4.871 | 0.074 [0.068, 0.084] |
| | 1437 | 4096 | 748.545 | 38.968 | 44.119 | 0.058 [0.057, 0.067] |
| | 60000 | 32 | 178.912 | 28.798 | 23.367 | 0.122 [0.121, 0.158] |

Digits uses the published seed-42 split. The others use training prefixes
and the first 360 official test images scaled by 255. Batches cycle through
these held-out rows; 4,096 measures throughput, not extra independent tests.
All labels agreed. Accuracy on the 360-row batches was 97.5%, 85.0% and
78.3%. A full stable sort of SciPy distances checked ordered IDs for Rust.
For each engine we also checked uniqueness, distance order, the distance
of each returned ID and the vote. Scikit-learn reordered 15 digits rows
including two different tied sets. On two zero-distance duplicates plus
four unit-distance points it returned the same set in a different order.
The largest absolute distance error was below `1.7e-13`.

**Where to look next:** on 32 digits queries the isolated eight-lane
distance loop took 0.621 ms (scalar 1.342), selection 0.072, packing
0.0033, cloning queries 0.0010 and voting 0.00074. On full MNIST the
distance loop alone took 335 ms vs 1.02 ms for selection. The probes
check exact scalar equality but materialize distances separately; they
are not additive fractions of the fused production call. Tile sizes 32
and 256 offered no consistent gain. Optimizing voting alone cannot explain
the reversal. This study measures the cost of the Rust distance loop; it
does not identify a particular BLAS instruction as the cause.

On 60,000 Fashion-MNIST rows the fitted Rust model owned another copy:
median fit peak RSS **726 MiB**, growth **360 MiB**, versus **484 MiB**
and **2.9 MiB** in Python. Prediction peak/growth was 726/0.2 vs
485/0.2 MiB. Phase baselines include runtime, inputs and earlier live state.
Short peaks may fall between samples. Each median is computed separately.

### Does the 32-query speedup transfer to Linux?

**No, for the first byte loop.** In a separate paired experiment the
baseline divided by candidate prediction time was **2.204** on Apple M5
Pro and **0.909** on AMD EPYC 7763. At 360 queries the byte loop beat
the original Rust scan on both, yet still trailed scikit-learn.

| Batch | M5 baseline / candidate | EPYC baseline / candidate |
|---:|---:|---:|
| 1 | 0.983 | 1.000 |
| 32 | 2.204 | 0.909 |
| 360 | 3.190 | 1.180 |
| 4,096 | 3.387 | 1.215 |
| 360, pixels divided by 16 | 0.997 | 0.999 |

This is an [independent audit](../../benchmarks/digits_transfer.py) of
the [other contributor's original runs and build settings](https://github.com/dmoliveira/scikit-learn-in-rust/blob/5cf0d4b43aff4621a0c269190199d8bd10557bb1/docs/byte-neighbors.md),
including the [Ubuntu x86-64 job](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49736587037).
It measures the first shortcut at that revision, not later x86-specific
changes. SciPy distances, stable full sorting and an explicit smallest-label
tie break independently reproduced the input and ordered graph/vote SHA-256
for **all 200 process runs**. Each measured seven calls after warm-up.
The separate one-thread reference runs agreed on every label (351/360
correct). Rust vs scikit-learn took 2.175 vs 1.874 ms on M5 and 6.151 vs
3.003 ms on EPYC. Do not combine their absolute times with the earlier curve.

Dividing pixels by 16 preserves ties but disables exact byte packing. Divide
each 360-query paired speedup by that round's fractional control. Median
relative speedup [95%] was **3.247 [3.143, 3.546]** on M5 and **1.181
[1.177, 1.184]** on EPYC. This controls for a change shared with the
fallback. It does not isolate instruction costs. Resample five adjacent
opposite-order pairs of rounds 2,000 times (seed 42). The [audit output](digits-transfer-5cf0d4b.json)
includes source hashes, order, timing medians and intervals. With the
worker and Python setup below, run `python benchmarks/digits_transfer.py`
in a clone containing `5cf0d4b`, or supply `--profiles` pointing to its
`docs/profiles` directory.

### Did changing the x86 loop fix that reversal?

On **one Xeon 6973P-C**, the original panel won all ten 32-query
pairs against the first byte loop and lost all ten against the revised
loop. The [second audit](digits-transfer-f363c29.json) independently
checked **400 more** process records, including the [three-way Xeon
job](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49740565923)
and a separate AMD EPYC 9V74 run. Every graph and vote matched. The
Xeon comparisons used exactly three executable digests, each repeated
in the two comparisons that require it. Substituting another panel
digest in one comparison fails the check.

| Numerator / denominator | 32 queries | 360 queries | 360 relative to fractional control [95%] |
|---|---:|---:|---:|
| Xeon panel / first loop | 0.942 | 1.271 | 1.272 [1.245, 1.307] |
| Xeon first / revised | 1.467 | 1.706 | 1.703 [1.673, 1.740] |
| Xeon panel / revised | 1.384 | 2.107 | 2.110 [2.086, 2.117] |
| EPYC 9V74 panel / revised | 1.292 | 1.921 | 1.906 [1.894, 1.921] |

Each row is paired separately. Dividing by 16 bypasses the byte loop;
the first-to-revised comparison still shows a large gain after adjusting
for that control. The separate 360-query comparison with scikit-learn
still favored Python: 2.868 vs 2.187 ms (Rust vs Python) on Xeon and
3.202 vs 2.505 ms on 9V74. The [original report and raw data](https://github.com/dmoliveira/scikit-learn-in-rust/blob/f363c29c1f630550ca145a485f25a8d9b639ef35/docs/byte-neighbors.md)
identify the tested builds and missing thermal data. Run
`python benchmarks/digits_transfer.py --revised` with `f363c29` in
the local Git history or `--profiles` pointing to its `docs/profiles`.

### Does it matter if the nearest pixels tie?

The [image audit at d23b84d](pixel-transfer-d23b84d.json) ranks every row
twice: by exact squared distance in byte units, and by Euclidean distance
after dividing every coordinate by 255. It uses two SciPy full sorts,
breaking ties by training index. The Rust binding matched all five IDs,
all returned floating-point distances and all votes of the second sort.

| Test prefix | Train | Queries | Changed distances out of five per query | Changed votes |
|---|---:|---:|---:|---:|
| MNIST | 1,437 | 360 | 1,319 / 1,800 | 0 |
| MNIST | 60,000 | 256 | 881 / 1,280 | 0 |
| Fashion-MNIST | 1,437 | 360 | 1,475 / 1,800 | 0 |
| Fashion-MNIST | 60,000 | 256 | 1,057 / 1,280 | 0 |

Computing `sqrt(integer sum) / 255` changed **4,732 of 6,160** distance
values by at most `2.05e-14`, with no ID changes. But none of these
prefixes tied at the fifth neighbor. They cannot test the decision that
matters most: which tied rows qualify for a floating-point rerank?

Try [the one-step tie](../../benchmarks/pixel_transfer.py) with an all-black
query. Rows 0–11 start with `[129,1,1]`; row 12 has `[1,1,129]`. Zero-pad
them to 64 pixels and add 1,011 white images. Only rows 0, 1 and 12 have
label 1. The integer sort takes 0–4 and votes **0**. After normalization
row 12 wins by one floating-point step. The order becomes 12, 0, 1, 2, 3
and the vote is **1**. This extends the
[integer-shell counterexample](https://github.com/dmoliveira/scikit-learn-in-rust/blob/ba7922e3adfe5a440db2b833cec199632f747bf9/tests/byte_neighbors.rs#L61-L85)
to a label change. The batch repeats one query 32 times; that is one
counterexample. A shortcut that keeps only the first five tied IDs cannot
recover the missing row.

After the binding and image setup below, run `python benchmarks/pixel_transfer.py`.
The [input and graph fingerprints](../../benchmarks/digits_transfer.py)
cover every matched batch, including cycled queries. The larger reference
checks use the first 256 official queries and the same first 360 labels in
the input digest. These are correctness checks, independent of timing.

### Which tie affects the full test sets?

**The class vote.** With 60,000 training images and all 10,000 official
test images per dataset, no integer distances tied at the fifth-neighbor
boundary. No ordered ID changed. Yet reversing the priority of the **labels**
changed 372 predictions. In a five-neighbor vote among ten classes, two
classes can each get two votes, or five classes can get one each.

| Data | Different distances / 50,000 | Tied votes (five-way) | Only smaller ID correct | Only larger ID correct | Correct, smaller → larger ID |
|---|---:|---:|---:|---:|---:|
| MNIST | 35,674 | 63 (0) | 22 | 25 | 9,688 → 9,691 |
| Fashion-MNIST | 40,968 | 309 (2) | 142 | 104 | 8,554 → 8,516 |

For Fashion-MNIST query 11 (zero-based) the five labels are **7, 5, 5,
9, 9**. Label 5 is correct. Recode every training label as `9 − y`,
refit Rust, then undo the coding after prediction: label 9 wins instead.
For MNIST query 318, `[2, 0, 3, 0, 3]` votes for 0 or 3. Both miss the
true 2. The direction of the aggregate change depends on the examples.

The [full-sort control](pixel-full-800e0d7.json) at `800e0d7` used
SciPy 1.18.1 in blocks of 16 queries. Rank all 60,000 candidates twice;
check each selected distance by adding from left to right. Both sets of
Rust IDs and normalized distances matched exactly. The largest change from
using `sqrt(integer sum) / 255` was `1.78e-14`. This predates the optimized
normalized scan on this branch. The constructed one-step tie above remains
necessary even after checking all 20,000 real queries.

After integrating the optimization, a [fresh check at `8c3ad23`](pixel-check-8c3ad23.json)
matched **all 100,000 ordered neighbor IDs and binary64 distances**, all
votes and both label-reversal counts against those saved fingerprints.
It used one thread and the default release binding. Each dataset includes
39 batches of 256 and a 16-query tail.

### Does the faster scan beat scikit-learn?

**No on these full MNIST or Fashion-MNIST passes.** The timing archive
contains two different experiments. The [auditor](../../benchmarks/pixel_profiles.py)
checks their inputs and outputs separately against the independent sorts.

| Host and threads | Data | Earlier / revised Rust, 256 queries [95%] | scikit-learn / revised Rust, all 10,000 | Rust peak / extra MiB, all 10,000 |
|---|---|---:|---:|---:|
| [Apple M5 Pro](pixel-profiles-m5-8b79709.json), 1 | MNIST | 5.802 [5.360, 6.574] | 0.475 | 776.0 / 49.1 |
| | Fashion-MNIST | 6.030 [5.927, 6.125] | 0.874 | 776.2 / 49.8 |
| M5 Pro, 8 | MNIST | 8.588 [6.765, 9.988] | 0.819 | 776.6 / 49.2 |
| | Fashion-MNIST | 6.534 [5.108, 6.534] | 0.932 | 776.4 / 49.5 |
| [AMD EPYC 9V45](pixel-profiles-epyc-8b79709.json), 1 | MNIST | 3.079 [2.915, 3.106] | 0.474 | 413.2 / 47.2 |
| | Fashion-MNIST | 3.180 [3.158, 3.224] | 0.462 | 413.3 / 46.9 |

* **Which Rust build?** Compare all 420 Apple and 340 Linux fresh-process
  records, including digits controls, to the independent prefix input,
  ordered ID, distance and vote hashes. All matched. At every normalized
  batch of 32 or more queries the revision won 10/10 pairs. Check the same
  two executable hashes throughout each host, group consecutive opposite-order
  rounds, then take the 2.5th and 97.5th percentiles of the median ratios
  over all `5⁵` ordered block resamples. The full training matrix was
  repacked for every prediction call.
* **Which library?** A separate pair of processes per setting measured
  three calls each. The nine reference reports (including digits) matched
  full-sort accuracy. For the six image reports we also checked the four
  compressed-file digests, support, per-class errors, balanced accuracy
  and macro F1 for both engines. The reports give 100% label agreement,
  not per-query distances or independent timing intervals. Ratios below
  one here favor scikit-learn. Do not divide the two ratio columns.
* The [raw profiles and revisions](../pixel-neighbors.md#did-the-extra-neighbor-pay-for-itself)
  include the failed first attempt and [Linux job](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49744235937).
  Both hosts used rustc 1.100.1 release and scikit-learn 1.10.0. Apple
  used Accelerate and reported no thermal warnings. Linux used one thread
  per numerical library, OpenBLAS 0.3.30 / 0.3.31.dev, with no thermal
  data. The RSS columns use each process's own baseline. Allocators and
  operating systems can account for resident pages differently.

After the setup below, `--full` recomputes the slow oracle. `--check-full`
uses its saved fingerprints to check the current release binding, including
the final 16 queries outside the optimized batch path. The last two commands
only need NumPy and a clone containing the archived revision. Omit `--revision`
to read local profile files instead.

```sh
python benchmarks/pixel_transfer.py --full
python benchmarks/pixel_transfer.py --check-full docs/research/pixel-full-800e0d7.json
rev=8b79709c68aa5a61416d64f3164b6a59d16f5f47
python benchmarks/pixel_profiles.py docs/profiles/pixels/m5 --revision "$rev" --eight
python benchmarks/pixel_profiles.py docs/profiles/pixels/epyc --revision "$rev"
```

## How many batches repay a more expensive fit?

For native vs scikit-learn take the median paired fit difference (native
minus reference) and divide by median prediction savings (reference minus
native). Round up. Zero means no initial debt. With positive debt and
nonpositive savings there is **no** break-even. These figures describe
alternating independent process rounds, not a service-level guarantee.

| Train × columns | Ridge 32 | Ridge 4096 | Logistic 32 | Logistic 4096 |
|---|---:|---:|---:|---:|
| 512 × 12 | 0 | 0 | 0 | 0 |
| 8192 × 12 | 0 | 0 | 5 | 14 |
| 8192 × 64 | 31 | 42 | 74 | none |
| 8192 × 64, last column ≈ first | 24 | 69 | 61 | none |

At 8192 × 64, logistic on 32 queries cost 0.00129 ms native, 0.00200
through the Python binding and 0.03862 in scikit-learn. On 4096 it cost
0.15767, 0.20496 and 0.10733. Extra fit time of 2.87 ms could never be
recovered at that batch size. The wrapper comparison includes conversion,
validation and output allocation. Tiny calls approach clock granularity.
Try [73 batches](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/curves.html?model=logistic&revision=aa2865e902922ef3594bfa13e823998745826284&fixture=8c7f40331af2d188347ca441b15fa4491166d668a5d0195a4dd1549395831ecc&engine=sklearn&batches=73)
and increment the count once, then switch to the larger batch.

The Gaussian fixtures use PCG64 seed 42, an unpenalized intercept and
unit L2 penalty. The near-copy adds `1e-5` times the previous last column.
Ridge has a direct solve; logistic L-BFGS used 11/11, 10/8, 10/10 and
10/10 iterations (native/reference, table order). Largest infinity norms
of the penalized gradient divided by row count, including the unpenalized
intercept residual, were `4.6e-15` or less for Ridge and `8.3e-9` or less
for logistic. Maximum prediction differences: `3.2e-14` and `1.33e-7`.

## Forest: quality is different from agreement

On the published synthetic housing split (10,000/2,000), 16 trees, depth
10 and all eight features, seed 42 reproduced RMSE **26.4844** vs
**26.6318** against truth, yet **6.8699** between predictors. Across
seeds 42–49 the median cross-engine distance was 6.7750. All 28 within-
engine seed pairs gave medians 6.6738 for Rust and 6.7913 for scikit-learn.
Those pairs share models; they are descriptive, not independent replicates.

Using identical PCG64 bootstrap counts as sample weights on 16 separate
trees reduced the distance to **2.3311** (truth RMSE 26.8123 vs 26.8519).
It doesn't synchronize feature traversal or finite-precision split ties.
For example, both columns of `[0,0,1,1]` perfectly predict the same target.
At the root, seed 3 chooses column 1 in Rust and 0 in Python. On `[0,1]`
and `[1,0]` the stumps therefore give opposite answers despite zero training
error. This counterexample does not apportion the remaining housing gap.

For classification, [swap just the bootstrap counts](../reliability/README.md#is-the-same-probability-the-same-vote)
in the seven-tree example. Using Python's counts on both sides closes
two probability gaps but opens a third. Six of 21 original tree–query
votes differ; using the same Rust counts leaves one, using the same
Python counts leaves five. The effect of matching draws depends on
which draws are shared.

### Did the two machines grow trees on the same houses?

Check `split_sha256` **before** comparing the forest reports. The Rust
[housing generator](../../benchmarks/src/data.rs) uses logarithms, cosines
and sines. The same seeds on Ubuntu and macOS in [the two-host run](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49919930612)
gave different hashes (`03a6691f…` and `4605477e…`). The 31 timed inputs
matched; this separate, untimed control did not. Interpret its eight seeds
and shared-bootstrap comparison within each split.

When the [second run held the housing bytes fixed](curves-e3e5f13/README.md),
scikit-learn's seed-42 forests still differed on 22 test predictions.
[Follow a query through three training rows](curves-e3e5f13/README.md#follow-query-1)
to see how two optimal cuts send it to different leaves.

New workflow artifacts include `forest.f64le` beside `forest.json`.
These 108,000 little-endian doubles are the training matrix, targets, test
matrix and test targets, in that order. To hold the data fixed, copy both
files from one host to the other and rerun the comparison there:

```sh
python benchmarks/forest_gap.py --save-split target/forest.f64le > target/forest.json
# On the second host, using the copied pair:
python benchmarks/forest_gap.py --replay-split target/forest.f64le --match target/forest.json
```

To check a new host's generator against the original M5 run, use
`--match docs/research/forest-gap-aa2865e.json` alone. A different split
stops the comparison before fitting. `--match` checks inputs, not scores.

## Reproduce

Use a Python 3.12 environment at `benchmarks/.venv` and the dataset
[terms and cache commands](../../BENCHMARKS.md). From the root:

```sh
python -m pip install -r benchmarks/requirements.txt psutil==7.2.2 maturin
maturin develop --release --locked
cargo build --release --locked -p sklearn-bench --example workload_curve --bin sklearn-bench
cargo xtask dataset fetch mnist
cargo xtask dataset fetch fashion-mnist
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
target/release/sklearn-bench profile-neighbors
python benchmarks/workload_curve.py images --output target/images.jsonl
python benchmarks/workload_curve.py linear --output target/linear.jsonl
python benchmarks/forest_gap.py
```

`digits` skips external datasets. Every row archives a buffer SHA-256 and
three rounds of shuffled engine order with fresh processes, one profiled
warm-up and seven timed calls. The table gives medians of process medians
and **medians of paired ratios**, not ratios of table entries. Intervals
resample the three ratios 2,000 times (seed 42); with three rounds these
usually reduce to the observed range. Repeat with `--rounds 10` on a quiet
machine before choosing an implementation. Kernel probes are a separate
single-process diagnostic. Native and binding builds use the benchmark
and maturin manifests respectively, with their default features.

### Compare two new machines

The [Matched image and linear workloads](../../.github/workflows/workload-curves.yml)
workflow builds the same commit on Ubuntu x86-64 and macOS arm64. It runs
on request or when a pull request changes the workflow. Each job builds
the binding and native worker in separate directories, verifies the dataset
archives and runs ten fresh-process rounds. It also checks
the full ordered graph fingerprints and reversed-label predictions
outside the timing loop. It uploads raw
reports for 30 days. Only use **successful** jobs for complete curves;
failed jobs can retain partial files to diagnose mismatches. These are
shared runners, so compare paired timings within a host. Each header records
the CPU, BLAS, compiler, revision, runner and worker hashes. The start and
end of each series include load and thermal observations. A VM without
temperature sensors is marked explicitly. The workflow is a reproduction
recipe; its presence does not establish a result on either host.

For the same input check locally, add `--rounds 10 --balanced --match
docs/research/images-curve-aa2865e.jsonl` to the `images` command above
and use `linear-curve-aa2865e.jsonl` for `linear`. `--match` checks the
model, case order, matrix dimensions and SHA-256 of the actual training,
label and query bytes before timing each case. It does not require a speedup.
The workflow also runs `--check-only` with `--match` for **both** suites
before starting any timers. Each `*-inputs.json` contains the ordered
hashes; choose a fresh `--output` path for each invocation.

**Why keep 222 Gaussian draws?** The [first Ubuntu attempt](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49915254016/job/153839100280)
stopped at the sixth linear case. With 8,192 rows and 12 columns, Ridge
matched at 32 queries but not 4,096. Changing query element 15,678
(zero-based, row-major) from `-0x1.e804779c422aap+1` to the adjacent
`-0x1.e804779c422abp+1` reproduces the entire failed buffer hash.
The first five timings are excluded. Seed 42 alone did not specify
identical input bytes.

For matched linear runs the [tail file](../../benchmarks/fixtures/linear-normal-tail.json)
records every value with magnitude above 3.65 in the longest M5 stream:
`numpy.random.default_rng(42).standard_normal((8192 + 4096) * 64 + 8192)`
with NumPy 2.3.5. Shorter shapes restart the same stream. Each host logs
the local and canonical hashes and any corrected offsets and hex values.
Only one-step differences at these positions qualify. A changed position,
a larger difference, or a different SHA-256 over all 794,624 corrected
little-endian doubles stops the run. The final 16 training/label/query
hashes must still match the original archive, including the sampled
binary labels. Omit `--match` to study uncorrected local draws.

**Why reverse the order?** With ten independent seed-42 shuffles, native
Rust would run before scikit-learn just once on one linear workload but
eight times on another. `--balanced` picks a random order and reverses it
in the next round. Every engine precedes each other engine five times.
The recorded `orders` keep the sequence explicit. The 95% intervals use
the median of the ten paired timing ratios in each of the `5⁵` ordered
resamples of entire two-round blocks. These estimate run-to-run variation
on a host. They do not describe variation over new datasets.

Run `python benchmarks/test_workload_curve.py` for negative controls. A
small training gradient can coexist with predictions in the wrong order.
The runner reconstructs every query from the fitted coefficients and
intercept (and the sigmoid for logistic) outside the clocks. An image ID
must be integral before indexing; a fractional value cannot silently fall
back to a coincident training row. Each engine records separate digests of
the ordered ID–distance pairs and labels, so a matching vote alone cannot
stand in for an identical graph.
