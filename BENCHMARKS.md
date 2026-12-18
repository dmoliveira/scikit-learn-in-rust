# Measuring Rust machine learning

| Question | Where to start |
|---|---|
| How does Rust compare with scikit-learn? | [Seven workloads](#seven-default-experiments) · [Fit, inference and memory](#what-this-early-run-shows) · [How to read the comparison](#how-the-comparison-works) |
| What changes on larger inputs? | [Public datasets](#opt-in-public-datasets) · [Sparse rows](#a-million-rows-of-sparse-preprocessing) · [Streaming](#when-rows-outgrow-memory) |
| Did a code change help? | [Match two builds](#comparing-two-native-builds) · [Scaler layouts](#does-clipping-save-a-pass) · [Cross-validation](#what-does-an-integer-cv-search-keep-in-memory) · [HDBSCAN](#matched-fit-costs) |
| How much does feature extraction cost? | [Dictionaries](#does-a-numeric-dictionary-need-the-training-values) · [Hashed features](#does-streaming-feature-names-help) · [Learning a vocabulary](#which-part-of-learning-a-vocabulary-gets-faster) · [Dense queries](#how-much-memory-does-a-dense-query-need) · [Image patches](#can-we-copy-a-patch-one-row-at-a-time) |
| What does restoring a model cost? | [Copy or reload](#does-copying-a-fitted-model-need-a-file-format) · [Ridge](#how-much-does-the-new-ridge-reader-save) · [Neighbor searches](#what-does-one-extra-training-row-cost) |

## Native Rust vs Python scikit-learn

[Interactive charts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/) ·
[All scores and ratios](docs/benchmarks/README.md) ·
[CSV](docs/benchmarks/report.csv) · [Raw trials and environment](docs/benchmarks/report.json) ·
[Learner evidence dashboard](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/) · [Scaling lessons](#scaling-lessons) ·
[Streaming lesson](https://dmoliveira.github.io/scikit-learn-in-rust/streams/)

From a checkout with stable Rust and [uv](https://docs.astral.sh/uv/), run:

```sh
cargo xtask benchmark all
```

Open **`target/benchmarks/all/index.html`** directly in a browser. It contains
the measurements, so you can share the HTML file offline. `README.md` has
the tables printed to the terminal, `report.csv` has one row per experiment
and engine, and `report.json` retains every timing, the two RSS baselines,
hardware, versions and settings. The charts let you switch between training,
inference, RAM, throughput and quality. Bar lengths compare the two engines
**within a row**. Use the numbers to compare different workloads.

```sh
cargo xtask benchmark all --quick --repeats 2
cargo xtask benchmark digits
cargo xtask benchmark forest --threads 4 --seed 7 --repeats 9
cargo xtask benchmark all --threads 4 --output target/benchmarks/four-threads
cargo xtask benchmark --help
```

To vary the **scale** experiment, pass `--train-rows` from 1,000 to
2,000,000. The default is 200,000. The generated training prefix grows
independently of the 50,000 held-out sensor rows. Start with the
[precision and performance checks](docs/scaling.md#when-can-a-positive-variance-give-a-divisor-of-one).

For the inverse operation, run a native pair of fresh workers with a new
output matrix and a reusable buffer. Reverse worker order on alternate
rounds. The [round-trip check](docs/scaling.md#can-a-score-recover-the-original-reading)
compares every held-out value and checks that the two paths agree bit for bit.

```sh
cargo xtask profile-scaling --train-rows 2000000 --threads 4 --repeats 11 --rounds 4 --output target/scale-inverse.json
```

For [variance-based feature selection](docs/scaling.md#why-does-a-variance-of-100-show-up-as-20),
compare identical sensor readings with and without a padding slot per row.
No downloads are needed. Run the first command before editing the estimator,
then use the saved worker as a control. For a single build, omit `--baseline`.

```sh
cargo run --release --locked -p sklearn-bench --example variance_threshold -- --save-worker target/mask-before
cargo run --release --locked -p sklearn-bench --example variance_threshold -- --train-rows 2000000 --threads 4 --repeats 9 --rounds 6 --baseline target/mask-before --output target/mask.json
```

Each fresh worker checks the indices and every selected value in a fixed
50,000-row holdout. The coordinator checks the fitted statistics against
the known spreads, verifies the worker hashes before and after the run,
and compares output digests across layouts and builds. Only a baseline
may report uncapped variances at zero. Choose new file names for each run.

For [missing readings](docs/scaling.md#is-an-absent-reading-zero), add
`--missing` to the second command and choose a fresh output path. The
worker omits one in 16 training pairs for every third sensor and checks
held-out NaNs by bit pattern. Use `--late-missing` instead to move the
outage to the last 125,000 rows of the two-million-row run. Both workers
must support the chosen pattern. [Compare both patterns and layouts](docs/scaling.md#can-a-copy-change-which-sensor-survives)
and check near-cutoff decisions with `cargo xtask reference variance_threshold_reference`.

For [sparse storage](docs/scaling.md#what-does-a-trillion-byte-matrix-cost),
the following experiment checks training statistics, both column maps,
empty rows and stored signed zeros. It never constructs a dense control.

```sh
cargo run --release --locked -p sklearn-bench --example sparse_variance -- --save-worker target/csr-mask-before
cargo run --release --locked -p sklearn-bench --example sparse_variance -- --train-rows 2000000 --threads 1 --repeats 7 --rounds 6 --baseline target/csr-mask-before --output target/csr-mask.json
cargo run --release --locked -p sklearn-bench --example sparse_variance -- --missing --train-rows 2000000 --threads 1 --repeats 7 --rounds 6 --baseline target/csr-mask-before --output target/csr-missing.json
cargo xtask reference variance_threshold_reference
```

For the sparse `--missing` run, both workers must support stored NaNs.
The same locations are stored as in the finite run. Some pairs now
contain NaNs, others remain complete. Check each variance against the
known spread and the [per-column divisor](docs/scaling.md#how-many-observations-does-a-sparse-column-have).
The report counts missing training entries and retained held-out NaNs.

Run `cargo xtask centroid-summary` to check
[when a cheaper fit loses the race](docs/research/centroid.md).
The same 4,096 six-term documents fit in far less memory as CSR. At
2,048 columns the reference recovered its extra fit time by the second
batch of 512 queries in every round. At 128 columns the projected
crossover varied from 1 to 112 batches. The offline replay checks the
32 empty-query ties, the old dense rounding error and both clocks.

Does that crossover survive a change to prediction? Run
`cargo xtask centroid-summary --grid` to
[replay the follow-up](docs/research/centroid-grid-c71316e3/README.md).
Reusing class norms sped up the wide count batch in 19/20 hosted rounds.
Replace one count per document with 1/3: the labels stay the same,
Rust uses the direct scan and scikit-learn wins all 20 rounds.
Add `--details` for both widths, same-build controls, the slower Linux
fit, and the first cheaper batch in each round.

Run `cargo xtask impute-summary` to check [sparse imputation](docs/research/impute-storage.md)
on the same 32,768 rows. Rust reconstructs the input and nine outputs,
then checks paired timings and sampled process memory. Look for the
reversal: the three Boolean flags take **more** space compressed.
Pass one or more study JSON files to check additional runs offline.
The corrected mean [won all 132 dense fit pairs but lost 43 of 44 CSR pairs](docs/research/impute-storage.md#compare-native-fits-across-builds).
Making the same addition available for inlining [won 130 of 132 CSR fit pairs](docs/research/impute-storage.md#what-happens-when-csr-stores-more-readings)
at three storage densities. Check the slower macOS dense control and the
separate transform results with `cargo xtask profile-summary docs/profiles/impute-csr-*.json`.
On two fresh macOS runners all four row-major fit ranges included one.
Run `cargo xtask impute-repeat --check` to [compare the six layouts with
the same executable in both slots](docs/research/impute-storage.md#is-a-small-change-larger-than-the-controls).

Run `cargo xtask dbscan-summary` to reconstruct
[three encodings of one signed radius graph](docs/research/dbscan.md).
Check all 576 core rows before comparing the paired costs. The original
filter won 10/10 one-hot CSR fits but only 4/10 on the boundary layout.
What changed when one stored zero per row became a one?
Pass matching report paths to replay further runs offline.

Run `cargo xtask dbscan-summary --gap` for the
[two-host follow-up](docs/research/dbscan-9808ff5e/README.md).
The strict gap cut won all 20 boundary CSR pairs but slowed the
axis case on both hosts. Check the fourth layout, `chain`, to see
why accepting an equal gap can turn a border point into a core point.

For [cosine similarity](docs/cosine.md), measure all 1,179,648 pairs of
768 queries and 1,536 reference rows. The ordinary dense case and four
representations of a second, sparse sample use independent seeds for each
side. Every worker checks every similarity against small-integer dot
products after timing. Compare the same case across builds.

```sh
cargo run --release --locked -p sklearn-bench --example cosine -- --save-worker target/cosine-control
cargo run --release --locked -p sklearn-bench --example cosine -- --rows 768 --threads 4 --repeats 7 --rounds 6 --baseline target/cosine-control --output target/cosine.json
cargo xtask reference cosine_reference
```

For [sparse Euclidean distances](docs/sparse-distances.md), save the
first worker at `cb23d34`, then run `b435bc9` with that frozen binary.
Both process the same ordinary-scale coordinates. The worker checks
digests of every merge and height, class distribution and held-out
probability. Test extreme units separately against the dense reference
in safe units. No dataset download is required.

```sh
cargo run --release --locked -p sklearn-bench --example sparse_distances -- --save-worker target/distance-control
cargo run --release --locked -p sklearn-bench --example sparse_distances -- --rows 4096 --queries 2048 --rounds 4 --threads 4 --repeats 3 --baseline target/distance-control --output target/sparse-distances.json
cargo xtask reference sparse_distance_reference
```

For [false discovery control](docs/selection.md), start with the same
two million p-values per family. The two cases vary the fraction of
small p-values. The timer excludes score generation and copying the
two owned vectors; the memory measurement includes those copies. Each
worker checks its ordered indices against a full sort after timing.

```sh
cargo run --release --locked -p sklearn-bench --example select_fdr -- --save-worker target/fdr-before
cargo run --release --locked -p sklearn-bench --example select_fdr -- --features 2000000 --threads 1 --repeats 7 --rounds 6 --baseline target/fdr-before --output target/fdr.json
cargo xtask reference univariate_reference
```

For [score ranking](docs/selection.md#which-sensors-win-a-tie), compare
top ten, top tenth and the 10% selector on continuous and tied scores.
Save the first worker before switching revisions. The runner checks all
selected indices against a stable full sort outside the timing and RSS passes.

```sh
cargo run --release --locked -p sklearn-bench --example rank_selection -- --save-worker target/rank-before
cargo run --release --locked -p sklearn-bench --example rank_selection -- --features 2000000 --threads 1 --repeats 7 --rounds 6 --baseline target/rank-before --output target/rank.json
cargo xtask reference rank_reference
```

The [Rust coordinator](benchmarks/src/main.rs) uses `uv` to provision CPython
3.12 and the [pinned reference packages](benchmarks/requirements.txt) in
`benchmarks/.venv/`, separate from Cargo's build cache. The first run may
download the interpreter and wheels. Before launching the digits comparison,
the coordinator checks for the bundled dataset and reinstalls the pinned
scikit-learn wheel if it is missing. PyO3 needs a Python build with a
linkable shared library. Only the
[reference worker](benchmarks/src/reference.rs) embeds CPython; it calls
upstream scikit-learn directly. The [native worker](benchmarks/src/native.rs)
calls this crate with its default features. Both executables are built in
release mode. No Python setup is needed for `cargo xtask benchmark` alone.

### How many prediction batches repay a slower fit?

Try `cargo xtask curve-summary` on the [two-host reports](docs/research/curves-d9d3ceb/README.md).
The Rust command reads local JSONL files. It needs neither the datasets
nor a Python environment. Pass reports together to check the ordered
workload names, shapes and full input hashes before printing any results.

```sh
cargo xtask curve-summary docs/research/curves-d9d3ceb/arm64/linear.jsonl docs/research/curves-d9d3ceb/x86_64/linear.jsonl
cargo xtask curve-summary --rss docs/research/curves-d9d3ceb/arm64/images.jsonl docs/research/curves-d9d3ceb/x86_64/images.jsonl
```

Look for logistic regression on **8,192 × 64** regular inputs. Both
machines ran the same queries, with one thread. Compare `sklearn` to
native Rust using the prediction times **within each round**:

| Host | Queries per batch | Extra native fit (ms) | Saved per batch (ms) | Native faster predictions | First batch to repay fit |
|---|---:|---:|---:|---:|---:|
| Virtual M1 | 32 | 3.819041 | 0.058730 | 10/10 | 66 |
| EPYC | 32 | 1.576348 | 0.059836 | 10/10 | 27 |
| Virtual M1 | 4,096 | 4.897230 | −0.070105 | 2/10 | Never |
| EPYC | 4,096 | 1.601962 | −0.073261 | 0/10 | Never |

On EPYC, 26 batches of 32 save about 1.56 ms. The 27th takes the
projected savings above 1.58 ms. Each cost is a median of paired
differences. The projection assumes one fit and repeated equal-sized
batches. If fitting is cheaper but predicting is slower, `≤` gives the
**last** batch count that still costs no more. Zero means fitting alone.

**Does the 27th batch always repay the fit?** Only six of ten observed
rounds on EPYC broke even at 27. The same was true at 66 on the virtual
M1. Recompute both medians together in every block resample. The middle
95% of first batch counts span 26–28 and 54–69 respectively. For the
larger queries, 3,125 of 3,125 EPYC draws and 3,093 of 3,125 M1 draws
never recover. The table keeps these draws at the high end when trimming
2.5% from each tail, rounding the number removed down.

Change `curves-d9d3ceb` to `curves-e3e5f13` in both paths to replay the
[second pair of hosts](docs/research/curves-e3e5f13/README.md#did-the-timing-reversals-repeat).
They needed 40 and 50 small batches on EPYC and virtual M1 respectively.

The [forest trace](docs/research/curves-e3e5f13/README.md#follow-query-1)
asks a separate question: can tied training splits change test predictions?
Use `cargo xtask forest-replay 1081` to
[check both forests offline](docs/research/curves-e3e5f13/README.md#replay-the-trees)
and see which tree changed that prediction.

**What if only the axes turn?** [Rotate the same 800 points](docs/research/rotations.md)
and count false alarms. `cargo xtask rotations` checks the diagram and
replays the paths of axis and oblique trees on identical samples. Compare
the score gains and throughput for each group of eight seeds.

Check the numerical evidence first. The command checks recorded error
bounds and counts; the original experiment checks individual predictions.
For images, changing the neighbor order need not change the set or the
vote. `default` and `brute` are scikit-learn's two search settings.
For linear models, `binding` calls Rust through Python. `--rss` shows
the separate medians of starting, peak and extra memory for each phase.

Ratios above one favor native prediction. A ten-round balanced report
must record each three-engine permutation and its reverse. The command
checks both stored interval endpoints against all 3,125 block resamples.
For twelve rounds it computes all 46,656 instead of using the runner's
random sample. The earlier three-round reports give point estimates only:

```sh
cargo xtask curve-summary docs/research/linear-curve-aa2865e.jsonl docs/research/images-curve-aa2865e.jsonl
```

### Does streaming feature names help?

On a local Apple M5 Pro, streaming numeric mappings won **20 of 20**
matched transforms against v0.12.0. The new binding reads each row as
it arrives. The earlier one copied all mappings and then unpacked
them into ordered Rust maps. Python input construction, imports and
reference checks are outside the clock.

| Output | Median ms before → after | Paired Δ ms | Before / after [range] | Before first | After first |
|---|---:|---:|---:|---:|---:|
| CSR, 1,048,576 columns | 52.8130 → 21.8324 | −30.7916 | 2.4055 [2.3779, 2.4279] | 2.4290 | 2.4019 |
| Dense, 16 columns | 53.2284 → 21.6887 | −31.2873 | 2.4523 [2.4244, 2.5023] | 2.4536 | 2.4348 |

Both launch splits divide before by after. Brackets are descriptive
percentiles over all 3,125 resamples of five reversed two-round blocks.
The memory pass precedes seven timed calls per fresh worker. The three
RSS columns below are separate medians in MiB.

| Output | Start | Peak | Extra | Paired Δ extra |
|---|---:|---:|---:|---:|
| CSR | 85.28 → 85.15 | 148.46 → 98.82 | 63.18 → 13.68 | −49.52 |
| Dense | 69.75 → 69.67 | 139.50 → 94.45 | 69.74 → 24.75 | −44.98 |

**What was matched?** The [driver](benchmarks/examples/hash_binding.rs)
replays 65,537 rows with eight names per nonempty row. Every seventeenth
row is empty. Distinct powers of two make sums exact and prevent
[cancellation to zero](docs/hashing.md), whose storage changed between
versions. Each worker checks its last result against scikit-learn 1.10.0:
493,445 CSR entries including row and column checks, or all 1,048,592
dense cells. These timings cover the old dictionary API on one host.
They do not compare speed against scikit-learn or measure the new input modes.

**Replay.** Build default release wheels from `e2d949dc` and `a70feef6`
with Maturin 1.16.0, CPython 3.12.16 and [isolated Cargo directories](#comparing-two-native-builds).
Install them in separate directories. Set `BEFORE` and `AFTER` to their
respective `_native` library paths beside `feature_extraction.py`.
At driver revision `60a50298`, run from the repository root:

```sh
cargo xtask reference hashing_reference
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" PYTHONHASHSEED=539 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  cargo run --locked --release -p sklearn-bench --features reference --example hash_binding -- \
  --baseline "$BEFORE" --extension "$AFTER" --threads 1 --rounds 10 --repeats 7 \
  --order-seed 539 --output target/hash-repeat.json
cargo xtask profile-summary target/hash-repeat.json
```

From this checkout, read the [40-worker report](docs/profiles/hash-60a5029.json)
with `cargo xtask profile-summary docs/profiles/hash-60a5029.json`. It identifies both
libraries and the shared executable. Only `wrapper_sha256` changes among
the per-worker evidence fields for a given output. Each library needs
its matching wrapper because the private call signature changed.

### What if every word repeats?

`HashingVectorizer` used to copy all documents and build an ordered
map for every row. Hashing one document at a time won **30 of 30**
matched transforms on a local Apple M5 Pro. The smallest gain came
when each document repeated a single word. In that case the old map
already reduced 16 occurrences to one hash lookup.

| Output and input | Median ms before → after | Paired Δ ms | Before / after [range] | Before first | After first |
|---|---:|---:|---:|---:|---:|
| Dense, 16 columns, mixed | 86.2836 → 47.7616 | −40.5724 | 1.8594 [1.6959, 1.9792] | 1.9435 | 1.6947 |
| CSR, 2²⁰ columns, mixed | 86.7629 → 38.8069 | −46.5458 | 2.1731 [2.1731, 2.2757] | 2.1761 | 2.1700 |
| CSR, 2²⁰ columns, repeated | 42.5422 → 33.9670 | −7.3808 | 1.2374 [1.1824, 1.2817] | 1.2320 | 1.3205 |

Both splits keep the earlier build in the numerator. The dense result
varied most by launch order. Brackets give descriptive 2.5th and 97.5th
percentiles across all 3,125 resamples of five reversed two-round blocks.
For each fresh worker we sampled RSS on a separate pass before seven
timed calls. Each column below is a separate median in MiB.

| Output and input | Start | Peak | Extra | Paired Δ extra |
|---|---:|---:|---:|---:|
| Dense, mixed | 55.42 → 55.47 | 181.38 → 86.15 | 125.65 → 30.74 | −95.21 |
| CSR, mixed | 71.54 → 71.27 | 202.12 → 99.39 | 130.46 → 28.59 | −101.78 |
| CSR, repeated | 71.63 → 71.63 | 108.18 → 73.40 | 36.91 → 1.66 | −34.91 |

**What was matched?** The [predeclared comparison](https://github.com/dmoliveira/scikit-learn-in-rust/issues/546#issuecomment-7812667755)
uses 65,537 in-memory documents, every seventeenth empty. The [driver](benchmarks/examples/hash_binding.rs)
draws 16 distinct seven-letter ASCII words per nonempty row. The control
repeats the first word 16 times, keeping document lengths fixed. Input
generation and the scikit-learn 1.10.0 check run outside the timer.
All 1,048,592 dense values and all CSR bytes matched, including row
boundaries and columns for 986,893 mixed and 61,681 repeated entries.
This measures the default signed, L2-normalized transform on one host.
File I/O, callbacks, other dtypes and [character windows](docs/hashing.md#inspect-the-windows-before-hashing)
are separate workloads.

**Replay.** Set `BEFORE` and `AFTER` as in the [dictionary comparison](#does-streaming-feature-names-help).
The earlier wheel was built at `62b1a205`, identical to `f893931e` for
the library, bindings, Python sources, manifests and lockfile. Build the
new wheel and driver at `b531ef64`. Each extension uses its own
`feature_extraction.py`; all other Python modules come from the driver
checkout. Start with `PYTHONPATH` unset.

```sh
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" PYTHONHASHSEED=546 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  cargo run --locked --release -p sklearn-bench --features reference --example hash_binding -- \
  --documents --baseline "$BEFORE" --extension "$AFTER" --threads 1 --rounds 10 \
  --repeats 7 --order-seed 546 --output target/document-repeat.json
cargo xtask profile-summary target/document-repeat.json
```

Read the [60-worker report](docs/profiles/documents-b531ef6.json) offline
with `cargo xtask profile-summary docs/profiles/documents-b531ef6.json`.
For each workload only `wrapper_sha256` differs among the evidence fields.

### Which part of learning a vocabulary gets faster?

**Returning the training matrix saved the most time.** On a local
Apple M5 Pro, the paired `fit_transform` speedup was 3.05–3.15× for
dense output and 4.40–4.57× for CSR. The new build took less time in
all 120 pairs. The two Rust builds agreed byte for byte on both splits.
Against scikit-learn, all counts and coordinates matched; the largest
absolute difference in IDF or TF-IDF was `3.33e-16` (rounded).

| Vectorizer · output | Call | Median ms before → after | Paired Δ ms | Before / after [range] | Before first | After first |
|---|---|---:|---:|---:|---:|---:|
| Count · dense | fit | 15.6467 → 9.3741 | −7.3967 | 1.8218 [1.7846, 1.8218] | 1.7993 | 1.8442 |
| Count · dense | fit_transform | 33.4206 → 10.8793 | −22.6233 | 3.1494 [3.0863, 3.2213] | 3.1501 | 3.1487 |
| Count · dense | transform | 4.5031 → 2.3423 | −1.9106 | 1.7143 [1.6265, 1.7389] | 1.7118 | 1.7169 |
| Count · CSR | fit | 39.1306 → 14.6861 | −23.1837 | 2.4687 [2.2473, 2.9381] | 2.8118 | 2.2694 |
| Count · CSR | fit_transform | 67.2289 → 15.8038 | −51.8637 | 4.5707 [4.2230, 4.7143] | 4.5645 | 4.7222 |
| Count · CSR | transform | 9.1810 → 2.7446 | −5.3643 | 3.1140 [2.8230, 3.1797] | 3.1207 | 2.9711 |
| TF-IDF · dense | fit | 17.3315 → 9.2871 | −7.7967 | 1.8926 [1.8083, 1.9326] | 1.9780 | 1.8657 |
| TF-IDF · dense | fit_transform | 38.2357 → 12.7364 | −25.4993 | 3.0493 [2.8973, 3.1106] | 3.0516 | 3.0471 |
| TF-IDF · dense | transform | 4.8749 → 3.0216 | −1.7727 | 1.6966 [1.6460, 1.8538] | 1.6910 | 1.7022 |
| TF-IDF · CSR | fit | 35.8269 → 12.8588 | −21.8293 | 2.6988 [2.3898, 2.9531] | 2.6959 | 2.7017 |
| TF-IDF · CSR | fit_transform | 64.1557 → 15.0623 | −49.3842 | 4.3965 [4.3206, 4.4078] | 4.4289 | 4.2122 |
| TF-IDF · CSR | transform | 8.5423 → 2.6266 | −5.5490 | 3.1271 [3.0869, 3.2598] | 3.1241 | 3.2144 |

Each worker reports the median of seven calls. Pair the two workers in
each round before taking the median change or ratio. The brackets span
the 2.5th to 97.5th percentiles of all 3,125 resamples of five reversed
two-round blocks. These describe one host. Other local work overlapped
the last round. As a sensitivity check, omitting each block in turn
left all 60 median ratios above 1.66. The table includes every round.

**Memory tradeoff.** Dense queries started about 2 MiB lower and peaked
lower, but used more memory above their own start: +0.17 MiB for counts
and +0.14 MiB for TF-IDF. Extra RSS rose in 10 and 8 of the respective
10 pairs. Each column below is a separate median in MiB from an untimed
first call, sampled at 0.5 ms intervals and at return. Short peaks can
fall between samples.

| Vectorizer · output | Call | Start | Peak | Extra | Paired Δ extra |
|---|---|---:|---:|---:|---:|
| Count · dense | fit | 48.44 → 48.62 | 51.02 → 49.26 | 2.58 → 0.64 | −1.94 |
| Count · dense | fit_transform | 48.80 → 48.90 | 64.05 → 62.73 | 15.44 → 13.48 | −2.14 |
| Count · dense | transform | 51.15 → 49.13 | 53.88 → 52.09 | 2.75 → 2.97 | +0.17 |
| Count · CSR | fit | 65.64 → 65.66 | 70.25 → 68.88 | 4.66 → 3.30 | −1.33 |
| Count · CSR | fit_transform | 65.74 → 66.05 | 76.12 → 75.77 | 10.89 → 10.25 | −0.65 |
| Count · CSR | transform | 70.00 → 68.79 | 71.25 → 69.70 | 1.16 → 1.04 | −0.12 |
| TF-IDF · dense | fit | 48.94 → 49.13 | 51.59 → 49.80 | 2.64 → 0.67 | −1.98 |
| TF-IDF · dense | fit_transform | 49.45 → 48.94 | 63.88 → 62.30 | 15.51 → 13.25 | −1.73 |
| TF-IDF · dense | transform | 51.76 → 49.65 | 54.45 → 52.37 | 2.83 → 2.95 | +0.14 |
| TF-IDF · CSR | fit | 65.34 → 65.55 | 71.50 → 68.84 | 5.67 → 3.31 | −2.38 |
| TF-IDF · CSR | fit_transform | 65.40 → 65.18 | 76.33 → 75.42 | 11.26 → 10.30 | −0.98 |
| TF-IDF · CSR | transform | 71.04 → 68.27 | 72.23 → 69.59 | 1.30 → 1.28 | −0.02 |

**What does each clock include?** `fit` builds a fresh estimator.
`fit_transform` also returns the training matrix. `transform` uses an
already fitted estimator and independent queries. The old fit-transform
path tokenized each document twice. The [new counter](src/feature_extraction/vocabulary.rs)
assigns temporary columns as it reads documents and remaps the stored
rows after choosing the vocabulary. Fit alone can skip storing the rows.
Queries look up the frozen column numbers.

**Inputs and checks.** The [registered protocol](https://github.com/dmoliveira/scikit-learn-in-rust/issues/552#issuecomment-7813478516)
uses 32,768 training notes and 8,193 queries (seeds 552 and 553).
Every seventeenth note is blank. The other notes have eight lowercase
ASCII words, the first repeated. A nonempty query ends in an unknown
word if its zero-based row index is divisible by three. Training covers every column. Both
builds return float64, including counts. The dense case has 32 columns,
CSR has 16,384. These are different corpora: compare builds within a
row, not output formats across rows.

Each worker checks both splits after timing, even if it timed only
`fit`. It fits independent scikit-learn 1.10.0 models, compares names
and vocabulary indices, checks count bytes and canonical CSR coordinates,
and bounds absolute error in IDF and weighted values by `1e-13`.
The [separate reference suite](docs/reliability/runs/vocabulary-62131dc.txt)
also checks pruning, binary padded character windows and declared order.
The timings cover default word analysis on in-memory lists. They do not
measure Python callbacks, file I/O, narrow output types or pruning.

**Replay.** Set `BEFORE` and `AFTER` to the installed `_native` files
as in the [dictionary comparison](#does-streaming-feature-names-help).
Build the earlier default release wheel at `b531ef64`, the new wheel and
[driver](benchmarks/examples/vocabulary_binding.rs) at `62131dc2`.
Each extension uses its own `feature_extraction.py`. All other modules
come from the driver checkout, including `_text_analysis.py` and
`_vocabulary.py`. Only the new fitted vectorizers use those two helpers.
Start with `PYTHONPATH` unset.

```sh
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" PYTHONHASHSEED=552 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  cargo run --locked --release -p sklearn-bench --features reference --example vocabulary_binding -- \
  --baseline "$BEFORE" --extension "$AFTER" --threads 1 --rounds 10 \
  --repeats 7 --order-seed 552 --output target/vocabulary-repeat.json
cargo xtask profile-summary target/vocabulary-repeat.json
```

To inspect the [240-worker archive](docs/profiles/vocabulary-62131dc.json)
offline, run `cargo xtask profile-summary docs/profiles/vocabulary-62131dc.json`.
Only `wrapper_sha256` changes among the per-worker evidence fields within
each case. The archive records 196,627 training and 46,995 query entries
for the narrow corpus, 215,847 and 51,399 for the wide one.

### How much memory does a dense query need?

**For 8,193 notes and 512 columns, extra RSS fell from 65.00 to
32.23 MiB for default integer counts.** A single result needs about
32 MiB. Median query time fell from 3.79 to 1.98 ms. On this M5 Pro,
the final version used less extra memory in all 60 mixed pairs and
had a lower process peak in 57. Two all-zero float64 cases used
slightly more extra memory.

The [earlier comparison](#which-part-of-learning-a-vocabulary-gets-faster)
found a small increase in extra RSS for dense queries. The old path
first built a complete CSR matrix, then a dense float64 array. Asking
for integer counts required a second dense array. The
[new binding](bindings/src/features/vocabulary.rs) keeps at most 256
rows of sorted counts beside the final typed result.
[Trace the first write after 256 blank rows](docs/vocabulary.md#where-does-the-first-word-after-a-blank-block-go).

**Memory at each width.** Medians in MiB, baseline `3129430f` →
final `c31f5c02`. Extra RSS is peak minus start **in each worker**.
The last column pairs the workers before taking the median difference.
The 8,192-column queries contain no known terms.

| Output | Columns | Start | Peak | Extra | Paired Δ extra |
|---|---:|---:|---:|---:|---:|
| Count int64 | 32 | 48.82 → 48.93 | 53.88 → 51.16 | 5.03 → 2.21 | −2.8125 |
| Count int64 | 512 | 48.96 → 49.02 | 113.98 → 81.24 | 65.00 → 32.23 | −32.7734 |
| Count int64 | 8,192 | 46.45 → 46.61 | 302.65 → 46.78 | 256.20 → 0.17 | −256.0312 |
| Count float64 | 32 | 48.73 → 48.87 | 51.71 → 51.11 | 2.98 → 2.22 | −0.7578 |
| Count float64 | 512 | 48.85 → 48.97 | 81.78 → 81.16 | 32.95 → 32.20 | −0.7500 |
| Count float64 | 8,192 | 46.51 → 46.79 | 46.66 → 46.95 | 0.14 → 0.16 | +0.0156 |
| TF-IDF float64 | 32 | 49.02 → 48.91 | 51.96 → 51.17 | 2.94 → 2.24 | −0.6797 |
| TF-IDF float64 | 512 | 49.08 → 49.20 | 81.95 → 81.44 | 32.94 → 32.23 | −0.7031 |
| TF-IDF float64 | 8,192 | 46.62 → 46.67 | 46.78 → 46.84 | 0.12 → 0.17 | +0.0391 |

The two increases were **16 KiB** for absent float64 counts and
**40 KiB** for absent TF-IDF. Extra RSS rose in 7/10 and 9/10 pairs
respectively. An untouched zero page can cost little RSS until a
caller reads it. Every worker checked the full 128 MiB after timing.

**Did the extra work per block slow queries down?** The final version
won 87 of 90 pairs. All nine medians favored it in both launch orders.
Each ratio is baseline time divided by final time within a round, then
the median across rounds. Above one favors the final version. A first
and B first are the same ratio on five pairs each.

| Output | Columns | Median ms, A → B | B faster | A/B [range] | A first | B first |
|---|---:|---:|---:|---:|---:|---:|
| Count int64 | 32 | 2.4268 → 1.8108 | 10/10 | 1.3323 [1.3206, 1.3499] | 1.2945 | 1.3875 |
| Count int64 | 512 | 3.7864 → 1.9820 | 10/10 | 1.8866 [1.7809, 2.0700] | 1.9929 | 1.8733 |
| Count int64 | 8,192 | 5.4529 → 0.6396 | 10/10 | 8.3679 [8.2049, 8.6221] | 8.4021 | 8.3241 |
| Count float64 | 32 | 2.3229 → 1.8269 | 9/10 | 1.2787 [1.2660, 1.2852] | 1.2782 | 1.2792 |
| Count float64 | 512 | 2.6042 → 2.0745 | 10/10 | 1.2589 [1.2247, 1.2669] | 1.2609 | 1.2358 |
| Count float64 | 8,192 | 0.7723 → 0.6391 | 9/10 | 1.2017 [1.1944, 1.2354] | 1.2068 | 1.1922 |
| TF-IDF float64 | 32 | 2.4290 → 1.9057 | 10/10 | 1.2917 [1.2471, 1.3302] | 1.3095 | 1.2435 |
| TF-IDF float64 | 512 | 2.7261 → 2.0418 | 9/10 | 1.3126 [1.2906, 1.3869] | 1.3088 | 1.3163 |
| TF-IDF float64 | 8,192 | 0.7704 → 0.6536 | 10/10 | 1.2058 [1.1289, 1.2190] | 1.2109 | 1.2006 |

**Why is 10/10 sometimes unclear?** At 32 columns the TF-IDF range
overlaps the final build's own repeatability range, which reaches
1.2974. The other eight ranges clear one and both controls before
rounding. Each range spans the middle 95% of all 3,125 resamples
of five two-round blocks with replacement. Each block reverses launch
order. These are descriptive ranges on one host.

<details>
<summary>Check the two same-build timing ranges for each query</summary>

| Output | Columns | A/A range | B/B range | B vs A |
|---|---:|---:|---:|---|
| Count int64 | 32 | 0.9225–1.0069 | 0.9440–1.0683 | Faster |
| Count int64 | 512 | 1.0117–1.0221 | 1.0182–1.0569 | Faster |
| Count int64 | 8,192 | 0.9888–1.0057 | 0.9659–1.0423 | Faster |
| Count float64 | 32 | 1.0029–1.0534 | 0.9804–1.0447 | Faster |
| Count float64 | 512 | 1.0255–1.0774 | 0.8732–1.0937 | Faster |
| Count float64 | 8,192 | 0.9975–1.0050 | 0.9870–1.1158 | Faster |
| TF-IDF float64 | 32 | 0.9574–1.0157 | 0.9909–1.2974 | Unclear |
| TF-IDF float64 | 512 | 0.9344–0.9971 | 0.9083–1.0291 | Faster |
| TF-IDF float64 | 8,192 | 0.9901–1.0161 | 0.9778–1.0145 | Faster |

</details>

**What went wrong on the way?** The first
[allocation experiment](https://github.com/dmoliveira/scikit-learn-in-rust/issues/562#issuecomment-7816379312)
at `e48780e2` explicitly cleared each block. In two exploratory runs,
reversing launch order, returning a 128 MiB all-zero float64 result
made an extra 128.16–128.20 MiB resident. Requesting zeroed storage
once lets the allocator defer touching pages. The logical size is
still 128 MiB. Reading the whole result can change its residency.

With that fix alone (`d731c248`), extra RSS fell in all 60 mixed
pairs. But float64 counts took longer in **18 of 20**. Both timing
ranges fell below one and both controls: 0.9455 [0.9288, 0.9483] at
32 columns and 0.9126 [0.8878, 0.9507] at 512. Only the 512-column
and all-absent integer counts were clearly faster. The other five
comparisons were inconclusive. The
[follow-up](https://github.com/dmoliveira/scikit-learn-in-rust/issues/562#issuecomment-7817146449)
at `c31f5c02` also skips the default Python decoder for plain content
strings. At the first other object, decoding resumes for the rest of
the stream. A callback may change the input mode.

<details>
<summary>Earlier blocks-only experiment, including both float64 count regressions</summary>

These are separate comparisons against the same baseline. The first
candidate is not the baseline for the second. All-absent TF-IDF extra
RSS rose by a paired median of 32 KiB on this first run.

| Output | Columns | Median ms, A → B | Extra MiB, A → B | A/B [range] | B vs A |
|---|---:|---:|---:|---:|---|
| Count int64 | 32 | 2.5379 → 2.4426 | 5.0078 → 2.2578 | 1.0253 [0.9986, 1.0516] | Unclear |
| Count int64 | 512 | 3.7229 → 2.7674 | 65.0000 → 32.2188 | 1.3972 [1.3323, 1.4776] | Faster |
| Count int64 | 8,192 | 5.2634 → 0.7799 | 256.1953 → 0.1562 | 6.7071 [5.7654, 6.9248] | Faster |
| Count float64 | 32 | 2.2881 → 2.4391 | 2.9688 → 2.2266 | 0.9455 [0.9288, 0.9483] | Slower |
| Count float64 | 512 | 2.6076 → 2.9185 | 32.9844 → 32.2188 | 0.9126 [0.8878, 0.9507] | Slower |
| Count float64 | 8,192 | 0.7682 → 0.7859 | 0.1562 → 0.1406 | 0.9709 [0.9037, 1.0038] | Unclear |
| TF-IDF float64 | 32 | 2.4650 → 2.4949 | 2.9688 → 2.2656 | 0.9719 [0.9454, 1.0264] | Unclear |
| TF-IDF float64 | 512 | 2.7493 → 2.8310 | 32.9609 → 32.2344 | 0.9548 [0.9381, 1.0113] | Unclear |
| TF-IDF float64 | 8,192 | 0.7707 → 0.7861 | 0.1328 → 0.1562 | 0.9900 [0.8283, 1.0388] | Unclear |

</details>

**What was measured?** Both comparisons used the same `3129430f`
baseline, one Apple M5 Pro and the [same executable](benchmarks/examples/dense_query.rs).
The [registered mixed workload](https://github.com/dmoliveira/scikit-learn-in-rust/issues/562#issuecomment-7816009319)
uses the [training and query generator](benchmarks/examples/vocabulary_binding/corpus.rs)
above at widths 32 and 512. The 8,193 queries contain 46,995 and
51,109 stored entries respectively. The separate all-absent case
learns one word per document, `word0` through `word8191`, then
alternates empty strings and `unknown` for 2,048 rows.

Only `transform` on a list is timed. Each fresh worker fits first,
samples RSS during an untimed call, then times seven calls. RSS is
sampled every 0.5 ms and at return; short peaks can be missed.
After timing, the worker compares retained dense bytes with its own
CSR result and checks names, column IDs, CSR coordinates and values
against an independent scikit-learn 1.10.0 fit. Counts must be exact.
IDF and weighted values have an absolute tolerance of `1e-13`. The
largest error was `2.22e-16` on mixed queries and zero on all-absent
ones. Both experiments reproduced the same input, vocabulary, dense
and CSR hashes. Together they cover **1,080 fresh workers and 7,560
timed calls**, including controls. This does not time callbacks,
iterators, file access or sparse output.

**Read the original observations.** Run `cargo xtask query-repeat --check`
offline. Each A/A and B/B control puts one build in both slots of its
own A/B launch log. The command checks the archived bytes, schedule,
input and result hashes, worker identities, middle trials and RSS.
`cargo xtask profile-summary FILE` shows the launch splits and memory
for an individual report.

| Candidate | Inputs | Build comparison | Same-build controls |
|---|---|---|---|
| `c31f5c02` · blocks and borrowed strings | Mixed | [A/B](docs/profiles/query-c31f5c0-mixed-ab.json) | [A/A](docs/profiles/query-c31f5c0-mixed-aa.json) · [B/B](docs/profiles/query-c31f5c0-mixed-bb.json) |
| `c31f5c02` · blocks and borrowed strings | All absent | [A/B](docs/profiles/query-c31f5c0-absent-ab.json) | [A/A](docs/profiles/query-c31f5c0-absent-aa.json) · [B/B](docs/profiles/query-c31f5c0-absent-bb.json) |
| `d731c248` · blocks | Mixed | [A/B](docs/profiles/query-d731c24-mixed-ab.json) | [A/A](docs/profiles/query-d731c24-mixed-aa.json) · [B/B](docs/profiles/query-d731c24-mixed-bb.json) |
| `d731c248` · blocks | All absent | [A/B](docs/profiles/query-d731c24-absent-ab.json) | [A/A](docs/profiles/query-d731c24-absent-aa.json) · [B/B](docs/profiles/query-d731c24-absent-bb.json) |

**Measure again.** Install the default release wheels in separate
directories as in the [hash comparison](#does-streaming-feature-names-help).
Set `BEFORE` and `AFTER` to their `_native` files, each beside its
own `_vocabulary.py`. Run from `c31f5c02` with `PYTHONPATH` unset.
All other Python modules come from this driver checkout. Use new
filenames for each comparison and keep the driver frozen through
both controls.

```sh
cargo xtask reference text_restart_reference
export PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" PYTHONHASHSEED=562
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 RAYON_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
cargo build --release --locked -p sklearn-bench --features reference --example dense_query
DRIVER=target/release/examples/dense_query
"$DRIVER" --baseline "$BEFORE" --extension "$AFTER" --threads 1 \
  --repeats 7 --rounds 10 --order-seed 562 --output target/mixed-ab.json
cargo xtask query-repeat target/mixed-ab.json "$DRIVER" "$BEFORE" target/mixed-aa.json
cargo xtask query-repeat target/mixed-ab.json "$DRIVER" "$AFTER" target/mixed-bb.json
cargo xtask query-repeat --check target/mixed-ab.json target/mixed-aa.json target/mixed-bb.json
```

For the all-absent case add `--all-absent` to the driver call and
replace `mixed` with `absent` in all three filenames.

### Can we copy a patch one row at a time?

**Yes. The larger windows benefited most.** On a local Apple M5 Pro,
extracting all 77,937 overlapping 8 × 8 patches fell from about 6 ms to
1.1 ms. The earlier implementation divided each output index into
coordinates for every pixel. The [new loop](src/feature_extraction/patches.rs)
finds the top-left pixel once per window, then copies whole rows. A
reversed view also needs a contiguous copy of the input.

| Window · columns | Median ms before → after | Paired Δ ms | Before / after [range] | Before first | After first |
|---|---:|---:|---:|---:|---:|
| 3 × 3 · forward | 0.8674 → 0.6349 | −0.2263 | 1.3530 [1.2940, 1.6175] | 1.3417 | 1.3643 |
| 3 × 3 · reversed | 0.8653 → 0.6680 | −0.2096 | 1.3204 [1.2874, 1.7407] | 1.2973 | 1.3232 |
| 8 × 8 · forward | 6.1466 → 1.0713 | −5.0697 | 5.5159 [5.4816, 5.9439] | 5.9427 | 5.4905 |
| 8 × 8 · reversed | 6.4726 → 1.0987 | −5.3773 | 5.5945 [5.4471, 5.9296] | 5.5775 | 5.6115 |

The new wheel was faster in **40 of 40** pairs. Each worker times
seven `transform` calls on a 256 × 320 float64 image. Pixels encode
their original offsets. Reversing columns uses a view with a negative
stride. After timing, every worker checks the shape and compares each
output byte with scikit-learn 1.10.0 on the same image in a batch of
one. The 3 × 3 cases return 80,772 patches each. These are timings of
the shared bare 2D API. [Sampling and color batches](docs/patches.md)
have [separate pixel checks](docs/reliability/runs/patches-3129430.txt).

Pair each worker median with its counterpart in the same round before
taking changes and ratios. Both launch splits divide before by after.
Brackets show descriptive 2.5th and 97.5th percentiles over all 3,125
resamples of the five reversed two-round blocks on this host.

**Memory.** Extra RSS rose in 37 of 40 pairs. The paired median increase
was 48 KiB for forward columns and 64 KiB for reversed columns. Peak RSS
changes were mixed. The values below are separate medians in MiB from
an untimed first call. Sampling every 0.5 ms and at return can miss
brief peaks, especially for the 3 × 3 windows.

| Window · columns | Start | Peak | Extra | Paired Δ extra |
|---|---:|---:|---:|---:|
| 3 × 3 · forward | 42.4453 → 42.4375 | 48.8516 → 48.8438 | 6.4062 → 6.4531 | +0.0469 |
| 3 × 3 · reversed | 42.5312 → 42.6328 | 48.9219 → 49.0000 | 6.3906 → 6.4531 | +0.0625 |
| 8 × 8 · forward | 42.5859 → 42.4219 | 81.4453 → 81.3906 | 38.9219 → 38.9688 | +0.0469 |
| 8 × 8 · reversed | 42.6094 → 42.4688 | 81.5234 → 81.4375 | 38.9062 → 38.9688 | +0.0625 |

**Replay the [registered comparison](https://github.com/dmoliveira/scikit-learn-in-rust/issues/561#issuecomment-7815287144).**
Set `BEFORE` and `AFTER` to the `_native` files from isolated default
release wheels as in the [dictionary comparison](#does-streaming-feature-names-help).
The baseline is `3a06466d` (same package sources as `796367f9`); the
new wheel and [driver](benchmarks/examples/patch_binding.rs) are at
`3129430f`. Start with `PYTHONPATH` unset. Each wheel supplies its own
`feature_extraction.py`; the other Python modules come from the driver
checkout. Only the wrapper hash differs among the per-case evidence fields.

```sh
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" PYTHONHASHSEED=561 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  cargo run --locked --release -p sklearn-bench --features reference --example patch_binding -- \
  --baseline "$BEFORE" --extension "$AFTER" --threads 1 --rounds 10 \
  --repeats 7 --order-seed 561 --output target/patches-repeat.json
cargo xtask profile-summary target/patches-repeat.json
```

To inspect the [80-worker archive](docs/profiles/patches-3129430.json)
offline, run `cargo xtask profile-summary docs/profiles/patches-3129430.json`.

### Comparing two native builds

**Build each revision in its own directory.** Selecting a checkout with
`--manifest-path` tells Cargo which files to use. With a shared target,
older source timestamps can still make the other revision's executable
look current. In a [two-checkout test](https://github.com/dmoliveira/scikit-learn-in-rust/issues/370),
requesting A → B → A ran A three times.

Use fresh `--target-dir target/before` and `--target-dir target/after`
paths on the respective `cargo run` commands. If you set a separate Cargo
`build.build-dir`, isolate it as well. For `cargo xtask`, see the
[environment settings](CONTRIBUTING.md#local-checks). Freeze the first
worker outside both directories with `--save-worker`, then pass it as
`--baseline`. Keep the commit IDs with the report: distinct hashes identify
two binaries, but cannot tell you which source each came from.
The [digits example](docs/byte-neighbors.md#reproduce) includes both builds.

Use `cargo xtask profile-summary` to read a paired JSON report without
repeating the experiment. Try the [stacking trace](docs/bounded-folds.md#how-much-does-reusing-the-split-save)
where one change won three out of four pairs but lost on the overall median:

```sh
cargo xtask profile-summary docs/profiles/stacking-kfold.json
```

Read the **evidence** first. The command flags changed fields outside the
timings. It rejects incomplete or duplicated pairs, mismatched input or
index hashes where supplied, inconsistent trial and RSS summaries, and
identical build hashes. An extension comparison names the two libraries
and their shared driver separately. Some older reports store outcomes only once,
at the top level. In that case read the experiment's own agreement checks.
Per-worker fields ending in `_bytes` appear in a separate table. These
exact payload sizes must agree across rounds for each build. They exclude
allocator overhead and are distinct from sampled process memory.

**Does the faster build still win when it starts second?** For seeded
pairs, read *Baseline first* and *Current first*. Both divide baseline
time by current time. If baseline always takes 4 ms and current always
takes 1 ms, both columns read 4. The mixed *First / second* column reads
2.125, the median of 4 and ¼. That alone says nothing about a launch
penalty. Compare with the [opposite case](docs/sample-weights.md#does-launch-order-change-the-result)
where only launch position matters. A missing reversal leaves all three
columns unverified. A same-build control uses the labels *Slot A first*
and *Slot B first* and measures repeatability.

Each table gives one vote to each round. **Paired change** is the median
of `current − baseline` for the same job and round. It can differ from
subtracting the two medians. Check the lower / equal / higher counts
alongside the time, starting RSS, peak RSS and extra RSS. Extra RSS is
`peak − start` **in each worker**. Subtracting the median start from
the median peak can give a different answer. The command reads the
`builds` and `runs` format, not the Rust vs Python `report.json`.

**How can the faster build have a higher median time?** Look at the fit
with four parallel workers in the stacking trace. The two medians are
1,235.7401 and 1,259.6882 ms. Dividing those gives 0.9810. But the current
build finished first in three of the four matched rounds. The **time
ratio** column divides baseline by current *within each round*, then takes
the median: **1.0532**. Above 1 favors the current build. Each round
contributes one observation, regardless of the number of timed calls.

For runs with an `order_seed` and 10 or 12 rounds, the command also
checks the recorded order for each case. A block is two consecutive
rounds with opposite build order: `AB BA` or `BA AB`. If the recording
has been reordered, the ratios still pair by round, but an unverified
order gets no interval.

Brackets show the 2.5th and 97.5th percentiles of the median ratio after
resampling complete blocks with replacement. With five blocks there are
`5⁵ = 3,125` draws; with six, `6⁶ = 46,656`. The Rust command enumerates
them all, using linear interpolation between adjacent sorted medians.
Shorter and longer runs show the ratio alone. These percentiles describe
one machine and workload. Check the win counts too: if the first worker
always takes twice as long, every block has ratios 2 and 0.5. Their
midpoint is 1.25 even though **neither build wins more often**.

### Does a median need a full sort?

**No.** Reusing partitions won all 44 shuffled fits on the
[two hosted machines](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/50053849419).
On ordered data, the original sort won 16 of 22 Linux fits. The order
of the readings matters even when the requested percentiles are the same.

`RobustScaler` needs at most six ranks per feature: two for the median
and two neighbors for each percentile. First we tried selecting each
rank separately on the local M5:

| Training column | Full sort, ms | Separate selections, ms | Paired ratio [range] | Wins |
|---|---:|---:|---:|---:|
| Shuffled | 12.9797 | 7.4358 | 1.7227 [1.6610, 1.7375] | 10/10 |
| Repeated ticks and NaNs | 3.8167 | 5.6887 | 0.6681 [0.6648, 0.7012] | 0/10 |
| Ordered | 2.3264 | 7.2279 | 0.3233 [0.3120, 0.3297] | 0/10 |

The [first attempt](docs/profiles/robust-separate-167.json) kept
partitioning the same column. The [second](docs/profiles/robust-partition-167.json)
reads ordered columns directly. On shuffled readings a selected median
fixes a boundary: a search for a higher rank can skip the lower half.
Keep each selected position fixed and repeat on the remaining slice.
This won 28/30 fits, but the two query controls exposed an extra copy.
Letting the first arithmetic operation create its output won
[all 72 query pairs](docs/profiles/robust-copy-731.json) against that
intermediate build. Median paired savings ranged from 6.8 to 7.6 µs per batch.

**Full sort vs shared ranks.** The final comparison returns to the
original sort (`a982d77f` → `7a7c13b2`). These are native Rust times.
Each worker fits 65,538 × 17 readings. Forward and inverse each get
4,097 × 17 fresh inputs; the inverse never sees a forward result. Across
three patterns, both builds agree on all 102 fitted statistics and
417,894 query cells. The [scikit-learn check](docs/reliability/runs/robust-6b57fda.txt)
uses the same inputs and also checks adjusted percentiles and
[sparse zeros](docs/scaling.md#can-one-missing-zero-change-a-score) after reload.

Above 1 favors shared ranks. The two seeds change **launch order**,
not the data. Each range resamples [reversed blocks](#comparing-two-native-builds)
within one schedule. Wins count faster fits across both schedules.

| Host · raw schedules | Training | Seed 167 · ratio [range] | Seed 731 · ratio [range] | Wins |
|---|---|---:|---:|---:|
| Linux Xeon [167](docs/profiles/robust-linux-167.json) / [731](docs/profiles/robust-linux-731.json) | Shuffled | 3.6239 [3.6027, 3.6348] | 3.6270 [3.6051, 3.6311] | 22/22 |
| Linux Xeon | Repeated ticks and NaNs | 1.0623 [1.0608, 1.0630] | 1.0580 [1.0575, 1.0608] | 22/22 |
| Linux Xeon | Ordered | 0.9986 [0.9975, 0.9994] | 0.9972 [0.9966, 0.9977] | 6/22 |
| macOS virtual M1 [167](docs/profiles/robust-macos-167.json) / [731](docs/profiles/robust-macos-731.json) | Shuffled | 2.5071 [2.2901, 2.9900] | 2.3056 [2.1171, 2.5076] | 22/22 |
| macOS virtual M1 | Repeated ticks and NaNs | 0.9287 [0.8809, 0.9964] | 0.9509 [0.7293, 1.1490] | 7/22 |
| macOS virtual M1 | Ordered | 0.8965 [0.8472, 1.0906] | 1.0400 [0.9503, 1.1516] | 10/22 |
| Local M5 Pro [167](docs/profiles/robust-m5-167.json) / [731](docs/profiles/robust-m5-731.json) | Shuffled | 2.7437 [2.6851, 2.7967] | 2.8310 [2.6895, 2.9353] | 22/22 |
| Local M5 Pro | Repeated ticks and NaNs | 1.1150 [1.0566, 1.1562] | 1.1342 [1.0960, 1.2030] | 18/22 |
| Local M5 Pro | Ordered | 1.2084 [1.1459, 1.2668] | 1.2071 [1.1252, 1.3740] | 21/22 |

**How large is the difference?** On Linux the first shuffled fit fell
from 32.5261 to 8.9675 ms. Its paired saving was 23.5572 ms. The two
ordered losses cost 7.7 and 15.7 µs per fit. On the virtual M1 both
ordered ranges include 1. With repeated ticks on the second schedule,
the separate medians fell from 8.7477 to 8.6273 ms, yet **only 5/12
pairs won** and the paired cost was +0.4356 ms.

**Query controls.** The queries are identical across training patterns.
On Linux, the ordered forward ratios were 1.0042 and 1.0039, but the
second ordered inverse lost 10/12 pairs. On the virtual M1 both ordered
query phases lost on the first schedule and were inconclusive on the
second. On M5 the shuffled forward transform lost 15/22 pairs, costing
1.9 and 0.6 µs per batch. Its ordered inverse also lost on the second
schedule, `0.9742 [0.9654, 0.9782]`.

**Memory.** Extra fit RSS rose on every host: by 64 KiB on Linux,
64–120 KiB on the virtual M1 and 112 KiB on M5. A smaller increment
can still mean a larger peak. For repeated ticks on the first M1
schedule, the forward pass started at 13.992 → 15.320 MiB. Its extra
RSS fell from 0.547 to 0.031 MiB, but the peak rose from 14.602 to
15.352 MiB. The [follow-up](#can-one-pass-keep-two-roundings) tests
the fit buffer and query passes separately.

```sh
cargo xtask profile-robust --check
cargo xtask reference preprocessing_reference
cargo xtask profile-robust target/robust
```

The first command replays this study and its follow-up offline. The last
needs the two commits, cached crates and a new output directory. It isolates both builds,
checks the worker hashes and launches **132 fresh processes**, one Rayon
thread each, with seven timed calls per phase after a memory pass.
`cargo xtask profile-summary target/robust/robust-167.json`
checks one recording and shows the order splits and all three RSS measures.

### Can one pass keep two roundings?

**Yes.** The packed loop won all 132 query pairs on Linux and 115/132
on the virtual M1. [Both hosts](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/50057796656)
matched every fitted statistic and every forward and inverse result.
One M1 comparison was sensitive to which build ran first.

Fit `RobustScaler` on −6, −3 and 0. Its median is −3 and its divisor
is 3. A new 4 scores `7 / 3`. Computing `7 × (1 / 3)` instead rounds
one step lower. Going back from a score of `1 + ε`, where `ε = 2⁻⁵²`,
gives `(1 + ε) × 3 − 3`. Rounding the product first gives `4ε`; a
fused multiply-add gives `3ε`. The [layout test](tests/robust_scaling.rs)
checks both examples, missing readings and signed zeros.

The new loop reads a packed row once and writes the result of the
**two separate operations**. Single columns, strided views and queries
with one operation disabled keep their original paths. Compare the two
passes (`e2f907ec`) with one (`fca8e4d8`) on the same 4,097 × 17 query
batches as [the fit study](#does-a-median-need-a-full-sort). Ratios
above 1 favor the packed loop. The seeds change launch order only.

**Linux EPYC.** The median paired savings were 37.9–42.1 µs forward
and 30.8–31.3 µs inverse. On the first shuffled batch the medians
fell from 108.6 to 68.9 µs forward, and from 74.2 to 43.0 µs inverse.
This run used a different CPU from the earlier Linux fit study.

| Linux · operation | Training | [Seed 167](docs/profiles/robust-packed-linux-167.json) · ratio [range] | [Seed 731](docs/profiles/robust-packed-linux-731.json) · ratio [range] | Wins |
|---|---|---:|---:|---:|
| Forward | Shuffled | 1.5683 [1.5576, 1.6043] | 1.5941 [1.5820, 1.6012] | 22/22 |
| Forward | Repeated ticks and NaNs | 1.5991 [1.5814, 1.6126] | 1.5511 [1.5223, 1.6195] | 22/22 |
| Forward | Ordered | 1.6174 [1.6072, 1.6397] | 1.5636 [1.5577, 1.5736] | 22/22 |
| Inverse | Shuffled | 1.7242 [1.7197, 1.7259] | 1.7179 [1.7086, 1.7328] | 22/22 |
| Inverse | Repeated ticks and NaNs | 1.7219 [1.7179, 1.7321] | 1.7208 [1.7170, 1.7266] | 22/22 |
| Inverse | Ordered | 1.7293 [1.7248, 1.7332] | 1.7213 [1.7146, 1.7308] | 22/22 |

**Virtual M1.** Eleven of twelve ranges clear 1. For the ordered
forward pass on seed 731, the ratio was 1.1583 when the original
ran first and 0.6767 when the packed loop ran first. The combined
range crosses 1. Treat that comparison as inconclusive.

| macOS · operation | Training | [Seed 167](docs/profiles/robust-packed-macos-167.json) · ratio [range] | [Seed 731](docs/profiles/robust-packed-macos-731.json) · ratio [range] | Wins |
|---|---|---:|---:|---:|
| Forward | Shuffled | 1.2124 [1.1795, 1.2334] | 1.2560 [1.1585, 1.3091] | 21/22 |
| Forward | Repeated ticks and NaNs | 1.1308 [1.0553, 1.2207] | 1.1896 [1.0841, 1.2286] | 20/22 |
| Forward | Ordered | 1.1959 [1.1434, 1.2192] | 1.0851 [0.8726, 1.1816] | 17/22 |
| Inverse | Shuffled | 1.1980 [1.1452, 1.4036] | 1.1661 [1.1038, 1.2360] | 18/22 |
| Inverse | Repeated ticks and NaNs | 1.1470 [1.0970, 1.1967] | 1.1839 [1.1489, 1.2234] | 18/22 |
| Inverse | Ordered | 1.1334 [1.1230, 1.1727] | 1.1445 [1.0759, 1.1920] | 21/22 |

**Local M5 Pro.** The packed loop saved 5.7–6.3 µs per batch and
won 63/66 forward and 65/66 independent inverse pairs.

| M5 Pro · operation | Training | [Seed 167](docs/profiles/robust-packed-m5-167.json) · ratio [range] | [Seed 731](docs/profiles/robust-packed-m5-731.json) · ratio [range] | Wins |
|---|---|---:|---:|---:|
| Forward | Shuffled | 1.3080 [1.2940, 1.3213] | 1.2883 [1.2867, 1.2962] | 20/22 |
| Forward | Repeated ticks and NaNs | 1.3025 [1.2826, 1.3142] | 1.2994 [1.2948, 1.3061] | 22/22 |
| Forward | Ordered | 1.3070 [1.3056, 1.3092] | 1.3077 [1.3020, 1.3087] | 21/22 |
| Inverse | Shuffled | 1.3250 [1.3146, 1.3494] | 1.3136 [1.2983, 1.3258] | 21/22 |
| Inverse | Repeated ticks and NaNs | 1.3146 [1.2375, 1.3351] | 1.3005 [1.2786, 1.3262] | 22/22 |
| Inverse | Ordered | 1.3040 [1.2924, 1.3143] | 1.3115 [1.3062, 1.3323] | 22/22 |

**Fit control.** Even with identical fit source, the first M1 schedule
lost 6/10 fits on repeated ticks: `0.9429 [0.9411, 0.9950]`, an extra
0.6073 ms. That slowdown costs about as much as 132 forward batches
save on the same inputs. On M5, shuffled fits cost an extra 0.1227 ms
on the first schedule, `0.9709 [0.9419, 0.9890]`. Both second ranges
cross 1. Conversely, the packed build won 22/22 repeated fits on
Linux. This is why the performance claim is limited to queries.

**Memory.** Paired extra query RSS was unchanged on Linux and within
8 KiB on M5. On M1 it usually rose 16 KiB. For the first inverse on
repeated ticks it fell 384 KiB, yet the peak **rose** 80 KiB. That
phase started 440 KiB higher. These are separate paired medians.

**Why keep the growing fit buffer?** A column of 65,538 values just
exceeds a power of two. Can we avoid a final allocation by reserving
space only for stored entries? Two M5 experiments compared that idea
with `e2f907ec`. Each saved memory but lost 58 of 66 fits, including
every ordered pair. We kept the original fit.

| Rejected change | Extra fit RSS saved | Ordered ratio · 167 | Ordered ratio · 731 |
|---|---:|---:|---:|
| Reserve per column (`20d85cd5`) | 48–64 KiB | [0.8249](docs/profiles/robust-reserve-m5-167.json) | [0.8062](docs/profiles/robust-reserve-m5-731.json) |
| Size from the first column, then filter (`fde30bdd`) | 80 KiB | [0.8407](docs/profiles/robust-first-m5-167.json) | [0.8824](docs/profiles/robust-first-m5-731.json) |

```sh
cargo xtask profile-robust --check
cargo xtask profile-robust --packed target/robust-packed
```

Use a new directory for a fresh comparison. Each schedule reuses the
same two frozen workers. The checker verifies the original input,
answer and launch fingerprints before calculating ratios.

### Does clipping save a pass?

Yes, but saving a pass can still cost time. Fit `MinMaxScaler` on 10 and
14. For a reading of 16 the ordinary score is 1.5. The older build wrote
1.5 and a second pass replaced it with 1. The newer build can write 1
directly. In the [hosted experiment](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/50033382126)
it won **all 44 column-major clipping pairs**. For packed rows the answer
depended on the machine.

Each cell gives two median **baseline/current** time ratios, first
10 rounds (seed 497), then 12 (seed 167). Above one favors current.
Read across one row before comparing operations.

| Layout | Operation | Linux EPYC | macOS virtual M1 | Local M5 Pro |
|---|---|---:|---:|---:|
| Rows | Fit | 1.0089 / 1.0054 | 1.0032 / 0.9760 | 1.0024 / 1.0014 |
| Rows | Transform | 1.4324 / 1.4672 | 1.3893 / 1.2489 | 1.4962 / 1.5079 |
| Rows | Transform and clip | **1.0908 / 1.0875** | **1.0833 / 0.9643** | **0.7290 / 0.7386** |
| Rows | Inverse | 1.4011 / 1.3798 | 1.2649 / 1.4132 | 1.4482 / 1.5202 |
| Columns | Fit | 1.9773 / 2.0003 | 4.5077 / 4.4268 | 5.1698 / 5.4115 |
| Columns | Transform | 1.8038 / 1.8054 | 2.4247 / 2.6205 | 12.0860 / 13.0665 |
| Columns | Transform and clip | 1.9310 / 1.9071 | 3.2745 / 2.8400 | 9.9886 / 10.4922 |
| Columns | Inverse | 2.0066 / 1.9738 | 2.6385 / 2.6427 | 12.7439 / 11.6904 |

- **Row clipping:** Linux won 21/22 pairs with [block ranges](#comparing-two-native-builds)
  [1.0862, 1.1126] and [1.0740, 1.1084]. The M1 split 11/22; both
  ranges crossed one. In its first run, launching the old build first
  or second gave ratios of 1.1913 and 0.8482. The local M5 lost 22/22,
  adding 0.548 and 0.520 ms per batch. [Try a different row traversal](#can-two-single-pass-loops-take-different-times).
- **Row fit:** no consistent gain. In the second M1 recording the new
  fit won only 3/12, adding 16.5 µs per batch, ratio 0.9760 [0.8583, 0.9943].
- **Columns:** all four operations won every hosted pair. The comparison
  includes both the changed affine arithmetic and the new memory traversal.

Raw trials, Rust 1.100.1 on 17 December 2026:
Linux [497](docs/profiles/extrema-linux-497.json) / [167](docs/profiles/extrema-linux-167.json) ·
virtual M1 [497](docs/profiles/extrema-macos-497.json) / [167](docs/profiles/extrema-macos-167.json) ·
local M5 [497](docs/profiles/extrema-m5-497.json) / [167](docs/profiles/extrema-m5-167.json).

**Why separate the layouts?** With 65,537 rows, moving one column to
the right advances one `f64` in row-major storage and 65,537 in
column-major storage. The new implementation walks packed columns and
keeps that order in its output. Timing each inverse on its own forward
output would give the two builds different strides. The
[Rust worker](benchmarks/examples/extrema.rs) instead builds the scores
independently in each order. Both inverses get **1.5** in the example,
not the [clipped score](docs/fitted-state.md#can-the-inverse-recover-a-clipped-reading).

The 32,771 training rows and 65,537 probes each have 33 features. One
column is constant, another starts at 10¹⁵. Training uses even ticks
and probes use odd ticks in units of 1/2,048 of the divisor.
[`extrema_disjoint_ticks`](proofs/Streaming.lean) proves the two grids
are disjoint in exact arithmetic. At 10¹⁵ the tick is 0.125, exactly
one binary64 step. Of 2,162,721 probes across all columns, 540,681 fall
below zero and 540,680 exceed one on the score scale.

**Reproduce.** Replay archived samples offline, or choose a new directory
to measure the two historical revisions on your machine. The latter needs
both commits in local Git history and the locked crates cached.

```sh
cargo xtask profile-extrema --check
cargo xtask profile-extrema target/layouts
cargo xtask profile-summary target/layouts/extrema-497.json
```

The [driver](tools/src/profile_summary/extrema/run.rs) exports
[`7947be42`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/7947be428c621926291adf25a0a84bc769539bfe)
and [`c1db66d7`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/c1db66d764d7c43c3a1217ee80d71d83ed93a7cd)
into isolated build directories, supplies the same example and freezes
both executables. Each run uses one Rayon thread. Per machine, 352
fresh processes each run a memory pass and time seven calls (2,464
total). The [replay](tools/src/profile_summary/extrema.rs) checks launch
order, fingerprints, strides and [integer-derived answers](tools/src/profile_summary/extrema/grid.rs)
before calculating ratios. On Linux at seed 497, row clipping started
at 27.836 → 27.840 MiB and peaked at 44.406 → 44.410 MiB. Both added
16.570 MiB: the second pass reused the output. Sampling every 0.5 ms
can miss brief peaks. [Run on Linux and macOS](.github/workflows/extrema.yml).

### Can two single-pass loops take different times?

Yes. Contiguous slices won **44/44 hosted row-clipping pairs** and
22/22 local pairs. Both loops compute `score = reading * scale + offset`
and clip it before writing. The [baseline](https://github.com/dmoliveira/scikit-learn-in-rust/commit/b0720b1afdc14a4b7d343fdb69a41fa6c3595946)
broadcasts two parameter vectors over the matrix. The [candidate](https://github.com/dmoliveira/scikit-learn-in-rust/commit/9f7941d9a504f4d069e253b6c836d46f716265f7)
walks four contiguous slices: the input row, scale, offset and output
row. Each starts at column zero again for the next observation. The
[tests](tests/preprocess.rs) cover a short last lane, signed zero,
overflow, NaNs and reversed inputs. Columns and strided rows use the
existing paths.

**Why keep the two roundings?** Fit on 10¹⁵ and 10¹⁵ + 3. At 10¹⁵ + 1,
subtracting first gives about 0.3333. Multiplying first and then adding
the offset gives 0.3125. Both lie inside the interval, so clipping
cannot hide the difference. The [continuation check](benchmarks/tests/continuation_reference/numeric.rs)
compares both layouts with scikit-learn after a restart.

The [first trial](https://github.com/dmoliveira/scikit-learn-in-rust/issues/502#issuecomment-7803429428)
only changed the bounds check. Its row-clipping ratio was 1.0004
[0.9785, 1.0134] with 5/10 wins, so we dropped it. The table below uses
fresh builds of the **two single-pass loops** with the same probes and
launch orders as above. Above one favors contiguous slices.

| Host and seed | Row clipping, ms | Paired ratio [block range] | Wins | Baseline first / current first | Column clipping ratio |
|---|---:|---:|---:|---:|---:|
| Linux EPYC [497](docs/profiles/extrema-packed-linux-497.json) | 2.1161 → 1.7677 | 1.2126 [1.1565, 1.2446] | 10/10 | 1.2329 / 1.1924 | 1.0019 |
| Linux EPYC [167](docs/profiles/extrema-packed-linux-167.json) | 2.1094 → 1.7757 | 1.1821 [1.1708, 1.1914] | 12/12 | 1.1725 / 1.1926 | 0.9983 |
| Virtual M1 [497](docs/profiles/extrema-packed-macos-497.json) | 3.8389 → 2.6001 | 1.5681 [1.5167, 1.6220] | 10/10 | 1.5798 / 1.4706 | 0.9952 |
| Virtual M1 [167](docs/profiles/extrema-packed-macos-167.json) | 4.1376 → 2.6952 | 1.5113 [1.5017, 1.7872] | 12/12 | 1.5221 / 1.5108 | 0.9967 |
| M5 Pro [497](docs/profiles/extrema-packed-m5-497.json) | 1.5155 → 0.7046 | 2.1411 [2.1313, 2.1762] | 10/10 | 2.1340 / 2.1482 | 0.9931 |
| M5 Pro [167](docs/profiles/extrema-packed-m5-167.json) | 1.5073 → 0.7075 | 2.1467 [2.1041, 2.1754] | 12/12 | 2.1426 / 2.1510 | 1.0044 |

The [hosted comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/50037456186)
saved a paired median 0.3751 and 0.3234 ms per Linux batch, and 1.4563
and 1.4784 ms per M1 batch. On the local M5 Pro the savings were 0.8065
and 0.8041 ms. Compare within each run: Linux used an EPYC 9V74 here
and a 9V45 in the original experiment.

- **Controls.** All six column clipping ranges included one. The unchanged
  Linux row inverse went from 1.0022 [1.0011, 1.0038] to 0.9979
  [0.9912, 0.9988] between seeds, a 4.1 µs loss on the second seed.
  All 14 other ranges on each Apple host included one.
- **Memory.** The median paired change in extra RSS for row clipping was
  zero except on the second M1 run (+0.047 MiB). There, starting RSS
  fell by 0.102 MiB and peak RSS fell by 0.062 MiB in paired medians.
  A lower peak can accompany a larger increase from the starting point.

`cargo xtask profile-extrema --check` replays all twelve recordings.
Use a fresh directory for a new comparison:

```sh
cargo xtask profile-extrema --packed target/packed
cargo xtask profile-summary target/packed/extrema-497.json target/packed/extrema-167.json
```

### Does copying a fitted model need a file format?

No. Python's `copy.deepcopy` can clone an owned Rust value directly.
Previously it encoded that value as bytes and decoded it again. A streaming
`Ridge` keeps a square matrix so it can [learn from the next batch](docs/fitted-state.md).
With 1,024 features that matrix alone holds 8 MiB of numbers.

The [matched run](docs/profiles/fitted-copy.json) timed copies of an
already-fitted model, with a protocol-5 pickle round trip as a control.
Direct copies were faster in **18 of 18 pairs**. The control had mixed
timing and **higher extra RSS in all 18 pairs**.

| Operation | Features | Median ms, before → after | Paired Δ ms | Faster / 6 | Peak MiB | Extra MiB |
|---|---:|---:|---:|---:|---:|---:|
| Deep copy | 8 | 0.0219 → 0.0086 | −0.0130 | 6 | 41.45 → 41.27 | 0.14 → 0.02 |
| Deep copy | 128 | 0.3571 → 0.0127 | −0.3452 | 6 | 45.81 → 45.50 | 0.32 → 0.02 |
| Deep copy | 1,024 | 20.9226 → 0.2069 | −20.6933 | 6 | 101.88 → 83.59 | 10.22 → 0.03 |
| Pickle | 8 | 0.0316 → 0.0324 | +0.0010 | 3 | 41.41 → 41.60 | 0.17 → 0.25 |
| Pickle | 128 | 0.3951 → 0.3955 | −0.0535 | 4 | 46.00 → 45.91 | 0.40 → 0.52 |
| Pickle | 1,024 | 23.9112 → 24.5063 | +0.5290 | 2 | 95.84 → 103.20 | 4.22 → 19.65 |

The widest pickle peaked higher in all six pairs, although its starting
RSS was about 8 MiB lower. The saved bytes matched exactly at every width
(1,398, 152,499 and 9,473,599 bytes). [Changing just the importer](#can-importing-a-library-change-the-memory-result)
made the wide comparison much closer.
RSS includes allocator reuse; the 0.5 ms sampler can miss short peaks.
In particular, 0.03 MiB of extra RSS does **not** mean an 8 MiB matrix
fits in 30 KiB.

The [Rust driver](benchmarks/examples/fitted_copy.rs) fits 2,049 rows,
copies the model and checks predictions on 127 independently generated
rows. Updating the copy with another 67 rows must change its predictions
and leave the original alone. Feeding the original the same batch must
then reproduce the updated predictions bit for bit. All 72 workers passed.
Each sampled RSS once before seven timed calls (504 total); `rows_per_second`
counts copies per second. Both case and build order reverse each round.

**Reproduce.** Use the [pinned environment](benchmarks/requirements.txt)
from `cargo xtask reference selection_reference`. Run the first two commands
at `e6b03e3`, the rest at `e24590a` with the first library still available.
Use `.so` on Linux. The `snapshot` profile inherits release settings and
keeps this extension separate from the CV benchmark. Choose new output paths.

```sh
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --config 'profile.snapshot.inherits="release"' --profile snapshot --locked -p sklearn-rust-python
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example fitted_copy -- --extension target/snapshot/lib_native.dylib --save-worker target/fitted-reducer.dylib
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --config 'profile.snapshot.inherits="release"' --profile snapshot --locked -p sklearn-rust-python
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 target/release/examples/fitted_copy --extension target/snapshot/lib_native.dylib --baseline target/fitted-reducer.dylib --rounds 6 --repeats 7 --threads 1 --output target/fitted-copy.json
```

Read the archive with `cargo xtask profile-summary docs/profiles/fitted-copy.json`
on current `main`. Recorded 16 December 2026 on Apple M5 Pro, macOS 26.4.1
arm64, Rust 1.100.1, CPython 3.12.16 and NumPy 2.3.5.

### Can importing a library change the memory result?

Yes. The old driver read the whole extension into a temporary buffer to
check its hash. The two libraries are 8,361,216 and 8,415,072 bytes.
They straddle the size of the Ridge matrix (8,388,608 bytes). Although
the buffer was gone before training, the allocator could reuse its pages.
The [new importer](benchmarks/src/binding.rs) copies and hashes the same
bytes in 64 KiB chunks before importing either library.

The [bounded replay](docs/profiles/fitted-copy-bounded.json) kept both
extensions, Python sources, inputs and call counts fixed. With 1,024
features the median starting RSS for the two pickle workers was now
83.28 and 83.34 MiB. Peak and extra RSS each went up in three pairs and
down in three. The original six higher peaks no longer repeated. The
**small** control still showed a difference: extra RSS rose in all six
8-feature pairs (0.17 → 0.25 MiB) and four of six 128-feature pairs
(0.41 → 0.47 MiB).

**Hold the model fixed.** In a [24-worker cross-check](docs/profiles/fitted-import.json)
we switched **drivers** on the same library and reversed the order each
round. On the earlier library alone, starting RSS fell from 91.52 to
83.55 MiB and the peak **rose** from 95.23 to 102.35 MiB in all six
pairs. On the later library, peaks went both ways (103.69 → 103.82 MiB).
This isolates the effect of the importer. It doesn't establish which
individual allocation reused a page. See the [Rust replay](https://github.com/dmoliveira/scikit-learn-in-rust/issues/307#issuecomment-7758289248).

Direct copies were again faster in 18 of 18 pairs. At 1,024 features
they took 22.39 → 0.22 ms, with peaks of 102.32 → 83.35 MiB. These are
comparisons **within** each run. Different runs had different loads.

**Where is the memory used?** In a [separate run](docs/profiles/fitted-pickle-split.json),
each save or load got its own fresh process. For `dumps`, the driver
only restored the result **after** measurement. For `loads`, it had
already built the input bytes before taking the starting RSS. The
[native reducer](bindings/src/state.rs) copies its CBOR buffer into a
Python `bytes` object; on load it reads a borrowed byte slice and builds
checked, owned statistics.

| 1,024 features | Start MiB | Peak MiB | Extra MiB | Higher extra / 6 | Median ms |
|---|---:|---:|---:|---:|---:|
| Round trip, original importer | 91.56 → 83.55 | 95.84 → 103.20 | 4.22 → 19.65 | 6 | 23.91 → 24.51 |
| Round trip, bounded importer | 83.28 → 83.34 | 102.58 → 102.68 | 19.27 → 19.30 | 3 | 21.24 → 22.78 |
| Save only, bounded | 83.48 → 83.35 | 94.41 → 93.66 | 10.95 → 10.62 | 3 | 12.26 → 11.18 |
| Load only, bounded | 94.43 → 93.90 | 103.12 → 102.89 | 9.36 → 9.49 | 4 | 21.47 → 19.92 |

The arrows compare the same two **extensions** in each row. Don't add
the separate timings or peaks: the workers have different starting
allocations. Load-only extra RSS rose in all 12 narrow pairs, by median
paired differences of 0.047 MiB at 8 features and 0.039 MiB at 128.
Other processes were active; the fifth round included wide worker
medians above 150 ms. All rounds are included. The unchanged control
doesn't establish a pickle speedup.

**Reproduce.** Keep both libraries from the [first run](#does-copying-a-fitted-model-need-a-file-format).
Build the driver at `ab8b806` for the bounded replay, then at `6feb01c`
for the split run. Run the last command from the first run each time,
choosing a new `--output` and adding `--split-pickle` for the second.
All 216 workers across the three reports matched on input hashes, saved
bytes and predictions before and after the next batch.

```sh
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-bench --features reference --example fitted_copy
cargo xtask profile-summary docs/profiles/fitted-copy.json docs/profiles/fitted-copy-bounded.json docs/profiles/fitted-pickle-split.json
cargo xtask profile-summary docs/profiles/fitted-import.json
```

### Does the first load cost more memory?

At 8 and 128 features the first load added more RSS than the second
in **23 of 24** same-extension pairs. In the [first-use control](docs/profiles/fitted-load-control.json)
the newer extension added more RSS than the earlier one in **10 of 12** narrow pairs on the
first load. When each worker loaded and dropped one copy before starting
the sampler, that difference disappeared: **six lower, six tied**. But
the newer extension still peaked higher in **10 of 12** warmed pairs.
At 128 features its starting RSS was higher in every warmed pair.

Each arrow compares the [same two extensions](#does-copying-a-fitted-model-need-a-file-format).
“Load” is the call sampled for memory. Timing always uses seven **later**
calls per worker. Growth is measured from that worker's own start. Δ is
the median of the six paired differences in growth, in KiB.

| Features | Load | Start MiB | Peak MiB | Growth MiB | Δ KiB | Higher growth / 6 | Median ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 33.02 → 33.08 | 33.09 → 33.19 | 0.063 → 0.109 | +48 | 6 | 0.0140 → 0.0128 |
| 8 | 2 | 33.19 → 33.26 | 33.20 → 33.26 | 0.016 → 0 | −8 | 0 | 0.0131 → 0.0129 |
| 128 | 1 | 37.67 → 37.58 | 37.80 → 37.83 | 0.141 → 0.219 | +72 | 4 | 0.2605 → 0.2359 |
| 128 | 2 | 37.64 → 37.80 | 37.70 → 37.83 | 0.016 → 0 | −8 | 0 | 0.2472 → 0.2353 |
| 1,024 | 1 | 94.01 → 93.41 | 103.01 → 101.68 | 8.891 → 8.109 | +40 | 5 | 19.3456 → 16.0974 |
| 1,024 | 2 | 102.03 → 102.90 | 111.35 → 112.00 | 8.516 → 8.016 | 0 | 1 | 15.7438 → 16.3765 |

**Compare down the rows instead.** At 1,024 features the second load
started and peaked higher in all 12 same-extension comparisons. Median
paired peak increases were 8.05 and 9.13 MiB. The
[longer run](#does-memory-keep-growing-after-a-copy-is-dropped) follows
the same payload through 128 drops.
Zero measured growth can mean reuse or a missed short peak. The wide
timings went both ways; neither extension changed its pickle code.

**Repeat.** Keep both libraries from the first run. Build `fitted_copy`
at `db571a9` and add `--load-control` to the original comparison command
with a fresh output path. Run `cargo xtask profile-summary docs/profiles/fitted-load-control.json`
to check the archive. All 72 fresh workers matched the earlier input,
saved bytes and predictions before and after the next batch. Worker and
case order reversed each round. All 504 timed calls are included.

### Does memory keep growing after a copy is dropped?

**It leveled off, but only after a large increase.** The [new reader](#how-much-does-the-new-ridge-reader-save)
avoids most of that increase. In the original study at 1,024 features,
post-drop RSS grew from about 94 MiB to 579 MiB by drop 64. In each of
the 12 long runs, every reading from drop 64 through 128 fell within a
4 MiB band. Each ended 4 MiB below its own reading at drop 64.

The [recorded traces](docs/profiles/fitted-load-drops.json) follow one
process at a time. The original Ridge and its 9,473,599-byte pickle stay
in memory. **Live** is a reading just before releasing a loaded copy.
**After drop** is a second reading after a weak reference confirms that
the Python wrapper is gone. Each column shows the median of six workers
on the [same Mac and two extensions](#does-copying-a-fitted-model-need-a-file-format).

| Copy | Earlier live MiB | Earlier after drop MiB | Newer live MiB | Newer after drop MiB |
|---:|---:|---:|---:|---:|
| Before loading | — | 94.58 | — | 94.31 |
| 1 | 102.91 | 102.92 | 102.84 | 102.85 |
| 2 | 111.69 | 111.69 | 111.19 | 111.19 |
| 8 | 160.98 | 160.98 | 160.52 | 160.52 |
| 32 | 354.94 | 354.94 | 353.94 | 353.94 |
| 64 | 587.39 | 579.39 | 586.49 | 578.49 |
| 128 | 575.39 | 575.39 | 574.49 | 574.49 |

At 8 features the post-drop readings stayed flat from drop 8 through
128 in all 12 runs. At 128 features the largest range over that interval
was 320 KiB. A dead wrapper tells us about object lifetime. RSS also
counts memory available for reuse. [What accounts for the increase?](#can-a-buffer-reproduce-the-increase)

**What did the next call cost?** Fresh workers profiled loads 1, 2 and
129 with the 0.5 ms sampler. At 1,024 features, median extra RSS on load
129 was zero for both extensions, although their median peaks were still
575.43 and 574.55 MiB. In 11 of 12 worker pairs, the median of seven
subsequent calls was slower after 128 drops than after one. Across rounds,
median times rose from 15.29 to 16.16 ms and from 15.07 to 16.52 ms.

**Repeat.** Keep both [frozen libraries](#does-copying-a-fitted-model-need-a-file-format)
and build the driver at `1528b5c`. Six rounds alternated case and
extension order. All 108 workers matched the earlier input, pickle and
predictions before and after the next batch. All 4,644 weak references
cleared without forced collection. The 756 timed calls exclude tracing.

```sh
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-bench --features reference --example fitted_copy
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 target/release/examples/fitted_copy --extension target/snapshot/lib_native.dylib --baseline target/fitted-reducer.dylib --load-after 0,1,128 --rounds 6 --repeats 7 --threads 1 --output target/fitted-load-drops.json
cargo xtask profile-summary docs/profiles/fitted-load-drops.json
```

### Can a buffer reproduce the increase?

Yes. A Rust vector that grew from 1 to 8 MiB reproduced most of the
increase **without decoding a model**. Reserving 8 MiB up front gave
zero post-drop growth in all 12 wide buffer controls. Both vectors
received the same 1,048,576 numbers in the same order.

Why start at 1 MiB? The saved Ridge scatter matrix contains a sequence
of `f64` values. The ordinary `Vec` reader in serde 1.0.230
[caps its initial reservation](https://docs.rs/crate/serde_core/1.0.230/source/src/private/size_hint.rs)
at 1 MiB, even when the sequence announces its length. The two paths
use the same reservation at 8 and 128 features. Neither narrow buffer
control grew by more than 144 KiB.

In the [control run](docs/profiles/fitted-drop-controls.json), each worker
kept the original Ridge and saved bytes resident. **Growth** is the
change from the start to just after drop 128, calculated within each
worker. **Next peak** samples one subsequent `pickle.loads` in that
worker, regardless of which control ran first. Values are medians in
MiB over six rounds at 1,024 features.

| Released 128 times | Earlier growth | Newer growth | Earlier next peak | Newer next peak |
|---|---:|---:|---:|---:|
| Loaded model | 480.73 | 480.63 | 575.35 | 575.47 |
| Deep copy | 506.73 | 0.05 | 600.94 | 102.97 |
| Growing buffer | 468.56 | 468.63 | 575.55 | 576.34 |
| Fully reserved buffer | 0 | 0 | 102.77 | 102.87 |

The two extensions differ in [how they deep-copy a model](#does-copying-a-fitted-model-need-a-file-format).
Only the earlier one encodes and decodes the matrix for a deep copy.
The buffer experiment isolates the reservation choice on this host.
RSS alone cannot identify the owner of every remaining page.

**Repeat.** Build `fitted_copy` at `5f685bc`. Use the same two libraries
and command as above, replacing `--load-after 0,1,128` with
`--load-after 128 --drop-controls` and choosing a fresh output path.
All 144 workers matched the earlier inputs, saved bytes and predictions
on both sides of the update. The 18,432 drops included 9,216 model
wrappers, all released. The 1,008 timed calls measure loads only.
Read the **Total Δ MiB** column in
`cargo xtask profile-summary docs/profiles/fitted-drop-controls.json`
on current `main`.

### How much does the new Ridge reader save?

After 128 loads and drops at 1,024 features, the next load peaked at
**94.51 MiB instead of 574.69 MiB**. The following loads took **4.45
instead of 12.57 ms**. All 18 wide pairs had lower peaks and faster
loads. The [new reader](bindings/src/state.rs) uses `minicbor-serde`
to decode typed values from a slice. The [matrix reader](src/matrix_state.rs)
reserves up to 8 MiB for the matrix. The writer still produces the
same bytes, including shorter encodings of exactly representable floats.

| Features | Prior drops | Peak MiB, old → new | Subsequent load ms, old → new | Faster / 6 | Lower peak / 6 |
|---:|---:|---:|---:|---:|---:|
| 8 | 0 | 33.81 → 33.59 | 0.0150 → 0.0123 | 5 | 3 |
| 8 | 1 | 33.48 → 33.70 | 0.0126 → 0.0107 | 6 | 1 |
| 8 | 128 | 33.83 → 33.66 | 0.0107 → 0.0092 | 5 | 5 |
| 128 | 0 | 38.33 → 38.30 | 0.2152 → 0.0806 | 6 | 4 |
| 128 | 1 | 38.38 → 38.16 | 0.1660 → 0.0770 | 6 | 5 |
| 128 | 128 | 38.43 → 38.31 | 0.1672 → 0.0837 | 6 | 4 |
| 1,024 | 0 | 103.23 → 94.06 | 11.9079 → 4.4740 | 6 | 6 |
| 1,024 | 1 | 112.08 → 94.48 | 11.2219 → 4.4795 | 6 | 6 |
| 1,024 | 128 | 574.69 → 94.51 | 12.5675 → 4.4491 | 6 | 6 |

**Read the [measurements](docs/profiles/fitted-gram-typed.json).** Each
column reports medians over six rounds on the same shared Mac. At 8
features, peaks rose in 9 of 18 pairs. At 1,024, median post-drop growth
after 128 cycles fell from 480.35 MiB to 160 KiB. Extra RSS **during**
the next call was zero at the median on both builds. The starting RSS
captures almost the entire difference. The 0.5 ms sampler can miss short
peaks. Larger matrices and streams without a length can still reallocate.

**Repeat.** Use `5946934` and `246c2c1` in the [procedure below](#can-ridge-reserve-its-matrix-in-one-step).
Run `cargo xtask profile-summary docs/profiles/fitted-gram-typed.json` for
the paired differences and traces. All 4,644 weak references cleared,
and the 108 workers agreed on every input, pickle and prediction hash
before and after the next batch.

### Can Ridge reserve its matrix in one step?

Yes, provided the reader knows the sequence length and the matrix fits
the reservation. [The first change](docs/profiles/fitted-gram-reserve.json)
raised the initial limit for this one array from 1 to 8 MiB. At 1,024
features, median growth after 128 drops fell from **480.82 to 0.23 MiB**.
No post-drop sample on the new reader exceeded its worker's starting
RSS by more than 256 KiB at that width.

There was a speed cost. Although every wide pair had a lower peak,
the new reader took longer in 14 of 18 pairs. At 128 features, where
the reservation already fit, 15 of 18 pairs took longer too.

| Prior drops | Peak MiB, original → reserved | Subsequent load ms | Faster / 6 |
|---:|---:|---:|---:|
| 0 | 103.38 → 94.26 | 11.66 → 14.92 | 2 |
| 1 | 111.99 → 95.40 | 12.34 → 14.94 | 1 |
| 128 | 575.17 → 94.56 | 12.19 → 14.83 | 1 |

**Was the I/O adapter the bottleneck?** A [second experiment](docs/profiles/fitted-gram-slice.json)
used the reservation with `ciborium`'s default features disabled, so
it read directly from a byte slice. In this comparison with the same
frozen original, all 18 pairs at 128 features and all 18 at 1,024
features were slower. After 128 drops, the wide peak fell from 575.24
to 94.27 MiB but time rose from 11.16 to 14.31 ms. We dropped this
variant. Compare within each experiment: the baseline timings moved too.

**Repeat.** Use the [snapshot build](#does-copying-a-fitted-model-need-a-file-format)
at `5946934` and `3c1ff56`. Save each extension under its own name with
`--save-worker`. Keep the [load driver and arguments](#does-memory-keep-growing-after-a-copy-is-dropped)
from `1528b5c` and substitute these files for `--baseline` and `--extension`.
For the adapter experiment, rebuild the second extension with
`ciborium = { version = "0.2", default-features = false }` in `bindings/Cargo.toml`.
The driver samples the peak on a separate call before timing seven more
loads. Each experiment's 108 workers reproduced the earlier inputs, protocol-5
bytes and held-out predictions before and after the next batch.

### What does one extra training row cost?

`NearestNeighbors` saves its training rows. With 64 features, each row
adds **512 bytes** of numbers. Row 16,385 takes the matrix just past
8 MiB. The protocol-5 pickle grew by 576 bytes, from 9,437,552 to
9,438,128 bytes. How much did that change the process's memory use?

**First try: stop reserving at 8 MiB.** The [first comparison](docs/profiles/fitted-neighbors-reserve.json)
reused the [Ridge reader](#how-much-does-the-new-ridge-reader-save). At
exactly 8 MiB all 12 pairs loaded faster and peaked lower. With one
extra row only 5 of 12 loaded faster. Within that new build, the extra
row raised the first-load peak in all six rounds, by a median **8.09 MiB**.
Starting with space for 8 MiB can mean growing to 16 MiB for that row.
The 4-feature control also peaked higher in 9 of 12 pairs.

**Second try: work backwards from the length.** The [new reader](src/matrix_state.rs)
halves a larger count, rounding up until it fits the initial limit.
Here it requests **4 MiB + 256 bytes**. One doubling then covers the
whole matrix. The [capacity proof](proofs/Neighbors.lean) explains the
arithmetic; Rust does not guarantee a particular growth factor.

In the [second comparison](docs/profiles/fitted-neighbors-halved.json),
**all 24 wide pairs** loaded faster and peaked lower. After 128 drops,
the extra row raised the old build's peak by a median 4.06 MiB. The new
build's paired difference was **−8 KiB**, with changes in both directions.
At 16,385 rows, median growth from the start through drop 128 fell from
11.67 to 0.17 MiB. Both builds then added zero RSS at the median on the
next load. The difference was already present when that load started.

| Rows × features | Prior drops | Peak MiB, original → new | Later load ms, original → new | Lower peak / 6 | Faster / 6 |
|---:|---:|---:|---:|---:|---:|
| 16,384 × 4 | 0 | 35.84 → 35.91 | 1.065 → 1.088 | 4 | 2 |
| 16,384 × 4 | 128 | 37.64 → 37.64 | 1.067 → 1.042 | 3 | 2 |
| 16,384 × 12 | 0 | 42.91 → 42.89 | 1.781 → 1.796 | 4 | 3 |
| 16,384 × 12 | 128 | 47.23 → 46.38 | 1.744 → 1.678 | 5 | 3 |
| 16,384 × 64 | 0 | 73.84 → 69.24 | 5.999 → 3.882 | 6 | 6 |
| 16,384 × 64 | 128 | 76.66 → 69.03 | 5.550 → 3.736 | 6 | 6 |
| 16,385 × 64 | 0 | 78.53 → 69.11 | 7.629 → 4.042 | 6 | 6 |
| 16,385 × 64 | 128 | 80.73 → 69.18 | 7.447 → 3.961 | 6 | 6 |

The 4- and 12-feature cases rebuild a tree. At 4 features **8 of 12**
pairs were slower; at 12 the timings split evenly. The 64-feature
searches use a scan. Compare builds within each run: even the original's
timings moved on this shared Mac. Each worker profiled one load for RSS,
then timed seven more. Queries were outside both passes. RSS includes
allocator reuse, and a 0.5 ms sampler can miss short peaks.

**Repeat.** Build the [driver](benchmarks/examples/fitted_copy/neighbors.rs)
at `dab969f`. Use the [snapshot instructions](#does-copying-a-fitted-model-need-a-file-format)
to freeze the original extension at `3542d49` and the alternatives at
`237bf78` and `b70447d`. Keep the same driver. Run the comparison once
per alternative with fresh paths.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 target/release/examples/fitted_copy --extension target/fitted-neighbors-halved.dylib --baseline target/fitted-neighbors-before.dylib --neighbors --load-after 0,128 --rounds 6 --repeats 7 --threads 1 --output target/neighbor-loads.json
cargo xtask profile-summary docs/profiles/fitted-neighbors-reserve.json docs/profiles/fitted-neighbors-halved.json
```

Across both runs 192 workers matched on inputs, pickle bytes and the
IDs and distance bits of five neighbors for each of 127 independent
queries per shape. All 12,288 weak references cleared. The archives
include all 1,344 timed calls. To check against scikit-learn rather
than another build, run `cargo xtask reference neighbor_restart_reference`.

### What does a validation plan cost during fit?

The [weighted LassoCV worker](benchmarks/examples/validation_plans.rs)
fits the same five uneven folds as an integer and as explicit indices.
A third case shuffles the rows before splitting. Use the
[measured results and memory breakdown](docs/bounded-folds.md#how-many-copies-does-a-fold-need)
to compare the three. The timer starts **after** building the index lists
and includes validation and the final refit. There is no download.

```sh
cargo xtask profile-summary docs/profiles/cv-combined-dense.json docs/profiles/cv-combined-sparse.json
cargo xtask reference selection_reference
```

To reproduce with fresh workers, run the first command at `3395d82`
and the next two at `1e4ce0a`, keeping the saved worker accessible.
Use new output paths. Omit `--baseline` for a single-build run.

```sh
cargo run --release --locked -p sklearn-bench --example validation_plans -- --save-worker target/cv-original
cargo run --release --locked -p sklearn-bench --example validation_plans -- --baseline target/cv-original --rows 200003 --threads 4 --repeats 5 --rounds 6 --output target/cv-dense.json
cargo run --release --locked -p sklearn-bench --example validation_plans -- --baseline target/cv-original --rows 200003 --threads 4 --repeats 5 --rounds 6 --sparse --output target/cv-sparse.json
```

### What survives a search interruption?

Run `cargo xtask resume` to [stop after 17 of 40 fits](docs/research/resume.md)
and check that a lost write leaves the previous scores intact. Compare
fits saved, paired search time and whole-process time. In the published
run, resuming won all four search timings and only two process timings.
Use `--output FILE` to record a new study and `--check FILE` to verify it.

### What does an integer CV search keep in memory?

The [Ridge study](benchmarks/examples/cv_binding.rs) starts **before**
split preparation. Compare `GridSearchCV(cv=k)` with the same unshuffled
`KFold` supplied as an iterator or a list. A fourth control uses
`TimeSeriesSplit(gap=3)`; it excludes the gap and future rows, so compare
it only with its own baseline. [Work through one fold](docs/model_selection.md#how-many-indices-does-a-fold-need).

**The compact integer plan lowered peak and extra search RSS in 8/8
pairs. Search time was mixed.** We used 200,003 rows and four features.
Each cell below compares eager → compact medians; paired time is the
median difference within rounds.

| Folds · raw trials | Whole search ms | Paired ms | Faster pairs | Search peak MiB | Search extra MiB |
|---|---:|---:|---:|---:|---:|
| [5](docs/profiles/cv-binding-five.json) | 62.93 → 61.14 | −4.69 | 3/4 | 154.59 → 148.32 | 28.49 → 22.44 |
| [20](docs/profiles/cv-binding-twenty.json) | 459.79 → 600.39 | +17.89 | 1/4 | 184.23 → 158.79 | 57.91 → 32.06 |

| Folds | Prepare ms | Iterate ms | Gather ms | Fold fits ms | Separate refit ms |
|---|---:|---:|---:|---:|---:|
| 5 | 0.2867 → 0.0013 | 0.0002 → 0.1094 | 9.40 → 7.87 | 46.53 → 39.80 | 2.97 → 2.96 |
| 20 | 3.7338 → 0.0020 | 0.0007 → 2.7514 | 62.25 → 66.74 | 440.95 → 571.34 | 5.19 → 5.62 |

Preparation got faster and bare iteration got slower in all eight pairs.
The eager version only looks up array handles during iteration. The new
one builds each pair again for each penalty. That alone doesn't explain
the 20-fold timing difference: even the fit-only clocks varied widely
under competing load. The four eager search times ranged from 424 to
1,715 ms. Keep the memory finding separate from a speed claim.

**Who owns the indices?** At five folds the eager integer plan held
`5 × 200,003 × 8 = 8,000,120` bytes of indices. The compact plan held
zero **index arrays** between traversals. It still generates 8,000,120
bytes per traversal, or 32,000,480 at 20 folds. Here are the five-fold
controls using the same candidate wrapper:

| Plan · candidate wrapper | Prepare ms | Search ms | Search RSS MiB · start / peak / extra |
|---|---:|---:|---:|
| Integer | 0.0013 | 61.14 | 125.88 / 148.32 / 22.44 |
| Streamed `KFold` | 1.3719 | 59.57 | 125.95 / 157.58 / 31.87 |
| Prebuilt `KFold` list | 0.4303 | 69.87 | 136.32 / 163.22 / 27.09 |
| Three-row gap | 0.2796 | 46.11 | 125.93 / 170.47 / 44.63 |

The list looks cheaper than the iterator by **extra** RSS. But the list
already held 8,000,120 caller bytes at the start, and the search snapshots
both sides of each fold. Its process peaked higher. The gap plan holds
only 5,333,360 bytes of indices and fits varying training prefixes. Index
bytes alone cannot predict its process peak.

**Controls.** Both builds use the same dense features and noisy linear
target (seed 227), Ridge penalties `[0.1, 1, 100]` and 1,024 independent
holdout rows (seed 228). At five folds the first two ordinary mean R²
scores differed by only `2.51 × 10⁻¹⁰`. Rounding to six places before
selecting a winner would hide the difference. Workers check ordered
indices, the digest of every separately fitted fold score, the search
means, the first winning penalty and the prediction digest against each
equivalent plan. A standalone full-data fit must reproduce the search
predictions exactly. All 128 workers passed. Both ordinary searches and
the five-fold gap chose `0.1` (holdout R² `0.97385492`). The 20-fold
gap chose `1` (`0.97385517`). Always predicting the training mean gave
`−0.00083560`.

**What the clocks cover.** One process prepares the plan, traverses it
once without gathering data, then traverses it again gathering features
and targets. `fold_fits` times only the `3 × k` Ridge fits on gathered
training rows. A fresh process times the **whole search**, including
preparation, scoring and final refit. It then times a separate full-data
`refit` at the winning penalty. These phases overlap; don't add them.
Each phase samples RSS on a separate first pass, including work outside
the fit timer. Sampling every 0.5 ms can miss short peaks.

`retained_bytes` counts the prepared plan's index payload, `caller_bytes`
counts a list held before measurement, and `traversal_bytes` counts every
index yielded on one pass. None includes Python objects, allocator
overhead, feature copies or the model. The search worker inspects a fresh
plan **after** timing, so inspection cannot raise the search peak.
`rows_per_second` normalizes each phase by input rows, even when
the phase visits those rows several times.

Medians across four rounds, reversing both job and build order, three
timed calls per phase per worker. Each RSS column has its own median.
On 16 December 2026: Apple M5 Pro, macOS 26.4.1 arm64, Rust 1.100.1
release, CPython 3.12.16, scikit-learn 1.10.0, NumPy 2.3.5, SciPy 1.18.1,
one Rayon thread and BLAS thread limits set to one.

```sh
cargo xtask profile-summary docs/profiles/cv-binding-five.json docs/profiles/cv-binding-twenty.json
```

Only `wrapper_sha256` and, for integer CV, `retained_bytes` should change
in the evidence. The shared package hash includes the extension.

**Reproduce.** Provision the [pinned environment](benchmarks/requirements.txt)
with `cargo xtask reference selection_reference` in each checkout. Run the
first command at `3ff22a0`, then the rest at `3517ec9`. Keep the frozen
worker accessible. Both executables embed `model_selection.py` and use
one candidate extension and the same remaining Python files. Use `.so`
on Linux. Choose unused output names.

```sh
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example cv_binding -- --extension target/release/lib_native.dylib --save-worker target/cv-eager
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-rust-python
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example cv_binding -- --extension target/release/lib_native.dylib --save-worker target/cv-compact
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1 target/cv-compact --baseline target/cv-eager --extension target/release/lib_native.dylib --rows 200003 --folds 5 --threads 1 --repeats 3 --rounds 4 --output target/cv-binding-five.json
```

Repeat with `--folds 20` and a new path. For a small offline check after
setup, use `--rows 103 --folds 5 --rounds 1 --repeats 1`. The separate
[Rust check](benchmarks/examples/cv_binding/check.rs) rejects reordered
training rows and leaking a gap or future row. The [binding tests](tests/test_cv_splits.py)
also compare a 53-row Ridge grid and unseen predictions with scikit-learn.

### What does reporting every fold score cost?

How do we know a search reported the right scores in the right order?
A different ordering can have the **same mean**. The [search worker](benchmarks/examples/cv_binding/check.rs)
now reads each candidate across the `split*_test_score` columns after
timing. The hash of those values must match the separate fold fits,
including the gapped control. You can also [trace one tied winner](docs/model_selection.md#which-row-won-the-search).

Here both workers already use compact integer folds. The new one adds
the result table, including parameter masks, ranks and timings. It keeps
one score per candidate per fold and reuses the two fold timing arrays
for the next candidate. The score payload for 20 folds and three
penalties is `20 × 3 × 8 = 480` bytes. RSS measures the entire process.

| Integer CV · raw trials | Whole search ms · compact → with table | Paired ms | Faster pairs | Peak MiB | Extra MiB |
|---|---:|---:|---:|---:|---:|
| [2,003 rows · 5 folds](docs/profiles/cv-binding-results-small.json) | 1.2187 → 1.2689 | +0.1008 | 1/4 | 125.47 → 125.76 | 0.73 → 0.75 |
| [200,003 rows · 20 folds](docs/profiles/cv-binding-results-large.json) | 209.24 → 211.33 | −0.09 | 2/4 | 149.07 → 150.45 | 23.29 → 24.90 |

Across all four split sources, the table cost time in 11/16 small pairs
and 9/16 large pairs. The small gapped search was slower in all four
pairs. The large integer search used more peak and extra RSS in three
of four pairs. The same penalties won and all 1,024 predictions matched
within each comparison. Holdout R² was `0.97400571` on the small study
versus `−0.00001042` for the training mean. The larger study reproduced
the ordinary and gapped scores above.

**Did the memory saving survive the new table?** In a [direct comparison
with eager folds](docs/profiles/cv-binding-results-combined.json) on
200,003 rows and 20 folds, the new search reduced peak RSS from 181.35
to 154.51 MiB and extra RSS from 55.45 to 28.27 MiB. Both fell in all
four integer pairs. Search time was mixed: 244.40 → 245.90 ms, paired
median +1.40 ms, two faster pairs. This comparison uses the same inputs
and alternating order within each round. Don't subtract times from the
earlier, busier run to estimate the cost of the table.

Use the [same host settings and commands](#what-does-an-integer-cv-search-keep-in-memory),
keeping the extension from `3517ec9` for both sides. Compare the compact
worker at `3517ec9` with `c9444b0` (save as `target/cv-results`) using
`--baseline target/cv-compact`.
Use four rounds, `--rows 2003 --folds 5 --repeats 7` for the small
study and `--rows 200003 --folds 20 --repeats 3` for the large one.
For the direct comparison, use the large settings with `--baseline target/cv-eager`.
Choose fresh output paths. Expect a new `reported_scores_sha256` in
search workers alongside the changed wrapper hash.

```sh
cargo xtask profile-summary docs/profiles/cv-binding-results-small.json docs/profiles/cv-binding-results-large.json docs/profiles/cv-binding-results-combined.json
```

### Selection inside each fold

[Read the exercises and results](docs/selection.md#which-rows-should-a-selector-hold-out).
For the native comparison, save the worker at `3e432ec` and run the
comparison at `618d023`. Both use stratified labels. Forward and backward
selection take two steps; RFECV visits every width. A worker checks
selection scores, rankings, indices and a digest of all 50,000 test calls.

```sh
cargo run --release --locked -p sklearn-bench --example selector_folds -- --save-worker target/folds-before
cargo run --release --locked -p sklearn-bench --example selector_folds -- --rows 100000 --threads 1 --repeats 3 --rounds 4 --baseline target/folds-before --output target/folds.json
cargo xtask reference selectors_reference
```

For the [binding comparison](benchmarks/examples/rfecv_binding.rs),
provision the pinned environment with the reference command above. Each
executable embeds its revision's `feature_selection.py`. Save the first
at `748464b` and compare at `2e8357f`, sharing one compiled Rust extension.
Use separate Cargo target directories for separate checkouts, passing
absolute paths to the frozen worker and extension if needed. On Linux
replace `.dylib` with `.so`. Match the Python runtime and cap BLAS threads.

```sh
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-rust-python
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example rfecv_binding -- --extension target/release/lib_native.dylib --save-worker target/rfecv-before
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1 PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example rfecv_binding -- --extension target/release/lib_native.dylib --rows 32768 --threads 1 --repeats 3 --rounds 4 --baseline target/rfecv-before --output target/rfecv.json
```

Check for **different** executable and selector hashes and an identical
shared-package hash. Step one and minimum width two keep the same 15
candidates on both sides. Support, ranks and the prediction digest must
agree. Steps that skip widths have a separate pinned correctness check.

### Ordinal encoding

The [array comparison](benchmarks/examples/ordinal_binding.rs) isolates
two entry points into one Rust extension. Save the list worker at
`7355703`. Build the extension and run the comparison at `e333894`.
Use the same pinned environment for both builds. On Linux use `.so`.

```sh
# At 7355703, provision the pinned environment and freeze the baseline.
cargo xtask reference preprocessing_reference
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example ordinal_binding -- --extension target/release/lib_native.dylib --save-worker target/ordinal-lists
# At e333894, check parity and run both wrappers with this extension.
cargo xtask reference ordinal_reference
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-rust-python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1 PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example ordinal_binding -- --extension target/release/lib_native.dylib --rows 262144 --threads 1 --repeats 5 --rounds 6 --baseline target/ordinal-lists --output target/ordinal-arrays.json
```

Both workers embed `preprocessing.py`.
They check the remaining package and extension hash, independent training
and query seeds, and each of the 65,537 × 8 codes against the generating
rule. See [the measurements and inverse-code caveats](docs/ordinal.md).

### When does a polynomial fit need its powers table?

**Only when you ask for it.** The fitted [Rust plan](src/preprocessing/polynomial.rs)
stores one range per degree. With 256 inputs, degree two and a bias, an
explicit `powers_` request produces 33,153 × 256 integers. The Python
wrapper used to build and keep all 67,897,344 bytes on every fit. It now
retains zero ndarray bytes on these inputs. [See how a sparse row finds
its output columns](docs/polynomial.md).

| Input | Fit, ms | Fit peak RSS, MiB | Transform, ms | Transform peak RSS, MiB | Read `powers_`, ms |
|---|---:|---:|---:|---:|---:|
| Dense, 16 | 0.5832 → 0.6167 | 58.48 → 58.73 | 5.1847 → 6.2254 | 80.05 → 80.36 | 0.0002 → 0.0019 |
| CSR, 128 | 0.4411 → 0.2561 | 74.54 → 66.09 | 1.5649 → 1.5154 | 78.21 → 69.44 | 0.0003 → 0.1010 |
| CSR, 256 | 1.0916 → 0.2687 | 131.20 → 66.32 | 1.4861 → 1.5160 | 135.08 → 69.13 | 0.0003 → 0.7363 |

These are medians across six alternating pairs, eager → on demand.
Both sparse widths had faster fits and lower fit and transform peaks
in every pair. Sparse transform **time** split 3–3 at each width. The
dense control was slower in four pairs for both phases. Its median paired
fit change was +0.0031 ms, smaller than the difference between medians.
Explicit reads cost more in all 18 pairs. At width 256 the new read added
64.84 MiB and reached 134.99 MiB with the query result still live. Save
the returned array if you need to inspect it repeatedly.

The [36 workers](docs/profiles/polynomial-powers.json) used 65,536 training
rows and 16,385 separate queries (seeds 238 and 239). CSR training rows
have two nonzeros. Queries can activate a column absent in training, and
every 17th query is empty. After a separate RSS pass and seven timed calls
per phase, each [worker](benchmarks/examples/polynomial_binding.rs) checked
all query values, CSR indices and row boundaries where applicable, and
every exponent against scikit-learn 1.10.0. The inputs, outputs, shared
package and extension matched across builds. Only the wrapper hash and
retained bytes changed. Host: Apple M5 Pro, macOS arm64, CPython 3.12.16.

Use the pinned reference environment above. Freeze the first worker at
`89f9956`, then compare at `49c4a6e` in the same checkout. Both use one
extension. On Linux replace `.dylib` with `.so`.

```sh
# At 89f9956
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-rust-python
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example polynomial_binding -- --extension target/release/lib_native.dylib --save-worker target/polynomial-eager
# At 49c4a6e
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1 PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example polynomial_binding -- --extension target/release/lib_native.dylib --rows 65536 --threads 1 --repeats 7 --rounds 6 --baseline target/polynomial-eager --output target/polynomial-powers.json
# Return to the current revision for the logical byte counts.
cargo xtask profile-summary target/polynomial-powers.json
```

### Does a numeric dictionary need the training values?

**Only the names determine the columns.** Each of the 65,536 training
mappings contains four readings. Even with 16 distinct names, the
[previous fit](#can-two-selected-keys-fit-in-two-columns) copied all
262,144 entries to Rust. The [new fit](bindings/src/features/dictionary.rs)
collects distinct string keys and sorts those names. A query looks up
each name before converting its value. For CSR it sorts the known
entries of one row at a time. Short batches search the sorted names;
batches at least as long as the vocabulary use a temporary index.

**Fit used about 30 MiB less extra memory at both widths.** On an
Apple M5 Pro, B was faster in all 40 fit and query pairs. A is
`ea7d2e5b`, B is `98942542`. These are two builds of this project.
Use ratios within this run: the earlier wrapper comparison shared
one extension and had different absolute times.

| Output | Phase | Median ms, A → B | Paired Δ ms | A/B [range] | A first | B first |
|---|---|---:|---:|---:|---:|---:|
| Dense, 16 | Fit | 23.6910 → 5.3617 | −18.2018 | 4.4464 [4.3697, 4.5401] | 4.4677 | 4.4418 |
| Dense, 16 | Query | 6.2426 → 2.6556 | −3.6160 | 2.3357 [2.2865, 2.5532] | 2.3726 | 2.2361 |
| CSR, 4,096 | Fit | 28.4788 → 7.5743 | −20.9506 | 3.7507 [3.7318, 3.8259] | 3.7361 | 3.8401 |
| CSR, 4,096 | Query | 13.6264 → 3.7616 | −9.8710 | 3.6770 [3.5926, 3.7635] | 3.6900 | 3.6641 |

Above one favors B in both launch orders. Each same-build control
puts one wheel in both slots of the original schedule. The B/B range
for CSR fit excludes one even though the build is identical. All four
A/B ranges clear one **and** both control ranges before rounding.

| Output | Phase | A/A [range] | B/B [range] |
|---|---|---:|---:|
| Dense, 16 | Fit | 1.0025 [0.9667, 1.0480] | 0.9845 [0.9247, 1.0355] |
| Dense, 16 | Query | 0.9842 [0.9278, 1.0083] | 1.0005 [0.9736, 1.0088] |
| CSR, 4,096 | Fit | 1.0165 [0.9634, 1.0473] | 1.0289 [1.0066, 1.0595] |
| CSR, 4,096 | Query | 1.0110 [0.9836, 1.0367] | 1.0572 [0.9813, 1.0929] |

**Why did extra query memory rise?** Each worker queried after
fitting. B started the query about 32 MiB lower, leaving less resident
memory to reuse. Extra RSS rose in all ten dense queries and nine CSR
queries, even as peak RSS fell in every pair. These are process
measurements; they cannot identify which allocations were reused.

| Output | Phase | Start MiB, A → B | Peak MiB, A → B | Extra MiB, A → B | Paired Δ start | Paired Δ peak | Paired Δ extra |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense, 16 | Fit | 69.3047 → 69.2109 | 99.7578 → 69.4297 | 30.3750 → 0.2188 | −0.1172 | −30.1250 | −30.1484 |
| Dense, 16 | Query | 102.2188 → 69.5000 | 104.3594 → 71.7031 | 2.1250 → 2.2031 | −32.5547 | −32.4844 | +0.0781 |
| CSR, 4,096 | Fit | 90.0625 → 89.8594 | 120.0469 → 90.4453 | 30.2734 → 0.5000 | −0.0938 | −29.6250 | −29.8281 |
| CSR, 4,096 | Query | 122.3203 → 90.5469 | 122.6172 → 91.6875 | 0.2109 → 1.2188 | −31.7500 | −30.8516 | +0.5938 |

Calculate each change (B − A) and ratio (A/B) **within** a round,
then take the median. For example, the paired increase in CSR query
extra RSS is 0.5938 MiB, not the difference between the two medians.
Seed 570 shuffles the cases and reverses launch order within each
two-round block. Brackets span the middle 95% of all 3,125 resamples
of the five blocks. They describe variation on this machine.

**What was timed?** The [registered comparison](https://github.com/dmoliveira/scikit-learn-in-rust/issues/570#issuecomment-7818239557)
uses default `float64`, sorted string keys and 16,385 separate query
rows. Seeds 174 and 175 give the same inputs as the [original study](#feature-dictionaries).
Each worker checked the fitted column order and all 61,684 known
readings, including CSR positions or the number of nonzeros per dense
row. The [integer cases](docs/fitted-state.md#can-a-counter-go-up-without-the-matrix-changing)
check precision separately. These timings do not cover mixed keys,
category expansion, streaming iterators or `fit_transform`.

The [Rust driver](benchmarks/examples/dictionary_binding.rs) launched
120 fresh single-threaded workers including controls. Each phase began
with one untimed RSS pass (sampled every 0.5 ms and at return, so brief
peaks can be missed), then seven timed calls. That is 240 RSS passes
and 1,680 timed calls. Both release wheels used Rust 1.100.1, CPython
3.12.16, NumPy 2.3.5 and SciPy 1.18.1. Only the extension and its
adjacent wrapper changed in the per-worker evidence.

**Check or repeat.** `cargo xtask dictionary-repeat --check` verifies
the archived [A/B](docs/profiles/dictionary-98942542-ab.json),
[A/A](docs/profiles/dictionary-98942542-aa.json) and
[B/B](docs/profiles/dictionary-98942542-bb.json) files offline. Use
`cargo xtask profile-summary FILE` for the launch splits and memory.
For fresh measurements, [install two release wheels](#does-streaming-feature-names-help)
with separate Cargo output and intermediate directories. Set `BEFORE`
and `AFTER` to their `_native` files, each beside its own
`feature_extraction.py`. Run from `98942542` with `PYTHONPATH` unset.
All other Python modules come from the driver checkout. Keep the
same compiled driver through both controls.

```sh
cargo xtask reference dictionary_reference
export PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" PYTHONHASHSEED=570
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 RAYON_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
cargo build --release --locked -p sklearn-bench --features reference --example dictionary_binding
DRIVER=target/release/examples/dictionary_binding
"$DRIVER" --installed --baseline "$BEFORE" --extension "$AFTER" --rows 65536 \
  --threads 1 --repeats 7 --rounds 10 --order-seed 570 --output target/dict-ab.json
cargo xtask dictionary-repeat target/dict-ab.json "$DRIVER" "$BEFORE" target/dict-aa.json
cargo xtask dictionary-repeat target/dict-ab.json "$DRIVER" "$AFTER" target/dict-bb.json
cargo xtask dictionary-repeat --check target/dict-ab.json target/dict-aa.json target/dict-bb.json
```

### Can two selected keys fit in two columns?

**Yes, even if both are called `1`.** The keys `1` and `"1"` can hold
different readings. A saved `DictVectorizer(sort=False)` now keeps them
separate. [Put the text key first](docs/fitted-state.md#can-two-columns-both-be-called-1)
and check the readings after a reload.

**What gets smaller?** A 32,768 × 32,768 table of doubles would need
8 GiB. The [Python check](tests/test_dict_vectorizer.py) decodes one
stored reading per row from CSR and fails if the decoder requests a
dense copy. After selection, the fitted Rust dictionary holds two keys.
Its dense result needs **512 KiB**. These are logical sizes, not RSS.

The [independent comparison](benchmarks/tests/dictionary_reference.rs)
trains on a single mapping with 32,768 keys. Select the last key, then
the first. The compact Rust vocabulary is sorted, so its permutation
is `[1, 0]`. On 16,385 new mappings, both columns matched scikit-learn
1.10.0, as did the coordinates and bits of all 16,384 stored readings.
The two inverse transforms returned [12,288 nonzeros](docs/reliability/runs/dictionary-18fd7e3.txt):
4,096 negative zeros were stored but absent from the recovered mappings.
The [pinned Python suite](CONTRIBUTING.md#replay-the-encoder-suite) went
from 4/38 to 38/38. A separate [integer precision case](https://github.com/dmoliveira/scikit-learn-in-rust/issues/571)
found that this version rounded a reading of `2**53 + 1` before encoding it.

**Did ordinary numeric dictionaries get slower?** The previous wrapper
lacked selection, so the [40 workers](docs/profiles/dictionary-18fd7e35.json)
time only the existing `fit` and `transform` on string keys. The dense
fit was slower in seven pairs. Its range fell below one, but the two
launch orders point in different directions. All three other ranges
include one. The last block included unusually long fits on both sides:
even omitting it, the dense fit ratio was 0.9748.

| Output | Phase | Median ms, A → B | Paired Δ ms | B faster | A/B [range] | A first | B first |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense, 16 | Fit | 13.4281 → 14.4614 | +0.3388 | 3/10 | 0.9748 [0.9403, 0.9827] | 1.0027 | 0.9627 |
| Dense, 16 | Query | 3.5608 → 3.7412 | +0.1079 | 3/10 | 0.9717 [0.9365, 1.0293] | 0.9939 | 0.9303 |
| CSR, 4,096 | Fit | 12.6208 → 13.3397 | +0.3641 | 3/10 | 0.9725 [0.8601, 1.0462] | 0.9698 | 1.1172 |
| CSR, 4,096 | Query | 6.7404 → 6.7125 | −0.0106 | 6/10 | 1.0015 [0.9809, 1.0177] | 0.9991 | 1.0333 |

A is `767980eb`, B is `18fd7e35`. Above one favors B in both launch
orders. The brackets span the middle 95% of all 3,125 resamples of five
two-round blocks, each reversing order. Each worker measured RSS, then
timed seven calls per phase. All 560 timings are in the archive.

| Output | Phase | Start MiB | Peak MiB | Extra MiB | Paired Δ extra MiB |
|---|---|---:|---:|---:|---:|
| Dense, 16 | Fit | 68.8281 → 68.7812 | 99.2812 → 99.2344 | 30.4375 → 30.4375 | −0.0156 |
| Dense, 16 | Query | 99.4062 → 99.9688 | 101.5156 → 102.2734 | 2.1094 → 2.3359 | 0.0000 |
| CSR, 4,096 | Fit | 89.3672 → 89.0859 | 119.7109 → 119.6328 | 30.4453 → 30.5625 | +0.0703 |
| CSR, 4,096 | Query | 119.7578 → 119.8750 | 119.9375 → 120.0312 | 0.1484 → 0.1406 | −0.0078 |

Dense query extra RSS rose in four pairs, tied in five and fell in one.
Subtracting the two medians would miss that the typical paired change
was zero. The fit itself used about 30 MiB extra at **both** widths.
[See the follow-up with two installed wheels](#does-a-numeric-dictionary-need-the-training-values).

**Replay.** The [original generator](#feature-dictionaries) supplies
65,536 training and 16,385 held-out mappings (seeds 174 and 175).
Both input hashes match the earlier study. Each worker checked all
61,684 known readings and their positions. On one Apple M5 Pro, both
workers used Rust 1.100.1, CPython 3.12.16, NumPy 2.3.5, SciPy 1.18.1
and the same B extension and remaining Python files. Only the frozen
`feature_extraction.py` differs among the per-case evidence fields.

```sh
# From B, set A to an isolated checkout at 767980eb. See Comparing two native builds.
cargo xtask reference dictionary_reference
export PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python"
export CARGO_TARGET_DIR="$PWD/target/current" CARGO_BUILD_BUILD_DIR="$PWD/target/current/build"
cargo build --release --locked -p sklearn-rust-python
LIB="$PWD/target/current/release/lib_native.dylib"  # .so on Linux
CARGO_TARGET_DIR="$A/target/base" CARGO_BUILD_BUILD_DIR="$A/target/base/build" \
  cargo run --manifest-path "$A/Cargo.toml" --locked --release -p sklearn-bench \
  --features reference --example dictionary_binding -- \
  --extension "$LIB" --save-worker target/dict-base
PYTHONHASHSEED=566 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  cargo run --locked --release -p sklearn-bench --features reference \
  --example dictionary_binding -- --extension "$LIB" --baseline target/dict-base \
  --threads 1 --rounds 10 --repeats 7 --order-seed 566 --output target/dict-repeat.json
cargo xtask profile-summary target/dict-repeat.json
```

### Feature dictionaries

The [paired dictionary workers](benchmarks/examples/dictionary_binding.rs)
share a compiled Rust extension. One wrapper copies numeric dictionaries
in Python and converts a dense table to SciPy CSR. The other passes
numeric records straight to Rust and returns the three compressed arrays.
Both request the same output format explicitly. The dense control has
16 columns and the sparse case has 4,096.

| Output | Fit, ms | Fit peak RSS, MiB | Transform, ms | Transform peak RSS, MiB |
|---|---:|---:|---:|---:|
| Dense | 25.39 → 12.50 | 108.86 → 96.41 | 5.95 → 3.38 | 94.70 → 91.38 |
| CSR | 24.29 → 12.53 | 129.35 → 116.64 | 148.49 → 6.60 | 625.77 → 109.94 |

The [24 workers](docs/profiles/dictionary-direct.json) used 65,536 training
records and 16,385 independent queries (seeds 174 and 175). Each known
row names one sensor in each of four disjoint ranges. Every 17th query
has no known keys and every ninth includes an unknown key. The workers
checked all 61,684 known values and their positions against the generating
rule, including all row boundaries for CSR. The [reference check](benchmarks/tests/dictionary_reference.rs)
also compares negative zeros bit for bit with scikit-learn.

Fit and transform time and process peak RSS fell in all six alternating
pairs per case, with five timed calls per worker and a separate memory
pass. The wide transform avoided a 512 MiB dense allocation. Extra RSS
over the transform's own starting point fell from 512.50 to 0.49 MiB for
CSR but **rose from 2.33 to 2.50 MiB** for the dense control. The baseline
already includes the input records, fitted vocabulary and allocator reuse.

```sh
# Freeze the wrapper at 0d3baa2. Use .so on Linux.
cargo xtask reference preprocessing_reference
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example dictionary_binding -- --extension target/release/lib_native.dylib --save-worker target/dictionary-dense
# At a3ae753, check the reference and run both wrappers with the same extension.
cargo xtask reference dictionary_reference
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-rust-python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1 PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example dictionary_binding -- --extension target/release/lib_native.dylib --rows 65536 --threads 1 --repeats 5 --rounds 6 --baseline target/dictionary-dense --output target/dictionary-direct.json
```

### How much does the quantile grid matter?

**At 1,000 uniform landmarks, mapping 32,769 new rows took 11.62 → 9.08 ms.
Mapping them back took 11.93 → 5.77 ms.** These are native transforms
on one thread, with fitting outside the clock. Every measured build
returned bit-identical landmarks, ranks, transformed values and inverses
for the same case.

The inverse starts from a regularly spaced grid. Multiplying the rank
by the number of gaps usually gives the right interval, but `0.3 × 10`
rounds to `3` while the stored knot `3 × 0.1` lies just above `0.3`.
The [implementation](src/preprocessing/quantiles.rs) checks the two
neighbors before interpolating. It searches ambiguous edges, including
exact knots. The [edge test](tests/quantile_map.rs) magnifies the effect
of getting that interval wrong.

The [first trial](docs/profiles/quantile-bracket.json) (`c152484b`)
won all 40 inverse pairs but **lost 28 of 30 uniform forward pairs**.
The [selected change](docs/profiles/quantile-blocks.json) (`908daf9a`)
also separates the two directions at compile time and reuses one feature's
landmarks across 128 rows. It won all 80 pairs below.

| Grid | Direction | Before → selected (ms) | Paired time ratio [interval] |
|---|---|---:|---:|
| 17 uniform | Forward | 6.2756 → 5.1063 | 1.2343 [1.2169, 1.2458] |
| | Inverse | 7.4827 → 4.9866 | 1.4932 [1.4879, 1.5469] |
| 1,000 uniform | Forward | 11.6230 → 9.0790 | 1.2330 [1.2100, 1.3269] |
| | Inverse | 11.9323 → 5.7665 | 2.1048 [2.0435, 2.1444] |
| 8,193 uniform | Forward | 22.0953 → 15.5575 | 1.4294 [1.3971, 1.6177] |
| | Inverse | 17.7729 → 6.7375 | 2.6999 [2.5969, 2.8077] |
| 1,000 normal | Forward | 40.0591 → 36.5341 | 1.1105 [1.1031, 1.1105] |
| | Inverse | 25.7728 → 18.6139 | 1.3846 [1.3506, 1.3915] |

For the 1,000-point uniform inverse, starting RSS was 17.55 → 17.50 MiB
and peak RSS 21.83 → 21.78 MiB. Median extra RSS was 4.28 MiB for both
builds in every row. Starting and peak medians are independent; see
[how to read paired results](#comparing-two-native-builds).

**Controls.** With [four threads](docs/profiles/quantile-four-threads.json)
the selected build won 78/80 pairs. Both losses were on the smallest grid.
With [17 query rows](docs/profiles/quantile-short.json) and one thread,
it won 74/80. The short normal forward interval included 1.

**One million rows.** The first check failed on row 644,860, column 7.
It assumed normal scores clip only within `1e-7` of a measured endpoint.
The inverse also clips within `1e-7` of an endpoint **in rank units**.
On a range from 0 to 20 with two landmarks, a reading of `1e-6` is only
`5e-8` of a rank above zero. Both implementations return zero on inversion.
The [pinned comparison](benchmarks/tests/projection_restart_reference.rs)
checks both units. The [revised driver](benchmarks/examples/quantile_grid.rs)
uses each end's fitted slope and tightens the normal interior tolerance
from `2e-7` to `1e-9`.

With that check on both workers, the [million-row run](docs/profiles/quantile-million.json)
won 75/80 pairs on four threads. The 1,000-point uniform inverse went from
119.4770 to 63.6448 ms, ratio **1.8012 [1.6629, 1.9398]**, winning 10/10.
Its median extra RSS was 129.72 MiB on both builds. The normal forward
transform won 7/10, ratio 1.0872 [1.0380, 1.1040].

**Reproduce.** Native release workers on Apple M5 Pro, macOS arm64,
Rust 1.100.1. Training used 16,385 rows (seed 392), queries a separate
draw (393), with six rounded and eleven continuous columns and two
out-of-range queries. Each report has ten rounds, 80 fresh workers,
separate RSS passes and seven timed calls per direction (101 for short
queries, three for one million). Intervals resample the five reversed-order
blocks [as described above](#comparing-two-native-builds).

Use `229a9037` at `../before` and `908daf9a` here for the first table.
For one million rows, use `8980b980` here, copy only
`benchmarks/examples/quantile_grid.rs` into the same path at `../before`,
choose fresh build and output paths, and replace the run settings with
`--rows 1000000 --threads 4 --repeats 3` keeping the rounds and seed.

```sh
CARGO_TARGET_DIR="$PWD/target/grid-before" CARGO_BUILD_BUILD_DIR="$PWD/target/grid-before/build" cargo run --manifest-path ../before/Cargo.toml --locked --release -p sklearn-bench --example quantile_grid -- --save-worker "$PWD/target/grid-baseline"
CARGO_TARGET_DIR="$PWD/target/grid-after" CARGO_BUILD_BUILD_DIR="$PWD/target/grid-after/build" cargo run --locked --release -p sklearn-bench --example quantile_grid -- --baseline target/grid-baseline --threads 1 --rounds 10 --order-seed 392 --repeats 7 --output target/grid.json
cargo xtask profile-summary target/grid.json
cargo xtask profile-summary docs/profiles/quantile-*.json
cargo xtask reference projection_restart_reference
```

### What does configurable TF-IDF cost on sparse counts?

**Fitting got faster in all 20 pairs. Transform time was mixed.** The
[first implementation](docs/profiles/tfidf-configurable.json) made the
default transform slower in all 20 pairs. For 32 terms per nonempty row it
took 4.0868 ms instead of 2.3192 ms; for four terms, 0.6972 instead of
0.3639 ms. Both implementations produced the same weights.

The [selected build](docs/profiles/tfidf-banks.json) counts document
frequencies in one pass over stored entries. CSR already guarantees
unique columns in each row. For the default transform it checks signs
while finding the largest count, then accumulates squares in the original
column order. Scaling by the largest count first avoids overflow.

| Terms / columns | Phase | Baseline → selected (ms) | Faster / 10 | Paired time ratio [interval] |
|---|---|---:|---:|---:|
| 32 / 65,536 | Fit | 5.2372 → 4.1028 | 10 | 1.2696 [1.2608, 1.3535] |
| | Transform | 2.7063 → 2.7741 | 4 | 0.9523 [0.9032, 1.0504] |
| 4 / 4,096 | Fit | 0.6162 → 0.1993 | 10 | 2.9719 [2.8020, 3.1047] |
| | Transform | 0.4009 → 0.3741 | 6 | 1.0261 [0.9215, 1.0780] |

Times are medians. Each ratio is the median of paired baseline / candidate
times; above one favors the candidate. The descriptive intervals use the
2.5th and 97.5th percentiles of all 3,125 resamples of five reversed-order
round pairs. Both transform intervals include one. Compare **within** each
run: baseline times varied across runs on this shared Apple M5 Pro.

| Terms | Phase | Start (MiB) | Peak (MiB) | Extra over own start (MiB) |
|---:|---|---:|---:|---:|
| 32 | Fit | 37.63 → 37.67 | 38.16 → 38.20 | 0.55 → 0.52 |
| 32 | Transform | 39.20 → 39.27 | 54.77 → 54.91 | 15.80 → 15.67 |
| 4 | Fit | 10.48 → 10.55 | 10.55 → 10.61 | 0.06 → 0.05 |
| 4 | Transform | 10.93 → 10.99 | 13.14 → 13.15 | 2.21 → 1.23 |

These are separate medians from a memory pass. The median paired peak
change for the four-term transform was **−0.91 MiB**, even though the two
peak medians rose slightly. Starting RSS includes the input and allocator
reuse. The larger transform's median paired extra RSS change was zero.

**What we tried.** Each trial used the same frozen `5286dad` baseline.
The table reports transform ratios, including the discarded trials.

| Candidate | 32 terms | 4 terms |
|---|---:|---:|
| [Configurable weighting, `66b2e00`](docs/profiles/tfidf-configurable.json) | 0.5654 | 0.5137 |
| [Reuse validated row structure](docs/profiles/tfidf-normalized.json) | 0.9714 | 0.9419 |
| [Check signs in the maximum pass, `54b682a`](docs/profiles/tfidf-fused.json) | 0.8647 | 1.0339 |
| [Four independent maxima, `a0625c2`](docs/profiles/tfidf-banks.json) | 0.9523 | 1.0261 |
| [Copy values one row at a time](docs/profiles/tfidf-rows.json) | 0.9535 | 0.7627 |

Copying as we went lost all ten short-row pairs, so the selected build
keeps the bulk copy. The [driver](benchmarks/examples/tfidf.rs) measured
native smoothed L2 weighting alone, excluding tokenization and Python.
Each run used 40 fresh workers, one thread and seven timed calls per
phase. Training used 65,536 rows (seed 342); 32,769 independent queries
(seed 343) included reserved terms every 17th row. Every 31st row was
empty. The largest case stored 2,029,472 training and 1,014,752 query
entries. All 200 workers checked every IDF and query value against the
formula within `1e-14`, plus row lengths and column indices. Input and
result digests matched by case. The [pinned reference](benchmarks/tests/text_restart_reference.rs)
separately compares three weighting settings after a reload.

```sh
# From the selected checkout, with a separate checkout of 5286dad at ../before:
cp benchmarks/examples/tfidf.rs ../before/benchmarks/examples/
CARGO_TARGET_DIR="$PWD/target/before" CARGO_BUILD_BUILD_DIR="$PWD/target/before/build" cargo run --manifest-path ../before/Cargo.toml --locked --release -p sklearn-bench --example tfidf -- --save-worker "$PWD/target/tfidf-before"
cargo run --locked --release -p sklearn-bench --example tfidf -- --baseline target/tfidf-before --threads 1 --rounds 10 --order-seed 342 --repeats 7 --output target/tfidf.json
cargo xtask profile-summary target/tfidf.json
cargo xtask profile-summary docs/profiles/tfidf-*.json
cargo xtask reference text_restart_reference
```

### Can a binary sampler reuse a batch without changing the next draw?

The [pixel worker](benchmarks/examples/rbm_pixels.rs) generates 32,771
binary 16 × 16 images with a noisy vertical stripe. It fits 48 hidden
units for one ordered epoch at rate 0.01, then transforms 4,097 new
images. Seeds 158 and 159 separate training and queries. Both batch
sizes leave three rows at the end, but the persistent chain retains
the configured number of rows.

The [first change](docs/profiles/rbm-borrowed.json) (`1731b35` → `9c841be`)
borrowed each batch, reused the probabilities for samples and staged
the next weights in the positive gradient. It saved memory but **slowed
all 12 fits**: 152.148 → 159.337 ms with 16 rows, and 126.149 → 141.192 ms
with 256. The [next change](docs/profiles/rbm-blocks.json) processes
independent pairs of MT19937 words between twists, computes the sigmoid
with one exponential of a nonpositive argument and fuses the weight update.

| Batch | Fit ms | Extra fit MiB | Transform ms | Transform peak MiB |
|---:|---:|---:|---:|---:|
| 16 | 151.371 → 132.720 | 0.703 → 0.563 | 2.422 → 2.216 | 77.672 → 76.445 |
| 256 | 125.882 → 113.746 | 2.828 → 1.813 | 2.310 → 2.251 | 79.078 → 76.945 |

Each row compares `1731b35` with `37529eb` on an Apple M5 Pro, macOS
arm64, Rust 1.100.1, 16 December 2026. Medians of six fresh workers
per build and batch size, reversing both orders each round. Each worker
profiles memory separately and times three calls per phase. Fit time
fell in 12/12 pairs, peak fit RSS in 10/12 and transform time in 10/12.
Across both experiments, all 48 workers agreed on the input, parameters,
chain and held-out activation hashes for their batch size. The
[generator test](src/mt19937.rs) also compares the next uniform draw
after starting at odd offsets and crossing multiple twists.

```sh
# At 1731b35:
cargo run --release --locked -p sklearn-bench --example rbm_pixels -- --save-worker target/rbm-original
# At 37529eb (or 9c841be to reproduce the regression):
cargo run --release --locked -p sklearn-bench --example rbm_pixels -- --baseline target/rbm-original --rows 32771 --rounds 6 --repeats 3 --threads 1 --output target/rbm-results.json
```

### Does a large vocabulary need a different update?

Each [Rust worker](benchmarks/examples/discrete_batches.rs) learns from
eight consecutive batches of 32,768 sparse documents. Each document has
eight stored terms and one of twelve labels. The first term carries a
noisy class signal. Seed 174 generates training data and 175 generates
16,385 independent queries. Smoothing stays at 0.75.

The first revision (`3fe7177`) reused likelihood buffers, cached logarithms
of common smoothed counts and split work by class. It helped the wide
tables with [four threads](docs/profiles/discrete-reuse.json) and
[one thread](docs/profiles/discrete-reuse-serial.json), but **all 18
[128-term pairs](docs/profiles/discrete-reuse-narrow.json) regressed**
in both time and peak RSS. A minimum chunk size still starts the worker
pool. The next revision (`2e2de20`) runs tables below 32,768 entries or
with one class on the calling thread. Sorted labels `0..k` also index the
counts directly; gapped labels still use binary search.

| Terms · threads | Method | Eight batches, ms | Peak RSS, MiB | Faster pairs |
|---|---|---:|---:|---:|
| [128 · 1](docs/profiles/discrete-compact-narrow.json) | Multinomial | 2.035 → 1.855 | 38.406 → 38.375 | 5/6 |
| 128 · 1 | Bernoulli | 1.813 → 1.536 | 38.430 → 38.391 | 6/6 |
| 128 · 1 | Complement | 2.065 → 1.787 | 38.383 → 38.391 | 6/6 |
| [65,536 · 1](docs/profiles/discrete-compact-serial.json) | Multinomial | 34.205 → 12.827 | 62.430 → 57.016 | 6/6 |
| 65,536 · 1 | Bernoulli | 50.287 → 14.097 | 74.469 → 62.523 | 6/6 |
| 65,536 · 1 | Complement | 28.445 → 22.203 | 62.945 → 57.508 | 6/6 |
| [65,536 · 4](docs/profiles/discrete-compact.json) | Multinomial | 31.802 → 8.363 | 62.438 → 57.055 | 6/6 |
| 65,536 · 4 | Bernoulli | 48.022 → 7.951 | 74.453 → 62.609 | 6/6 |
| 65,536 · 4 | Complement | 25.245 → 13.671 | 62.930 → 57.578 | 6/6 |

Measured 16 December 2026 on an Apple M5 Pro, macOS arm64, Rust 1.100.1.
Each entry compares the original `a2fab09` with `2e2de20`. Take the median
of six fresh workers per build and case, each with a separate memory pass
and five timed fits. Reverse both build and method order each round. All
36 wide pairs used less peak RSS. **Compact memory was mixed**: peak RSS
rose slightly for Complement and median extra RSS above the starting
point rose by 0.008–0.055 MiB across the three methods.

For each case the input, fitted count and log tables, and held-out
probability hashes agreed bit for bit across builds. Each worker also
checked its streamed fit against a single fit on the same integer counts.
The [independent reference](benchmarks/tests/continuation_reference.rs)
changes settings between calls and includes fractional counts.

```sh
# Freeze these two builds with the same Cargo profile and target directory.
# At a2fab09:
cargo run --release --locked -p sklearn-bench --example discrete_batches -- --save-worker target/discrete-original
# At 2e2de20:
cargo run --release --locked -p sklearn-bench --example discrete_batches -- --save-worker target/discrete-compact
target/discrete-compact --baseline target/discrete-original --batch-rows 32768 --width 128 --threads 1 --rounds 6 --repeats 5 --output target/discrete-compact-narrow.json
target/discrete-compact --baseline target/discrete-original --batch-rows 32768 --width 65536 --threads 1 --rounds 6 --repeats 5 --output target/discrete-compact-serial.json
target/discrete-compact --baseline target/discrete-original --batch-rows 32768 --width 65536 --threads 4 --rounds 6 --repeats 5 --output target/discrete-compact.json
```

### Continuous learning

For a short edit–measure cycle, save a baseline, change the implementation,
then measure the same ordered inputs. No live feed, Python or external
dataset is needed. Use new filenames for each iteration.

```sh
cargo xtask streams bench --output target/before.json
cargo xtask streams bench --compare target/before.json --require-equivalent --output target/after.json
cargo xtask streams bench --compare target/before.json --eta 0.1
cargo xtask streams drift --repeat-seeds
cargo xtask streams drift --batches
cargo xtask streams drift --alarms
cargo xtask streams sparse
cargo xtask streams decisions
cargo xtask streams decisions --rehearsal
```

`streams decisions` replays both delayed regressions on the 600-minute
pilot. `--rehearsal` generates a 36-day study offline. Read the first
table by answer and the second by complete day. [Change just one
attempt](docs/streams/replication.md#replay-the-decision-in-rust) to see
why a lower mean error can still leave the study incomplete.

`--require-equivalent` checks for identical scores and drift windows. Omit
it when intentionally changing the model. See the [development sample and
measured optimizations](benchmarks/fixtures/README.md). `sparse`
compares immediate and batched CSR updates with 16 stored features per
event at three different model widths. To experiment
on more data, use `--capture docs/streams/capture` for both runs.
`cargo xtask streams holdout` chooses a rate on the development prefix and
checks it on later forecasts. `cargo xtask streams traffic` compares
a five-minute lookback with the original features on the same later traffic
targets from minute 180. `cargo xtask streams horizon` tests a different
target: traffic and bike readings measured 300–390 seconds after issuance,
scoring issues from minute 240. `cargo xtask streams intervals` and
`cargo xtask streams changes` evaluate forecast bands and change
probabilities from minute 300. `cargo xtask streams drift --alarms`
tests the cost of starting over after two high-error windows, including
false alarms. `cargo xtask streams paired` runs a
same-build control; pass `--baseline` with the path to an earlier
`sklearn-bench` release executable to alternate two builds.

**Who gets a 90% interval?** [Compare split conformal with MAPIE](docs/research/intervals.md)
on 40 simulations with `cargo xtask intervals`. Check the bounds with Rust
Ridge, compare coverage by group and see what happens when an answer
arrives five forecasts later.

For a small batch exercise, run `cargo run --locked -p sklearn-bench --example traffic`.
Fit five models on two prefixes and [compare their forecasts on the same 11 issues](docs/streams/README.md#five-frozen-models-on-one-road).
The optional `cargo xtask reference sensor_reference` checks both fits against scikit-learn.

Read the [overnight scorecard](docs/streams/SCORES.md) or regenerate
it with `cargo xtask streams scorecard`. Each follow-up row
compares two methods on the same answers. The last-32 frequency, GaussianNB
and learned blend start scoring at different times. Use the
[cutoff guide](docs/streams/README.md#which-readings-count) before comparing
scores. To inspect each answer, [rebuild the observation studies](docs/streams/README.md#reproduce-the-evidence).
For the [workflow timing](docs/streams/README.md#how-much-time-does-one-command-save),
we compared ten fresh processes with one on the same checked input.

Run `cargo xtask streams verify` to check the archived NYC air temperatures,
Espoo traffic and Oslo bike totals, reproduce a known change in distribution,
and check the load measurements offline. `cargo xtask streams --help` lists
the opt-in experiments. Only `capture` calls the public feeds.
For a local HTML file, use `cargo xtask streams view docs/streams/capture
--output target/replay.html`. The command also accepts an immutable
`streams preview` directory while longer experiments are running.
See [sources, settings and limitations](docs/streams/README.md) or
[step through a forecast](https://dmoliveira.github.io/scikit-learn-in-rust/streams/).

### Bounded ensemble fitting

`cargo run --release --locked -p sklearn-bench --example voting_regressor`
compares widths 1, 2 and 4 in fresh processes. The thread pool stays at
four workers. Check both fit time and [peak memory by phase](docs/bounded-folds.md#does-fitting-more-members-at-once-help)
before deciding how many fits to run together.

For hard classification, [how many totals does a vote need?](docs/bounded-folds.md#how-many-totals-does-a-vote-need)
compares two and 128 classes on the same number of queries. This isolates
vote aggregation: each member reads one column of precomputed predictions.

```sh
cargo run --release --locked -p sklearn-bench --example hard_votes -- \
  --queries 262144 --threads 1 --rounds 6 --repeats 5 --output target/votes.json
```

To compare changes, first run the example on the earlier checkout with
`--save-worker target/hard-votes-before` in place of the measurement flags.
Give the second build its own Cargo target directory and pass `--baseline`
with the absolute path to the saved worker. The driver reverses both case
and worker order each round. It checks the executable hashes, a separate
ordered-map tally on every row and the input and output digests.

For stacking, use the [YearPredictionMSD](#opt-in-public-datasets) cache.
`cargo xtask profile-stacking` verifies the archive, prepares the official
split once, then checks every refitted feature and prediction across fresh
workers. [Read the results](docs/bounded-folds.md#sharing-a-fold-across-models)
before choosing training and prediction widths. For a short run:

```sh
cargo xtask dataset fetch year
cargo xtask profile-stacking --train-rows 10000 --rounds 1 --repeats 3
```

To compare two implementations of the same folds, freeze the first build
with `cargo xtask profile-stacking --save-worker target/stack-before`.
After the change, run `cargo xtask profile-stacking --baseline target/stack-before
--rounds 4 --output target/stack-pairs.json`. Each round reverses both width
and build order. The report records worker hashes and requires bit-for-bit
agreement across builds and widths. Use fresh paths for both files.

### Weighted batches

`cargo run --release --locked -p sklearn-bench --example sample_weight -- --threads 1`
measures regression summaries, power-zero deviance and a single SGD update
pass. [Compare two million rows](docs/sample-weights.md#two-million-rows)
with mixed weights, one contributor or none. The last case uses a separate
control that already rejects all-zero vectors before fitting.

The [ordered SGD study](docs/sample-weights.md#when-does-an-ordered-sgd-pass-help)
compares two Rust builds on Linux and macOS. One dense squared-error
pass with a constant step won 88/88 pairs. See the per-host intervals,
increased RSS and the slower Linux deviance control. Replay a report with
`cargo xtask profile-summary docs/profiles/weights-squared-ubuntu-420.json`.

In a later deviance comparison, **unchanged** SGD lost 22/22 Linux
pairs with repeating weights. Did that repeat? [Inspect the identical-worker
controls](docs/sample-weights.md#does-launch-order-change-the-result).
Compare one pair of builds with two replays of its exact launch schedule:

```sh
cargo xtask weight-repeat --check docs/profiles/weights-control-2-ab-154.json \
  docs/profiles/weights-control-2-aa-154.json docs/profiles/weights-control-2-bb-154.json
```

[`kernel_projection`](docs/sample-weights.md#predicting-after-a-zero-fit)
measures held-out prediction after a scalar-zero fit and after editing
one or all coefficient rows. All three cases check the exact product.

### Coordinate descent at two origins

Does adding `10¹²` to every reading change a fitted slope? The
[million-row study](docs/scaling.md#how-much-does-centering-cost)
times Lasso and weighted ElasticNet on eight features, then checks
32,769 independent predictions at both origins. The [paired workers](benchmarks/examples/coordinate_fit.rs)
compare Rust builds. `cargo xtask reference coordinate_reference`
checks the two estimators and their multi-task variants against scikit-learn.

#### What does checking the weight signs cost?

The [one-slope example](docs/sample-weights.md#what-if-every-weight-changes-sign)
shows why reversing all the weights is safe but mixing signs can make
the loss unbounded. To measure the cost for existing users, compare the
same **nonnegative** weights before (`a9d9a5c1`) and after (`ff753e6d`)
the change. Unweighted Lasso is the control. All 80 pairs matched on
input bytes, slopes, dual gap, iteration count and the prediction hash
for 32,769 held-out rows.

| Rows | Origin | Weighted ElasticNet fit, ms | Faster pairs | Paired ratio [95% block range] | Lasso control ratio |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 0 | 2.3248 → 2.3236 | 4/10 | 0.9982 [0.9842, 1.0020] | 0.9929 |
| 100,000 | 10¹² | 2.3267 → 2.2768 | 7/10 | 1.0148 [1.0040, 1.0195] | 1.0046 |
| 1,000,000 | 0 | 40.2471 → 39.7891 | 4/10 | 0.9895 [0.9689, 1.0080] | 0.9972 |
| 1,000,000 | 10¹² | 40.6431 → 39.9915 | 6/10 | 1.0204 [0.9759, 1.0475] | 0.9941 |

At a million rows and origin zero, the new median looks faster but the
new fit took **0.4143 ms longer** in the median matched pair. The median
peak was 158.94 MiB for both builds there. The two origins split the
million-row wins evenly overall. There is no consistent speedup.

These [100,000-row](docs/profiles/coordinate-sign-100000.json) and
[million-row](docs/profiles/coordinate-sign-1000000.json) runs used
one thread on an Apple M5 Pro. Each worker made a separate memory pass
and seven timed fits. Ratios are the median of `before / after` within
rounds. Ranges use all 3,125 resamples of five reversed-order pairs.
Follow the [worker instructions](docs/scaling.md#how-much-does-centering-cost)
at the revisions above, adding `--order-seed 154 --rounds 10 --repeats 7`
in place of the original round and repeat counts. To check the archives:

```sh
cargo xtask profile-summary docs/profiles/coordinate-sign-100000.json docs/profiles/coordinate-sign-1000000.json
```

### One-class sigmoid SVM

`cargo run --release --locked -p sklearn-bench --example sigmoid -- --threads 1`
times fitting and scoring 512 independent queries. Compare 8 and 32
features, with and without a row cache. The [8,192-row experiment](docs/svm.md#how-much-should-we-cache)
checks the support expansion and all held-out decisions across builds.

### Gaussian process factors

The [factor study](docs/gaussian-process.md) compares a fixed three-feature
RBF fit with its previous implementation, then does the same for two
normalized targets, per-row noise and two restarts. Exact fitting costs
cubic time in the number of training rows. Freeze the older worker first:

```sh
cargo run --release --locked -p sklearn-bench --example gp_factors -- --save-worker target/gp-before
```

Build the candidate separately. Use its own target directory if using
another checkout, and pass the path to the frozen worker:

```sh
cargo run --release --locked -p sklearn-bench --example gp_factors -- --baseline target/gp-before --rows 2048 --optimized-rows 384 --threads 1 --repeats 3 --rounds 4 --output target/gp-reuse.json
cargo xtask reference gp_reference
```

Each worker times fit, 257 posterior means and standard deviations, then
one new call for the first query. The coordinator checks exact digests
across workers, including the joint covariance for the single-target fit.
The reference suite checks scikit-learn separately. To see the raw
balanced-label variances and inspect [the triangular-factor check](docs/gaussian-process.md#what-can-a-tie-teach-us),
use `RUST_TEST_NOCAPTURE=1 cargo xtask reference gp_reference`.

### Target units

`cargo run --release --locked -p sklearn-bench --example target_scale -- --threads 1`
measures fitting, transforming the training targets and decoding 50,000
independent scores. The [two-million-row comparison](docs/scaling.md#whose-units-does-a-prediction-use)
checks the same known moments and all outputs on packed and strided columns.

### Opt-in public datasets

```sh
cargo xtask dataset list
cargo xtask dataset fetch covertype
cargo xtask dataset verify covertype
```

`list` shows the sources, download sizes and SHA-256 pins. `fetch` streams
one named dataset over HTTPS into `target/datasets/`, checks the length and
digest, then atomically installs each file. It reuses valid files and repairs
corrupted ones. `verify` checks the cache offline. For single-file datasets,
`cargo xtask dataset import NAME ARCHIVE` verifies your own local copy against
the same pin before installing it. `cargo xtask benchmark all`
and CI do not download these datasets. Data files stay outside Git.

For named public runs, shared preparation includes reading, decoding,
feature construction and staging inputs. The coordinator samples its own
peak and incremental RSS during that pass. Download, verification and
reference setup precede it. Worker clocks and memory are measured separately.

#### Local BenchAtlas splits

[Replay the saved comparison](docs/benchatlas.md#replay-the-saved-measurements)
with Python's standard library to see all 35 datasets, including fit time,
response time, peak worker memory and quality for both Rust builds and
scikit-learn.

If you already have a [BenchAtlas](https://github.com/dmoliveira/bench-atlas)
checkout with prepared data, compare the installed Rust **Python bindings**
with scikit-learn. Use a fresh output name each time. The runner reads the
local checkout and never fetches a dataset.

```sh
uv pip install . -r benchmarks/requirements.txt psutil==7.2.2
uv run --no-project python benchmarks/benchatlas.py "$ATLAS" --output target/atlas.jsonl
uv run --no-project python benchmarks/benchatlas.py "$ATLAS" --datasets har cover --models linear --tol 1e-4 --output target/atlas-multiclass.jsonl
uv run --no-project python benchmarks/benchatlas.py "$ATLAS" --datasets fraud --output target/atlas-fraud.jsonl
```

Set `ATLAS` to the checkout containing `docs/datasets/` and `data/prepared/`.
The [runner](benchmarks/benchatlas.py) verifies CSV, row ID and participant
file hashes against each `stats.json`. It checks that source rows and HAR
participants do not cross the supplied split. The report records exact test
matches after projection: different events can share predictors and target.
Use `--suite prepared` for all 12 prepared tasks, or `--suite local` for
[35 offline workloads](docs/benchatlas.md), including single-archive datasets.

| Dataset | Holdout | Primary score |
|---|---|---|
| `cancer` | Stratified, malignant = 1 | ROC AUC ↑ |
| `concrete` | Random, some mixes repeat | RMSE in MPa ↓ |
| `bike` | Last 3,476 hours | MAE in rentals ↓ |
| `housing` | Random, not spatial transfer | RMSE in dollars ↓ |
| `bank` | Stratified, excludes call duration | Average precision ↑ |
| `fraud` | Later transactions | Average precision ↑ |
| `har` | Nine unseen participants | Macro F1 ↑ |
| `cover` | Stratified, nearby sites may overlap | Accuracy ↑, also inspect macro F1 |

The first five run by default. `--models linear extra hist` compares
standardized Ridge or logistic regression, 32 depth-16 Extra Trees and 40
histogram boosting stages. Both engines get the same float64 arrays. Fit
medians, category vocabularies and scales on training rows only. The
constant uses the training mean or class frequencies. On `bike`, `linear`
also runs `calendar`: replace the numeric hour by a separate category for
each hour and working-day combination, then one-hot encode the calendar.
On the Atlas chronological 80/20 split this cut Ridge MAE from 168.24 to
85.13 rentals per hour in both engines. The encoded matrix grew from 7 to
75 columns. `cargo xtask benchmark bike` uses a different year boundary.

Each worker measures a warm-up for sampled process RSS, then times three
fresh fits and three full holdout predictions by default. Input preparation,
imports and scoring are outside the clocks. JSONL records per-call times,
peak and extra MiB, input and prediction hashes, classification log loss,
solver warnings and the largest output gap. Check warnings before comparing
solvers: logistic regression can reach 500 iterations at `--tol 1e-7`.
Matching seeds do not synchronize Extra Trees' random draws.

To check a speed change, [build each revision separately](#comparing-two-native-builds).
Install the new wheel in the active environment and the previous wheel under
`target/previous` with `uv pip install --no-deps --target target/previous OLD.whl`.
Replace scikit-learn with that previous build for four paired rounds:

```sh
uv run --no-project python benchmarks/benchatlas.py "$ATLAS" --datasets har --models linear --tol 1e-4 --baseline target/previous --rounds 4 --output target/atlas-pair.jsonl
```

Each pair of rounds reverses process order. The check requires distinct
extensions and bit-identical predictions or probability matrices. Repeats
measure timing variation on a fixed split, not variation across populations.

For **old Rust / new Rust / scikit-learn** in a single table, keep the
previous wheel installed as above. The extra raw loaders use pandas.
The [report](benchmarks/benchatlas_report.py) compares quality, fit time,
response time for the entire query set and sampled peak worker RSS. Run one
expensive suite at a time. Use `--datasets bike bank fraud --models extra`
instead of `--suite local` to focus on the forest changes. To measure the
tradeoff between prediction quality and latency, [compare two forest
sizes](docs/benchatlas.md#compare-two-forest-sizes) with `--trees`.

When comparing across the multi-output Ridge solver change, pass
`--check-ridge`. This [checks every Energy and M5 prediction](docs/benchatlas.md#how-to-read-a-run)
against an independent fit. Omit it to require exact old/new hashes there too.

```sh
uv pip install pandas==2.2.3
uv run --no-project python benchmarks/benchatlas.py "$ATLAS" --suite local --tol 1e-4 \
  --baseline target/previous --three-way --check-ridge --output target/atlas-all.jsonl
uv run --no-project python benchmarks/benchatlas_report.py target/atlas-all.jsonl \
  --old "$OLD_REV" --new "$NEW_REV" --csv target/atlas-all.csv > target/atlas-all.md
```

**Why check both scores and outputs?** On the HAR split (7,352 training
windows, 2,947 queries, 561 features), the [dense logistic solver](src/linear_model/logistic.rs)
shares slopes across four training rows for 3–8 classes, then scores eight
queries together. The [ordered sums](tests/classify.rs) keep the same
feature order for each logit and sample order for each gradient. In a local
one-thread comparison with `fdfa4413`, both builds took 123 iterations at
`tol=1e-4` and returned all 17,682 probabilities bit for bit. By contrast,
scikit-learn 1.10.0 took 111 iterations. Its macro F1 was close (0.95468
versus 0.95447), but one probability differed by 0.385.

#### Covertype: how much does a larger training set help?

[Covertype](https://doi.org/10.24432/C50K5N) by Jock Blackard, UCI Machine
Learning Repository (1998), is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The compressed file uses the same SHA-256 pin as scikit-learn's `fetch_covtype`.

```sh
cargo xtask benchmark covertype --quick --repeats 3 --output target/benchmarks/cover-1k
cargo xtask benchmark covertype --train-rows 100000 --repeats 3 --output target/benchmarks/cover-100k
cargo xtask benchmark covertype --repeats 3 --output target/benchmarks/cover-full
cargo xtask benchmark covertype --threads 4 --repeats 3 --output target/benchmarks/cover-parallel
```

One seeded permutation assigns each record a rank. Ranks below 464,809
form the training pool. Choose a prefix (`--quick` means 1,000 rows) and
always test on the last 116,203 ranks. The ten quantitative columns use
training means and scales; 44 wilderness and soil indicators remain binary.
Both engines see the same ordered rows for one epoch of averaged one-vs-rest
logistic SGD. The dummy always predicts the most frequent **training** class.
[Lean checks why this minimizes training mistakes](proofs/Baselines.lean).
Compare accuracy to balanced accuracy and macro F1 over all seven classes:
common cover types can mask poor rare-class recall. Nearby sites can appear
in both splits, so this measures random holdout performance, not transfer
to a new geographic region.

The Rust coordinator verifies, parses and preprocesses the data once. It
stages temporary native-endian arrays under `target/` (about 243 MiB for
full Covertype) and keeps test labels outside both workers. The clocks and
worker RSS exclude preparation. The comparison tests the estimators on
identical inputs; it does not independently validate the preprocessing.

#### Adult Income: what happens to missing and unseen categories?

```sh
cargo xtask dataset fetch adult
cargo xtask benchmark adult --repeats 3
cargo xtask benchmark adult-hist --seed 42 --threads 1 --repeats 3
```

[Adult](https://doi.org/10.24432/C5XW20) by Barry Becker and Ronny Kohavi
(UCI, CC BY 4.0) has an official 32,561/16,281 split. Fit a scaler on the
six numeric predictors (including `fnlwgt` as an input, not a weight) and a
one-hot encoder on eight categorical columns, both using only the training
file. Keep `?` as its own category. An unseen category gives an all-zero
block. The result has 108 columns. Compare logistic regression with constant
training class probabilities. F1 uses `>50K` as positive. These labels
describe a historical US census sample, not current or individual prospects.

**Can a perfect copy have zero importance?** [Shuffle age, its copy or
both](docs/research/permutation.md) on the same held-out rows. Compare
two feature budgets in native histogram boosting. The exercise includes
a two-row calculation, five development folds and twelve independent
synthetic controls. With Adult cached, check the held-out losses and
paired changes against the published numbers:

```sh
cargo xtask permutation --check docs/research/permutation-8cb80a12.json
```

#### Bike Sharing: can a calendar predict a future year?

```sh
cargo xtask dataset fetch bike
cargo xtask benchmark bike --repeats 3
cargo xtask benchmark bike-hist --seed 42 --threads 1 --repeats 3
```

[Bike Sharing](https://doi.org/10.24432/C5W894) by Hadi Fanaee-T (UCI,
CC BY 4.0) records hourly rentals in Washington, DC. Fit Ridge on 8,645
observed hours from 2011 and predict all 8,734 observed hours of 2012
without updating. Use hour crossed with working-day status, month, weekday
and holiday. Exclude IDs, realized weather and the counts `casual` and
`registered`: **their sum is the target**. Compare RMSE, MAE and R² to the
2011 mean. A random split would hide changes in ridership over time.

The `-hist` cases swap the linear estimator for a histogram gradient
booster on the same dense inputs: 40 stages, learning rate 0.1, at most
64 bins and 15 leaves, minimum leaf size 20, L2 penalty 1 and no early
stopping. On one Apple M5 Pro thread (seed 42, three trials), both engines
scored **86.50%** on Adult, with log losses 0.301848. Correcting the
[cut locations](docs/sample-weights.md#what-determines-the-cut) reduced
the largest probability difference from [0.00489](docs/reliability/runs/adult-hist.json)
to **5.23e-9**. Bike RMSE was **156.14** in both, worse than Ridge
(149.36) but better than the constant baseline (227.81). The largest
prediction difference was 1.15e-6 rentals.

| Workload | Fit ms, Rust / scikit-learn | Prediction ms | Fit peak MiB | Extra fit MiB |
|---|---:|---:|---:|---:|
| [Adult, 108 inputs](docs/reliability/runs/adult-hist-blocks.json) | 828.63 / 465.00 | 13.65 / 22.86 | 39.28 / 161.75 | 5.22 / 10.31 |
| [Bike, 68 inputs](docs/reliability/runs/bike-hist-blocks.json) | 223.96 / 67.71 | 12.41 / 11.45 | 12.92 / 130.69 | 1.66 / 1.86 |

These are `b2ab6fd` results. Process peaks include different runtime
overheads. Rust fits remain slower than scikit-learn. Compared with the
corrected `a674098` controls on [Adult](docs/reliability/runs/adult-hist-cdf.json)
and [Bike](docs/reliability/runs/bike-hist-cdf.json), Rust fit times fell
from 2,696.19 and 787.86 ms. Prediction times **rose** from 12.01 and
11.38 ms. These are separate runs with identical settings, scores and
maximum gaps. They do not isolate a cause for the prediction difference.

#### How much work can four histograms share?

The [training worker](benchmarks/examples/histogram_fit.rs) uses 262,144
rows × 8 columns with NaNs and a separate 32,769-row query set. Both cases
use explicit weights. In the second, every fifth training row introduces
a third label with zero mass. It still occupies a probability column.
Fit eight stages with at most 12 leaves, without early stopping.

```sh
# Save the corrected a674098 build, then run the second command at b2ab6fd.
cargo run --release --locked -p sklearn-bench --example histogram_fit -- --save-worker target/histogram-cdf
cargo run --release --locked -p sklearn-bench --example histogram_fit -- --rows 262144 --threads 1 --rounds 6 --repeats 5 --baseline target/histogram-cdf --output target/histogram-blocks.json
```

| Labels | Fit ms, before → after | Fit peak MiB | Extra MiB | Correct / 32,769 |
| --- | ---: | ---: | ---: | ---: |
| Binary | 165.97 → 127.91 | 41.84 → 39.56 | 19.83 → 17.55 | 28,761 |
| Three, middle label masked | 303.91 → 235.13 | 49.94 → 47.67 | 27.92 → 25.65 | 28,811 |

The [24 fresh workers](docs/profiles/histogram-blocks.json) alternate
build and case order. Times are medians of six worker medians, each
from five calls after a separate memory pass. Fit time and peak RSS fell
in all 12 pairs. The worker checks executable hashes and matches the
inputs, cuts, tree nodes, losses, feature importances, labels and
probabilities bit for bit within each case.

The [split search](src/ensemble/histogram/tree.rs) reads a row’s
derivatives once per four columns while preserving the order of additions
to each bin. Independent left and right sums protect a light child from
subtraction error. The first tree uses its derivatives directly. Later
class trees share the same pre-stage scores. See [how missing values
choose a branch](examples/histogram_boosting.rs).

#### Can several trees share a prediction step?

On Bike, many trees ask the same question about an hour or weekday.
The [batch predictor](src/ensemble/histogram/batch.rs) answers each
distinct question once for 64 rows, packing the answers into one word.
The key includes the missing-value direction: two splits at 0.5 can
agree everywhere except on NaN. A node sends its active bits left by
intersecting with the answer word, and right by intersecting with the
complement. Each row still gets one leaf value per tree in the original
order. [Lean](proofs/Baselines.lean) checks that routing invariant given
the split decisions, including the inactive bits in a short final batch.

An [earlier trial](docs/profiles/histogram-tiled.json) changed only the
order of traversal over tiles of rows. It improved Bike prediction from
11.36 to 9.40 ms but slowed Adult from 10.74 to 17.91 ms. Both peak
memory medians rose. We discarded it and tested the shared comparisons
against the same baseline in a fresh set of pairs.

The plan covers at most 64 trees at a time. Small requests (under 256
rows or eight trees), strided inputs, models with a tree larger than
32 leaves, and staged predictions use individual row walks.

Use the verified Adult and Bike files above. Save the first worker at
`a14faec`, then compare at `426c875` in the same checkout:

```sh
cargo xtask profile-histogram --save-worker target/hist-public-base
cargo xtask profile-histogram --baseline target/hist-public-base --rounds 6 --repeats 5 --output target/hist-public-masks.json
```

| Holdout | Prediction ms, walks → masks | Speedup | Prediction peak MiB | Fit ms | Fit peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adult, 16,281 people | 10.803 → 2.691 | 4.01× | 53.23 → 53.41 | 830.75 → 830.86 | 39.23 → 39.54 |
| Bike, 8,734 hours | 11.043 → 0.626 | 17.64× | 17.74 → 17.80 | 223.24 → 224.14 | 12.88 → 12.88 |

The [24-worker report](docs/profiles/histogram-masks.json) uses the
same 40-stage settings as the reference runs. The [coordinator](benchmarks/src/real/profile_histogram.rs)
hashes the prepared inputs and both executables before and after, reverses
case and build order each round and checks all 32,562 probabilities
and 8,734 forecasts bit for bit. Medians summarize six one-thread
workers per build and case, each timing five calls after a separate
memory pass. The masks reduced prediction time in all 12 pairs.
Median extra prediction RSS rose by 0.016 MiB on each dataset. The
0.5 ms RSS sampler can miss short-lived allocations. Fit medians rose
by less than 0.5%. These timings compare Rust builds on this host;
the earlier scikit-learn measurements came from a separate run.

#### Poker Hand: evaluate a million predictions in small batches

```sh
cargo xtask dataset fetch poker
cargo xtask benchmark poker --repeats 3
```

[Poker Hand](https://doi.org/10.24432/C5KW38) by Robert Cattral and Franz
Oppacher (UCI, CC BY 4.0) has 25,010 training hands and 1,000,000 test
hands. A depth-12 decision tree sees the original five suit/rank pairs.
The loader rejects impossible cards, duplicates and out-of-range labels.
The two trees can break equal-gain ties differently.

Inference time sums the 123 prediction calls per pass (122 × 8,192 rows
plus 576). File I/O, conversion and scoring are outside the clock. Sampled
RSS covers the whole pass, including batch buffers. Temporary files use
about 82 MiB. [ClassificationStats](src/metrics/classification_stats.rs)
combines per-class counts before computing global scores; [Lean checks
count addition](proofs/Baselines.lean). Never average batch F1s.

Check the class counts alongside accuracy: the two commonest hands make up
over 92% of the test set, while only three examples belong to class 9.
Splitting on one card at a time makes it difficult to learn relationships
across positions. Macro F1 gives each class equal weight, exposing this
limitation even when the two trees agree on most predictions.

#### YearPredictionMSD: does training memory have to grow with the data?

```sh
cargo xtask dataset fetch year
cargo xtask benchmark year --train-rows 1000 --batch-rows 1024 --repeats 3 --output target/benchmarks/year-small
cargo xtask benchmark year --train-rows 100000 --batch-rows 1024 --repeats 3 --output target/benchmarks/year-medium
cargo xtask benchmark year --repeats 3 --output target/benchmarks/year-dense
cargo xtask benchmark year --batch-rows 1024 --repeats 3 --output target/benchmarks/year-stream
cargo xtask benchmark year --batch-rows 8192 --repeats 3 --output target/benchmarks/year-wide
```

[YearPredictionMSD](https://doi.org/10.24432/C50K61) by Thierry Bertin-Mahieux
(UCI, CC BY 4.0) uses 90 timbre features per song. Preserve the official
artist-disjoint boundary: use a prefix of the first 463,715 rows, skip any
unused training rows, then test on the final 51,630. No shuffling. Predict
years directly and compare with the mean release year in the chosen prefix.
Budget about 202 MiB for the ZIP and 360 MiB of temporary space for a full run.

Both engines use Ridge with an intercept and α = 1. Without `--batch-rows`
both train in memory. With it, Rust accumulates [centered cross-products](src/linear_model.rs)
one chunk at a time and solves once; scikit-learn Ridge always trains on
the full selected matrix. The streamed timer sums the updates and final
solve, excluding reads. Compare Rust runs against the same dense reference
and check the maximum prediction gap alongside peak RSS. The [merge
identity](proofs/Streaming.lean) holds in exact arithmetic; changing chunk
size may still change rounding. Test prediction uses the same dense holdout.

#### HIGGS: train one pass over 10.5 million events

```sh
cargo xtask dataset fetch higgs
cargo xtask benchmark higgs --quick --repeats 3 --output target/benchmarks/higgs-1k
cargo xtask benchmark higgs --train-rows 100000 --repeats 3 --output target/benchmarks/higgs-100k
cargo xtask benchmark higgs --train-rows 1000000 --repeats 3 --output target/benchmarks/higgs-1m
cargo xtask benchmark higgs --repeats 3 --output target/benchmarks/higgs-full
```

[HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) by Daniel Whiteson
(UCI, CC BY 4.0) contains 11 million simulated particle-physics events.
Budget **6 GiB free** for the 2.62 GiB gzip file and up to 2.46 GiB of
temporary arrays. Its SHA-256 matches the [TensorFlow Datasets pin](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/higgs.txt).
Even a quick run reads and validates the whole archive: the last 500,000
events always form the test set. The separate preparation time covers
decoding, validation, staging and the training prior, excluding download
and checksum verification.

Both implementations use the 28 features as supplied, with no fitted
rescaling or shuffling. They declare both classes on the first `partial_fit`
and keep the same model and sample clock for one pass. A fresh model
starts each trial. Default `--batch-rows 8192` needs about 1.8 MiB per
training batch of features and labels. Timing sums estimator calls only.
Worker peak RSS includes data buffers, runtime and model memory. Prediction
uses the fixed dense test matrix (about 107 MiB); scoring retains 500,000
probability pairs per engine and sorts test scores for exact [binary ROC
AUC](src/metrics.rs). Equal scores receive half credit. Only training is
out of core. Compare both log loss and AUC to the constant training prior.

**Averaging experiment.** Run `cargo xtask benchmark higgs --average`
to average the iterates in both engines. This is a separate diagnostic:
with averaging, scikit-learn 1.10.0 can resume binary `partial_fit` from a
stale unaveraged intercept. In a [zero-feature-value example](tests/stochastic.rs)
with eight positive labels, the mean of eight logistic intercept updates
is about 0.02237. Rust returns it for batches of 1, 4 or 8. The pinned
reference returns 0.005, 0.01247 and 0.02237 respectively. The default
online comparison disables averaging in both engines. Inspect the maximum
probability gap, not just aggregate accuracy.

#### SUSY: how much do the ten derived features help?

```sh
cargo xtask dataset fetch susy
cargo xtask benchmark susy --low-level --repeats 3 --output target/benchmarks/susy-low
cargo xtask benchmark susy --repeats 3 --output target/benchmarks/susy-all
cargo xtask benchmark susy --batch-rows 1024 --repeats 3 --output target/benchmarks/susy-small
cargo xtask benchmark susy --seed 7 --repeats 3 --output target/benchmarks/susy-seed
```

[SUSY](https://doi.org/10.24432/C54606) by Daniel Whiteson (UCI, CC BY
4.0) has 4,500,000 training events followed by 500,000 test events.
Allow 2 GiB for the 880 MiB download and temporary files. Every run
validates the binary target and all 18 predictors. `--low-level` retains
only the first eight detector measurements. The remaining ten features
are functions of those measurements, which can help a linear classifier
use nonlinear relationships. Compare ROC AUC and log loss against the
same training prior on exactly the same rows.

Use the HIGGS protocol above: one unshuffled, unaveraged logistic SGD
pass, with 8,192 rows per update by default. Varying the chunk size
tests whether training resumes correctly. Changing the seed is a
negative control: with fixed input order and zero initialization it
should have no effect. These runs do not estimate variation across splits.

#### Criteo: how much does the categorical hash width matter?

```sh
cargo xtask dataset fetch criteo
cargo xtask dataset verify criteo
cargo xtask benchmark criteo-small --train-rows 1000000 --batch-rows 8192 --repeats 3
cargo xtask benchmark criteo --train-rows 1000000 --batch-rows 8192 --repeats 3
```

Use Criteo's [Display Advertising Challenge research release](https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/)
(`dac-v1`, assembled by Olivier Chapelle, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)).
The [Figshare archive](https://doi.org/10.6084/m9.figshare.5732310.v1)
is 4,576,820,670 bytes. The SHA-256 pin comes from the same-size
[Recommenders mirror](https://huggingface.co/datasets/Recommenders/criteo/blob/1d462d3f6add11c4b4d5b7567da59a3311ee909e/dac.tar.gz).
If you already have `dac.tar.gz`, run
`cargo xtask dataset import criteo /path/to/dac.tar.gz` instead of `fetch`.

The [release notes](https://github.com/tneller/criteo/blob/master/readme.txt)
describe seven days in chronological order, with clicks and non-clicks
subsampled at different rates. The last 500,000 of 45,840,617 labeled
`train.txt` rows are the fixed test suffix, not a known calendar day.
The competition's `test.txt` has no labels. Choose a training prefix of
1,000 (`--quick`) through 45,340,617 rows (default). Even quick runs
stream and validate the entire labeled file inside the gzip tar archive.

`criteo-small` uses 65,536 buckets and `criteo` uses 1,048,576.
The [reader](benchmarks/src/real/criteo.rs) hashes `C1=value` through
`C26=value` with signed Murmur3, sums collisions and drops zeros.
The following 13 columns are signed `log1p(abs(x)) / 10` clipped to
±1. Missing fields contribute nothing. Budget **12 GiB free** for the
archive and at most 6.71 GiB of temporary inputs: 26 packed bucket/count
words, 13 `f32` values and one label byte for training rows only.

Both engines decode identical `f64` CSR batches for training and prediction
(`--batch-rows` defaults to 8,192, maximum 65,536). They run one unshuffled,
unaveraged logistic `partial_fit` pass with L2 α = 0.0001 and constant
η = 0.01. Timing and throughput cover estimator calls; decoding, CSR
conversion and scoring are outside the clocks. Compare log loss and ROC
AUC against the selected training prefix's click rate. The reported
prevalences describe the sampled release, not live traffic.

#### MNIST and Fashion-MNIST: how does the same classifier handle different images?

```sh
cargo xtask dataset fetch mnist
cargo xtask dataset fetch fashion-mnist
cargo xtask benchmark mnist --threads 8 --repeats 3
cargo xtask benchmark fashion-mnist --threads 8 --repeats 3
cargo xtask benchmark mnist-knn --threads 8 --repeats 3
cargo xtask benchmark fashion-mnist-knn --threads 8 --repeats 3
cargo xtask benchmark mnist-mlp --repeats 3
cargo xtask benchmark fashion-mnist-mlp --repeats 3
```

The first two runs use one epoch of averaged, unshuffled one-vs-rest
logistic SGD. The `-knn` runs use exact Euclidean search with five
uniform votes. Each full k-NN pass compares **600 million pairs**. Try
`--quick` first (1,000 training images), or `--train-rows 10000` for
an intermediate step. Set `--output` to keep separate reports.

The `-mlp` cases use the same pixels and split. See the
[three-epoch learning and memory comparison](docs/mlp.md) and the
[controlled exact-neighbor comparison](docs/scaling.md).

For a matched Rust comparison, freeze the earlier build in its own
checkout, then pass the absolute path of that file to the later build.
Use a separate Cargo target directory per checkout. A same-hash pair is
a repeatability check, not evidence of a change.

```sh
cargo xtask profile-mlp --save-worker target/mlp-before
# In the later checkout, set BEFORE to the frozen executable's absolute path.
cargo xtask profile-mlp --baseline "$BEFORE" --rounds 4 --repeats 3 --output target/digits-mlp.json
cargo xtask profile-mlp --baseline "$BEFORE" --fashion --rounds 4 --repeats 3 --output target/fashion-mlp.json
```

The [profiler](benchmarks/src/real/profile_mlp.rs) checks the dataset,
prepares one shared split, alternates fresh workers and rechecks both
executable hashes at the end. Each worker profiles memory separately,
then times three fits and three calls to `predict_proba`. It checks all
probability rows and returns SHA-256 digests of the parameters and test
probabilities. Both digests and the predicted labels must agree across
workers. The three losses must repeat within a build; compare the stored
curves across builds when the loss definition is the same. Use
`--train-rows 1000` for a smaller control with the full test set.

[MNIST](https://www.tensorflow.org/datasets/catalog/mnist) by LeCun,
Cortes and Burges contains handwritten digits. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
by Xiao, Rasul and Vollgraf (Zalando SE, [MIT](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE))
contains clothing and accessories. The download pins match TensorFlow
Datasets. Allow about 42 MiB for both downloads and 420 MiB for a full
temporary split. The [IDX reader](benchmarks/src/idx.rs) checks
magic numbers, counts, 28 × 28 dimensions, payload lengths and class
IDs before converting pixels to `f64` divided by 255. [Lean checks the
distance scaling identity](proofs/Neighbors.lean) in exact arithmetic;
floating-point ties at the fifth neighbor can still affect predictions.
The [normalized pixel experiment](docs/pixel-neighbors.md) shows a tie
that changes the selected ID and checks the fix against a full sort.
At 256 queries on one thread the revised Rust scan took about one sixth
of the original time on the Mac and one third on [Linux](docs/pixel-neighbors.md#linux-x86-64-on-amd-epyc-9v45).
Scikit-learn still predicted faster on both full image tests on each host.

Use the original 60,000 training images or a prefix. All 10,000 official
test images stay in file order. k-NN receives at most 256 queries per
call, including a final 16-row batch. Timing covers all 40 calls. The
fitted model retains the training images. Compare per-class error counts
with each class's test count and the training majority. For Fashion-MNIST,
IDs 0–9 mean T-shirt/top, trouser, pullover, dress, coat, sandal, shirt,
sneaker, bag and ankle boot.

#### RCV1-v2: one document can have several topics

```sh
cargo xtask dataset fetch rcv1
cargo xtask benchmark rcv1 --repeats 3
```

This experiment uses derived research data from **Reuters Corpus, Volume 1
(Reuters Ltd.)**, corrected and vectorized by [Lewis, Yang, Rose and Li
(2004)](https://jmlr.org/papers/v5/lewis04a.html). Credit Reuters and
the LYRL2004 collection when publishing results. The six files are the
[scikit-learn RCV1-v2](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_rcv1.html)
Figshare mirrors of the vectors and topic judgments. For original stories
and their separate access agreements, see [NIST](https://trec.nist.gov/data/reuters/reuters.html).
Allow 2 GiB of disk for the compressed inputs and temporary CSR arrays.

The [reader](benchmarks/src/real/rcv1.rs) joins labels to document IDs,
rejecting duplicates, missing judgments and invalid sparse indices. Train
on the LYRL2004 training file (23,149 documents), then predict the four
test parts in order (781,265 documents). Keep the supplied log TF-IDF
weights and 47,236-column vocabulary. This tests learning on published
features, not fitting a text vectorizer on raw training documents.

Both workers train a separate averaged logistic SGD model for each of
four broad topics: CCAT (corporate/industrial), ECAT (economics), GCAT
(government/social) and MCAT (markets). A document can match any subset.
Each model uses five unshuffled passes. The dummy predicts each topic's
training majority. Micro F1 pools counts across topics; macro F1 weights
all four equally. The scores describe this subset, not all 103 topics.

Rust and SciPy read one sparse split at a time. The reports divide sampled
worker peak bytes by the corresponding number of nonzeros. This includes
runtime and model overhead as well as CSR storage. Conversion into each
library's CSR layout occurs before the clock and sampling. [Lean verifies
that skipping zero terms preserves the exact dot product](proofs/Coordinate.lean).

#### Centered PCA on Reuters documents

Use the same [Reuters research data](#rcv1-v2-one-document-can-have-several-topics),
without topic labels as features. The native [PCA profiler](benchmarks/src/real/profile_pca.rs)
verifies all six files, fits eight axes on the official training split and
transforms every held-out document. Then it transforms the first 256 test
documents individually, checking every score against the batch by its bits.

```sh
cargo xtask dataset verify rcv1
cargo xtask profile-pca --threads 4 --rounds 1 --repeats 3
```

To compare two revisions, freeze the older worker with
`cargo xtask profile-pca --save-worker target/pca-before`. Build the new
revision with its own Cargo target directory. Pass the path to the frozen
worker in place of `target/pca-before` if using separate checkouts.

```sh
cargo xtask profile-pca --baseline target/pca-before --threads 4 --rounds 4 --repeats 3 --output target/pca-pairs.json
cargo xtask reference pca_reference
cargo xtask reference geometry_reference
```

The coordinator rejects identical executables and checks their hashes
again after the last round. It requires identical SHA-256 digests for
the fitted values and the 6,250,120 scores. File preparation, query
construction, result hashing, orthogonality and retained-energy checks
run outside the timers. Each phase samples RSS separately on the first
call. For sparse projection that first call also prepares the offset;
the timing trials reuse it. The singleton phase includes 256 result
allocations, with the full query and batch scores still in memory.
[Read the measurements and the independent checks](docs/centered-pca.md).

#### NYC yellow taxis: predicting March trip duration at pickup

```sh
cargo xtask dataset fetch taxi
cargo xtask benchmark taxi-feb --repeats 3
cargo xtask benchmark taxi --repeats 3
```

Use the January–March 2024 [NYC Taxi and Limousine Commission yellow
trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
under [NYC Open Data terms](https://opendata.cityofnewyork.us/overview/#termsofuse).
TLC publishes vendor submissions and does not guarantee their accuracy.
The cache pins all three Parquet files by size and SHA-256. Allow 1.5 GiB
of disk including temporary files. `taxi-feb` learns from February alone;
`taxi` adds January. Both predict on the same March trips.

The [Rust reader](benchmarks/src/real/taxi.rs) streams 8,192 rows at a
time from three nullable columns: `tpep_pickup_datetime` and
`tpep_dropoff_datetime` (local INT64 timestamps in microseconds) and
`PULocationID` (INT32). Reject nulls, pickups outside the named month,
unknown zones (outside 1–263), durations outside 1–120 minutes, trips
touching the skipped March 10 hour, and training trips ending at or after
March 1. Reports count rejected rows by split. These scores describe
filtered, completed trips, excluding very long rides.

Only pickup information enters Ridge: daily and half-daily sine/cosine
pairs, six weekday indicators (Monday as reference) and three airport
origin flags (Newark, JFK, LaGuardia). Drop-off time supplies the target
and eligibility check. Compare the historical **training mean** to both
models in minutes, including the [nearest-rank P95](proofs/Baselines.lean)
of absolute errors. Rust fits in 8,192-row updates by default (adjust with
`--batch-rows`); scikit-learn fits a dense array. Both predict on a dense
March matrix. The coordinator retains labels for exact quantile scoring.

#### MovieLens 25M: how well can simple user and movie biases predict later ratings?

```sh
cargo xtask dataset fetch movielens
cargo xtask benchmark movielens --repeats 3
```

For an existing [GroupLens archive](https://grouplens.org/datasets/movielens/25m/),
replace `fetch` with `cargo xtask dataset import movielens /path/to/ml-25m.zip`.
Follow the [MovieLens 25M research terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html):
acknowledge GroupLens and [Harper & Konstan (2015)](https://doi.org/10.1145/2827872),
imply no endorsement and obtain permission for commercial use or redistribution.
No ratings are published with the reports.

The [reader](benchmarks/src/real/movielens.rs) uses **timestamps**, because
the CSV is ordered by user and movie. Learn from 23,799,461 ratings before
2019-01-01 UTC. Evaluate on all 1,200,634 later ratings, including new users
and titles, with no holdout updates. Give each training user and movie its
own column. Each CSR row has at most two unit entries. Both workers see the
same seeded training permutation and run three epochs of averaged L2 SGD
on deviations from the global training mean, without an intercept.

The prediction in stars is `mean + user_bias + movie_bias`. An unseen ID
adds zero; if both are unknown this gives the global mean. [Subtracting
the mean from both sides preserves the error](proofs/Baselines.lean).
No clipping or rounding is applied. Compare RMSE and MAE with three
training-only baselines: global, per-user and per-movie means. The latter
two fall back to the global mean for unseen IDs. Cold counts are test
**rows**, not distinct IDs. This evaluates rating prediction, not ranking.
Allow 1 GiB of disk and several GiB of RAM; each worker loads the sparse
training matrix, never a dense user-by-movie table.

**Is an unrated movie a zero?** [Try a two-by-two example](docs/research/masked.md)
and replay masked versus zero-filled NMF on twelve generated matrices and
a warm slice of MovieLens. With the ratings cached, `cargo xtask masked-nmf`
checks both archives and reports how often masking beats both controls.
The two-bias model wins on all five real starts.

#### MovieLens 25M: will the next like make the top ten?

Use the same verified cache and research terms. Rank all previously unseen
training movies for each eligible user. [Compare popularity, item cosine
and pairwise factors](docs/research/ranking.md) on 10,314 people. Read the
warm-user timings separately: 5,702 users fall back to popularity.
The guide includes a full-sort control, an independent replay and paired
user intervals. Only aggregates and digests are published.

Check the recorded [four-pair comparisons](docs/research/ranking.md#check-the-pairs-offline)
without downloading any ratings:

```sh
cargo xtask movie-ranking --check docs/research/movie-ranking-*-pairs.json
```

To run the experiment and independently replay it with the verified cache:

```sh
RAYON_NUM_THREADS=1 cargo xtask movie-ranking --output target/ranks.json
cargo xtask movie-ranking --replay target/ranks.json
```

### Scaling experiments

The [scaling guide](docs/scaling.md) compares matched revisions on
Covertype and both image sets, then varies sample count and thread budget
at a fixed streaming batch size. [Dense kernel measurements](docs/profile-dense.md)
break down allocations, blocking and tree traversal on smaller fixtures.

### Seven default experiments

The same [Rust data generator](benchmarks/src/data.rs) runs in both workers.
Six workloads simulate use cases with seeded `f64` data. The seventh uses
the [UCI handwritten digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
bundled with scikit-learn. Synthetic training and test rows use independent
random streams. For digits, one seeded permutation supplies disjoint splits.
`--quick` caps synthetic inputs at 2,048 training and 256 test rows, keeping
the full digits split.

| Case | Question | Train / test × features | Held-out checks |
|---|---|---:|---|
| `ridge` | Predict noisy linear energy demand | 100,000 / 20,000 × 16 | RMSE, MAE, R² |
| `logistic` | Estimate churn probability under class imbalance | 50,000 / 10,000 × 12 | Log loss, accuracy, positive-class F1, balanced accuracy |
| `digits` | Classify 8 × 8 images by five nearest neighbors | 1,437 / 360 × 64 | Accuracy, macro F1 over ten classes, balanced accuracy |
| `kmeans` | Recover four overlapping delivery zones | 40,000 / 10,000 × 2 | Adjusted Rand index (ARI), cluster purity |
| `scale` | Standardize sensors with different offsets and gains | 200,000 / 50,000 × 16 | Worst absolute column mean and deviation of population SD from one |
| `kde` | Estimate the density of standard Gaussian sensor readings | 10,000 / 512 × 4 | Mean log density, MAE against the known log density |
| `forest` | Predict nonlinear house prices using 16 depth-limited trees | 10,000 / 2,000 × 8 | RMSE, MAE, R² |

### What this early run shows

Apple M5 Pro, 64 GiB, macOS arm64, rustc 1.100.1, CPython 3.12.16,
scikit-learn 1.10.0, NumPy 2.3.5, SciPy 1.18.1. Seed 42, **one thread per
engine**, median of seven timed calls. Each cell is **Rust / Python**.
Times are per batch; memory is sampled peak process RSS.

| Workload | Fit ms | Inference ms | Fit MiB | Test MiB |
|---|---:|---:|---:|---:|
| Energy demand | 2.574 / 2.272 | 0.072 / 0.099 | 19.88 / 141.09 | 22.48 / 143.59 |
| Customer churn | 8.869 / 7.828 | 0.095 / 0.110 | 12.44 / 122.47 | 12.53 / 122.50 |
| Handwritten digits | 0.021 / 0.140 | 3.544 / 1.095 | 8.41 / 119.95 | 8.91 / 120.62 |
| Delivery zones | 1.178 / 2.073 | 0.044 / 0.084 | 8.06 / 126.66 | 8.14 / 126.66 |
| Sensor calibration | 2.264 / 8.113 | 0.362 / 0.743 | 30.98 / 155.86 | 43.31 / 168.11 |
| Sensor density | 0.008 / 1.013 | 26.186 / 114.252 | 6.91 / 119.09 | 7.14 / 119.17 |
| House prices | 116.819 / 289.177 | 1.271 / 2.048 | 9.84 / 126.75 | 10.73 / 127.30 |

- **Digits:** both predicted the same labels and got 351 of 360 right
  (97.5%). Rust fit faster, but Python classified the batch about 3.2×
  faster. How often you refit matters. A [later exact byte scan](docs/byte-neighbors.md)
  compares those Rust panels with packed pixels and checks every top-five
  neighbor against a full sort.
- **Scaling:** the largest difference in transformed values was below `5e-13`.
  Both processes grew by **6.125 MiB** during the test call despite very
  different total footprints.
- **Forests:** Rust and Python achieved R² of **0.8240** and **0.8221**.
  A shared seed does not produce the same bootstrap draws in different
  random number generators. The RMSE between predictions was 6.87, distinct
  from either model's RMSE against the test targets. [Replaying the same
  bootstrap rows](docs/forest-draws.md) narrowed that gap to 2.15 while
  **increasing** Rust's error against the targets.

### What changed in Rust

Compare the [first snapshot](https://github.com/dmoliveira/scikit-learn-in-rust/blob/87a4d2a/docs/benchmarks/report.json)
with the [new trials](docs/benchmarks/report.json). These are two Rust runs
on the same machine and split, using the settings above. Small differences
can reflect system load or allocator reuse.

| Rust workload | Earlier → current median | What to study |
|---|---:|---|
| k-NN prediction | 20.326 → 3.544 ms | [Scan eight queries together](src/neighbors/search.rs) without storing all pairwise distances. Check [ties and extreme norms](tests/neighbors.rs). |
| Binary logistic fit | 33.313 → 8.869 ms | [Share one exponential](src/logit.rs) between loss and gradient, then [merge gradients in a fixed order](src/linear_model/logistic.rs). |
| Churn probabilities | 0.440 → 0.095 ms | Write both probabilities directly. The [tail tests](tests/classify.rs) cover confident predictions where subtracting from one loses precision. |
| K-means fit | 2.567 → 1.178 ms | [Reuse assignments](src/cluster/centroid.rs) and check whether any label changed. Both implementations found the same partition. |
| Ridge fit | 3.376 → 2.574 ms | [Center one block at a time](src/linear_model.rs) using the shard means. Check the result against [an independent SVD solve](tests/stream.rs). |

### Scaling lessons

The [sensor scaling run](docs/benchmarks/report.json) fits `StandardScaler` on
200,000 rows and checks 50,000 held-out rows. Its diagnostics are the worst
absolute transformed-column mean and the largest population-standard-deviation
deviation from one. They describe this finite test split; exact zero is not an
expected outcome.

The [centered-merge identity](proofs/Streaming.lean) is useful when deriving
streaming sufficient statistics: shard means can be reconciled with a
cross-product correction, avoiding a second pass over all rows. It is an exact
algebraic identity, not a statement about floating-point execution or the
benchmark result. The proof does not establish that an implementation meets
its assumptions, nor does it cover rounding, overflow, missing values or
solver tolerances. Use numerical tests and measurements for those questions.

For a math exercise, compare the [per-query sum](proofs/Neighbors.lean),
[binary residual](proofs/Coordinate.lean) and [centered cross-products](proofs/Streaming.lean)
with their Rust loops. Lean checks the identities; the numerical tests
exercise rounding, memory layouts and solver tolerances.

### How the comparison works

1. **Isolation.** Each experiment runs one fresh process per implementation,
   sequentially, alternating which engine goes first. `--threads` sets the
   Rayon, BLAS and OpenMP thread limits and the Python forest job count.
   This is a requested budget, not CPU affinity. Some operations are serial.
2. **Time.** Each phase has one profiled warm-up. The [same Rust clock](benchmarks/src/lib.rs)
   then measures fitting a fresh model or inference on the final fitted
   model. For batched runs it sums the estimator calls for a complete pass.
   Inference uses `predict`, `predict_proba` for binary probability models,
   `transform` for scaling and `score_samples` for density. Estimator
   validation, internal copies and result allocation count. Startup, imports,
   generating arrays, moving them into NumPy, dropping prior results, extracting
   predictions and scoring are outside the timers. Throughput is rows divided
   by median seconds. Ratios use Python time divided by Rust time.
3. **RAM.** A separate thread samples the worker's current resident set before,
   during (about every 0.5 ms) and immediately after the first call, with the
   output still alive. Sampling stops before timed trials. Peak includes
   runtime, libraries, inputs and allocator pages; extra is peak minus that
   phase's baseline. The test phase starts after releasing caller-owned training
   inputs, with the fitted model and any dense test input present. For
   streamed inputs, batch buffers are allocated during the pass. Models may retain
   data, and allocators can retain pages. A zero increase can reflect reuse
   or a missed short peak. This measures the worker, not the whole machine,
   helper processes or serialized model size.
4. **Quality.** [One Rust scorer](benchmarks/src/quality.rs) evaluates both
   outputs against the same held-out truth. A separate column compares outputs
   to each other. For instance, the two K-means partitions agree perfectly
   (ARI 1) but achieve ARI 0.770 against the generating zones. Cluster names
   do not matter; [Lean checks the pair-count identity](proofs/Baselines.lean).
   Scaling diagnostics on unseen rows need not be zero.

The [settings table](docs/benchmarks/README.md#relative-time-and-prediction-agreement)
records matching hyperparameters. Implementations can do different work:
the exact Rust KDE scans the stored rows, while scikit-learn builds a tree.
K-means uses the same four initial centers and one Lloyd run. Distance ties
at a neighbor cutoff can change labels. Repeats measure timing variability on
one split. Rerun with other seeds, thread budgets and hardware before drawing
conclusions about a different workload.

## Native Rust

```sh
cargo xtask benchmark --rows 250000 --repeats 7
```

The [Rust benchmark](examples/benchmark.rs) creates seeded `f64` inputs
outside the timer, warms each estimator once and reports median elapsed
time for fitting and returning the output. On an Apple M5 Pro, macOS arm64,
with 18 Rayon threads, a release build measured:

| Median of 7 trials | Native Rust |
|---|---:|
| StandardScaler · fit + transform | 3.311 ms |
| Ridge · fit + predict | 0.950 ms |
| Gaussian KernelDensity · fit + score | 4.757 ms |

Scaling and ridge use 250,000 × 16 inputs. Ridge predicts 512 rows.
KDE uses the first 10,000 training rows and scores 512 queries. Set
`RAYON_NUM_THREADS` before launching to compare thread counts.

## Earlier Python interface comparison

One local run on an Apple M5 Pro, macOS arm64, 18 logical CPUs. Python 3.12.16,
NumPy 2.5.5, scikit-learn 1.10.0, rustc 1.100.1, release build. Both libraries
used their default thread settings. These are **wall times for these workloads**,
not equal-thread comparisons or a general speed guarantee.

| Median of 7 trials | scikit-learn | Rust via Python | sklearn / Rust |
|---|---:|---:|---:|
| StandardScaler · fit + transform | 14.18 ms | 3.90 ms | 3.63× |
| Ridge · fit + predict | 6.14 ms | 1.65 ms | 3.73× |
| Gaussian KernelDensity · fit + score | 116.80 ms | 4.63 ms | 25.20× |

This separate run generated seeded, dense `float64` data outside the timer,
checked outputs against scikit-learn, then alternated call order. The timings
include input copies at the NumPy boundary, training and returning the output.
Scaling and ridge use 250,000 × 16 training matrices. Ridge predicts 512 new
rows. KDE uses 10,000 training rows and 512 queries in 16 dimensions. The
Rust KDE does an exact parallel scan; scikit-learn defaults to a tree. Lower
dimensions, larger training sets or approximate search may favor the tree.

The two runs used different random generators and interfaces. The ratios in
this table use only the paired, alternating Python calls.

## When rows outgrow memory

```sh
cargo run --release --locked --example stream
```

This example generates a million rows in chunks of 8,192, trains a single
ridge model, and checks a fresh prediction. Peak resident memory measured
4,128,768 bytes locally. The full 1,000,000 × 16 input alone would occupy
128,000,000 bytes. The generator, temporary arrays and allocator all affect
RSS. This example measures a single Rust process, not Python.

Ridge retains a centered Gram matrix and a right-hand side, requiring **O(p²)**
state for `p` features. Large, narrow batches are split into at most 64 shards.
Training costs O(np² + p³); streaming helps with row count, not extremely wide
data. Consider sparse operations or SGD for high-dimensional features.

### CLI checkpoint sizes

How much state does a streaming fit save? The [offline sizing experiment](cli/tests/workflow/checkpoint_sizes.rs)
generates 128 rows once per width and sends the same feature values to all
three estimators. The supervised target cycles through 0 to 7. Each model
trains in one batch; a separate `inspect` process checks its row count and
feature width. Run from the repository root:

```sh
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 cargo test --release --locked -p sklearn-cli --test workflow checkpoint_sizes -- --ignored --nocapture
```

Serialized JSON bytes on macOS arm64, including headers and restart state:

| Features | Ridge | GaussianNB (8 classes) | MiniBatchKMeans (8 centers) |
|---:|---:|---:|---:|
| 32 | 21,678 | 11,992 | 12,146 |
| 512 | 5,175,873 | 178,978 | 88,895 |
| 1,024 | 20,659,111 | 357,117 | 170,973 |

Doubling the last width nearly quadrupled the Ridge file because it
stores all pairwise feature products. Even the 512-feature model exceeds
the 4 MiB forecast limit. The [ordinary CLI](README.md#train-from-csv)
defaults to 64 MiB per file, over three times the largest measured save.
The limit counts bytes, including UTF-8 names and trailing whitespace;
it does not bound working memory. Change it with `--max-checkpoint-bytes`
on each invocation. The writer stops at the limit and the reader checks
for one extra byte before accepting a complete document. Only a model
that passes read-back validation can replace an earlier fit.

The command prints SHA-256 digests for matched comparisons. All nine
sizes and digests agreed before and after adding the budget, using the
same inputs and build settings. Float formatting and learned state can
affect file sizes on other inputs or builds.

## A million rows of sparse preprocessing

```sh
cargo run --release --locked --example wide_preprocessing
```

The [Rust example](examples/wide_preprocessing.rs) permutes a million
distinct values in (0, 1). It fits two maps to the endpoints, then times
their transforms, including allocation and CSR validation. A local macOS
arm64 run with rustc 1.100.1 measured these medians after one warm-up:

| Transform | Columns | Stored entries | CSR buffers | Dense `f64` equivalent | Median of 7 |
|---|---:|---:|---:|---:|---:|
| Cubic splines | 100,003 | 4,000,000 | 71.63 MiB | 800.024 GB | 54.957 ms |
| One-hot uniform bins | 100,000 | 1,000,000 | 23.26 MiB | 800.000 GB | 19.242 ms |

The example checks that each row sums to one. Buffer sizes use the allocated
capacities of the values, column indices and row offsets. They exclude the
input, fitted map and other process memory. The dense sizes are calculated.

Finally, the same input serves as a million unique category IDs for
leave-one-out target encoding. Each category disappears from its own
training fold, so its expected encoding is the mean of the other 999,999
targets. Fitting the map and returning all cross-fitted values took
**101.052 ms** (median of seven); the largest absolute error was
**2.442 × 10⁻¹³**. Prefix and suffix moments avoid a table with a
trillion category–fold pairs.

## A wide text vocabulary

```sh
cargo build --release --locked --example sparse_text
/usr/bin/time -l target/release/examples/sparse_text  # macOS; use -v on Linux
```

The [synthetic corpus](examples/sparse_text.rs) has 100,000 short documents
and 50,003 distinct terms. Each document uses only three terms. The CSR
matrix stores **300,000 values** and their indices, plus row offsets.
An equivalent dense `f64` array would take 40,002,400,000 bytes (37.26 GiB).

One local run on the machine above used **27,754,496 bytes (26.47 MiB) peak
RSS** for the Rust process, including generating strings, fitting TF-IDF,
training a two-class multinomial model and predicting three held-out labels.
The dense number is an allocation calculation, not a measured comparison.
Vocabulary size, document length and class count all matter: the classifier
still stores dense counts and weights for each class × feature.

## Clustering a million sparse rows

```sh
cargo build --locked --release --example cluster_stream
/usr/bin/time -l target/release/examples/cluster_stream  # macOS; use -v on Linux
```

The [mini-batch example](examples/cluster_stream.rs) generates 1,000,000
synthetic documents in batches of at most 8,192. Each row has four nonzero
terms among 16,384 features: one strong topic signal and three random
terms. One local run took **0.41 s** and used **9,486,336 bytes (9.05 MiB)
peak RSS**, including data generation, 123 updates and 1,024 fresh predictions.
The eight clusters recovered the eight topics up to a permutation. Mean
squared distance to the nearest center was 2.9993 on the fresh rows.

The retained center matrix is dense, so its size depends on the number
of clusters and features. `compute_labels` is off here. The synthetic
topics are well separated, and the example does not retain earlier batches.

## When does HDBSCAN disagree?

The same five groups can hide different answers about their edges.
On 4,000 two-feature points, the two fits disagreed about just **one**
noise designation. Yet **327** membership probabilities moved by more
than `1e-10`. To see why, start with the 200-row smoke case, then opt
into the six larger fits:

```sh
cargo xtask profile-hdbscan
cargo xtask profile-hdbscan --scaling --seed 226 --rounds 4 --repeats 5 --output target/density.json
cargo xtask profile-summary target/density.json
cargo xtask reference hdbscan_reference
```

### Matched fit costs

[All trials](docs/profiles/hdbscan-reference.json) · 16 December 2026 ·
`95a897a` · Apple M5 Pro, 64 GiB, macOS 26.4.1 arm64 · Rust 1.100.1
release · scikit-learn 1.10.0, CPython 3.12.16, NumPy 2.3.5, SciPy 1.18.1.
Each cell is **scikit-learn / Rust**. Four rounds alternate worker
and case order, with a fresh process for each side and one compute
thread. The table takes the median of four worker medians. Preparation
generates the shuffled matrix; hashing, NumPy ownership transfer and
scoring are outside both clocks. Fit includes a fresh estimator and its
hierarchy, with no center computation or prediction step.

| Rows × features | Prepare (ms) | Fit (ms) | Thousand rows/s |
|---|---:|---:|---:|
| 1,000 × 2 | 0.034 / 0.036 | 3.451 / 4.698 | 289.74 / 212.88 |
| 2,000 × 2 | 0.072 / 0.072 | 9.075 / 17.462 | 220.39 / 114.58 |
| 4,000 × 2 | 0.151 / 0.160 | 28.488 / 66.069 | 140.41 / 60.55 |
| 1,000 × 10 | 0.174 / 0.173 | 4.630 / 10.127 | 215.99 / 98.75 |
| 2,000 × 10 | 0.375 / 0.372 | 13.962 / 40.988 | 143.25 / 48.80 |
| 4,000 × 10 | 0.815 / 0.872 | 54.363 / 157.596 | 73.61 / 25.38 |

Rust was slower in **24/24** pairs. Quadrupling the rows at ten
features took about 15.6 times as long in Rust. These widths use the
nearest-neighbor index for core distances, but the [tree scan](src/cluster/agglomerative.rs)
still considers `n(n−1)/2` pairs: 499,500 at 1,000 rows and 7,998,000 at
4,000. It keeps one best incoming edge per remaining row. These are
whole-fit timings, not separate measurements of the two passes.

### What did the processes retain?

The first call of each phase samples process RSS at entry, about every
0.5 ms and at return. Five later calls run without the sampler. These
are medians in MiB, again **scikit-learn / Rust**. Each column is
aggregated independently. A short peak can fall between samples.

| Rows × features | Before fit | Peak during fit | Extra during fit |
|---|---:|---:|---:|
| 1,000 × 2 | 125.844 / 6.734 | 126.578 / 7.406 | 0.750 / 0.672 |
| 2,000 × 2 | 125.867 / 6.750 | 126.836 / 7.578 | 1.008 / 0.828 |
| 4,000 × 2 | 125.656 / 6.828 | 127.102 / 7.703 | 1.469 / 0.875 |
| 1,000 × 10 | 125.820 / 6.828 | 126.602 / 7.562 | 0.742 / 0.734 |
| 2,000 × 10 | 125.805 / 6.906 | 126.750 / 7.766 | 0.930 / 0.859 |
| 4,000 × 10 | 126.047 / 7.078 | 127.500 / 8.031 | 1.453 / 0.953 |

Most of the peak difference was already present before fitting: the
reference worker imports the Python stack. Extra fit RSS was lower in
22 pairs, equal in one and higher in one. Extra **preparation** RSS was
higher for Rust in all 24 pairs. Neither figure measures model size.

### Which points changed groups?

The [generator](benchmarks/src/hdbscan.rs) shuffles five equal groups
and 5% outliers with `StdRng` seed 226. Seed 227 draws Gaussian offsets
(σ = 0.45) around the origin and four corners `(±5, ±5)`; extra coordinates
have mean zero. Outliers are uniform on `[−12, 12)` in every coordinate.
Workers verify identical input hashes. Both use Euclidean distances,
`min_samples = 5` including the query, `min_cluster_size = 10`, `alpha = 1`
and excess-of-mass selection. Both found five groups on all six inputs.

Adjusted Rand index (ARI) compares same-group decisions without using
cluster names. Count noise as its own group and also check the noise
mask separately. ARI against the generated groups is **0** for the
one-cluster baseline. These are descriptive training partitions.

| Rows × features | ARI vs generated (pin / Rust) | ARI between fits | Different pairs | Noise rows (pin / Rust) | Membership changes > 1e−10 | Largest change |
|---|---:|---:|---:|---:|---:|---:|
| 1,000 × 2 | 0.96436 / 0.96575 | 0.99858 | 218 | 26 / 27 | 138 | 0.12190 |
| 2,000 × 2 | 0.96089 / 0.96089 | 1 | 0 | 47 / 47 | 0 | 2.22e−16 |
| 4,000 × 2 | 0.97204 / 0.97168 | 0.99901 | 2,433 | 126 / 125 | 327 | 0.51733 |
| 1k, 2k, 4k × 10 | 1 / 1 | 1 | 0 | Both 50, 100, 200 | 0 | 2.22e−16 |

**Why can a tie affect many points?** Several edges can share a
weight because the same core radius sets their distance. The order in
which branches split can change the peak density used to normalize an
entire group's memberships. The [controlled replay](benchmarks/tests/hdbscan_reference.rs)
rebuilds the pinned edge list once for each two-feature input. Its
default sort reproduced the public fit exactly. Keeping insertion order
at equal weights instead matched the Rust partitions, noise masks and
probabilities within `1e-12` on all 7,000 rows. The table uses the
public sort. The summary flags even last-bit changes in output hashes.

### Can we skip edges without changing the tree?

The [block scan](docs/sparse-distances.md#when-can-hdbscan-skip-an-edge)
reuses the spatial order from the nearest-neighbor index. Each group of
up to 32 unvisited rows tracks its best incoming edge and an upper bound
on weights that can still improve. When a whole block is too far away,
its previous winner still applies. Otherwise a partial distance can rule
out individual rows. Updating only on a strict improvement preserves the
first parent; original row IDs break ties between destinations.

This path needs more than 64 dense rows, at most 12 features, Euclidean
distance, `alpha = 1` and a safe upper bound on squared distances. It uses
linear space. Overlapping boxes can still require quadratic work.

**Before and after.** On the same host, seed and six shapes as above,
compare `v0.1.0` (`7ffdda9`) with `66e6113`. The executable digests start
with `efd8d8a2207b` and `d40b8b82b619`. All **24/24** matched fits got
faster. Every input, label and membership digest matched, including the
two cases that differed from the public Python estimator.

| Rows × features | Fit ms, before → after | Median paired Δ ms | Peak RSS MiB | Extra fit RSS MiB |
|---|---:|---:|---:|---:|
| 1,000 × 2 | 5.148 → 2.352 | −2.894 | 7.398 → 7.523 | 0.633 → 0.742 |
| 2,000 × 2 | 19.817 → 6.567 | −13.277 | 7.602 → 7.727 | 0.789 → 0.914 |
| 4,000 × 2 | 73.772 → 22.904 | −50.868 | 7.727 → 7.883 | 0.852 → 1.008 |
| 1,000 × 10 | 11.485 → 6.977 | −4.284 | 7.633 → 7.719 | 0.695 → 0.844 |
| 2,000 × 10 | 43.305 → 26.668 | −16.183 | 7.836 → 7.914 | 0.797 → 0.961 |
| 4,000 × 10 | 177.195 → 108.368 | −70.383 | 8.297 → 8.391 | 0.898 → 1.094 |

The [48 workers](docs/profiles/hdbscan-frontier.json) used one thread,
four rounds in alternating order and five timed calls per phase after a
separate RSS pass. The table reports medians of worker medians. Paired Δ
uses the four within-round differences. Peak RSS rose in 22 pairs and
extra fit RSS rose in 23. Bounding boxes and pending edges cost memory
even when they save distance evaluations.

**What helped?** Each step below used its own matched workers. Compare
within a row: timings from separate runs are not paired.

| Change | 4,000 × 2 fit ms | 4,000 × 10 fit ms | Faster pairs |
|---|---:|---:|---:|
| [Cache spatial blocks](docs/profiles/hdbscan-blocks.json), `95a897a` → `9aa28cc` | 68.99 → 30.17 | 157.11 → 134.28 | 24/24 |
| [Stop early per row](docs/profiles/hdbscan-point-bound.json), `9aa28cc` → `910fada` | 29.88 → 20.53 | 133.38 → 99.54 | 24/24 |
| [Group similar core radii first](docs/profiles/hdbscan-bands.json), experimental change to `910fada` | 20.45 → 21.84 | 99.91 → 99.99 | 4/24 |

The last experiment stably sorted the row permutation by
`core[i].to_bits() >> 52` and started fresh blocks at each exponent.
The idea was to isolate distant outliers. It raised peak RSS in **24/24**
pairs and slowed **20/24** fits, so the final scan keeps spatial order.

**Recheck against scikit-learn.** In a [separate run](docs/profiles/hdbscan-frontier-reference.json)
all six quality records matched the original public comparison exactly.
Other workloads were active during this recheck. Rust finished first in
12/12 two-feature pairs and last in 12/12 ten-feature pairs. Use the
native comparison above to measure the change; the two public runs had
different machine loads.

To repeat the native comparison, save a worker on `v0.1.0`, then run
the next two commands on the candidate in the same checkout:

```sh
cargo xtask profile-hdbscan --save-worker target/hdbscan-before
cargo xtask profile-hdbscan --baseline target/hdbscan-before --scaling --rounds 4 --repeats 5 --output target/hdbscan-after.json
cargo xtask profile-summary target/hdbscan-after.json
```

## A million sensor readings with BIRCH

```sh
cargo build --locked --release --example birch_stream
/usr/bin/time -l target/release/examples/birch_stream  # macOS; use -v on Linux
```

The [BIRCH example](examples/birch_stream.rs) generated 1,000,000 two-coordinate
readings from 64 simulated sensors at four sites. With 4,096 rows per batch,
branching factor 6 and radius threshold 0.055, the tree retained **80 leaf
summaries**. A sensor can contribute to more than one leaf as the tree grows.
The final Ward pass grouped the summaries into four sites. All 2,048 new
readings mapped to the correct site up to a permutation of the labels.

One macOS run, including generation and prediction, took **0.40 s** and used
**2,998,272 bytes (2.86 MiB) peak RSS**. These sites are deliberately well
separated. With a small threshold or widely dispersed observations, the tree
can retain a summary for every row, and Ward needs quadratic working space
in the number of summaries. The example defers Ward until the stream ends.

## A t-SNE map of sparse rows

```sh
cargo run --release --locked --example sparse_tsne
cargo run --release --locked --example sparse_tsne -- --check-layout
cargo xtask reference geometry_reference
```

The [Rust example](examples/sparse_tsne.rs) places 4,096 observations on
eight separate rings. Each row has three stored values in a space of
1,000,000 possible features. The CSR input holds 12,288 entries; a dense
`f64` copy would take 30.5 GiB.

The optional layout check drops the 999,990 columns that are identically
zero, keeping the other ten in order. After the timed fit it runs the
same seed on this dense control. A four-thread run matched all 8,192
coordinates bit for bit, the iteration count and KL divergence. For
[independent comparisons](docs/sparse-distances.md#why-compare-a-t-sne-map-before-drawing-it),
the reference suite checks both kinds of affinity on 256 rows, scores
two independently trained maps of 512 digits and checks average linkage
with four Minkowski powers. It uses the pinned local digits dataset.

One run on the machine above took **417.54 ms** for 500 Barnes–Hut iterations
including initialization and neighbor search. Perplexity 25 retains 76
neighbors per row before symmetrization. The final approximate KL divergence
was 0.4735. Trustworthiness at ten neighbors, measured separately, rounded
to 1.000000 on these deliberately simple rings.

The tree approximates repulsion in the two-dimensional map. Finding the
initial neighbors still scans all pairs of sparse rows, and the separate
trustworthiness calculation ranks original distances for every observation.
Exact t-SNE additionally retains all nonself affinities and recomputes all
pairwise forces at every iteration.

## A million local density estimates

```sh
cargo build --locked --release --example local_outliers
/usr/bin/time -l target/release/examples/local_outliers  # macOS; use -v on Linux
```

The [LOF example](examples/local_outliers.rs) generates a million seeded
uniform points in two dimensions, builds an exact KD-tree, fits Local
Outlier Factor at `k=20` and checks two novelty predictions. One local run
on the machine above took **1.39 seconds** with **62,652,416 bytes (59.75 MiB)
peak RSS**, including data generation. This is a single-process measurement
with default Rayon threading.

The implementation queries each training row three times: first for its
k-th distance, then for its density, then to compare it to nearby densities.
Retained statistics are linear in row count. Keeping all 20 million edges
as `usize`/`f64` pairs would alone occupy 305 MiB on this machine. Very wide
or duplicate-heavy datasets may still require quadratic distance work.

## Covariance from shifted batches

```sh
cargo build --locked --release --example covariance_stream
/usr/bin/time -l target/release/examples/covariance_stream  # macOS; use -v on Linux
```

The [streaming example](examples/covariance_stream.rs) generates one million
16-feature rows in 1,000 batches. Changing the batch means exercises the
re-centering terms in the third and fourth moments. After the last update,
it computes empirical and Ledoit–Wolf estimates from the same state, checks
trace preservation and checks a variance against its generating distribution.
One local run used **2,326,528 bytes (2.22 MiB) peak RSS** including the
generator. A dense copy of all observations would occupy 122.07 MiB. State
grows quadratically with feature count, independently of the row count.

## A million nonlinear training rows

```sh
cargo build --locked --release --example kernel_stream
/usr/bin/time -l target/release/examples/kernel_stream  # macOS; use -v on Linux
```

The [random Fourier example](examples/kernel_stream.rs) trains two ridge
models on 250 batches of 4,000 uniform points in [−1, 1]². The noiseless
target is `sin(3x) cos(2z)`. One model uses the original coordinates; the
other reuses 64 seeded random features with `gamma=1`. On 10,000 fresh
points their R² scores were **0.349156** and **0.999670**, respectively.
The entire process, including generation and evaluation, used **23,248,896
bytes (22.17 MiB) peak RSS** in one local run. Storing all 64-feature rows
at once would require 488.28 MiB for the transformed values alone.

The map approximates an RBF kernel. Accuracy depends on the target, feature
count, seed and bandwidth. Exact kernel ridge would need a square training
matrix, so this example compares two streaming models instead.
