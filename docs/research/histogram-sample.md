# How much of a histogram fit goes into binning?

[Issue #667](https://github.com/dmoliveira/scikit-learn-in-rust/issues/667)
· [Protocol](model-search.md#protocol) · [Earlier attempt](histogram-bins.md)
· [Seven paired cases](histogram-sample.jsonl)

**Keep the current binning code.** On Fraud, estimating the cuts and
assigning bins took a median 18.30% of the original native fit. Changing
only the sampled preparation reduced full Python fit CPU by 7.62% at
the paired median. On HAR, the original binning share was only 1.71%.
The candidate missed the response guard on Bike. The size of the
slowdown varied on remeasurement, and a separate resident-model check
also raised concerns on Concrete. The candidate remains on an
[experimental branch](https://github.com/dmoliveira/scikit-learn-in-rust/commit/d2c727f49a4a2c055fc4db0a933d982ae286514f).

## Within a native fit

The [test-only timer](../../src/ensemble/histogram/profile.rs) brackets
`Bins::fit` inside each complete native training call. The interval
includes sampling, cut estimation and assignment into feature-major
bytes. After one warm-up we measured **six elapsed fractions** per
build and dataset, each using its own fit as denominator. Fresh
Python workers supplied the separate end-to-end measurements below.

| Case | [Original](histogram-prior-phases.jsonl) median (range) | [Candidate](histogram-sample-phases.jsonl) median (range) |
|---|---:|---:|
| HAR | 1.71% (1.31–8.29%) | 2.52% (0.99–6.78%) |
| Fraud | 18.30% (14.40–26.35%) | 12.73% (4.19–23.18%) |

These profiles ran separately under variable host load. A smaller
fraction can also reflect a slower remainder of the fit. Indeed the
median binning times on Fraud were 820 and 1,021 ms, while full native
medians were 4,489 and 19,170 ms. Do not subtract the fractions to
estimate savings. Every measured fit matched its warm-up cuts and all
tree nodes. The two builds produced the same digest of the complete
debug representation of the warm-up fit on each dataset.

## What changed

The [candidate](https://github.com/dmoliveira/scikit-learn-in-rust/blob/d2c727f49a4a2c055fc4db0a933d982ae286514f/src/ensemble/histogram/bins.rs)
requires **more than 200,000 training rows** and at most 400,000 rows
in the input. Only Fraud qualifies here. It makes the existing draw
with replacement, including the weighted CDF when supplied. It copies
training values into a reusable contiguous column and looks up the same
sample indices with multiplicity. A prefix with more distinct observed
values than bins proves that percentile cuts apply. The candidate then
partitions at both neighbors of each requested rank. Otherwise it does
the usual full sort. No extra random numbers are drawn. Assignment
still visits zero-weight training rows and skips validation rows.

The candidate tests compare to full sorting for 2–255 bins, including
repeated values, signed zeros and infinities. They check missing
values, weights and a reversed training partition against a replayed
sample. The existing [boundary test](../../tests/histogram_boosting.rs)
pins independent cut values at 200,000 and 200,001 rows. The two new
native tests, 29 release integration tests and 62 Python histogram
tests passed. The normal library build has no phase timer.

## Installed wheels

We ran six reversed-order rounds on the M5 Pro with one thread, one
warm-up and two calls per phase. All cases used 40 iterations, 15 leaves,
64 bins, L2 penalty 1, seed 42 and no early stopping. Fit and response
include public input conversion. Both Rust builds returned the same
output bytes across **76,876 queries**. Each of the three wheels
reproduced its own [v9](benchatlas-v9/README.md) scores and hashes,
using v9 Rust as the reference for both Rust builds. The baseline
has the released histogram code in an intermediate research wheel
(`c16985d7`); the candidate (`d2c727f4`) changes only binning and
adds tests and a profiling script.

| Dataset · train / test | Metric | Rust / scikit-learn | Paired fit savings %, elapsed / CPU | Paired response savings %, elapsed / CPU |
|---|---|---:|---:|---:|
| Fraud · 227,845 / 56,962 | AP ↑ | .722263 / .722263 | 17.60 / 7.62 | 19.59 / 1.44 |
| HAR · 7,352 / 2,947 | Macro F1 ↑ | .928265 / .927594 | −8.64 / .40 | −27.20 / −3.12 |
| Cancer · 455 / 114 | ROC AUC ↑ | .996362 / .996362 | 18.26 / 1.96 | .32 / 3.65 |
| Concrete · 824 / 206 | RMSE ↓ | 5.477883 / 5.477883 | −33.23 / −7.21 | 51.97 / 1.47 |
| Bike · 13,903 / 3,476 | MAE ↓ | 74.225283 / 74.225283 | 2.74 / 2.20 | −47.10 / −13.21 |
| Housing · 16,512 / 4,128 | RMSE ↓ | 56578.521862 / 56578.521866 | 9.45 / 1.93 | 21.71 / 4.06 |
| Bank · 36,168 / 9,043 | AP ↑ | .460730 / .460730 | −9.31 / −.67 | 20.30 / 3.50 |

Savings are medians of `100 × (1 − candidate / baseline)` within
rounds. Fraud fit CPU savings were positive in all six (1.28–16.36%);
elapsed savings ranged from −44.08% to 67.99% with four improvements.
Scikit-learn used less fit CPU in all six. On HAR, the paired CPU
changes spanned −2.44% to 2.26% in fit and −25.51% to 15.06% in
response. See the [report script](../../benchmarks/benchatlas_iteration_report.py)
for all ranges, counts and phase RSS baselines.

All triples read **prior Rust / candidate Rust / scikit-learn**.
Timings are medians across round medians in ms. Separate medians can
give a different ordering from the paired ratios.

| Dataset | Fit elapsed | Fit CPU | Response elapsed | Response CPU |
|---|---:|---:|---:|---:|
| Fraud | 5690.231 / 4714.165 / 3800.803 | 2289.152 / 2097.682 / 1340.814 | 77.407 / 53.673 / 122.779 | 28.760 / 27.895 / 44.591 |
| HAR | 11700.545 / 12274.818 / 7743.767 | 5849.977 / 5914.264 / 4045.779 | 24.597 / 28.333 / 97.857 | 13.511 / 13.936 / 60.242 |
| Cancer | 9.166 / 6.958 / 40.537 | 6.422 / 6.170 / 23.321 | .116 / .105 / .781 | .114 / .113 / .653 |
| Concrete | 4.915 / 6.174 / 24.909 | 4.374 / 4.746 / 21.128 | 1.176 / .691 / 1.051 | .450 / .472 / .870 |
| Bike | 41.187 / 40.660 / 46.636 | 38.913 / 38.183 / 45.392 | .610 / .704 / 2.809 | .604 / .673 / 2.788 |
| Housing | 107.131 / 121.129 / 180.790 | 68.513 / 68.085 / 89.459 | 2.971 / 2.565 / 13.652 | 1.754 / 1.710 / 7.498 |
| Bank | 783.965 / 810.194 / 749.211 | 578.181 / 577.713 / 452.378 | 4.277 / 3.750 / 28.702 | 3.278 / 3.208 / 17.252 |

RSS is sampled during warm-up, in MiB. Each increase uses its own
phase baseline. Worker peak is the median of the larger of the two
peaks in each worker. Under memory pressure these measurements can
include pages becoming resident again.

| Dataset | Fit increase | Response increase | Worker peak |
|---|---:|---:|---:|
| Fraud | 121.26 / 121.52 / 102.44 | 25.83 / 26.09 / 13.36 | 211.84 / 214.33 / 241.45 |
| HAR | 38.02 / 53.45 / 29.68 | 26.12 / 26.01 / 12.52 | 148.34 / 137.12 / 199.94 |
| Cancer | 1.10 / 1.12 / .77 | .11 / .12 / .03 | 72.30 / 72.31 / 150.02 |
| Concrete | .95 / .98 / 1.01 | .08 / .08 / .03 | 72.20 / 72.32 / 153.33 |
| Bike | 1.75 / 2.18 / .95 | .16 / .19 / .09 | 75.00 / 75.09 / 154.03 |
| Housing | 3.32 / 3.09 / 1.14 | .12 / .16 / .03 | 78.23 / 78.01 / 153.66 |
| Bank | 18.84 / 18.68 / 4.25 | 3.61 / 3.65 / .03 | 109.23 / 113.47 / 171.65 |

## Checking apparent regressions

On Bike the first comparison exceeded the 5% slowdown threshold on
both response clocks, with five slower elapsed rounds and four slower
CPU rounds. In [six new rounds of nine calls](histogram-sample-confirm.jsonl),
the paired median increases were 14.06% elapsed and 11.34% CPU, with
four slower rounds on each clock. The magnitude repeated but the
five-of-six condition did not. The initial Concrete fit slowdown did
not repeat: savings were 2.49% elapsed and 2.76% CPU.

We also [kept each fitted model resident](histogram-sample-responses.jsonl)
and replayed the original engine order with one warm-up and 31 checked
queries per turn. A [repeat](histogram-sample-responses-confirm.jsonl)
used fresh processes for the two small regressors. Entries give paired
median **savings** and how many of six turns were slower. These turns
share the same fit within each run.

| Case | Elapsed saved (slower turns) | CPU saved (slower turns) |
|---|---:|---:|
| Bike | −18.04% (4) | +1.38% (2) |
| Bike repeat | −6.81% (4) | −6.84% (4) |
| Concrete | −16.53% (5) | −17.44% (5) |
| Concrete repeat | −21.97% (4) | −22.40% (4) |
| HAR | +5.80% (1) | −1.72% (4) |
| Fraud | −5.16% (5) | −.57% (4) |

The resident Concrete difference was about 30 microseconds per batch.
Neither small regressor reaches the changed sample code. The response
comparisons identify a risk in the compiled wheels under these conditions;
they cannot attribute it to the sampling algorithm. We are withholding
the patch because we could not demonstrate a clean response comparison
alongside the Fraud gain. Profiling tree growth on HAR has more potential
than further changes to its binning step.

## Reproduce

Install separate [release wheels](iteration-budget.md#reproduce) from
`c16985d7` (`PRIOR`) and `d2c727f4` (`SAMPLE`). Use a verified local
BenchAtlas checkout in `ATLAS`. For the confirmation, change the dataset
list to `bike concrete`, set nine repeats and choose a fresh file. Repeat
the resident command with `bike concrete` and a new output path.

```sh
PYTHONPATH="$SAMPLE" python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets fraud har cancer concrete bike housing bank --models hist \
  --rounds 6 --repeats 2 --check-bytecode --baseline "$PRIOR" --three-way \
  --old-revision c16985d7950bedba327cd2790751778c6c1189a0 \
  --new-revision d2c727f49a4a2c055fc4db0a933d982ae286514f \
  --verify-screen docs/research/benchatlas-v9/screen.jsonl \
  --output target/histogram-sample.jsonl
PYTHONPATH="$SAMPLE" python -B benchmarks/benchatlas_responses.py "$ATLAS" \
  target/histogram-sample.jsonl --datasets bike concrete har fraud \
  --repeats 31 --baseline "$PRIOR" --output target/histogram-sample-responses.jsonl
python -B benchmarks/benchatlas_iteration_report.py docs/research
```

For native profiles, use a checkout of `93c7599c` (instrumentation
over the prior version) and a separate checkout of `d2c727f4` with
`93c7599c` cherry-picked. In each, obtain the test executable from
the `compiler-artifact` record with a non-null `executable` below, then
pass that path as `EXE`. The profiler writes the temporary training
matrix and fitted state outside the recording, then deletes them.

```sh
cargo test --locked --release --features serde --lib --no-run --message-format=json
python -B benchmarks/benchatlas_phases.py "$ATLAS" --test "$EXE" \
  --output target/phases.jsonl
```
