# How much faster can a complete experiment run?

This follow-up to the [working paper](scientific-iteration.md) uses
[the Rust build in #745](https://github.com/dmoliveira/scikit-learn-in-rust/commit/6f60bcc78ccb39873ca9494fa930055ab85e0ffa)
as its baseline. The target was a tenfold reduction in elapsed and
process CPU time for the same work, with the same decisions. The largest
gain on the M1 was **39.13× elapsed and 38.95× CPU** on a two-response
Ridge search with 101 penalties. The default three penalties gave **5.18×
and 5.17×** on that split. For scientific document search we also tested
a change of ranking method, keeping the two quality comparisons separate.
These are exploratory results on two Apple Silicon machines. The large
grids gave substantial gains; neither default-grid search reached 10×.
In the [four-second experiment](#four-seconds-for-resampling), the
third build finished **292–309 scored resamples** per run, against 12
for the earlier Rust build and 35 for scikit-learn.

## Exact leave-one-out Ridge

One call constructs `RidgeCV` or `RidgeClassifierCV` with `cv=None`,
scores each penalty, refits and predicts the entire holdout. This is a
different statistical question from [explicit three-fold CV](model-search.md).
The speedups cannot be multiplied. All fits use float64 and the default
intercept. The [runner](../../benchmarks/benchatlas_press.py) reuses
the exact four arrays from each earlier split:

- Digits: 1,437 training images, 64 features and 360 held-out images.
  The loss uses ten signed responses. Evaluation counts correct labels.
- Synthetic regression: 20,000 training rows, 32 predictors, two outputs
  and 4,000 held-out rows. The [generator](../../benchmarks/benchatlas_search.py)
  fixes the design, slopes and noise at seed 42.

Both splits have finite inputs, distinct training rows and no feature
row repeated across the train and test sets. The Digits split is
stratified by class at seed 42. It does not hold out entire writers.

The three grids are `(0.1, 1, 10)` and 31 or 101 log-spaced values from
0.01 to 1,000. We use all rows for each search. The holdout plays no
part in choosing a penalty. Each Rust worker compares every candidate's
negative mean squared deletion error against scikit-learn's stored
per-row errors outside timing. A different penalty or label, or an
absolute difference above `1e-9` in scores or regression predictions,
invalidates a run.

### Three implementations measured against the same baseline

The [first change](https://github.com/dmoliveira/scikit-learn-in-rust/commit/42430ad846d0ba4a080f7da17de87de0da71997f)
replaced a vector update for each row, penalty and eigenvector with
matrix products. Let `A` be the centered, weighted design, `B` the
corresponding targets, `V` the eigenvectors of `AᵀA`, `Q = AV` and
`Z = VᵀAᵀB`. For penalty `a`, let `D[j,a]` be the reciprocal of eigenvalue
`j` plus the scaled penalty. Each block computes:

1. Fitted responses from `Q` times the columns `D[:,a] * Z[:,t]`.
2. Leverage from elementwise squared `Q` times `D`, plus the normalized
   sample weight when fitting an intercept.
3. Deleted residuals by dividing each residual by one minus its leverage.

That version reached 5.74× and 12.78× CPU on the two 101-penalty cases.
The [second change](https://github.com/dmoliveira/scikit-learn-in-rust/commit/2d2792403ca79dd9d7a6229267c85a34f294318a) stores consecutive
penalties for a given response together, uses Accelerate on eligible
macOS blocks and keeps the portable matrix product elsewhere. The
eigensystem and final coefficient calculation are unchanged.
The [third change](../../src/linear_model/ridge/press.rs) walks the
contiguous response and leverage rows together. It checks denominators
as it computes them and branches on whether to save individual losses
once per target, outside the penalty loop.

The fast path needs dense data, at least 512 rows, at least 16 features
and at least four rows per feature. At most 1,024 response-penalty columns
and 1,048,576 coefficient entries are packed. A block has at most 512
rows. Ill-conditioned systems, deletion denominators below `1e-4`,
nonfinite results and close winners (relative gap at most `1e-11`)
use the original ordered calculation. A late fallback replays every
included row. The [tests](../../tests/test_ridge.py) also remove individual
observations and refit by SVD across block boundaries.

**M1, six paired rounds.** Times are medians of round medians, in ms.
The ratios are medians of within-round ratios. Brackets span all six.
Each build was paired with a separate run of the original control. The
ms, elapsed ratios and scikit-learn comparisons use the third run.

| Task · penalties | CPU ms, prior → third | CPU speedup, first → second → third | Elapsed speedup [range] | CPU vs scikit-learn |
|---|---:|---:|---:|---:|
| Digits · 3 | 4.268 → 1.101 | 2.85× → 3.63× → 3.80× | 3.85× [3.61, 4.11] | 2.07× |
| Digits · 31 | 21.635 → 1.497 | 5.03× → 12.38× → 14.40× | 14.59× [13.96, 14.86] | 5.26× |
| Digits · 101 | 65.629 → 2.804 | 5.74× → 18.07× → 23.61× | 23.77× [21.38, 24.83] | 7.79× |
| Regression · 3 | 19.843 → 3.975 | 3.98× → 5.05× → 5.17× | 5.18× [4.43, 6.08] | 1.42× |
| Regression · 31 | 118.815 → 5.339 | 10.11× → 18.60× → 22.42× | 22.47× [21.10, 22.98] | 7.29× |
| Regression · 101 | 363.962 → 9.403 | 12.78× → 30.42× → 38.95× | 39.13× [29.33, 40.53] | 12.63× |

On the M1 all 36 pairs favored the third Rust implementation over #745 on
both clocks. The 101-penalty runs had median sampled worker peaks of
140.39 → 144.30 MiB on Digits and 151.62 → 152.47 MiB on regression.
Scikit-learn used 125.84 and 147.12 MiB. The speedup costs scratch space.

We also [paired builds two and three directly](press-increment-m1.jsonl).
On the 101-penalty runs the third build gained another 1.30× CPU on
Digits and 1.38× on regression, winning every pair. All validation
score and prediction hashes agreed between these builds. With three
penalties the paired CPU ratios were just 1.02× on both tasks. Centering,
forming the products and solving the eigensystem still happen for
every grid, however short.

The Digits winner moved from 1 (338/360 correct) to about 3.1623
(339/360) on both larger grids. Regression chose 1, 0.6813 and 0.7943
in grid order; all three held-out RMSEs round to 0.996430. The finer
grids slightly increased held-out RMSE. Extra candidates can improve
validation without improving generalization.

**M5 Pro replication.** This machine had heavy, variable background load.
The third build used less CPU in all 36 pairs, and finished sooner in
35. The default Digits grid lost one elapsed comparison. The 31-penalty
Digits search fell short of 10× on CPU. The 101-penalty peaks were
163.28 → 161.95 MiB and 171.65 → 178.22 MiB, respectively.

| Task · penalties | CPU ms, prior → third | CPU speedup, second → third | Elapsed speedup [range] | CPU vs scikit-learn |
|---|---:|---:|---:|---:|
| Digits · 3 | 6.140 → 1.885 | 3.12× → 3.17× | 2.93× [0.92, 6.17] | 2.52× |
| Digits · 31 | 29.700 → 3.075 | 8.96× → 9.64× | 14.84× [5.23, 37.20] | 5.77× |
| Digits · 101 | 88.780 → 5.851 | 12.87× → 15.18× | 14.46× [11.58, 26.64] | 7.90× |
| Regression · 3 | 26.723 → 6.241 | 4.19× → 4.26× | 4.35× [3.78, 5.57] | 1.69× |
| Regression · 31 | 150.623 → 8.960 | 15.22× → 16.75× | 15.13× [9.78, 21.10] | 7.63× |
| Regression · 101 | 458.053 → 14.910 | 24.95× → 30.68× | 32.44× [28.31, 38.72] | 14.49× |

The two Rust builds produced byte-identical predictions within each
comparison. Across both machines, the revised searches differed from
scikit-learn by at most `8.66e-15` in grid scores and `2.03e-13` in
regression predictions. Every selected penalty and class label agreed.

### Prediction after fitting

We flagged a slowdown when the median paired increase exceeded 5% on
both clocks and at least five of six rounds were slower on either clock.
Two standalone prediction timings for the second build on the M5 Pro met this rule. Both
followed the 31-penalty fit, although the 101-penalty fit produces the
same labels on Digits. We [repeated those measurements](press-response-m5.jsonl)
with the same wheels, data and predictions, timing nine groups of
100 complete `predict` calls per worker. Percentages below are changes
in paired times; a positive value means slower.

| M5 Pro | Single-call elapsed / CPU | 100 calls elapsed / CPU | Pairs slower, 100 calls (elapsed / CPU) |
|---|---:|---:|---:|
| Digits, second | +81.4% / +75.2% | −44.6% / −9.5% | 2 / 1 |
| Regression, second | +22.5% / +11.4% | +15.2% / +2.1% | 4 / 4 |
| Digits, third | +26.1% / +20.4% | −1.5% / −1.3% | 3 / 3 |
| Regression, third | +19.5% / +4.8% | −0.4% / +0.4% | 2 / 3 |

Neither signal met the rule in the longer test. The M1 did not flag
either case. On the third build the short Digits timing was again
slower in four of six pairs on each clock. In the [third build's
longer test](press-response-slices-m5.jsonl) the changes were within
1.6% on both tasks. No third-build Ridge phase met the flagging rule.
The wide variation on this host limits conclusions about short calls.
The search timings include one prediction; these results do not
establish an improvement for prediction alone.

### Four seconds for resampling

The [M1 deadline experiment](press-budget-slices-m1.jsonl) starts with the same
regression arrays in memory. After warming up at seed 41, each process
starts at seed 42. A trial shuffles the training rows, copies the first
18,000 without replacement, selects from 101 penalties by leave-one-out,
refits, predicts all 4,000 holdout rows and computes RMSE. Only trials
scored strictly before four seconds count. Process totals include the
last attempt even when it ran late. RSS here is the process high-water
mark, including imports and warm-up.

| Implementation | Completed, in round order | Median | Elapsed / CPU s | Peak MiB |
|---|---|---:|---:|---:|
| Prior Rust | 12, 12, 12, 12, 12, 12 | 12 | 4.279 / 4.257 | 148.52 |
| Third Rust build | 299, 309, 297, 303, 298, 292 | 298.5 | 4.006 / 3.979 | 151.57 |
| scikit-learn | 35, 35, 35, 35, 35, 35 | 35 | 4.063 / 4.030 | 149.57 |

The median paired completion ratios were **24.88×** against prior Rust
and **8.53×** against scikit-learn. The [second build](press-budget-m1.jsonl)
had completed 268–276 trials, versus 11–12 and 34–36 in its own controls.
Outside the deadline, scikit-learn replayed all 309 distinct seeds.
Every selected penalty matched; the
largest score and RMSE differences were `1.87e-14` and `2.11e-15`.
The common prefix hides some variation: 303 seeds chose 0.7943 and
six chose 0.8913. The first exception was seed 81, trial 40, beyond
the longest control run. RMSE ranged from 0.996083 to 0.996995. These
overlapping training samples share one holdout. They measure sensitivity
to which training rows are present, and cannot be treated as independent
estimates of generalization or used to pick a best test seed.

## SciFact: the cost of changing ranking methods

[Case 62](https://github.com/dmoliveira/scikit-learn-in-rust/issues/733)
uses 5,183 documents, 35,899 terms and 300 test queries. A shared
`CountVectorizer` learns only from corpus titles and abstracts. The
[v9 counts](benchatlas-v9/README.md) contain 613,302 document and 3,485
query entries. Timings start from those CSR matrices. The original
pipeline weights documents, computes a sparse query product, materializes
1,554,900 scores and performs a stable full sort. The [older Rust index](scifact-postings.md)
already avoids the dense ranking.

The second build cached `1 + ln(tf)` for integer counts 1–127. Fractional
and larger counts still use a logarithm. The new [BM25 index](../fitted-state.md#can-i-search-a-saved-corpus)
instead stores length-adjusted document weights in the postings, leaving
query counts unchanged. The [fixed v9 recipe](../../benchmarks/atlas/media.py)
uses `k1 = 1.2`, `b = 0.75` and `ln((n + 1)/(df + 0.5))`. Its aggregate
score was known before this experiment. No settings were selected on the
relevance judgments.

The second build's M1 TF-IDF total CPU speedup over the existing index
was 1.21×. Query CPU alone improved in only two pairs. Of 300 queries,
263 visited at least 5,183 postings and 26 more visited at least a
quarter of the corpus size. For small `k` the [third build](../../src/feature_extraction/retrieval.rs)
switches from tracking individual hits to a linear scan at that quarter
threshold. It tests eight scores at a time against the current cutoff.
A block containing any nonfinite value must still undergo the scalar
check. Ties retain corpus order. In a [direct comparison to build two](bm25-increment-m1.jsonl)
the third build improved indexed TF-IDF query CPU by 1.15× and total CPU
by 1.07×, winning five of six pairs on each measure. This threshold
was chosen after profiling SciFact; it needs testing on other corpora.
That comparison also flagged a cost: the third build took more CPU
to construct postings (7.801 ms) than the second took to prepare
the full sort (6.504 ms) in all six pairs. Both builds already had the
log cache. Against the second build's **postings** setup, the paired
build-time ratio rounded to 1.00×. The full build-and-query comparison
against the second build's sort was 9.34× faster on CPU.

**M1 medians.** Build and query are independent phase measurements.
Total directly times a new build and all 300 queries together. Snapshot
size is the protocol-5 pickle of the search state, outside the timer.
RSS is the median sampled peak during the combined warm-up. Extra memory
is measured over each phase's own starting RSS.

| Pipeline | Build CPU ms | Query CPU ms | Total CPU / elapsed ms | Peak MiB | Extra MiB, build / query | Snapshot bytes | NDCG@10 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior Rust TF-IDF + full sort | 9.480 | 104.409 | 113.394 / 113.846 | 224.50 | 21.86 / 43.73 | 7,991,350 | 0.628553 |
| scikit-learn TF-IDF + full sort | 7.739 | 104.781 | 111.327 / 111.872 | 209.55 | 11.91 / 54.67 | 7,668,095 | 0.628553 |
| Prior Rust TF-IDF index | 10.300 | 4.626 | 14.925 / 14.979 | 176.09 | 28.83 / 0.31 | 7,820,536 | 0.628553 |
| Revised Rust TF-IDF index | 7.525 | 4.257 | 11.768 / 11.793 | 176.23 | 28.84 / 0.35 | 7,820,536 | 0.628553 |
| NumPy/SciPy BM25 + full sort | 6.357 | 103.466 | 110.016 / 110.438 | 214.48 | 16.86 / 54.53 | 7,380,698 | 0.659629 |
| Rust BM25 index | 4.264 | 4.274 | 8.460 / 8.458 | 165.80 | 19.28 / 0.34 | 7,497,440 | 0.659629 |

Relative to the **existing index**, the TF-IDF build saved time in all
six rounds. The total CPU speedup was 1.28× (1.22–1.33×). Against the
prior full sort the speedup was 9.69×. Isolated median CPU costs in ms:
CSR preparation 0.822 → 0.814, IDF 0.589 → 0.631, sparse transform
5.127 → 2.407 and weighting plus index construction 7.229 → 4.688.
The last two profiles overlap. BM25 needed 0.803 ms for CSR preparation
and 3.223 ms to weight and build from prepared counts.

Against the **same BM25 recipe with a full sort**, the index achieved
a 12.97× CPU speedup for a build and batch (9.13–13.48×),
with a 13.03× elapsed speedup. The query-only CPU speedup was 24.46×.
Against the earlier TF-IDF index, switching to BM25 gave a 1.77× total
CPU speedup with a different ranking.

Every index had to return all 3,000 ordered IDs from its own full sort,
including tie order. BM25 raised NDCG@10 by 0.031076 compared with
TF-IDF: **57 queries improved, 210 tied and 33 declined**. The mean
gain among improvements was 0.2920; the mean loss among declines was
0.2219. The top result changed on 84 queries and the top-ten set changed
on 293. The index reproduces the existing BM25 control. These are
zero-shot results on SciFact alone. Neither TF-IDF defaults nor the
original benchmark rows changed.

### Did relevant documents move up, or appear for the first time?

The [quality replay](../../benchmarks/benchatlas_scifact_quality.py)
checks both ranked-ID hashes, the judgments and the 300 query-level
score differences. A hit means at least one document judged relevant
appeared within the specified cutoff. Of 300 queries, 277 have a single
positive judgment.

| Cutoff | TF-IDF hits | BM25 hits | Gained | Lost | Neither |
|---|---:|---:|---:|---:|---:|
| First | 145 | 160 | 25 | 10 | 130 |
| First three | 207 | 208 | 12 | 11 | 81 |
| First ten | 238 | 241 | 8 | 5 | 54 |

The largest net change was at rank one. Two pairs of queries have
identical count vectors. A paired bootstrap sampled the 298 distinct
vectors with replacement 10,000 times at seed 733, retaining all queries
in each sampled group and averaging by query. The 2.5th and 97.5th
percentiles of the NDCG@10 difference were **+0.0119 and +0.0506**.
This describes sensitivity to the mix of queries on this corpus.
The procedure treats different vectors as independent even if claims
share a topic, and unjudged documents receive zero credit.

### M5 Pro replication of retrieval

| Pipeline | Build CPU ms | Query CPU ms | Total CPU / elapsed ms | Peak MiB | Extra MiB, build / query | Snapshot bytes | NDCG@10 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior Rust TF-IDF + full sort | 12.570 | 131.189 | 143.988 / 186.648 | 249.13 | 22.86 / 43.86 | 7,991,350 | 0.628553 |
| scikit-learn TF-IDF + full sort | 10.303 | 133.191 | 143.995 / 192.738 | 233.48 | 11.91 / 54.78 | 7,668,095 | 0.628553 |
| Prior Rust TF-IDF index | 13.354 | 7.628 | 21.160 / 24.021 | 199.45 | 29.77 / 0.38 | 7,820,536 | 0.628553 |
| Revised Rust TF-IDF index | 9.974 | 7.242 | 17.733 / 21.930 | 197.85 | 29.88 / 0.47 | 7,820,536 | 0.628553 |
| NumPy/SciPy BM25 + full sort | 9.108 | 131.784 | 138.688 / 160.657 | 240.12 | 17.06 / 54.57 | 7,380,698 | 0.659629 |
| Rust BM25 index | 6.267 | 7.112 | 13.418 / 15.663 | 190.79 | 19.28 / 0.39 | 7,497,440 | 0.659629 |

The M5 Pro TF-IDF change improved build CPU in six pairs. Including
queries, it improved CPU in six (1.16×) and elapsed time in three
(1.01×). Against its own full sort, BM25 reached 10.08× CPU and 9.89×
elapsed overall and 17.21× CPU for queries. Switching from the prior
TF-IDF index to BM25 gave 1.51× CPU and 1.56× elapsed overall.
Across hosts the ID hashes and snapshot sizes agreed. Maximum score
differences from the full sorts were `3.34e-16` for TF-IDF and zero
for BM25. All query times describe batches on a local corpus.

## Reproduce

Use the [release wheel instructions](iteration-budget.md#reproduce).
The machines used the same arm64 wheels, Python 3.12.16, NumPy 2.3.5,
SciPy 1.18.1, scikit-learn 1.10.0 and psutil 7.2.2. Rust was 1.100.1
and maturin 1.16.0. The earlier wheel was built at `ca9f09df`; its
estimator sources, bindings, Python package, manifests and lockfile
match `6f60bcc7`. `OLD` and `NEW` below are separate installs with
checked-hash bytecode. `ATLAS` is a verified local BenchAtlas checkout.

Each round uses fresh processes, one requested thread and identical
inputs. The next round reverses engine order. Each phase has a separate
warm-up with sampled RSS and three timed calls. The three Ridge grids
run in increasing order in each worker. Memory from prior phases can
remain resident; the samples can miss short peaks. Imports, common
dataset preparation and independent answer checks are outside the clock.

| Recording | M1 | M5 Pro |
|---|---|---|
| First blocked Ridge | [Six rounds](press-first-m1.jsonl) | — |
| Second build, Ridge | [Six rounds](press-fast-m1.jsonl) | [Six rounds](press-fast-m5.jsonl) |
| Second build, retrieval | [Six rounds](bm25-fast-m1.jsonl) | [Six rounds](bm25-fast-m5.jsonl) |
| Third build, Ridge | [Six rounds](press-slices-m1.jsonl) | [Six rounds](press-slices-m5.jsonl) |
| Third build, retrieval | [Six rounds](bm25-slices-m1.jsonl) | [Six rounds](bm25-slices-m5.jsonl) |
| Third vs second | [Ridge](press-increment-m1.jsonl) · [Retrieval](bm25-increment-m1.jsonl) | — |
| Resampling and seed replay | [Second](press-budget-m1.jsonl) · [Third](press-budget-slices-m1.jsonl) | — |
| Prediction follow-up | — | [Second](press-response-m5.jsonl) · [Third](press-response-slices-m5.jsonl) |

```sh
prior=6f60bcc78ccb39873ca9494fa930055ab85e0ffa
candidate=663f057aab465788df127f5f649db4a06da03d98
python -B benchmarks/benchatlas_press.py --baseline "$OLD" --rust "$NEW" \
  --old-revision "$prior" --new-revision "$candidate" --output target/press.jsonl
python -B benchmarks/benchatlas_bm25.py "$ATLAS" --baseline "$OLD" --rust "$NEW" \
  --old-revision "$prior" --new-revision "$candidate" --output target/bm25.jsonl
python -B benchmarks/benchatlas_scifact_quality.py "$ATLAS" target/bm25.jsonl
python -B benchmarks/benchatlas_press_budget.py --baseline "$OLD" --rust "$NEW" \
  --output target/press-budget.jsonl
python -B benchmarks/benchatlas_press_response.py --baseline "$OLD" --rust "$NEW" \
  --paired target/press.jsonl --output target/press-response.jsonl
python3 -SB benchmarks/benchatlas_throughput_report.py docs/research
python3 -SB benchmarks/benchatlas_throughput_report.py docs/research --tables
python3 -SB benchmarks/test_benchatlas_throughput.py
```

For the first pass use candidate `42430ad846d0ba4a080f7da17de87de0da71997f`
and its wheel in the first command. For the second build (including the
prediction follow-up), use `b487214d623a1a87881f7b7b51ef64ab9e7c8f19`
and its wheel as the candidate. For the incremental comparison use
that same revision and wheel as the baseline against the third build.
Keep the benchmark scripts at the revision containing this report and
use fresh recording destinations. The last three commands need only
the standard library and archived aggregates. They check the timings,
seeds and hashes, print the main tables and compare the published
cells against those tables.
