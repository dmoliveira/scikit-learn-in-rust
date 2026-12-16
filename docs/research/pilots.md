# Exploratory studies: decision rules

These are small, single-threaded experiments under `benchmarks/studies`,
outside the estimator catalogue. Run from the repository root with the
[benchmark pins](../../benchmarks/requirements.txt), Python 3.12 and a
clean copy of the study files. Each JSON records its revision, hashes,
versions and individual runs. Use new output paths. All thresholds below
are decisions for **another experiment**, not statistical guarantees.

1. **Unobserved ratings.** Compare masked and zero-filled squared loss
   with the same initialization, number of updates and dense kernels.
   Check monotone descent, equivalence with a dense Gram update if all
   entries are observed and invariance to changes in hidden values.
   Twelve independent synthetic matrices, two missingness mechanisms;
   five initializations on one warm MovieLens slice. Continue model
   development only if the mask beats both filling and the two-bias
   control in at least four of five real fits. Retain a reproducible
   missingness counterexample separately.
2. **Rotations.** Compare axis and oblique splits on the same train and
   test rows, before and after rotation. Fixed tree counts, maximum depth,
   candidates and training subsamples. Require at least +.01 mean balanced
   accuracy or average precision on the corresponding real task, gains in
   both orientations, and at least half the axis prediction throughput.
   Otherwise keep only the demonstration of orientation sensitivity.
3. **Intervals.** Check the split-conformal bounds against MAPIE at
   `1e-10` absolute tolerance. Require mean marginal coverage within two
   percentage points of 90% across 40 exchangeable simulations before
   interpreting the drift contrast. Break out subgroup and period results
   even if the aggregate looks good.
4. **Interrupted search.** Repeat the same candidate and split sequence
   with a mid-fold-series checkpoint. Require bit-identical ordered scores
   and selection, rejection after changing one input and at least one
   third fewer fits after restart than rerunning from scratch. Account for
   checkpoint cost separately. Restoring model coefficients is out of scope.

## 11. Which zeros belong in the loss?

[Runner](../../benchmarks/studies/masked_nmf.py) · [All loss traces](masked-22ab0a9.json)

| Test RMSE, mean across trials | Training mean | User + item bias | Zero-filled NMF | Masked NMF |
|---|---:|---:|---:|---:|
| Random observations | 1.370 | .462 | 2.710 | .0058 |
| Popularity-dependent observations | 1.416 | .471 | 2.540 | .0068 |
| MovieLens warm slice (stars) | 1.090 | .857 | 2.645 | .873 |

In each noiseless 180 × 120 synthetic matrix the true rank is at most four.
Reserve the same random 20% of entries before either mask. Retain remaining
cells with probability .5 or .15–.85 according to the item's mean rank.
With 100 rank-four updates, the mask won all 12 seeds under both mechanisms.
On the uniform masks the mean prediction fell from **3.93 to 1.45** when
missing entries were scored as zeros. Every training objective decreased;
different objectives cannot be compared by their training loss.

For [MovieLens 25M](ranking.md#reproduce-at-499e4fe), restrict the study to
the first 8,192 user IDs. Select the 256 most rated titles **before** 2019
(lower ID wins ties) and users with ≥5 ratings on those titles. This leaves
7,560 users, 361,222 training ratings and just **1,501** later ratings by
144 users out of 57,329 future prefix rows. This is a selected, warm slice.
No matrix entries or user IDs are published. The bias baseline uses the
[rating benchmark](../../BENCHMARKS.md#movielens-25m-how-well-can-simple-user-and-movie-biases-predict-later-ratings)
settings with NumPy PCG64 row order, three epochs, no clipping. These
numbers are not directly comparable with the full benchmark.

Rank eight, 30 updates: the mask beat filling 5/5 times but beat the cheaper
bias fit **0/5** times. Mean compute including training loss traces was
.247 s for each factorization versus .046 s for bias including CSR setup.
**Stop at the counterexample.** Changing the treatment of missing cells
matters; it does not establish that NMF is the best model for ratings.

```sh
cargo xtask dataset fetch movielens
cargo build --locked --release -p sklearn-bench --bin sklearn-bench
python benchmarks/studies/masked_nmf.py
```

## 12. Does an unusual point stay unusual after a rotation?

![On the narrow synthetic cloud, rotating the coordinates lowers axis average precision from .85 to .23. Random projection scores stay near .36.](rotation.svg)

[Runner](../../benchmarks/studies/rotations.py) · [Eight seeds and timed calls](rotations-1309b8e.json)

| Task | Axis score, original → rotated | Oblique, original → rotated | Mean absolute change, axis / oblique | Fit ms, axis / oblique | Thousands of queries/s, axis / oblique |
|---|---:|---:|---:|---:|---:|
| Noisy boundary | .963 → .954 | .962 → .962 | .009 / .003 | 7.73 / 8.25 | 740 / 542 |
| Thin cloud | .853 → .226 | .362 → .360 | .627 / .054 | 13.94 / 11.90 | 179 / 149 |
| Wisconsin diagnostic | .943 → .954 | .953 → .956 | .011 / .008 | 10.87 / 12.47 | 200 / 136 |
| Novel digit | .136 → .134 | .153 → .148 | .036 / .045 | 10.22 / 14.66 | 196 / 97 |

The two classification rows report balanced accuracy. The two isolation
rows use **average precision** (step-weighted PR area; prevalence .10).
Each tree sees 256 identical training positions across methods and views,
16 trees, depth at most eight. Classification compares all distinct Gini
cuts for up to four directions. Isolation uses one random cut uniform
over each node's projected extent, with expected path correction at leaves.
These are shared-kernel prototypes, not reproductions of a particular
library's Extended Isolation Forest. Predictions use five timed calls after
warm-up; the table takes medians across both orientations and seeds.

Turn the 2D axes 45° without moving any points relative to each other.
The thin cloud is 18 times longer than it is wide, with a small second
cloud displaced across its width. An axis cut can separate the clouds
easily **before** rotation. A smaller score change does not imply a better
detector: oblique cuts also gave up much of the original advantage.

For the [Wisconsin diagnostic](https://doi.org/10.24432/C5DW2B) and
[handwritten digits](https://doi.org/10.24432/C50P49) examples, use the
scikit-learn loaders with stratified 35% and 40% holdouts respectively.
Scale diagnostic features using training statistics; omit nines from
digit training and ask which test rows are nines. Apply eight rounds of
random plane rotations to both sides after splitting. The same datasets
recur across seeds, so this measures sensitivity, not independent replications.

**Stop here.** Classification gained about .006 on the real task. Detection
gained .016, but the prediction throughput ratio was .494, just below the
predeclared .5. That timing boundary is sensitive to machine load. These
Python timings are not evidence about Rust performance.

```sh
python benchmarks/studies/rotations.py
```
