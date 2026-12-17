# Is an unrated movie a zero?

**Masking the gaps helped, but a simpler model won.** On 1,501 later
MovieLens ratings, scoring the gaps as zeros gave a test RMSE of 2.645
stars. Ignoring gaps lowered it to 0.876. A mean plus two biases reached
0.858 and beat the factorization on **all five** starts.

[Corrected runs and loss traces](masked-14e62d71.json) ·
[Experiment](../../benchmarks/studies/masked_nmf.py) ·
[Sparse replay with Rust SGD](../../benchmarks/studies/check_masked_nmf.py)

## Predict one missing entry by hand

Three people–movie pairs have rating 1. A fourth pair is unobserved:

```text
          Movie A   Movie B
User 1       1         1
User 2       1         ?
```

Start with one nonnegative factor per user and movie, all set to 1.
Every prediction equals 1. The three observations already fit. Should
the fourth prediction move?

Minimize the sum over entries of `Mᵢⱼ (Xᵢⱼ − (WH)ᵢⱼ)²`, with a Boolean
mask `M`. Use zero as a storage placeholder in `X`. One multiplicative
step updates the movies first, then the users, using the new movie factors:

```text
H ← H ⊙ (Wᵀ X) / (Wᵀ (M ⊙ WH))
W ← W ⊙ (X Hᵀ) / ((M ⊙ WH) Hᵀ)
```

Here `⊙` and division are entrywise; denominators have a `10⁻¹⁵` floor.
If `M₂₂ = 0`, the factors stay at 1. If all entries count, the missing
pair becomes a zero target. The movie factors become `(1, ½)` and the
user factors `(6/5, 4/5)`. The missing pair now scores **2/5**. Even the
observed pairs move. Converting a sparse matrix to dense gives the same
numeric zero for an absent entry and an observed zero. Retain the mask
separately if they mean different things.

## Decision rule

Keep the [original stopping rule](https://github.com/dmoliveira/scikit-learn-in-rust/blob/22ab0a9a36e62dfc1d6669f24277f606c6ea25d9/docs/research/pilots.md):
continue model development only if observed-entry NMF beats **both**
zero filling and the two-bias baseline on held-out rating RMSE in at
least **four of five** MovieLens fits. A reproducible missingness
counterexample is worth retaining regardless. The five fits use the same
people and ratings. They test optimization sensitivity, not five cohorts.

The [original experiment](masked-22ab0a9.json) restarted the latent-factor
generator for initialization. In each synthetic matrix, `W` and `H`
started at half their true values plus 0.1 (up to rounding). Across
14,400 entries the maximum discrepancy was `1.11e−16`. This gives the
optimizer information it could not learn from observed entries alone.
The rating data are real and were never generated from these factors.

For the correction, freeze the complete synthetic matrices, test entries,
observation masks, ratings split and iteration budgets. Vary initialization
using a separate child stream, and give the bias baseline its own shuffle.
Compare the old and new starts **only on the same NMF objective**. Keep
the two missingness mechanisms paired within dataset. Report sensitivity
across the twelve generated matrices and across whole users in the real
holdout. The decision rule still uses the five raw paired comparisons.

## How much did the starting point matter?

| Mean test RMSE | Training mean | User + movie bias | Zero-filled NMF | Masked NMF | Historical masked NMF |
|---|---:|---:|---:|---:|---:|
| Uniform observations | 1.36956 | .46234 | 2.71341 | .18061 | .00581 |
| Popularity-dependent observations | 1.41619 | .47149 | 2.54529 | .21189 | .00681 |
| Warm MovieLens slice, stars | 1.09040 | .85804 | 2.64483 | .87649 | .87263 |

All 29 train/test digests matched the historical run. With independent
starts, masked RMSE rose in **24/24** synthetic fits, by a factor of about
31 on average in each row. It still beat both alternatives on each
matrix. On the uniform masks, treating missing ratings as zeros pulled
the average prediction from 3.929 to 1.449. The real data had no hidden
generator to leak; this row compares two sets of random starts.

Generate twelve `180 × 120` matrices as products of two positive rank-four
factors with independent uniform entries in `[.2, 1.8)`. Reserve 20% of
entries in expectation before applying either mask. Reuse the same
uniform draw per remaining cell. Observe it with probability .5, or
`.15 + .70 × rank/119` where rank orders movies by their true mean,
starting at zero. Only the simulator sees these means. There are 51,490
held-out cells shared by the two experiments. Fit rank four for 100
updates; this is noiseless data with a known factor count.

Use PCG64 seeds 42–53 for the true user factors, movie factors, test
mask and observation draws in that order. Both methods and masks start
from the same pair of factors drawn uniformly in `[.2, 1)` using
`SeedSequence(seed, spawn_key=(1,))`. The bias shuffle uses child `(2,)`.
The archive hashes the factors, shuffle and split and retains the full
training objective after each update, including step zero. Each trace
decreased. Losses from different masks have different targets and counts;
compare methods on the same held-out cells.

## What did the real test include?

Use [GroupLens MovieLens 25M](../../BENCHMARKS.md#movielens-25m-how-well-can-simple-user-and-movie-biases-predict-later-ratings)
under its research terms. Credit GroupLens and [Harper & Konstan
(2015)](https://doi.org/10.1145/2827872). Read IDs 1–8,192 in the
user-sorted file. Using only ratings before 2019-01-01 UTC, select the
256 most rated titles (lower movie ID first at ties), then users with at
least five ratings on those titles. Fit to 361,222 ratings from 7,560
users. Of the 57,329 later ratings in the prefix, only 1,501 from 144
users fall in this rectangle. These are selected warm pairs, not the
full benchmark or a [ranking task](ranking.md).

Use rank eight, 30 updates and seeds 42–46. Fit the bias control to
deviations from the training mean using two unit indicators, one row
per observed entry in user then movie order before permutation. Follow
the rating benchmark's three epochs of averaged SGD, learning rate .05,
L2 `5e−7`, no intercept, no reshuffle and no clipping. The permutation is
PCG64 here, rather than Rust `StdRng`. No test ratings are used to update
the predictions.

| Masked minus baseline RMSE [paired 95% range] | Zero filling | Two biases |
|---|---:|---:|
| Uniform | −2.533 [−2.583, −2.487] | −.282 [−.307, −.259] |
| Popularity-dependent | −2.333 [−2.374, −2.297] | −.260 [−.281, −.241] |
| MovieLens, stars | −1.768 [−2.039, −1.460] | +.018 [+.006, +.031] |

Negative favors masking. Resample **whole datasets** for the first two
rows. For MovieLens, sample 144 users with replacement and include all
their test ratings with their multiplicities. Compute rating-level RMSE
within each start, then average the paired differences across starts.
Use the same draw for every method, 2,000 draws, PCG64 seed 42 child
`(4,)` for datasets and `(3,)` for users. Report the linearly interpolated
2.5th and 97.5th percentiles. The real-data ranges condition on the
training set, catalogue, selected users and starts. They cannot establish
performance for cold users or for movies people never rated.

**Decision: stop.** Masking beat filling 5/5 times but beat the bias
baseline 0/5 times. On a shared M5 Pro with a one-thread budget, mean
times on this slice were 313 ms for masking, 316 ms for filling and 42 ms
for bias. Both NMF arms use the same dense kernels, alternate order by
seed and include objective tracking. The bias time includes CSR construction.
All times include producing test predictions and exclude split preparation,
initialization, permutation generation, hashing, scoring and resampling.
The timings describe this implementation; the stopping rule uses RMSE.

## Reproduce

From the repository root, with Rust and `uv` installed, check the two
published runs. Skip the download if you already have the verified ZIP.

```sh
cargo xtask dataset fetch movielens
cargo xtask masked-nmf
```

Look for the five-start comparison after the two replay summaries:

```text
MovieLens · 1501 held-out ratings from 144 users
Mean RMSE over five starts (stars): zero-filled 2.64483 · masked 0.87649 · bias 0.85804
Decision: stop. Masking beat both controls in 0/5 starts; 4 required.
```

To run the original dense experiment and then check your own report,
choose a new output path:

```sh
cargo xtask masked-nmf --output target/ratings.json
cargo xtask masked-nmf --check target/ratings.json
```

The Rust command verifies the ZIP and prepares the pinned Python 3.12
environment. The dense experiment uses scikit-learn for the bias model.
Each check loads this checkout's Rust extension in a temporary package
and also verifies the historical archive. Rust counts a win only when
the masked error is strictly below both controls **on the same start**.

The checker selects users and titles with separate passes over
the CSV, fits the [native bias model](../../benchmarks/src/native.rs),
uses sparse products over observed pairs and computes the zero-filled
objective via Gram matrices. The sampler, archive and numeric-buffer
hash format are shared. Each digest includes the dtype and shape before
the contiguous bytes. Exact input hashes can expose platform rounding:
for seed 42, replacing `uniform` with two NumPy operations changed
7,634 product entries by at most `2.67e−15` on this host.

Across both archives the replay matched 10,316 training losses within
`1e−11 + 1e−10 × |loss|` and 232 RMSEs, 116 prediction means and 14
interval endpoints within `1e−11`. It checks timing validity, not equality.
Only aggregate statistics and digests leave the local dataset cache.
