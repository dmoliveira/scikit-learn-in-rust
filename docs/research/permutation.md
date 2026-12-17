# Can a perfect copy have zero importance?

**Yes.** Give the histogram classifier two identical age columns. When
it considers every feature at every split, shuffling the second age column
on the Adult test set changes log loss by **zero** in all seven trials.
Let it consider 60% of the features at each split and the same column now
costs **0.00530 nats** per observation. The inputs and shuffles are identical.

[Raw trials](permutation-8cb80a12.json) · [Experiment](../../benchmarks/permutation_groups.py) ·
[Independent scoring check](../../benchmarks/check_permutation_groups.py)

## Predict the result for two rows

Train one stump on `(-1, -1)` twice with class 0 and `(1, 1)` twice with
class 1. Show both columns at every split. What happens when we swap the
first column between two new rows `(-½, -½)` and `(½, ½)`? What about
swapping just the second?

The gains tie. The [native split search](../../src/ensemble/histogram/tree.rs)
visits columns in ascending order and replaces a split only on a strictly
larger gain. The first column wins. With unit learning rate and no penalty,
the leaf gradients are ±1 and each Hessian sum is ½. The original logits
are −2 and +2. Swapping the first column reverses them, adding
`log(1 + exp(2)) − log(1 + exp(−2)) = 2` nats of loss per row. Swapping
only the copy adds zero. Swapping both adds two. The [pinned reference
test](../../benchmarks/tests/histogram_reference.rs) checks all eight
logits against that calculation and scikit-learn.

## Change one assumption on Adult

Start from the [official split and encoding](../../BENCHMARKS.md#adult-income-what-happens-to-missing-and-unseen-categories).
Fit the six scales and eight category dictionaries using training rows
only, including in each development fold. Append an exact copy of scaled
age and one standard normal column. The official design has 110 columns.
At a 60% feature fraction the later copy can be offered without the first.

Fit once per setting. Subtract the untouched held-out log loss from the
loss after shuffling. A positive Δ means the model did worse. Reuse the
same seven row orders in every column comparison and **move both ages
by the same permutation** in the joint test. No training rows move.

| Official holdout, nats per row | 60% (66 columns) | 100% (110 columns) |
|---|---:|---:|
| Original loss | .302648 | .301914 |
| Δ age | .031659 | .055899 |
| Δ copy | .005303 | 0 |
| Δ both | .055423 | .055899 |
| Δ noise | −.000020 | −.000047 |
| Δ both − Δ age − Δ copy | .018461 | 0 |

Moving one copy leaves the true value in the other column but creates
pairs of ages the model never saw. Moving both preserves equality and
removes that alternative source of information. The two individual losses
need not add up to the joint loss. Even the joint shuffle can disrupt
relationships with other features. This measures reliance of a fitted
model under a particular perturbation, not the causal effect of age.

## Does this repeat?

The 60% model, with new preprocessing and a new fit in each fold:

| Change in loss | Five Adult folds: mean [95%] | Twelve synthetic datasets: mean [95%] |
|---|---:|---:|
| Signal | .032903 [.027810, .036011] | .214028 [.190074, .239012] |
| Copy | .006742 [.004931, .009820] | .047742 [.038699, .057327] |
| Both together | .057646 [.056058, .059223] | .489438 [.472619, .505266] |
| Noise | −.000015 [−.000038, .000007] | −.000742 [−.001600, .000114] |
| Joint minus both individual effects | .018001 [.015595, .020576] | .227668 [.216027, .239960] |

Average seven shuffles **within** each fit first. For the last row form
the difference within fit too. Resample whole fold or dataset means
2,000 times with replacement (PCG64 seed 42). The brackets are the
linearly interpolated 2.5th and 97.5th percentiles. Fold training sets
overlap, so their range describes sensitivity to the split. The official
test is separate. The shuffles are not independent datasets.

Noise had a positive mean in **2/5** folds and **4/12** synthetic
datasets. Both ranges include zero. The joint change was positive in
all 17 fits. Twelve repetitions cannot establish that noise never matters.

### Why the earlier noise result changed

In the [original report](permutation-804cb09.json), restarting the
synthetic feature generator at the same seed copied the first 4,000
training values into the noise column, **including its 1,000 test
values**. All 48,000 draws across 12 datasets were reused. The subsequent
shuffles also drew from the original feature stream. That run found
positive noise changes in 7/12 datasets (mean +.000029). It is a
reproduction target, not an independent noise control.

Keep the original six independent normal features and Bernoulli labels
with logit `2*x0 − x1`. Use PCG64 seeds 100–111, first 3,000 rows to train,
last 1,000 to test. Use separate `SeedSequence` children `(1,)` for
noise and `(2,)` for permutations. On these **same new permutations**,
putting back only the copied noise gives 6/12 positive changes (mean
−.000328), versus 4/12 with independent noise. These paired diagnostics
reuse the same underlying data. All six original Adult designs, baseline
losses and 168 Adult perturbations reproduced exactly.

## Cost and reproduction

Native `HistGradientBoostingClassifier`, 40 iterations, 15 leaves,
64 bins, minimum 20 rows per leaf, learning rate .1, L2=1, no early
stopping. Five stratified folds of the 32,561 training rows use a shuffled
MT19937 split (42). Adult uses PCG64 draws for noise then permutations,
seed 50–54 by fold and 42 for the 16,281-row official test. The native
feature sampler uses the fit seed and the locked Rust `StdRng`.

| One release run on a shared M5 Pro, seconds | Fit | Baseline + 28 scores per fit |
|---|---:|---:|
| Official, 60% | 1.172 | .253 |
| Official, 100% | 1.670 | .278 |
| Five folds combined | 4.438 | .664 |
| Twelve independent controls combined | .171 | .549 |
| Twelve copied controls combined | .178 | .505 |

One thread. Scoring includes copying and perturbing the query matrix,
prediction and log loss. Both columns exclude setup, encoders, order
generation, hashing and bootstrap. Times are descriptive, not a speed ratio.

Use [UCI Adult](https://doi.org/10.24432/C5XW20) by Barry Becker and Ronny
Kohavi (CC BY 4.0), a historical census sample. From the repository root,
with Rust and `uv` installed:

```sh
cargo xtask dataset fetch adult
cargo xtask permutation --output target/groups.json
cargo xtask permutation --check docs/research/permutation-8cb80a12.json target/groups.json
```

To check just the archived results, skip the middle command and omit
`target/groups.json` from the last one. Only `dataset fetch` downloads
Adult. Both study commands verify the cache, prepare the pinned Python
3.12 environment and load a temporary release build of this checkout's
Rust classifier. Cargo can place its build products outside the checkout.
For the separate estimator comparisons, run `cargo xtask reference histogram_reference`.

Use a new output path. `base_sha256` and
`sha256` hash the unaugmented and augmented train matrix, labels, query
matrix and answers in order (row-major little-endian `f64`).
`orders_sha256` hashes the seven permutations as little-endian `u32`.
The checker reads the two pinned files, constructs the folds, indicators
and scales directly, then refits the same Rust model. It evaluates
`logaddexp(0, ±margin)` instead of calling `log_loss` on probabilities.
It checks both archives: 49 baseline losses, 1,372 changes and 46 interval
endpoints within `1e-13` absolute tolerance. Including a new run adds
31 losses, 868 changes and 30 endpoints. The model and the specified
random generators are shared. The hashes are exact and can expose
platform-dependent input rounding.
