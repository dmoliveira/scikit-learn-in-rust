# Which weights count?

Can a row of weight zero change a prediction? [Try three category
codes](fitted-state.md#can-a-zero-weight-row-change-the-winner) before
and after a restart. For clustering, the sign of a nearby weight matters too.

Put three points at 0, 1 and 5. Give them weights **2, 1 and −3**.
The weights sum to zero. Can the first two points form a cluster?

DBSCAN adds weights within a radius, including the point itself. With
radius 1 and minimum mass 3, the first two points each see **2 + 1**.
The third point is too far away to matter. In [Weigh a neighborhood](https://dmoliveira.github.io/scikit-learn-in-rust/#models/weighted-dbscan),
move just the third point:

| Position of −3 | Mass at 0 | Mass at 1 | Core rows | Labels in input order |
| ---: | ---: | ---: | --- | --- |
| 5 | 3 | 3 | 0 and 1 | `0, 0, −1` |
| 2 | 3 | 0 | 0 | `0, 0, −1` |
| 1 | 0 | 0 | none | `−1, −1, −1` |

At 2, row 1 becomes a **border** point. It still touches a core point.
Labels alone miss this change. The [independent comparison](../benchmarks/tests/sample_weight_reference.rs)
also checks the core indices and their coordinates on 10,000 rows, including
duplicates and points exactly on the boundary.

## Can a missingness flag turn a border point into noise?

Start with these five sparse rows. The third feature is zero whenever
observed. Its median fills the single gap with zero. With radius 5 and
minimum mass 4, which point will lose its cluster if we append a flag?

| Row | Coordinates | Weight | Mass without flag | Mass with flag |
|---:|---|---:|---:|---:|
| 0 | `(0, 0, 0)` | 2 | 4 | 4 |
| 1 | `(0, 0, NaN)` | 1 | 4 | 3 |
| 2 | `(3, 4, 0)` | 1 | 4 | 3 |
| 3 | `(6, 8, 0)` | 0 | 1 | 1 |
| 4 | `(0, 100, 0)` | −4 | −4 | −4 |

**Row 3 loses its cluster, even though its own mass stays at 1.**
The distance between rows 1 and 2 goes from 5 to √26. Row 2 loses
one unit of mass, so it stops being a core point. It still touches
core row 0, but a border point cannot extend the cluster to row 3.
The negative weight at row 4 is too far away to affect any other row.

```python
import numpy as np
from scipy.sparse import csc_matrix
from sklearn_rust import DBSCAN, Pipeline, SimpleImputer

x = csc_matrix([[0., 0., 0.], [0., 0., np.nan], [3., 4., 0.],
                [6., 8., 0.], [0., 100., 0.]])
for flags in (False, True):
    model = Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=flags)),
                      ("group", DBSCAN(eps=5, min_samples=4))])
    model.fit(x, group__sample_weight=[2, 1, 1, 0, -4])
    fit = model.named_steps["group"]
    print(fit.core_sample_indices_.tolist(), fit.labels_.tolist())
# [0, 1, 2] [0, 0, 0, 0, -1]
# [0] [0, 0, 0, -1, -1]
```

DBSCAN itself requires finite rows. A stored zero and an omitted coordinate
have the same distance. Python copies core rows in training order. Sparse
matrices and arrays give CSR matrices and arrays respectively, including
for CSC and COO input. With no core rows, `components_` is a dense float64
array of shape `(0, n_features)`, as in scikit-learn 1.10.0. In Rust,
`partition` returns indices without copying core features. The existing
dense `fit` and `fit_with_sample_weight` methods also return their coordinates.

**When can the dtype change?** Numeric rows keep their dtype unless
repeated sparse coordinates need summing. Two `int8` entries of 100 in
one position mean **200**. Converting COO to CSR in `int8` first gives
−56, even in scikit-learn 1.10.0. Rust's Python binding sums repeated
integer, Boolean and float32 entries in float64 for both the distance
calculation and the returned rows. An unsorted row with unique indices
keeps its original values, including integers above `2**53`. The distance
calculation still uses float64.

## Can a constant feature move a cluster?

Put the four rows at 0, 1, 2 and 5. Set `eps=1` and `min_samples=2`.
The nearest other point to 5 is three units away. Appending the same
coordinate `2**36` to every row should keep 5 isolated.

On this CSR input scikit-learn 1.10.0 instead puts all four points in
one cluster. Its squared norms and dot products contain `2**72`. The
spacing above that value in float64 is `2**20`: even adding 25 leaves
the norm squared unchanged. Subtracting the rounded terms gives a
distance of zero. Rust [subtracts coordinates first](sparse-distances.md)
and returns `[0, 0, 0, -1]` on both dense and CSR rows.

Run `python -m pytest -q tests/test_cluster.py -k dbscan` with the
[pinned packages](../benchmarks/requirements.txt) and a rebuilt wheel.
The [checks](../tests/test_cluster.py) reproduce that difference, compare
the pipeline after reload and test exact-radius ties and failed refits.
Try [three encodings of one radius graph](research/dbscan.md) to see
when the same answer takes very different amounts of work.

## Is a zero sum enough to reject a batch?

- **DBSCAN** accepts negative weights. Reject an all-zero vector, but
  allow nonzero entries to cancel. In exact units, when the global sum is
  zero, the mass inside a neighborhood is the negative of the mass outside.
- **SGD** takes a step for each row. Two opposite weights can sum to zero
  and [still move the model](#do-opposite-sgd-steps-cancel).
- **Lasso and ElasticNet** divide by total weight. All nonzero weights
  must [share a sign](#what-if-every-weight-changes-sign).
- **Huber regression** adds weighted errors to a fixed penalty. Even
  [doubling every weight](#does-a-uniform-weight-change-a-huber-fit)
  can change the prediction.
- **Poisson, Gamma and Tweedie regression** average the deviance before
  adding the penalty. A [common sign cancels](#when-does-a-perfect-fit-maximize-the-loss)
  in training and in the held-out D² score.
- **KernelRidge** takes square roots of nonnegative weights. A weight of
  zero removes that row's contribution to the solve. A vector with no
  contributor is invalid. The reference test compares two targets with
  just one contributor, including predictions on three new rows.
- **SVC** multiplies `C` by the class multiplier, then the row weight.
  A zero-weight row keeps its [original kernel column](svm.md#which-column-casts-the-deciding-vote)
  and counts toward balanced class frequencies. Each class needs positive
  weight. For `LinearSVC`, balancing uses weighted class totals instead.
- **RegressionStats** counts rows in a zero-weight batch. It still checks
  the observations and predictions for finite values, but skips their
  residuals. Merge a positive-weight batch before asking for a score.
  The test starts with a zero-weight row and compares the resulting MSE
  and R² with a single reference call on all 65,537 rows.

`cargo xtask reference sample_weight_reference` also compares mean Tweedie
deviance and D² at powers −1, 0, 1, 1.5, 2 and 3. See the [recorded run](reliability/runs/weights-2026-12-16.txt).
`cargo xtask proofs` checks the exact integer arguments for
[nonnegative weights](../proofs/Kernels.lean) and [signed neighborhoods](../proofs/Neighbors.lean).
The tests cover floating-point behavior separately.

### Does the type of zero matter?

In the scikit-learn 1.10.0 Python API, yes. `KernelRidge` sends a
Python float straight to the solver. With `sample_weight=0.0` the
fitted coefficients are all zero. Integer `0` and a vector of zeros
go through vector validation and raise `ValueError`. `DBSCAN` accepts
nonzero scalar weights, including negative ones, and rejects either form
of scalar zero. The [binding tests](../tests/test_kernels.py) check
dual coefficients, held-out predictions and failed refits.

Rust makes the distinction explicit. `fit_targets_with_uniform_weight`
accepts a finite nonnegative scalar. When it is zero, the fit checks
the inputs and returns zero duals without forming a square kernel.
`fit_targets` takes an optional weight vector and requires positive mass
if supplied. Both paths check the query shape and values on prediction.

## Do opposite SGD steps cancel?

Show `SGDRegressor` the same row twice: `x = 1`, `y = 1`. Start at
slope zero, use squared error and a constant learning rate of ½, with
no intercept, penalty or shuffling. Give the rows weights `+1` and `−1`.

| Visit | Prediction before | Residual | Change in slope | Slope after |
|---|---:|---:|---:|---:|
| First | 0 | 1 | +½ | ½ |
| Second | ½ | ½ | −¼ | ¼ |

The second visit sees a smaller error. For this example, a pair of
steps at rates `+a` and `−a` moves the slope by `a²` times the original
residual. At `a = ½` each pair leaves **¾** of the preceding error.
Compare the [exact identity](../proofs/Coordinate.lean) `sgd_opposite_steps`
with the [dense and sparse check](../tests/solver_stress.rs). The two
weighted losses cancel at a *fixed* slope, so these iterates describe
the order of updates, not minimization of a signed batch objective.

`SGDRegressor`, `SGDClassifier`, `SGDOneClassSVM` and Python `Perceptron`
accept finite signed sample weights in `fit` and `partial_fit`. Python
also broadcasts a scalar across the batch. A negative weight reverses
the row's loss update. Regularization, the one-class offset drift and
the learning clock keep their usual direction. Class multipliers must
still be nonnegative. An all-zero batch is invalid.

Run `cargo xtask reference solver_reference` to compare the stopping epoch,
clock and slope against scikit-learn 1.10.0. The
[binding tests](../tests/test_stochastic.py) resume a saved fit with a
zero-sum pair, a negative scalar and then ordinary weights.

## What if every weight changes sign?

Fit one slope `b` with no intercept on `(x, y) = (0, 0), (1, 2), (3, 0)`.
Set `alpha = 1/4` and ask for a prediction at **x = 2**. Both Lasso
and ElasticNet add a penalty to the weighted mean squared error divided
by two. The data term is

```text
             w₁ (2 − b)² + w₂ (3b)²
error(b) = ──────────────────────────
                2 (w₀ + w₁ + w₂)
```

| Weights | Error term | Lasso prediction | ElasticNet prediction (`l1_ratio = ½`) |
|---|---|---:|---:|
| `1, 1, 0` | `(2 − b)² / 4` | 3 | 2.8 |
| `−1, −1, 0` | `(2 − b)² / 4` | 3 | 2.8 |
| `2, 1, −1` | `((2 − b)² − 9b²) / 4` | No minimum | No minimum |

Changing every sign reverses both numerator and denominator. For the first
two rows the slopes are 1.5 and 1.4. In the last row the total is still
positive, but the coefficient of `b²` is −2. Lasso adds `|b| / 4`;
ElasticNet adds `|b| / 8 + b² / 16`. Neither stops the loss falling
without bound. Multiply each objective by 16 and drop the constant:
the [Lean proof](../proofs/Coordinate.lean) `negative_curvature_step`
applies to `loss (−32) 8 2 b` and `loss (−31) 8 1 b`, respectively.

Run `cargo xtask reference solver_reference` for the [paired check](../benchmarks/tests/solver_reference.rs).
On the mixed row scikit-learn 1.10.0 warns after 20 sweeps, with a NaN
dual gap for dense input and a positive gap for CSR. Rust rejects mixed
signs before scaling. Otherwise it divides by the signed entry of largest
magnitude first, keeping the sum finite before scaling to mean one.
The same rule applies to joint fits and validation paths. Each training
and validation set needs a nonzero weight. In Python a finite scalar,
including zero, selects an unweighted fit; a vector of zeros is invalid.

## Can a tiny weight determine the slope?

Yes. Set `z = 2^600` and train Lasso at `alpha = 1/4`:

| Row | x | y | Weight |
|---|---:|---:|---:|
| First | 1 | 0 | z |
| Second | z | z | 1/z |

Dividing the second weight by the first gives `2^−1200`, which rounds
to zero in binary64. Yet the second row contributes almost **one** to
the weighted mean of `x*y`. Taking the roots separately keeps the
relative row scale `1/z`, so the scaled reading and target are both 1.
The [training code](../src/linear_model/coordinate/design.rs) also
applies the common factor that makes the weights average one.

Without an intercept the weighted mean of `x²` is about 2, giving a
slope of `(1 − 1/4)/2 = 3/8` to working precision. With an intercept,
the variance is about 1 and the slope is `3/4`. Both fits predict `3/4`
at `x = 2`. In the [validation check](../tests/multitask.rs), erasing
the second row tied four penalties and selected `7/8` instead of `1/4`.

Now change the readings to `x = [z, 0]` and fit an intercept. The slope
is about **−3/4**. The zero in the second row can be absent from CSR
storage, yet it accounts for almost all the centered variance. Subtracting
the stored mass from the total can give zero. When that difference is
at most `sqrt(f64::EPSILON)` times the total, the weighted fit visits
the gaps between stored rows directly, scaling before squaring. This
costs a row scan for each such column without storing a dense copy.

[Lean](../proofs/SparseCenter.lean) checks that the gap scan covers every
missing position exactly once and gives the dense centered mean, norm,
correlation and residual update in exact arithmetic. The switching rule,
rounding and convergence are checked separately, including a
[joint fit with three different column layouts](../tests/test_multitask.py).

## Can reversing a validation pair change the penalty?

Fit `RidgeCV` without an intercept on `(x, y) = (1, 1), (0, 0)` with
unit weights. Test on `(0, 0), (1, 1)` with weights `a = 2^800` and
`b = 2^−300`. Only the light row has an error. Its fraction of the total
rounds to zero, yet it accounts for **all** the squared error and nearly
all the target scatter.

| Penalty | Slope `1/(1+alpha)` | Error on the light row | Validation R², rounded |
|---:|---:|---:|---:|
| 3 | 1/4 | 3/4 | 7/16 |
| 1 | 1/2 | 1/2 | 3/4 |

For targets `[0, x]` with `x ≠ 0` and residuals `[0, d*x]`, the target
scatter is `a*b*x²/(a+b)`. Dividing the loss `b*d²*x²` by that scatter
cancels `b*x²`, giving **R² = 1 − d²(1 + b/a)**. Centering the residuals
first gives explained variance `1 − d²`.

Computing `a * (b/(a+b))` used to report a constant target when the heavy
row came first. Both scores became zero and the first penalty won. Reversing
the rows picked 1. The [shared scorer](../src/metrics/regression_stats.rs)
now uses the smaller mass times the larger share for extreme merges.
That share is at least a half. It rescales tiny coefficients and mean
differences together, and keeps the mean relative to the heavier side.
Both orders now pick 1 in the [native example](../tests/validation_plans.rs).

[Lean](../proofs/RegressionScatter.lean) proves the identities in exact
arithmetic. The [numerical control](../benchmarks/check_regression_scatter.py)
checks 13,680 ordered pairs and 720 dense and CSR fits against rational
answers. The [public score check](../benchmarks/check_estimator_scores.py)
uses the actual predictions of 50 fitted estimators, including four with
unit weights only. It isolates scoring from solver accuracy.

### What if only the sum of the scores overflows?

Predict `[0, 8e153]` against `[0, 1]`. The target scatter is `1/2` and
the R² is about `−1.28e308`. Duplicate the column: the mean must stay
the same, but adding the two scores first gives negative infinity.
That used to reject a [valid Ridge fold](../tests/validation_plans.rs).
The [scorer](../src/metrics/regression_stats.rs) now uses the compensated
fold mean for finite columns. `KernelRidge` passes the whole response
matrix to it, too.

With `multioutput="variance_weighted"`, a constant column has zero
weight unless **every** target is constant. In that case use the uniform
mean of the per-column scores. For finite scores and positive total
scatter, the exact answer is one minus the sum of losses on varying
columns divided by the sum of their scatters. For example, with scores
`[1, 0]` and equal scatters of `2^1023` the answer is `1/2` even though
the raw weight sum overflows.

Explicit output weights must be finite and nonnegative, with at least
one positive entry. Scaling by a common power of two usually suffices.
When a share vanishes, a product leaves the normal range or signs
oppose, [integer products](../src/reduction/products.rs) preserve the
original weighted terms through summation. The two totals then round in
common units before division. [Lean](../proofs/OutputScores.lean)
checks the exponent bounds, exact ratios and duplicated-column winner.
The [controls](../benchmarks/check_output_scores.py) compare floating-point
scores to rational answers, including a small remainder between two
opposite scores.

## Does a uniform weight change a Huber fit?

Try three rows: `(0, 1), (0, −1), (1, 8)`. Fit one slope `b` without
an intercept. Set `epsilon = 1.5`, `alpha = 1` and give each row the
same weight `c`. Huber regression learns a noise scale `s` along with
the slope. A residual `r` costs `r²/s` up to `|r| = 1.5s` and
`3|r| − 2.25s` beyond that point.

The first two rows have errors of magnitude one. Suppose only the
last row is clipped and `b < 8`. Including the scale and penalty gives

```text
L(b, s) = c [3s + 2/s + 3(8 − b) − 2.25s] + b²
```

Setting the two derivatives to zero gives `s = √(8/3)` and `b = 1.5c`.
The clipping threshold is `√6 ≈ 2.45`, so both fits below satisfy the
assumption. Doubling `c` increases the cost of missing the data while
the penalty `b²` stays fixed.

| Python `sample_weight` | Last error | Slope | Prediction at `x = 2` |
|---|---:|---:|---:|
| `1` | 6.5 | 1.5 | 3 |
| `2` or `[2, 2, 2]` | 5 | 3 | 6 |

### Can a solver stop at the wrong point?

Keep the feature column. Change the targets to `(1, 0, 0)`, set
`epsilon = 2` and turn off the penalty. Both weight vectors below
sum to two. With `(1, ½, ½)` the slope is zero and the best scale is
`1/√2`. With `(2, 1, −1)` the loss near zero slope and unit scale is
`2s + (2 − b²)/s`. Both derivatives vanish at `(0, 1)`, but moving
the slope in **either** direction lowers the loss.

| Slope at scale 1 | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Signed loss | 4 | 3 | 0 | −4 | −8 |

For `b ≥ 2` the last residual is clipped. The loss is `8 − 4b`,
so [even integer slopes](../proofs/Coordinate.lean) beat any proposed
lower bound (`signed_huber_unbounded`). Scikit-learn 1.10.0 stops at
the initial saddle point without a warning. With `(−1, −1, −1)` at
zero slope and `s ≥ 1`, the loss is `−3s − 1/s`; increasing the scale
drives it down without bound. This time the solver warns after 12 steps.

Run `cargo xtask reference solver_reference` for the [dense and CSR
comparison](../benchmarks/tests/solver_reference.rs), including the
upstream loss and gradient. Rust requires nonnegative weights with finite
positive mass. The [binding tests](../tests/test_robust.py) also check
that an interrupted warm restart keeps the previous outlier flags,
scale and predictions together.

## When does a perfect fit maximize the loss?

Use one feature `x = (0, 0, 1)` and targets `y = (1, 1, 1)`. Fit a
Poisson regression with a log link, no intercept and no penalty. At
slope zero the three predicted means are exactly one. What happens
if we move the slope to `b`?

Only the last prediction changes, to `exp(b)`. Its half deviance is
`exp(b) − 1 − b`. A generalized linear model (GLM) multiplies this by
the row's weight **divided by the total weight**.

| Weights | Last row's share | Change in loss at `b = 1` | At `b = 4` |
|---|---:|---:|---:|
| `1, 0, 1` | ½ | +0.3591 | +24.7991 |
| `−1, 0, −1` | ½ | +0.3591 | +24.7991 |
| `2, 1, −1` | −½ | −0.3591 | −24.7991 |

The last row of the table rewards **missing** the target. Slope zero
is a maximum with zero gradient. Scikit-learn 1.10.0 stops there after
zero steps without a convergence warning. The loss falls without bound
as `b` grows. Gamma regression gives the same changes at slopes `−1`
and `−4`.

At Tweedie power 1.5, write the last mean as `m²`, with `m = exp(b/2)`.
The mixed-sign loss is `−(m − 1)²/m`. For any nonnegative integer `B`,
choose `m = B + 2`. The loss becomes `−B − 1/(B + 2)`, below `−B`.
See `signed_tweedie_unbounded` in the [Lean proof](../proofs/Coordinate.lean).
The [dense and CSR comparison](../benchmarks/tests/solver_reference.rs)
checks changes in the upstream loss itself. Run it with
`cargo xtask reference solver_reference`.

Rust accepts either common sign for GLM fitting, scoring, mean deviance
and D². Each supplied vector needs finite entries and a finite, nonzero
total. Mixed signs are checked before division so a tiny opposite weight
cannot disappear. Python GLM `fit` and `score` also accept a finite
nonzero scalar. The standalone Python metrics require a vector, as in
scikit-learn. Unlike Huber regression, changing the common weight
does not change the balance between the data and the penalty.

### Can rounding the mean change the score?

Predict `1` twice. The first target is `1`; the second is the next
binary64 number above it. Their midpoint is **not representable**.
Rounding that midpoint to `1` makes the model and the constant baseline
look equally good, giving a D² score of zero.

```python
from math import nextafter
from sklearn_rust.metrics import d2_tweedie_score

y = [1., nextafter(1., 2.)]
print(d2_tweedie_score(y, [1., 1.], power=0))  # -1.0
```

At power zero the loss is squared error. Write the gap as `g`. Our
predictions cost `g²` in total; the best constant costs two copies of
`(g/2)²`. The score is `1 − g²/(g²/2) = −1`. The implementation averages
offsets from the first rate here, then subtracts the offsets directly.
It never has to represent the midpoint to recover the two residuals.
With weights `1` and `w`, the exact score is
[`−w`](../proofs/RateDeviance.lean) for **any** two distinct responses.

An extreme weight can also erase a valid starting rate. Set `t = 2⁻⁶⁰`,
targets to `[1, t]` and weights to `[t, 1]`. Each row contributes `t`
to the numerator. An online update that rounds the second row's share
to one can give `1 + (t − 1) = 0`. A log link then rejects the fit.
Summing the products first gives a rate close to `2t` in either order.
The [exposure proof](../proofs/ExposureMean.lean) establishes the exact
order and centering identities. The [numerical check](../benchmarks/check_glm_units.py)
uses 96-digit arithmetic for the loss and score, including Poisson and
Gamma responses. It tests the [machine calculations](../src/metrics/deviance.rs)
separately from optimizer convergence.

## Can a positive total hide an unbounded loss?

Give three rows the same feature value, **0**, and labels **7, 7, 42**.
Fit binary logistic regression with an intercept. Every weight vector
below sums to **3**. Which one rewards the model for being confidently
wrong about the last row?

| Weights | Mass of class 42 | scikit-learn 1.10.0 | Rust |
|---|---:|---|---|
| `1, 1, 1` | 1 | Converges, P(42) ≈ 1/3 | Converges, P(42) ≈ 1/3 |
| `3, −1, 1` | 1 | Converges, P(42) ≈ 1/3 | Rejects negative weight |
| `2, 2, −1` | −1 | `ConvergenceWarning`, P(42) approaches 0 | Rejects negative weight |

Only the unpenalized intercept `b` affects the logits. If `m` is the
weight of class 42, the mean weighted log loss at zero slope is

```text
L(b)  = log(1 + exp(b)) − (m / 3) b
L′(b) = sigmoid(b) − m / 3
```

The first two rows of the table give the same objective: the two
class-7 observations are identical and contribute total weight 2.
The minimum is at `b = −log(2)`. In the last case the derivative stays
above **1/3**. Driving `b` toward negative infinity drives the loss there
too. A larger iteration budget cannot produce a finite minimum, and L2
on the slope cannot help an unpenalized intercept.

Rust logistic regression checks each weight before solving, so even the harmless
cancellation is outside its contract. DBSCAN's signed neighborhood sums
do not minimize this loss. Run `cargo xtask reference solver_reference`
for the [dense and CSR comparison](../benchmarks/tests/solver_reference.rs)
with L-BFGS, tolerance `1e-9` and 12 iterations. It checks the warning,
direction and negative loss rather than pinning a divergent iterate.

## Is zero weight the same as deleting a row?

Consider three readings: `(1, 7)`, `(1, 103)` and `(50, 29)`, where the
second number is a class label. Give the third reading zero weight. Its
value could be −50 instead: at fixed scores it contributes zero to the
[loss and gradient](../proofs/Coordinate.lean). Its **label** still sets
the size of the model. Deleting that row would remove class 29 entirely.

Fit logistic regression without an intercept. At input zero, all three
scores are zero, so each class gets probability **1/3**. At +1, the two
contributing labels push their scores above the score for 29. At −1 the
order reverses and **29 wins**. Try lesson 101 in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
`class_weight="balanced"` divides by each class’s total weight, so the
Rust implementation requires a positive total in every class in that mode.

Logistic regression’s Python `class_weight` dictionaries use the original labels. For these
readings `{29: 3}` gives the other classes weight one. `{"29": 3}` is an
error: a string key does not match a number. An extra key is harmless
when all labels already have weights. The [binding checks](../tests/test_estimator_protocol.py)
cover ten classifiers and first batches with a declared but absent label.

## Can a zero-weight row change the winning class?

Yes, even if all classes are still represented. Try `RidgeClassifier`
with one feature. Predict at **0.5**, first with all four rows, then
after deleting the last one. Which label wins?

```python
from sklearn_rust import RidgeClassifier

x, y, w = [[0.], [1.], [2.], [500.]], [3, 41, 97, 3], [1., 1., 1., 0.]
for n in (4, 3):
    model = RidgeClassifier(class_weight="balanced")
    model.fit(x[:n], y[:n], sample_weight=w[:n])
    print(model.classes_.tolist(), model.predict([[.5]]).tolist())
```

| Fit | Effective weights on the first three rows | Margins in class order `[3, 41, 97]` | Winner |
|---|---|---|---:|
| Keep the fourth row | 2/3, 4/3, 4/3 | (−9, −3, −31) / 43 | 41 |
| Delete it | 1, 1, 1 | (0, −1, −2) / 3 | 3 |

The class factor is `n_rows / (n_classes × rows_in_class)`. It counts
**rows before multiplying by sample weight**. The fourth row contributes
no squared error but increases the count for class 3 from one to two.
Change 500 to −500: the result stays the same. Turn balancing off:
both fits predict 3. This differs from the [weighted class totals used by
logistic regression](#is-zero-weight-the-same-as-deleting-a-row).

To check the first line by hand, give a class's own rows target +1 and
the others −1. With slope penalty 1 and a free intercept, the normal
equations for all three columns, multiplied by 3, are

```text
[10 12] [intercepts]   [ −6 −2 −2]
[12 23] [slopes    ] = [−12 −4  4]
```

The determinant is 86. Add half of each slope to its intercept to get
the three margins. The largest margin wins even if all are negative.

### What was directly checked?

- [Native tests](../tests/ridge.rs) check label order and binary ties.
  [One-vs-rest and pairwise tests](../benchmarks/tests/multi_reference.rs)
  check **composition** with a RidgeClassifier base.
- `cargo xtask reference ridge_classifier_reference` compares the
  **standalone** [eight-row fixture](../benchmarks/fixtures/ridge-classifier.json)
  to scikit-learn 1.10.0. The [test](../benchmarks/tests/ridge_classifier_reference.rs)
  requires identical classes and predictions and absolute error ≤ `1e-10`
  on all 12 margins. Swapping two class names must fail the comparison.
- `python -m pytest -q tests/test_ridge.py` adds dense and CSR fits,
  independent copies, reloads, and short or all-zero weight vectors.
  At the extra query `(0.75, 0.75)` the same 41 → 3 reversal occurs.
  The [checks at c5d2c53](https://github.com/dmoliveira/scikit-learn-in-rust/blob/c5d2c53448eebc6b3d4720599694ccd8e352895a/tests/test_ridge.py)
  with the [9fadd63 binding](https://github.com/dmoliveira/scikit-learn-in-rust/tree/9fadd635e6d56aaddba1d33356255ff256e9355c)
  gave 40/40 matching labels after pickle reload. The largest absolute
  difference over 120 margins was `7.77e-16` (rounded). Fixture SHA-256:
  `0751b27758e7fd1f3b72d95bbb56e9ed75d1239e429e9a4f2207241164acac32`.

## Can the penalty break a class tie?

Fit a line through the origin to each class's signed targets. Two
classes have the same slope at penalty 1. Can penalty 2 separate them?
Try the same seven rows as a dense array and as CSR.

```python
import numpy as np
from scipy.sparse import csr_matrix
from sklearn_rust import RidgeClassifierCV

x = np.array([-1., 0., -1., 1., 2., 1., -1.])[:, None]
y = [3, 41, 97, 41, 3, 3, 97]
fold = [([0, 1, 2, 3, 4], [5, 6])]
for rows in (x, csr_matrix(x)):
    model = RidgeClassifierCV(alphas=[1., 2.], cv=fold, fit_intercept=False)
    model.fit(rows, y)
    np.testing.assert_array_equal(model.scores_[:, 0], [1., 1.])
    assert model.alpha_ == 1.
    np.testing.assert_array_equal(model.coef_[:, 0], [.3, .1, -.5])
```

**No.** Each slope is `sum(w x y) / (sum(w x²) + alpha)`. The penalty
changes the same positive denominator for every class. The training
rows have unit weights and `sum(x²) = 7`:

| Class | Signed targets on the first five rows | Numerator | Slope at 1 | Slope at 2 |
|---|---|---:|---:|---:|
| 3 | `+ − − − +` | 1 | 1/8 | 1/9 |
| 41 | `− + − + −` | 1 | 1/8 | 1/9 |
| 97 | `− − + − −` | −3 | −3/8 | −3/9 |

At `+1`, class 3 wins the tie with 41 by label order. At `−1`, class 97
wins outright. Both penalties get both rows right, so the first penalty
wins. **Why do the fitted slopes differ from the table?** Refitting adds
the last two rows, giving numerators `[3, 1, −5]` and denominator 10.

[Before the fix](https://github.com/dmoliveira/scikit-learn-in-rust/issues/555),
the first two dense slopes at penalty 1 were `0.12499999999999994` and
`0.125`. That cost one correct answer. CSR also lost the first tie but
won the second, selecting penalty 2. The [one-column solve](../src/linear_model/ridge/slope.rs)
checks that the weighted products and sums are exact before dividing.
If a check fails, it uses the general solver. The same check applies to
the final leave-one-out fit; deleted losses still use the spectrum.
The [tests](../tests/ridge.rs) also give the larger label a real lead of
`1 / (2^52 + 4)`. Treating nearby margins as ties would erase that lead.

## Is one positive weight enough for RANSAC?

**RANSAC** fits on a random subset, then fits again on the winning
inliers. Both sets need a contributor. One positive weight can be enough
if every draw includes that row. Even a full-size draw can fail on refit:
give two readings at the same location values +1 and −1 with equal weight.
The fitted value is zero. With a residual threshold of 0.25 neither
contributor is an inlier. If the remaining rows all have value and weight
zero, the consensus contains many rows but no information for the refit.
The [independent cases](../benchmarks/tests/sample_weight_reference.rs)
distinguish this error from a failed draw.

## Where does a new NaN go in a decision tree?

Fit a `DecisionTreeRegressor` to positions `0, 2, 0, NaN`, targets
`0, 1, 0, 9` and weights `1, 100, 1, 0`. The cut is **1**. The left
child has two active rows of total weight 2. The right has one row of
weight 100. The training NaN has zero weight, so the split never saw
a missing value. A new NaN goes **left**, to the larger child by row
count. Give the third row zero weight too and the tie goes **right**.

The [CART and extra-tree builder](../src/tree/split.rs) removes zero-weight
rows before checking minimum child sizes. If a split does see missing
readings, prediction uses its stored direction. One possible split sends
all finite features left and missing ones right. The [routing proof](../proofs/TreeRouting.lean)
connects the training slices to the returned leaf indices for fixed cuts.
The [Rust checks](../tests/tree.rs) also cover rounding: just above 1,
the next `float64` still rounds to `float32` 1 and goes left.

## Can negative weights draw a tree?

Give four rows weights `[0, 3, 1, 2]`. A bootstrap forest draws the
second row with probability **3/6**. Reverse every sign: the probability
is now **−3/−6**, still one half. The tree receives a count for each row
drawn, so its training weights are always nonnegative.

`RandomForest` and `ExtraTrees` accept either common sign with
`bootstrap=True`. The total must be finite and nonzero. Rust checks
signs **before** division, so even a tiny negative weight among positives
is rejected. For a fixed draw count, reversing the sign preserves every
sampling boundary, including ties ([Lean: `bootstrap_prefix`](../proofs/Baselines.lean)).
The [reference comparison](../benchmarks/tests/sample_weight_reference/trees.rs)
checks the indices in scikit-learn and the out-of-bag counts in Rust.
Each implementation uses its own random stream.

**How many draws?** Try 20 rows with weights `0, 1, 2, 3, 4` repeated
four times. Python also accepts a scalar for a constant vector. Rust
[`fit_with_sampling`](../src/tree/forest.rs) returns the model and the
count. Pass a fraction only when the integer `max_samples` is unset.

| Python `max_samples` | Rule | Total +40 | Total −40 |
| --- | --- | ---: | ---: |
| `None` | Number of rows | 20 | 20 |
| `13` | Fixed count | 13 | 13 |
| `0.5` | Truncate half the signed total, minimum one | 20 | 1 |
| `1.0` | Truncate the signed total, minimum one | 40 | 1 |

With just one draw, each tree predicts a constant. Python warns about
small fractional draws. If the warning becomes an exception, the prior
labels, predictions, draw count and out-of-bag votes stay together.

### What if the leaf sees the weights directly?

Put rows at `0, 0, 1` with targets `0, 0, 8`. Weights `2, 1, −1` have
positive total 2. The weighted mean is **−4**, outside the target range.
Change the targets to class labels `0, 0, 1`: the class-1 share becomes
**−1/2**. The pinned 1.10.0 tree really returns probabilities `[1.5, −0.5]`.
All-negative `−2, −1, −1` also changes the regression fit: it predicts
2 everywhere instead of splitting the two locations.

A negative-mass child creates a second problem. Its weighted squared
loss can decrease without bound. In a histogram leaf the quadratic is
`2Gv + (H + λ)v²`. When `H + λ < 0`, choose the sign of `v` opposite
to `G` and increase its magnitude. [Lean: `signed_leaf_ray`](../proofs/Baselines.lean)
proves the bound `≤ −t²` for integer curvature and step magnitude `t`.
Direct trees, forests without bootstrap, gradient boosting and histogram
boosting therefore require nonnegative effective weights and positive
finite mass. The [binding checks](../tests/test_tree_weights.py) cover
all twelve classifiers and regressors.

## When does a forest balance classes?

For `RandomForestClassifier` and `ExtraTreesClassifier`, try one constant
feature, labels `[0, 0, 1, 1]` and weights `[1, 1, 9, 9]`. Without
bootstrapping, the leaf assigns class 1 a probability of **18/20**.
`class_weight="balanced"` gives each class total weight 10, so the
probability becomes **1/2** and the tie goes to class 0.

With bootstrapping, `"balanced"` adjusts the draw probabilities first.
`"balanced_subsample"` instead draws from the original weights and
balances just the classes present in each draw. This preserves which
rows were out of bag. Without bootstrapping the two modes agree.

Even rounding can affect the number of draws. With one class-A row
followed by eleven class-B rows, global balancing gives weights 6 and
`6/11`. In the pinned reduction order the sum is `11.999999999999996`.
At `max_samples=1.0` that means **11** draws. Per-draw balancing uses the
original twelve unit weights, so it gets **12**. Set `max_samples=12`
to request exactly twelve in both cases.
See the [prediction comparison](../tests/test_forest.py) and
[draw replay check](../tests/forest.rs).

## Can a row with zero weight unlock a split?

Try the [fourth row notebook](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/fourth-row.html)
or lesson 103 in the [playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
At positions **0, 0, 1**, a sensor reads **0, 0, 9**. Fit one histogram
tree with learning rate 1, no penalty and at least two rows per leaf.
The candidate cut is 0.5. Add a fourth reading of −100 with weight zero.
Where does the tree send it?

| Fourth position | Rows left / right | Weight left / right | Predictions at 0 and 1 |
| --- | ---: | ---: | ---: |
| No fourth row | 2 / 1 | 2 / 1 | 3, 3 |
| 0.50 | 3 / 1 | 2 / 1 | 3, 3 |
| 0.55 | 2 / 2 | 2 / 1 | 0, 9 |

At equality the row goes left. Just past the cut, both sides meet the
minimum count. The right mean is `(9 × 1 − 100 × 0) / 1`. Its denominator
is one, even though the leaf has two rows. A leaf with *no* weight would
still fail the curvature check. [Reduce the learning rate](https://dmoliveira.github.io/scikit-learn-in-rust/#models/fourth-row)
to 0.5: each prediction now moves halfway from 3, to **1.5** and **6**.

### What determines the cut?

1. [Set aside validation rows](../src/holdout.rs)
   before fitting. Automatic stopping uses the original row count
   (more than 10,000); classification stratifies by observed labels.
2. [Learn the cuts](../src/ensemble/histogram/bins.rs) from training
   observations. Drop NaNs and zero mass when estimating a column’s
   distribution. If the distinct values fit, take midpoints. Otherwise
   use the averaged inverse CDF: for eight equally weighted values
   `0…7` and three bins, ranks `8/3` and `16/3` select **2** and **5**.
   Average neighbors only at an exact boundary. At 4.75 the middle bin
   still applies.
3. Above 200,000 training rows, sample **200,000 with replacement**
   once for the whole table. Use weights as draw probabilities, then
   count the draws without weighting again. Supplying all ones changes
   the seeded sampling algorithm compared with omitting weights.
4. [Grow the tree](../src/ensemble/histogram/tree.rs) on all training
   rows. A NaN gets a learned direction. If none arrived at that split,
   new NaNs follow the larger child, right on a tie. Infinities are
   observed values. Numeric cuts are capped at `1e300`; undefined
   interpolations give no usable cut. A `+∞` split isolates missing rows.

### Why do two labels contribute the same curvature?

Consider two binary training rows at the same position with opposite
labels. At probability `p` the gradients are `p` and `p − 1`, but both
rows contribute `p(1 − p)` before weighting. If the model is very sure
of the wrong label for one row, that row’s gradient can round to `1`
or `−1`. Computing curvature from its magnitude then gives zero.

In the [three-row test](../tests/boosting.rs) the rare class starts
with a 1% prior. The first tree pushes its score at the mixed pair to
about 44.9. Each row still has curvature about `3.16e-20`. Losing one
row doubles the next classic boosting step. With weight `2e16` per
row the pair clears the histogram cutoff of `0.001`, but one alone
falls short. Both estimators now [recover the smaller probability](../src/logit.rs)
from the scores at the start of the stage when the gradient magnitude
exceeds `1 − 1/1024`. In [exact arithmetic](../proofs/LogitTail.lean),
only the true class and the winner can need this extra pass.

### Can a small improvement disappear?

Fit a histogram regressor at positions `[0, 1, 2]` with matching
targets, weights `[1, 1e18, 1e18]`, learning rate 1 and one row allowed
per leaf. After the cut at 1.5 the left node has a score of about
`2.5e17`. Isolating the first row improves it by about **1** without
a penalty. Subtracting two rounded scores of that size loses the gain.

The [split search](../src/ensemble/histogram/tree.rs) instead uses the
squared difference between the two proposed Newton steps. For child
weights `a` and `b` and no penalty, the multiplier is `ab/(a+b)`.
With L2, each child pays the penalty but the parent pays only once.
The [regression test](../tests/histogram_boosting.rs) checks gains near
1 and 0.25 at penalties 0 and 0.5, then rejection at penalty 1.

The starting prediction matters with a penalty. Change the targets to
`[0.75, 1, 2]`, the weights to `[1, m, m]` and the penalty to `1/8`.
For every positive `m`, [Lean proves](../proofs/NewtonGain.lean) that
splitting the first pair helps at the exact weighted mean but hurts at
1.5. For large enough `m` those starting values can round to the same
number. When checking the split, use the baseline the tree actually saw.

### Does stratification put every class on both sides?

No. With **2 rare and 10 common** rows, set aside two for validation.
The training shares are `10 × 2/12` and `10 × 10/12`. Their floors
give one rare and eight common rows. The larger remainder belongs to
the rare class, so its second row also goes into training. Both validation
rows are common. Reverse the sizes and the two training rows are common.

The [splitter](../src/holdout.rs) requires two rows per observed class
and space for at least the number of classes on each side. These checks
allow both examples. It shuffles classes with equal computed remainders,
then splits one shuffled list per class into adjacent training and
validation slices. It shuffles each combined list once more.

Even when the second quota pass takes **all** remaining rows, it can
affect the seeded order. For residual counts `[15, 15, 14]`,
`15 / 44 × 44` rounds to `14.999999999999998`. Both short counts
get an extra row, but shuffling that tie consumes a draw before the
row permutations. [Split tests](../src/holdout/tests.rs) check the
selected IDs and the next draw.

For a fixed split and number of stages, changing validation rows alone
cannot change a fit computed from the training rows. It can change the
loss used to stop. [Rust tests](../tests/histogram_boosting.rs) compare
the baseline, cuts, training losses and every tree node against fits on
the training rows alone, then change held-out readings and weights or
regression targets one row at a time. [Lean](../proofs/Holdout.lean)
checks both quota passes under explicit rounding bounds and proves the
two lists cover each row once.

### Which stage ends the fit?

Suppose the losses are **0.5, 0, 0, 0** and `n_iter_no_change=2`,
`tol=0`. The first number is the baseline, before any trees. At stage
two, at least one of the last two losses beats 0.5. At stage three,
neither beats the new reference of 0. The model keeps **three** stages,
including the one that ended the fit. With `max_iter=3`, monitoring was
active but Rust's `stopped_early` is false: no iteration was saved.

The [training loop](../src/ensemble/histogram.rs) uses validation loss
when available, otherwise training loss. Improvement means **strictly
below** the computed `reference_loss - tol`. Any stage in the window can
beat that cutoff. With fixed losses, more patience cannot shorten the run
and a larger tolerance cannot extend it. [Lean](../proofs/Stopping.lean)
proves these rules given the loss and cutoff order. It also relates the
last staged prediction to the packed prediction, including a stop partway
through a block of trees.

The rounding matters. For targets `[0, 0, 2, 2]` on four ordered rows, with
learning rate 0.5 and one row allowed per leaf, the first training loss
after the baseline of 0.5 was 0.125 here and 0.1250000000000001 in
scikit-learn 1.10.0. With patience one and `tol=0.37499999999999994`,
only the former beats the cutoff. Across 105 comparisons at five such
boundaries and their adjacent floats, the separate fits stopped at
different stages 11 times. Replaying the same scores through both rules
gave **zero** disagreements. [Rust fixtures](../tests/histogram_boosting.rs)
check both neighbors of each tie and the exact retained prefix.

In [Python](../python/sklearn_rust/_histogram.py), `validation_fraction=8`
requests eight rows. With eight inputs that leaves no training rows, so
the split fails if enabled. With `early_stopping=False` or `"auto"` on
these eight rows, no split runs and all rows train the model. A floating
fraction must still be strictly between zero and one. A positive patience
larger than the stage budget never fills, even if the Python integer is
too large to store in a native index.

### Can 64 queries share a split?

Consider training rows `[0, 0]`, `[0, NaN]`, `[1, 1]` and `[1, 2]`
with targets `0, 3, 10, 10`. The second column has cuts `0.5` and `1.5`.
After splitting on the first column, the left child sees just `0` and
`NaN` in the second. A cut at `0.5` would separate them in training.
But what should happen to a new row `[0, 1]`?

Since **no larger observed bin** reached that child, the
[builder](../src/ensemble/histogram/tree.rs) stores a `+∞` cut there.
It separates observed from missing, even for values that previously
appeared only in the sibling. With learning rate 1, no penalty and
one row allowed per leaf, `[0, 1]` and `[0, +∞]` predict **0**;
`[0, NaN]` predicts **3**. For these three queries the low three bits
of the split mask are `011`, with the first query in the low bit.

For packed input with at least 256 rows, at least eight trees and no
tree larger than 63 nodes, the [batch loop](../src/ensemble/histogram/batch.rs)
shares comparisons across up to 64 trees and 64 rows at a time. It can
reuse a result only when the feature, threshold bits **and missing
direction** agree. A three-row tail starts with just `111` active.
In the example the two children receive `011` and `100`; each row gets
one leaf update. A 65th tree in a five-class model still updates class
index 4, even though it starts a new block.

[Lean](../proofs/Histogram.lean) checks that ordered cuts give the same
bin and raw decisions. Starting at a root, any sequence of leaf splits
with appended child pairs gives matching scalar and packed leaf IDs.
The [bit-loop proof](../proofs/BitMasks.lean) checks that each set bit
is visited once. These arguments assume the fitted cuts and leaf choices.
[Rust checks](../tests/histogram_boosting.rs) instead count how many cuts
lie below each reading and reconstruct the leaf counts and weighted means.
They check all final block lengths against 65-tree regression and
five-class fits, comparing every output bit.

### What can I predict in Python?

Both builds use the [Rust histogram estimators](../src/ensemble/histogram.rs)
for dense numeric features, log loss and half squared error. Sample weights
must be finite and nonnegative, with positive mass in each used partition.
The classifier keeps sorted labels seen only at zero weight. Three labels
still give three trees per stage and three probability columns. A single
observed label gives one margin and, as in scikit-learn 1.10.0, **two**
probability columns. Every predicted label is the observed one.

`HistGradientBoostingClassifier` uses the **original labels** as
`class_weight` keys. For `[1, 2, 1, 2]`, `{1: 3.}` gives row weights
`[3, 1, 3, 1]`. In a single leaf, class 1 gets `6/8` of the probability.
`"balanced"` uses label counts. Either kind of factor multiplies any
supplied sample weights.

**Compatibility change:** scikit-learn 1.10.0 and earlier versions of this
wrapper interpret keys as sorted class positions, which can silently give
the extra weight to class 2 in this example. Replace positional keys with
labels: for `["large", "small"]`, write `{"small": 3.}` instead of
`{1: 3.}`. The [comparison](../tests/test_histogram.py) passes explicit
row weights to the reference to check probabilities and predicted labels.

`staged_predict` yields one independent result per iteration. Classifiers
also expose `staged_predict_proba` and `staged_decision_function`. Iterators
share fitted trees and own their query and running scores. In Python,
`train_score_` and `validation_score_` are negative losses including the
baseline when monitored, empty otherwise. Set `validation_fraction=None`
to monitor training alone. Rust retains positive loss histories.

The [binding tests](../tests/test_histogram.py) cover refits, score
histories, scalar and per-row weights, and iterator snapshots. The
[reference checks](reliability/runs/histogram-2026-12-16.txt) compare cuts
and predictions. [Lean](../proofs/Baselines.lean) checks the integer
weighted-sum and rank arguments. Categorical splits, custom scorers,
external validation arrays, constraints and warm starts are outside this
interface.

### Which four columns can the stump see?

Take seven columns and set `max_features=0.5`. Half of seven is 3.5, so
the splitter rounds **up to four**. With integer seed 42 it draws columns
**2, 4, 5 and 6** (counting from zero). How can we check that using only
predictions?

1. Train on four rows with targets `[-1, -1, 1, 1]`. Copy the target
   into just one column and set every other column to zero.
2. Fit one histogram regression stump with learning rate 1, two leaves,
   `min_samples_leaf=1` and early stopping off.
3. Ask for a prediction at 0.5 in the informative column and zero in
   the others. A split at zero predicts **1**. With no signal in the
   sample the stump returns the overall mean, **0**.

Move the signal and start a fresh fit with the same seed each time:

| Signal column | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier Rust fit | 1 | 1 | 0 | 1 | 0 | 0 | 0 |
| Corrected Rust and scikit-learn 1.10.0 | 0 | 0 | 1 | 0 | 1 | 1 | 1 |

The [comparison](../benchmarks/tests/histogram_reference/features.rs) covers
five seeds and 180 queries. Disagreements fell from 69 to zero. All 35
full-width controls agreed in both builds. Run it with
`cargo xtask reference histogram_reference`.

**Why does the second stump matter?** The first `RandomState` draw
(`1608637542`) seeds the holdout and binning streams separately. The
second (`3421126067`) seeds a [PCG64 generator](../src/ensemble/histogram/features/pcg.rs)
shared across nodes, trees and classes. The [sampler](../src/ensemble/histogram/features.rs)
follows NumPy 2.3.5's choice without replacement. With all seven columns
identical, the lowest sampled index wins a tie: 2 in the first stump,
3 in the second. Skipping the shuffle because the splitter sorts the
result would change the next draw. A [Lean proof](../proofs/Baselines.lean)
shows why a repeated draw in Floyd's algorithm still adds a fresh column.

### Which draw belongs to the next fit?

`random_state=42` starts the same sequence on each fit. Pass one
`np.random.RandomState(42)` to two estimators instead. Both use the
same stream, so the second fit starts where the first left off.
`random_state=None` shares NumPy's global stream in the same way.

| After one fit starting at 42 | First stump candidates | Next unsigned 32-bit draw |
|---|---|---:|
| Earlier shared-stream fit | 0, 1, 2, 5 | 3,421,126,067 |
| Corrected fit and scikit-learn | 2, 4, 5, 6 | 4,083,286,876 |

The earlier fit used one draw to start another generator. The corrected
fit takes the split and feature seeds **directly** from the stream, even
when every feature is eligible and early stopping is off. Try
`max_features=1.0`: the predictions can agree while the next draw
reveals the difference. The [binding checks](../tests/test_histogram.py)
compare successive fits, validation scores and the next four draws.
A missing target, a nonfinite weight or an invalid feature fraction
is rejected before advancing the stream.

In Rust, `HistBoostingSeeds::from_seed(42)` gives the first pair.
Pass `HistBoostingSeeds { split, features }` to `fit_with_seeds` to
[replay an external pair](../tests/histogram_boosting.rs) with optional
weights. This overrides the configured integer seed for that fit.
Nearly tied gains can still split differently: the reference stores
gradients in single precision.

## Two million rows

How much does a shared validation step cost? In the [first comparison](profiles/weights-shared.json)
it slowed summaries and deviance in all 24 pairs. [Packed checks](profiles/weights-blocks.json)
helped but left a second problem: walking one-column matrices as a series
of row views. [Flattening the loop](profiles/weights-single.json) helped
the one-contributor case, but mixed summaries still lost all six pairs.

The [final comparison](profiles/weights-packed.json) keeps a local
accumulator for packed single targets. Strided or multi-target input still
uses logical row order. The deviance loop checks every prediction first,
then loads a pair for the loss only when its normalized weight contributes.
Power zero uses half the squared residual without calling the other powers.

| Operation | Weights | Original → final, ms | Faster pairs |
| --- | --- | ---: | ---: |
| Regression summary | 0, 1, 2, 3, 4 repeating | 8.605 → 5.100 | 6/6 |
| Regression summary | last row only | 4.485 → 2.223 | 6/6 |
| Power-zero deviance | repeating | 8.090 → 2.760 | 6/6 |
| Power-zero deviance | last row only | 3.311 → 2.409 | 6/6 |
| One SGD pass | repeating | 27.869 → 27.231 | 4/6 |
| One SGD pass | last row only | 20.676 → 20.039 | 6/6 |

Each row is a median of six fresh-worker medians per build, seven timed
calls each. The original is `7dcde81`, the final build `087b45c`. Both
case order and build order reverse every round. The driver matches
result digests for mass and MSE, deviance, or coefficients and intercept.
It also checks both loss computations against an independent sum of
integer squares. Mixed-weight SGD was slower in two pairs, so treat
that small difference cautiously. Peak RSS stayed
within 0.1 MiB of 48 MiB for both builds. The extra RSS above the input
baseline rose by 0.031 MiB for summaries and 0.016 MiB for SGD.

**All zeros** require a different control. The original accepted the
invalid fits. Starting at `87572a8`, both builds reject them. In the
[first memory check](profiles/weights-zero-blocks.json), moving a target
copy after validation saved about 15 MiB. [Final measurements](profiles/weights-zero-packed.json):

| Operation | Shared check → final, ms | Peak RSS, MiB | Faster pairs |
| --- | ---: | ---: | ---: |
| Reject KernelRidge vector | 1.338 → 1.202 | 63.16 → 47.86 | 6/6 |
| Reject DBSCAN vector | 0.738 → 0.505 | 47.88 → 47.88 | 6/6 |
| Count an unscorable summary | 4.778 → 2.289 | 47.89 → 47.84 | 6/6 |

These are rejection costs, not times to fit a two-million-row kernel.
The driver checks a one-row rejection before trying a large invalid fit.
All runs used an Apple M5 Pro, macOS 26.4.1 arm64, Rust 1.100.1 release,
one worker thread and a separate memory pass. Inputs are deterministic
and generated outside the measured operations.

### Does the common-sign check affect SGD?

SGD still uses each weight directly. That makes one SGD pass a useful
control for the [GLM change](#when-does-a-perfect-fit-maximize-the-loss):
the two paths share validation but **only the GLM divides by total weight**.
Compare each build with `7db1648f` on two million rows, one feature, one
thread and seven calls per fresh process. “Repeating” means `0, 1, 2, 3, 4`
in order. The other case gives only the last row a nonzero weight.

| M5 Pro · SGD pass | Order seed | Last only · ratio (wins) | Repeating · ratio (wins) |
|---|---:|---:|---:|
| [Common sign · `eae1362f`](profiles/weights-common-sign.json) | 154 | 0.9636 (1/10) | 0.9684 (3/10) |
| [Same worker](profiles/weights-common-sign-420.json) | 420 | 0.9642 (1/12) | 0.9829 (4/12) |
| [Block checks · `b8514556`](profiles/weights-common-packed.json) | 154 | 0.9967 (4/10) | 0.8470 (0/10) |
| [Simpler update · `cb7abfa8`](profiles/weights-common-simple.json) | 154 | 0.9880 (4/10) | 1.0326 (7/10) |
| [Same worker](profiles/weights-common-simple-420.json) | 420 | 1.0065 (7/12) | 0.9963 (6/12) |

Each ratio is the median of **baseline / candidate within each round**.
Above one favors the candidate. The first two last-only intervals were
`[0.9573, 0.9707]` and `[0.9569, 0.9820]`. Checking features and targets
in blocks helped that case but lost all ten repeating pairs. Moving
the L2 decision outside the coordinate loop gave no clear winner.
External browser and build activity increased during these local trials;
compare paired results, not elapsed times across files.

### When does an ordered SGD pass help?

For packed dense rows, squared loss and a constant step, the
[ordered pass](../src/linear_model/stochastic/optimizer/squared.rs)
reads each row directly for the prediction and the update. It computes
the L2 decay once per pass and applies it at **every** row. Even a zero
weight advances the clock and contributes to the stopping monitor.
Shuffling, averaging, L1 truncation and sparse inputs use the general
solver. The [layout test](../tests/stochastic.rs) checks that switching
to a clock-dependent rate gives the same continuation, even after a
failed update on a masked row.

The [two-host run](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49936685182)
compared `7db1648f` with `56a374ca` using the same two-million-row
fixture as above. All **88 SGD pairs** favored the new pass. The table
shows median milliseconds per call and the median within-pair ratio.
Brackets cover the middle 95% of all 3,125 or 46,656 resamples of
consecutive round pairs, each with reversed worker order.

| Host · order seed | Weights | Before → after (ms) | Paired ratio [95%] |
|---|---|---:|---:|
| [Linux x86-64 · 154](profiles/weights-squared-ubuntu-154.json) | Last only | 27.3384 → 17.9624 | 1.5212 [1.5202, 1.5262] |
| | Repeating | 43.2287 → 28.4129 | 1.5210 [1.5201, 1.5227] |
| [Linux x86-64 · 420](profiles/weights-squared-ubuntu-420.json) | Last only | 27.3511 → 17.9462 | 1.5244 [1.5229, 1.5254] |
| | Repeating | 43.2075 → 28.3984 | 1.5216 [1.5212, 1.5220] |
| [macOS arm64 · 154](profiles/weights-squared-macos-154.json) | Last only | 45.0561 → 28.7468 | 1.6166 [1.4868, 1.6564] |
| | Repeating | 91.5185 → 49.7249 | 1.7738 [1.7384, 1.8616] |
| [macOS arm64 · 420](profiles/weights-squared-macos-420.json) | Last only | 43.1711 → 27.3990 | 1.5768 [1.4327, 1.6289] |
| | Repeating | 80.5222 → 44.8830 | 1.7933 [1.6613, 1.9268] |

**Memory cost.** For repeating weights with seed 420, the separate
memory pass gave these medians in MiB. Compute growth from each
worker's own starting RSS before taking the median.

| Host | Starting RSS | Peak RSS | Growth |
|---|---:|---:|---:|
| Linux | 48.8789 → 48.8438 | 49.0957 → 49.1055 | 0.1992 → 0.2617 |
| macOS | 48.8125 → 48.9219 | 48.9297 → 49.0391 | 0.1094 → 0.1250 |

**Controls.** The six result hashes, including both SGD slope/intercept
pairs, agreed across all four files. The timing gain did not carry over
to every operation. On Linux, repeating-weight power-zero deviance won
only 3/10 and 5/12 pairs: `0.9836 [0.9625, 1.0010]` and
`0.9965 [0.9918, 0.9989]`. On macOS it won 9/10 and 6/12. These are
measurements of one-feature passes on shared runners, not estimates for
other losses, feature widths or complete training runs.

<details>
<summary>Revisions, worker fingerprints and original artifacts</summary>

The [workflow](../.github/workflows/weighted-passes.yml) checked the
shared fixture and measurement sources, then built independent release
workers with rustc 1.100.1. The two seeds reuse the same workers per
host. Each file records the full worker hashes. The four files cover
528 fresh processes and 3,696 timed calls across all three operations.

| Runner | Worker SHA-256 prefixes | Artifact ID and ZIP SHA-256 |
|---|---|---|
| Ubuntu 26.04 | `b9c949c64246` → `0d93d0380393` | 17063771087 · `6034db8d1c3fbd393ffd3c27a498958bd93e905af6dd5fa965c7a979e64ce7ea` |
| macOS 15 | `6bd44116c18c` → `7f1f63b3d16b` | 17064485727 · `bd4f4f61896a51749ede732d80cd94d3afc4a0b26ed968bebe69e92eb56f07af` |

</details>

### Can a masked row still overflow?

Take two finite values, `−f64::MAX` and `f64::MAX`. Their difference
overflows. Multiplying the resulting loss by zero would give `NaN`.
The [power-zero path](../src/metrics/deviance.rs) checks every target
and prediction first, then skips a zero weight **before** division. It
also skips a nonzero weight if division by the total rounds it to zero.
For example, the smallest positive `f64` divided by 16 disappears.
The [boundary cases](../tests/glm.rs) check both kinds of zero, common
negative weights, and an infinite prediction on an excluded row.

For packed vectors the loop reads slices in logical order. It keeps
`w / sum(w)` and `0.5 × residual × residual` in the original order and
adds terms one by one. This matters: multiplying by a rounded reciprocal
or summing partial blocks can change the last bit. Strided vectors use
the general solver. Loss and D² matched bit for bit across the tested
layouts; the [independent comparison](../benchmarks/tests/sample_weight_reference.rs)
also checks both signs against scikit-learn.

The [follow-up to the slower control](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49946396674)
compared `1a1d2f1d` with `20111911` on the same two-million-row fixture.
The packed loop won **81 of 88** deviance pairs. For repeating weights
on Linux, it won **21 of 22**. Ratios use the median of baseline / current
within each round, with the same reversed-pair resampling as above.

| Host · order seed | Weights | Before → after (ms) | Faster | Paired ratio [95%] |
|---|---|---:|---:|---:|
| [Linux x86-64 · 154](profiles/weights-deviance-ubuntu-154.json) | Last only | 8.6622 → 7.1041 | 10/10 | 1.2159 [1.2137, 1.2192] |
| | Repeating | 8.8472 → 8.2524 | 10/10 | 1.0737 [1.0719, 1.0758] |
| [Linux x86-64 · 420](profiles/weights-deviance-ubuntu-420.json) | Last only | 8.6044 → 7.1154 | 12/12 | 1.2113 [1.2087, 1.2134] |
| | Repeating | 8.8454 → 8.2825 | 11/12 | 1.0634 [1.0612, 1.0727] |
| [macOS arm64 · 154](profiles/weights-deviance-macos-154.json) | Last only | 3.9208 → 3.1726 | 10/10 | 1.2279 [1.2241, 1.2342] |
| | Repeating | 4.7758 → 4.3754 | 8/10 | 1.0601 [1.0398, 1.1227] |
| [macOS arm64 · 420](profiles/weights-deviance-macos-420.json) | Last only | 3.9850 → 3.3078 | 11/12 | 1.2327 [1.1926, 1.2542] |
| | Repeating | 4.9386 → 4.6492 | 9/12 | 1.0515 [1.0245, 1.0664] |

**Repeating weights · separate memory pass, MiB.** Linux peak RSS changes
direction between seeds. Growth uses each worker's own starting RSS.

| Host · seed | Starting RSS | Peak RSS | Growth |
|---|---:|---:|---:|
| Linux · 154 | 48.8848 → 48.9199 | 49.0820 → 49.1113 | 0.1914 → 0.1914 |
| Linux · 420 | 48.9551 → 48.9023 | 49.1465 → 49.0762 | 0.1914 → 0.1914 |
| macOS · 154 | 48.9688 → 48.9375 | 49.0469 → 49.0156 | 0.0781 → 0.0938 |
| macOS · 420 | 48.9062 → 48.9062 | 49.0156 → 49.0000 | 0.1094 → 0.0938 |

**Controls.** Six output digests matched across 528 workers and 3,696
timed calls. The unchanged [repeating-weight SGD control](https://github.com/dmoliveira/scikit-learn-in-rust/issues/439)
lost all 22 Linux pairs: `0.9919 [0.9906, 0.9922]` and
`0.9903 [0.9899, 0.9904]`. Last-only SGD won all 22 on the same host.
On macOS the last-only summary lost seven of ten pairs at seed 154,
then won seven of twelve at 420. These shifts do not identify a cause.

<details>
<summary>Release workers · rustc 1.100.1, one thread per process</summary>

The [workflow](../.github/workflows/weighted-passes.yml) verified the
fixture and measurement sources before building. Each archive contains
both seeds, the source revisions and the compiler description. Full
executable digests appear in each linked report.

| Runner | Worker SHA-256 prefixes | Artifact ID and ZIP SHA-256 |
|---|---|---|
| Ubuntu | `57e0c53bce8b` → `935dcc2f2f96` | 17067523875 · `c6bebd67394f03b4c1ea2c795b9ea1ffff77aae2dd1764f83c1ff330e147d741` |
| macOS 15 | `c27f0096311d` → `658b2d8d4e41` | 17065934749 · `588af9e5e0959002c892b4e2333cfbf30fb2f3c5ced7a97bee853440baf70eb3` |

</details>

### Reproduce a comparison

Freeze the first build at a fresh path, then run the second command
from the changed checkout with that same path available. Use separate
Cargo target and build directories for the two revisions.

```sh
cargo run --release --locked -p sklearn-bench --example sample_weight -- \
  --save-worker target/weights-before
cargo run --release --locked -p sklearn-bench --example sample_weight -- \
  --baseline target/weights-before --threads 1 --rows 2000000 \
  --rounds 6 --repeats 7 --output target/weights-after.json
```

For the zero batch, start with a build that rejects zero vectors, use a
fresh output path and append `--zero` to the comparison command.
For the common-sign study use `--rounds 10 --order-seed 154` or
`--rounds 12 --order-seed 420`. Inspect a saved file without refitting:

```sh
cargo xtask profile-summary docs/profiles/weights-squared-ubuntu-420.json
```

### Does launch order change the result?

**The original 22 consecutive losses did not repeat.** With the same
Linux executables and repeating weights, the candidate won 17 of 44
SGD pairs in two new runner allocations. All four descriptive ranges
included one. Even two copies of the same program sometimes gave a
range entirely on one side of one.

Suppose the first process always takes **2 ms** and the second **1 ms**.
Run A before B, then B before A. Each wins once. The two A/B time ratios
are 2 and ½, with median **1.25**. First / second stays at **2** in both
rounds. A balanced schedule alone cannot rule out a launch effect.

`cargo xtask profile-summary` reports both ratios when a seeded schedule
reverses the two slots in every block. For the original Linux repeating
SGD measurements above, first / second was 1.0006 and 0.9988.

#### Repeating-weight SGD · two million rows, one thread

The [two repeats](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49957581492)
rebuilt [A](https://github.com/dmoliveira/scikit-learn-in-rust/commit/1a1d2f1df06ce9b6293fa49b09d348f3ea1b31cf)
and [B](https://github.com/dmoliveira/scikit-learn-in-rust/commit/20111911e33a9ce3ed655ef27001983d796c54d3)
from scratch on each runner. **Both runners reproduced both original
worker hashes.** They repeated the A/B comparison, then ran each
executable alone in both schedule slots. Links go to the raw reports.

| Runner · seed | Median ms A → B | B faster | A/B [block range] | First / second in A/B | A/A | B/B |
|---|---:|---:|---:|---:|---:|---:|
| [1 · 154](profiles/weights-control-1-ab-154.json) | 34.2696 → 34.4628 | 5/10 | 1.0003 [0.9870, 1.0181] | 1.0132 | [0.9986](profiles/weights-control-1-aa-154.json) | [0.9891](profiles/weights-control-1-bb-154.json) |
| [1 · 420](profiles/weights-control-1-ab-420.json) | 34.6456 → 34.8629 | 4/12 | 0.9935 [0.9796, 1.0182] | 1.0096 | [1.0086](profiles/weights-control-1-aa-420.json) | [0.9999](profiles/weights-control-1-bb-420.json) |
| [2 · 154](profiles/weights-control-2-ab-154.json) | 33.6626 → 33.5074 | 4/10 | 0.9985 [0.9973, 1.0063] | 0.9998 | [0.9960](profiles/weights-control-2-aa-154.json) | [1.0052](profiles/weights-control-2-bb-154.json) |
| [2 · 420](profiles/weights-control-2-ab-420.json) | 33.5669 → 33.7747 | 4/12 | 0.9972 [0.9928, 1.0054] | 0.9968 | [1.0034](profiles/weights-control-2-aa-420.json) | [0.9986](profiles/weights-control-2-bb-420.json) |

Divide the two worker times **within a round**, then take the median.
For runner 2 at seed 154, B has a lower median time yet loses six
pairs. Its A/A control gives `0.9960 [0.9929, 0.9985]` even though
the executable never changes. Each worker time is the median of seven
calls. The ranges use all 3,125 or 46,656 resamples of consecutive
reversed-order blocks. They describe variation within a schedule.
Neither a stable first-worker penalty nor a repeatable SGD slowdown
explains all the observations. Keep the ordered SGD path.

**Other cases · B faster out of 44 A/B pairs per column.** Last-only
SGD switched from 22/22 wins to 13/44. The packed deviance path still
won 81/88, with a smaller advantage on repeating weights. Its first
repeating-weight range included one: `1.0313 [0.9973, 1.0582]`.

| Runner · seed | Summary last | Summary repeating | SGD last | Deviance last | Deviance repeating |
|---|---:|---:|---:|---:|---:|
| 1 · 154 | 6/10 | 5/10 | 2/10 | 10/10 | 7/10 |
| 1 · 420 | 5/12 | 5/12 | 6/12 | 11/12 | 10/12 |
| 2 · 154 | 4/10 | 6/10 | 1/10 | 10/10 | 9/10 |
| 2 · 420 | 6/12 | 6/12 | 4/12 | 12/12 | 12/12 |

**Repeating-weight SGD · separate memory pass, MiB.** These are
medians of starts, peaks and each process's growth, respectively.

| Runner · seed | Starting RSS A → B | Peak RSS A → B | Growth A → B |
|---|---:|---:|---:|
| 1 · 154 | 48.895 → 48.902 | 49.131 → 48.996 | 0.258 → 0.104 |
| 1 · 420 | 48.871 → 48.902 | 49.133 → 49.014 | 0.262 → 0.074 |
| 2 · 154 | 48.844 → 48.881 | 49.105 → 49.002 | 0.262 → 0.135 |
| 2 · 420 | 48.887 → 48.908 | 49.119 → 49.012 | 0.258 → 0.104 |

<details>
<summary>What changed inside the executables?</summary>

The [workflow](../.github/workflows/weight-controls.yml) checked the
optimizer, weight validation, fixture and timing sources before building
with rustc 1.100.1 for x86-64 Linux. Across the 12 reports, 1,584 fresh
workers and 11,088 timed calls, the same six result hashes matched the
original study. Each report records the full worker hashes.

In the archived ELF files, the 13,822-byte `Solver::train` instance
for `SGDRegressor` moved from `0x103510` to `0xda200`. That changes
its offset modulo 64 from 16 to 0. To compare the bodies, decode x86-64
instructions from the symbol start and zero only RIP-relative memory
displacements and relative calls or jumps outside the function.
The raw SHA-256 prefixes differ (`761829d8e0e9` vs `198b0b0a6437`);
after masking 131 fields both give `55b53519c45e`. This shows a
layout difference. Masking hides the referenced addresses and cannot
establish a timing cause.

| Runner | Artifact ID | ZIP SHA-256 |
|---|---:|---|
| 1 | 17072787193 | `9af4399a74771a95efb7cc89ce0f6cd3a053c29ce2a694347261c0f5ffd2e7b7` |
| 2 | 17073585702 | `58dbe6bddb7e838033025dcf902f68e25fe0c00f9f702d9abf81fb805f51a94b` |

</details>

#### Check a schedule or run it again

Check the archived trio without downloading executables. This also
checks that the source bytes, worker identities, shuffled case order
and numerical results match. Use `profile-summary` for the full timing,
launch order and memory tables.

```sh
cargo xtask weight-repeat --check docs/profiles/weights-control-2-ab-154.json \
  docs/profiles/weights-control-2-aa-154.json docs/profiles/weights-control-2-bb-154.json
```

To run new controls, keep the two frozen `sample_weight` executables
and a nonzero, one-thread, seeded report from the same comparison:

```sh
cargo xtask weight-repeat target/ab-154.json target/original target/aa-154.json
cargo xtask weight-repeat target/ab-154.json target/selected target/bb-154.json
cargo xtask weight-repeat --check target/ab-154.json target/aa-154.json target/bb-154.json
cargo xtask profile-summary target/ab-154.json target/aa-154.json target/bb-154.json
```

Each replay uses **one executable in both slots**, launching fresh
processes in the recorded order for all six cases. It checks the worker
hash before and after, verifies the model or metric digest against each
original result and saves the source report hash. A/A and B/B measure
variation in repeated runs. Only A/B compares different builds.
The [Linux repeat](../.github/workflows/weight-controls.yml) makes two
clean builds of each revision on separate runners. Compare pairs within
each runner and keep the host results separate.

## Predicting after a zero fit

With 65,536 training rows, 512 queries, four features and two targets,
the usual linear projection evaluates 33,554,432 pairs in small blocks.
When every dual coefficient is zero, the answer is already known. A
scan can replace all those blocks. Rust callers can edit the coefficients
after fitting, so the check runs on every prediction.

| Coefficients | Before → after, ms | Peak RSS, MiB | Faster pairs |
| --- | ---: | ---: | ---: |
| All zero | 85.015 → 0.0094 | 9.36 → 8.10 | 6/6 |
| Last row, second target only | 84.860 → 84.491 | 9.36 → 9.34 | 4/6 |
| Dense | 84.957 → 84.525 | 9.38 → 9.36 | 5/6 |

The saving applies to **all-zero** coefficients. The two edited controls
still take the ordinary path; their timing differences were below 1% and
extra RSS over the input baseline rose by 0.023 MiB. All 36 fresh workers
agreed on the 1,024 output values for their case, checked against the
reassociated product `query · (trainᵀ · dual)` with exact small integers.
The [measurements](profiles/kernel-projection-zero.json) compare `189c6a1`
and `30f5489` with the same host, alternating order, thread count, rounds
and repeats as above. Timing covers prediction only.

```sh
cargo run --release --locked -p sklearn-bench --example kernel_projection -- \
  --save-worker target/projection-control
cargo run --release --locked -p sklearn-bench --example kernel_projection -- \
  --baseline target/projection-control --rows 65536 --threads 1 \
  --rounds 6 --repeats 7 --output target/projection.json
```
