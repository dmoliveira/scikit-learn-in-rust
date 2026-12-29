# Why update two support vectors at a time?

For the kernel SVM, write `a` and `b` for two **signed** coefficients.
An unregularized bias requires their total to stay fixed. Moving to
`a + t, b - t` preserves that total. Clip the nonnegative step to the
smaller of the room above `a` and the mass available below `b`. In
[`Kernels.smo_feasible`][kernel-proofs], both box constraints
then hold after the update.

Twice the change in the minimized dual objective is
`(Kaa + Kbb - 2 Kab) t² - 2 gap t`, where `gap` is the difference
of the two negative gradient components. With positive curvature the
unconstrained minimum is `gap / curvature`. With zero curvature and a
positive gap, move to the bound. `Kernels.smo_change` proves the
expansion; [duplicate observations][kernel-tests] exercise
the zero-curvature case in Rust. Neither identity proves convergence.

```rust
use sklearn_rust::{array, svm::SVC};
let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
let y = array![2, 7, 7, 2];
let mut svc = SVC::new(10.);
svc.options.cache_bytes = 32; // one row of four f64 entries
let fit = svc.fit(&x, &y)?;
assert!(fit.models[0].status.converged);
assert_eq!(fit.predict(&x)?, y);
# Ok::<(), sklearn_rust::Error>(())
```

Try `max_iter = 1` and inspect `status.violation` instead of assuming
the returned fit is stationary. `SVC` and `NuSVC` use pairwise models;
`SVR`, `NuSVR` and `OneClassSVM` use related dual constraints. Kernel
rows are cached within `cache_bytes` (default 8 MiB); too small a budget
streams values. This excludes model storage and linear-sized solver state.
Precomputed kernels require the caller to supply the Gram matrix.
`LinearSVC` and `LinearSVR` instead optimize one coordinate at a time and
regularize the synthetic intercept feature. All seven accept dense and
CSR input. Kernel probability calibration and the full libsvm/liblinear
option sets are outside this implementation.

## Can a zero-weight row overflow?

Squaring `2**550` overflows a double. But if that row has weight zero,
its dual coefficient stays zero. The linear solver checks the input is
finite and skips the unused squared norm. Try the default Python build
with SciPy installed:

```python
from scipy.sparse import csr_matrix
from sklearn_rust import LinearSVR

x = csr_matrix([[1.], [2.**550]])
for loss in ("epsilon_insensitive", "squared_epsilon_insensitive"):
    model = LinearSVR(loss=loss, epsilon=.5, C=2., fit_intercept=False)
    model.fit(x, [2., -7.], sample_weight=[.25, 0.])
    print(model.coef_[0], model.predict([[2.]])[0])
# 0.5 1.0
# 0.75 1.5
```

The active row has penalty `2 × .25 = .5`. For a slope `w` below
`1.5`, the excess beyond the tube is `1.5 − w`. Add half that excess
to `w²/2` and the minimum is at `w = .5`. Add half its **square**
instead and the minimum moves to `.75`. Make the second weight
positive and the solver reports curvature overflow. Neither loss
accepts negative weights, all-zero weights, NaNs or infinities.

The [Python wrapper][linear-svr] uses the same Rust
dual solver with or without `full`. It shuffles active rows with
MT19937 seeded at zero. `n_iter_` counts completed sweeps; `violation_`
is the largest feasible first-order improvement per unit step, measured
at the end of a sweep. If it still exceeds `tol` at `max_iter`, the
model warns and returns that iterate with `converged_ = False`.
The previous dense FerroLearn wrapper used a different order and
stopping rule. Short fits can give different predictions. For a
scikit-learn comparison use `dual=True` there; this wrapper has no
`dual`, `random_state` or `verbose` switch.

Integer weights and repeated rows define the same objective but can
take different paths to it. On scikit-learn 1.10.0's two weight
equivalence checks (dense and sparse), the largest prediction gap
between those fits was `1.10e-4` here and `1.98e-4` upstream at the
default tolerance. Both fail the checks. At `tol=1e-10` the gaps fell
to `1.03e-10` and `1.11e-10`, respectively.

## How wide is a learned tube?

`SVR` takes a half-width `epsilon`. `NuSVR` learns it. Give the first
row zero weight and change just `nu`. Can both sides of the tube use
the same observation?

```python
from scipy.sparse import csr_matrix
from sklearn_rust import NuSVR

x = csr_matrix([[2.], [-1.], [0.], [1.]])
for nu in (.5, 1.):
    fit = NuSVR(kernel="linear", nu=nu)
    fit.fit(x, [4., -2., 0., 2.], sample_weight=[0., .25, .5, 1.])
    print(fit.support_.tolist(), fit.dual_coef_.toarray().tolist())
    print(fit.coef_[0, 0], fit.intercept_[0], fit.epsilon_)
# [1, 2, 3] [[-0.25, -0.1875, 0.4375]]
# 0.6875 0.65625 0.65625
# [1, 2, 3] [[-0.25, -0.5, 0.75]]
# 1.0 1.0 0.0
```

Each side has mass `C × nu × sum(weights) / 2`. A pair update moves
mass **within** one side. At `nu = ½` the positive side puts all `7/16`
at 1. The negative side can put only `¼` at −1, leaving `3/16` at 0.
The slope is `7/16 + ¼ = 11/16`. The two uncapped rows at 0 and 1
touch opposite edges: `bias − epsilon = 0` and
`bias + epsilon = 2 − 11/16`. The bias and half-width are both `21/32`.

At `nu = 1` each side holds `7/8`. The negative side now has `1/8`
left after filling −1 and 0. It goes to 1, cancelling part of the
positive coefficient there. The reported signed coefficients have
absolute sum `3/2`, less than the combined mass `7/4`. The edges meet.
[Switch between the two recorded fits](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.NuSVR&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=7ff3f97088800b993d77074a4f7da86ffc79e43934b37b0354663b6bf2f841bc&layout=CSR&nu=1).
Here the unused row comes last, so the reported support indices agree.
The reference half-width is [derived from the supports][shared-support].

Try the [pipeline search][nu-svr] with held-out points
−2 and 2 and targets −2 and 2. At `nu = ¾` the validation line is
`(58x + 35)/64`. The two errors give R² `15015/16384`. That candidate
wins, and refitting on all six rows gives `y = x` with zero half-width.
For a precomputed kernel keep a column for the unused row, even after
reload. In scikit-learn 1.10.0 dropping its index can change the winner
or [just the refit](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.NuSVR&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=5837068a953dde2f624f41e52d6d5ff764582196aaa7877736250dbebd56b35a&zero=fourth&nu=0.75),
as in the [fixed-width example](#can-a-regressor-have-no-support-vectors).

Both Python builds use Rust `NuSVR::fit_with_reference_updates` with
`0 < nu <= 1` and the same kernels, cache budget, iteration warnings
and input restrictions as `SVR` below. The [two working sets][nu-tests]
share kernel rows. Their initial masses cancel mathematically, but the
order of floating-point additions can decide a tied first step. The
solver checks the rounded starting gradients against the exact ones:
if the rounding error alone could reach `tol` in a pair difference, it
uses exact cancellation. This matters when a kernel entry near `1e20`
would erase a target of 3. A constant target or zero update budget
needs no initial kernel sum. For other inputs that sum can take
quadratic work even with a short update budget.

Integer weights and repeating rows still fail both scikit-learn 1.10.0
weight-equivalence checks here and upstream. The maximum prediction
gap is `3.05e-3` with the defaults, `7.73e-4` with `gamma=.5`, and
`8.57e-9` with that fixed scale and `tol=1e-8`.

## Can a regressor have no support vectors?

Fit `SVR(kernel="linear", max_iter=128)` to `x = [−1, 0, 1, 2]` and
`y = 2x`. The previous `full` Python solver predicted four zeros. With
the default `epsilon = 0.1`, both endpoints should touch opposite sides
of the tube. The fitted values at −1 and 2 must be −1.9 and 3.9, so the
slope is `5.8 / 3` and the intercept is `1 / 30`. The [new fit][kernel-svr]
gives those values in either build.

Now move **2** to the front, give it zero weight and cap the penalties
on **−1** and **0**. When does a horizontal line become optimal?

```python
import numpy as np
from scipy.sparse import csr_matrix
from sklearn_rust import SVR

x = np.array([[2.], [-1.], [0.], [1.]])
y = 2 * x[:, 0]
weights = [0., .25, .5, 1.]
for width in (.25, 2.):
    fit = SVR(kernel="linear", epsilon=width)
    fit.fit(csr_matrix(x), y, sample_weight=weights)
    print(fit.support_.tolist(), fit.dual_coef_.toarray().tolist())
    print(fit.predict([[-2.], [2.]]).tolist())
# [1, 2, 3] [[-0.25, -0.5, 0.75]]
# [-1.25, 2.75]
# [] [[]]
# [0.0, 0.0]
```

At **¼**, the signed coefficients sum to zero. The slope is
`−¼ × (−1) − ½ × 0 + ¾ × 1 = 1`. The last support is below its cap,
so the line at 1 must equal `2 − ¼`. This fixes the intercept at ¾.
At **2**, zero is within the tube for every positive-weight target.
Both the penalty and the squared slope are zero: **no supports**.

With a precomputed kernel, query columns still refer to the **original**
training rows. In scikit-learn 1.10.0 the first fit reads columns 0, 1,
2 after dropping the zero-weight row. This makes the slope
`−¼ × 2 − ½ × (−1) + ¾ × 0 = 0`. Both predictions are ¾ instead.
Putting the unused row last restores agreement. Compare the
[one-class boundary](#can-moving-an-unused-row-change-a-prediction).

For a [pipeline search][kernel-svr], hold out two new
rows **−2, 2** with targets **−2, 2**. At width ¼ each error is ¾.
The validation R² is `1 − 2 × (¾)² / 8 = 55/64`, the highest of the
scores `[0, 11/16, 55/64, 3/4]` at widths `[2, 1, ¼, 0]`. Passing
`reg__sample_weight` trains the step. The two held-out weights `1, 2`
only enter the six-row refit, which changes the intercept to ¼.

[Put the unused row fourth](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.SVR&revision=f5f2ec356c249b06512407ee8fde691e4dd54a2c&fixture=f4deab3c42d391368c4c252fc2ad553580a36bce37250c6005b0374ce7f301ac&zero=fourth&epsilon=0.25).
Both precomputed searches pick the same width, but they predict **2.25**
and **3.25** at 2 after refitting. Move the unused row last or switch
to CSR to see [which columns changed][svr-refit].

**Solver and limits.** Python uses `SVR::fit_with_reference_updates`
for linear, RBF, polynomial, sigmoid and dense precomputed kernels.
The signed variables have bounds `[0, C × weight]` and
`[−C × weight, 0]` per row. Each side has its own gradient, but they
share one `f32` training kernel row. Prediction uses `f64`.
`cache_size` defaults to 200 MiB; a smaller-than-row budget streams
values. Shrinking sets aside bound variables until a full check.
`n_iter_` counts pair updates. Reaching an explicit `max_iter`, even
zero, warns and sets `fit_status_ = 1`. The default `−1` uses a ceiling
of 100,000 updates. Inspect `violation_` for the remaining gradient gap.
For nonconvex kernels a small gap does not certify a global optimum.
The ordinary Rust `fit` still uses the `f64` solver.

Use finite targets and features, finite nonnegative weights with positive
mass, and a symmetric positive semidefinite training Gram matrix when
precomputing. Callable kernels, sparse precomputed matrices and `verbose`
are unsupported. Both implementations fail the two integer-weight
equivalence checks in scikit-learn 1.10.0. Repeating rows changes the
variance behind `gamma="scale"`: the maximum prediction gap is `2.66e-3`
at default tolerance. Fixing `gamma=.5` gives `6.59e-4`; tightening
`tol` to `1e-8` at that fixed scale gives `5.98e-9`.

## Which class wins a tie?

There are two `ash` rows and one `sky` row. Give the last `ash` row
zero weight. Which class gets the larger multiplier, and what label
does the classifier give a query at zero?

```python
from scipy.sparse import csr_matrix
from sklearn_rust import LinearSVC

x = csr_matrix([[-1.], [2.], [16.]])
model = LinearSVC(C=1/16, loss="hinge", class_weight="balanced",
                  fit_intercept=False)
model.fit(x, ["ash", "sky", "ash"], sample_weight=[1., 3., 0.])
print(model.decision_function([[-1.], [0.], [1.]]).tolist())
print(model.predict([[0.], [1.]]).tolist())
# [-0.375, 0.0, 0.375]
# ['ash', 'sky']
```

**`ash` gets the larger multiplier.** Python balances the class
weights using the total mass (4) divided by twice each class's mass
(1 and 3). The multipliers are 2 and 2/3. Both active rows now have
penalty 1/8. While both margins are below one, the derivative of the
objective is `w − (1 + 2)/8`, so the slope is `3/8`. Remove
`class_weight="balanced"` and the slope becomes `7/16`.
Rust's `ClassWeight::Balanced` uses row counts; pass
`ClassWeight::Values(vec![2., 2./3.])` to reproduce the Python fit.

**`ash` also wins the tie.** The second sorted label needs a strictly
positive margin. With more than two classes the first maximum wins.
Dense and sparse predictions start at the bias and add products in
column order. Regrouping those additions can [turn a positive margin
into a tie][linear-tests].

**What if the exact margin is zero but the fitted margins are not?**
In a [weighted one-hot search][fold-labels]
all 18 fold scores agreed. For an unseen hue, Rust returned `−3.81e-13`
and scikit-learn `+6.72e-13` at `tol=1e-9`. The signs select different
labels. [Change the tolerance or the query](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.LinearSVC&revision=4b44bc8a3fbda0bc877bbcf4bbf9dde73bd24a4a&fixture=2720b5fe613255b890583ce853858e4cd91a0f4a3bca37d3c6f4b90e9147c1ef&tol=1e-9&query=5)
to see which columns contribute.

The [Python L2 one-vs-rest solver][linear-svc] accepts
hinge and squared hinge in the default and `full` builds. Each class
needs positive mass. In multiclass fits, only the positive side gets
its class multiplier; both sides keep the sample weights. `n_iter_`
and `violation_` report the largest sweep count and largest final
violation across the fits. All must converge for `converged_` to be true.

For comparison use scikit-learn's `dual=True`. Here `dual` checks
compatible settings: even `dual=False` with L2 squared hinge runs the
dual solver. The shuffle and stopping rules match the Rust `LinearSVR`
above. Short fits can differ from both scikit-learn and the previous
FerroLearn solver. On the same two integer-weight checks, the largest
margin gaps were `1.13e-4` here and `5.25e-5` upstream. Both fail at
default tolerance; at `tol=1e-10` the gaps fell to `1.02e-10` and
`7.99e-11`.

L1 and Crammer–Singer training require `full`, dense input and no
sample weights. They expose `n_iter_` but set `violation_` and
`converged_` to `None`. All fitted variants can score sparse rows.

## What if every support vector reaches its limit?

With `class_weight="balanced"` the penalty for each class is `C` times
the number of rows divided by the product of class count and class
frequency. Use the whole training set for that calculation, even when
fitting a single pair. A dictionary instead uses the original labels.

In the [eight-row example][kernel-tests], six rows have label
10 and two have label 30. At `C=0.15` their limits are `0.1` and `0.3`.
The slope is `0.6` and every support vector reaches its limit. None
can fix the intercept by itself. The margin inequalities give the
interval `[−1.6, −1.4]`, so the solver takes its midpoint, `−1.5`.
Taking the average residual over all support vectors gives `−2`,
outside that interval. At `C=0.01`, one coefficient instead stops
one rounding unit short of its bound. That free support vector fixes
the intercept at `0.2`. Rounding it to the bound changes the answer.

For Python `SVC`, the cap is `(C × class_weight) × sample_weight`.
With two coincident opponents, `C=.1`, class multipliers `[.3, 1.5]`
and row weights `[1.5, .3]`, both caps are `.045` on paper. In binary64
the first is one rounding unit smaller. The second support is free and
sets the intercept to **+1**. Multiplying by the row weight first would
give **−1**. The [native check][kernel-tests] tests the order.
Balanced `SVC` counts even zero-weight rows in the class frequencies;
Python `LinearSVC` balances row **mass** instead. Each class must retain
a positive penalty and every row weight must be finite and nonnegative.

## Which column casts the deciding vote?

The first row has zero weight. Train on four rows, score two more,
then refit the winner on all six. What changes if you move the unused
row from first to fourth, or past both validation rows?

```python
import numpy as np
from sklearn_rust import GridSearchCV, Pipeline, SVC

x = np.array([[2.], [-1.], [0.], [1.], [-2.], [2.]])
y = np.array([9, 3, 3, 9, 3, 9])
w = np.array([0., .25, .5, 1., 1/16, 2.])
q = np.array([[-.75], [-.5]])
for zero in (0, 3, 5):
    order = np.insert([1, 2, 3, 4, 5], zero, 0)
    rows = x[order]
    split = np.flatnonzero(order < 4), np.flatnonzero(order >= 4)
    pipe = Pipeline([("svc", SVC(kernel="precomputed"))])
    grid = GridSearchCV(pipe, {"svc__C": [.25, .5, 1., 2.]}, cv=[split])
    grid.fit(rows @ rows.T, y[order], svc__sample_weight=w[order])
    print(grid.cv_results_["mean_test_score"], grid.best_params_, grid.predict(q @ rows.T))
# All three: [0.5 1.  1.  1. ] {'svc__C': 0.5} [3 9]
```

At `C=.5` the four-row fit has signed coefficients `−1/8, −1/4, 3/8`
on **−1, 0, 1**. The line `(x + 1)/2` classifies both held-out rows
correctly. It wins the first tie. On refit, **−2** joins at its cap
`1/32`. The coefficient on **1** rises to `13/32` to keep the signed
sum zero. That free support requires a margin of one, giving the line
`(19x + 13)/32`. The two queries land on opposite sides: **−5/128**
and **7/64**.

Try the same imports from `sklearn.model_selection`, `sklearn.pipeline`
and `sklearn.svm` in scikit-learn **1.10.0**. With zero first, it selects
`C=2`. With zero fourth it selects `.5`, yet predicts **[9, 9]**. The
validation columns line up, but on refit column 3 is the unused **+2**
instead of **−2**. The first margin becomes **7/128**. Moving the zero
last realigns both fits. The [CSR control][kernel-svc]
uses actual support vectors and agrees in all three orders.

### What does the Python solver keep?

Both builds use Rust `SVC::fit_with_weighted_reference_updates` for
linear, RBF, polynomial, sigmoid and dense precomputed kernels. Use
finite dense or sparse features, or supply a symmetric positive semidefinite
training Gram matrix and **one query column per original training row**.
`support_` keeps original indices grouped by sorted class. The native
[checkpoint][fitted-state] stores shared support rows once. A binary
positive margin favors the second class. Multiclass `decision_function_shape="ovo"`
returns one margin per sorted pair, positive for the first class. An exact
zero votes for the second class in ordinary prediction. `break_ties=True`
uses multiclass `"ovr"` scores, where a zero first counts for the first class.

Like the regressors, `SVC` caches `float32` kernel rows (`cache_size` in MiB)
and expands predictions in `float64`. `n_iter_` and `violation_` are per
pair. `max_iter=-1` allows 100,000 updates per pair; zero returns an empty
expansion. Hitting the budget warns and sets `fit_status_=1`. With
`shrinking=True`, the solver periodically sets aside bound coefficients
and rechecks the full set before declaring convergence. For an indefinite
kernel this can change the stationary point, as in the
[negative-offset example][full-parity].

Rounding near a boundary can change a vote. In the [two-support check][kernel-svc]
the exact margin is `(2/3) × (−3/16) + 1/8 = 0`. Here it rounds to
zero; the arm64 reference gives `−8.33e−17`. Both implementations also
fail the dense and sparse integer-weight equivalence checks in 1.10.0.
Repeating rows changes `gamma="scale"`. The largest score gap on those
checks was `7.90e−4`, falling to `1.09e−4` at fixed `gamma=.5` and
`1.15e−9` with that scale and `tol=1e−8`. All labels agreed there.

`probability=True` still uses a separate FerroLearn calibrator in `full`.
It needs dense features, a nonzero update budget and no `sample_weight`;
calibrated fits do not support copying or saving. Callable kernels, sparse
precomputed matrices, `random_state` and `verbose` are unsupported.

## How much weight must each class supply?

Give four readings the labels **4, 9, 4, 9**. With `nu=.25` and unit
weights, each class supplies `nu × 4 / 2 = ½`. The closest opponents
are the last two rows. Moving half a unit from 0 to 1 and from 6 to 5
gives an unnormalized slope of 2 and a margin of 4. Dividing by that
margin gives the line `0.5x − 1.5`.

```python
from scipy.sparse import csr_matrix
from sklearn_rust import NuSVC

x = csr_matrix([[0.], [6.], [1.], [5.]])
model = NuSVC(nu=.25, kernel="linear")
for weights in (None, [.5, 1., .25, .25]):
    model.fit(x, [4, 9, 4, 9], sample_weight=weights)
    print(model.support_.tolist(), model.coef_[0, 0], model.intercept_[0])
# [2, 3] 0.5 -1.5
# [2, 3] 0.4 -1.2
```

The second fit needs only ¼ from each class. Both nearest rows now
reach their caps. The solver uses the midpoint between the nearest
and next available score on each side. The resulting line still
crosses zero at 3. A class with less than the required weight makes
the pair infeasible. If all rows in one class reach their caps, the
implementation uses the finite end of its optimality interval. A
nonpositive margin cannot normalize the decision and raises an error.

Even distinct rows can give zero separation. With a linear kernel,
`nu=.5`, inputs `[0, 2, 1]` and labels `[4, 4, 9]`, each class needs
weight ¾. Placing ⅜ on each endpoint gives the same weighted sum as
placing ¾ at the center. The optimal slope and margin are both zero.
Near this boundary, rounded kernel entries can change the sign of the
computed margin. Scikit-learn can return a model with reversed signs
if that value is slightly negative. The Rust solver rejects this case
in both builds. Check the separation and the choice of `nu` before
interpreting large coefficients.

Rust's `NuSVC::fit_with_reference_updates` uses a rounded kernel cache,
separate working sets and optional shrinking. Inspect `nu_scale` on
each pair to undo normalization. The [step-by-step test][nu-classification]
checks both class masses at zero, one and two updates. `fit` keeps its
existing full-precision solver. Both Rust methods honor class multipliers.

The [Python wrapper][nu-svc] uses the reference updates
in both builds. As in scikit-learn 1.10.0, it reports `class_weight_` but
only `sample_weight` changes the caps. `violation_` is measured before
normalization. Each pair has a default ceiling of 100,000 updates.
Predictions near a zero margin and fits stopped early can differ from
the former dense backend. The same calibration restrictions as `SVC`
apply. Precomputed inputs need a dense column for every training row,
including rows with zero weight.

## Can moving an unused row change a prediction?

Fit a line to the readings **0, 4, 1, 2**. Give the first row zero weight.
Should moving it to the end change whether a new **2** is an outlier?

```python
import numpy as np
from sklearn_rust import OneClassSVM

x = np.array([[0.], [4.], [1.], [2.]])
w = np.array([0., 1., .5, 1.5])
q = np.array([[2.], [3.]])
for order in ([0, 1, 2, 3], [1, 2, 3, 0]):
    rows = x[order]
    model = OneClassSVM(kernel="precomputed", nu=.5)
    model.fit(rows @ rows.T, sample_weight=w[order])
    print(model.support_, model.decision_function(q @ rows.T), model.predict(q @ rows.T))
# [2 3] [0.  2.5] [-1  1]
# [1 2] [0.  2.5] [-1  1]
```

**Only the indices should change.** The coefficients sum to
`nu * sum(w) = 1.5`. Each is capped at its row's weight. With positive
readings, minimizing the squared slope puts `.5` on **1** and the
remaining `1` on **2**. The slope is `.5 × 1 + 1 × 2 = 2.5`. The
coefficient at **2** is below its cap of `1.5`, so that row sets the
offset to `2.5 × 2 = 5`. The decision is `score_samples − offset_`;
only a strictly positive value predicts `+1`.

Try `from sklearn.svm import OneClassSVM` with scikit-learn **1.10.0**.
It numbers the supports after dropping the first row. For the first
ordering the precomputed lookup uses columns 1 and 2, corresponding
to **4** and **1**. At **2** that gives `.5 × 8 + 2 − 5 = 1` and
flips the label. Moving the unused row to the end realigns the columns.
Both linear fits use the correct support **values** in either order.
In a [weighted pipeline search][one-class], holding
out **2** and **3** with labels `−1` and `+1` gives accuracies
`[.5, 1, .5]` for `nu` in `[.75, .5, .125]` here. The upstream precomputed
fit with the zero first scores `[.5, .5, .5]`, selecting `.75`.
[Move the zero in the recorded grid](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.OneClassSVM&revision=6da7e9b02f65414248f2321ae12752e364d7f34b&fixture=1070f9623879bac74d2c30ef17e0e69954eac09ea6f67f484f1bdbd0b92838c3&zero=first&nu=0.5)
or [reproduce the two lookups][winning-nu].
Both pipelines use scikit-learn's `GridSearchCV` with `scoring="accuracy"`.

**What if every coefficient is at a bound?** Fit `kernel="linear"` to
**3, 1, 2, 0** with unit weights and `nu=.5`. The capped rows score
1 and 0; the unused rows score 3 and 2. The offset must lie between
1 and 2. The previous Python fit averaged the capped scores, giving
`0.5` and admitting **1**. The native solver uses the midpoint **1.5**.
At `nu=1` every positive cap is full, so it uses the largest capped
score. The pinned reference can reject this last case as nonfinite.

Python accepts finite dense or sparse rows for `linear`, `rbf`, `poly`
and `sigmoid`. Supply a dense symmetric positive semidefinite matrix
for `precomputed`; the fit checks shape, symmetry and the diagonal.
Weights must be finite and nonnegative with positive total mass.
`gamma="scale"` uses **all** training values, including implicit zeros
and zero-weight rows. If every entry has the same value, Rust and Python
use `gamma=1` even when summing repeated decimals would move their mean.
For example, eight copies of `0.1` give a default `OneClassSVM` score of
`4 × exp(−0.01)` at `0.2`. Scikit-learn 1.10.0 can choose a different
scale for some repeat counts, including three copies of `0.1`.

The [two integer-weight checks](https://scikit-learn.org/stable/modules/generated/sklearn.utils.estimator_checks.check_estimator.html)
also fail upstream: repeating rows changes this variance estimate.
Even at fixed `gamma=.5`, the largest decision gap on those inputs fell
from `5.24e-4` at the default tolerance to `6.36e-9` at `tol=1e-8`;
two of 15 signs still differed.

## What if the curve bends down?

[Play the two-row notebook](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/sigmoid-step.html)
or [rotate the fitted scores](https://dmoliveira.github.io/scikit-learn-in-rust/#models/sigmoid-step).
At ν = 0.5 the two rows share one unit of dual weight. Start with all of it
on A = (2, 0). How much should move to B = (1, 0)?

```rust
use sklearn_rust::{array, svm::{Kernel, OneClassSVM}};
let rows = array![[2., 0.], [1., 0.]];
let kernel = Kernel::Sigmoid { gamma: 0.5, coef0: 0. };
let k = kernel.gram(&rows)?;
let bend = k[[0, 0]] + k[[1, 1]] - 2. * k[[0, 1]];
assert!(bend < 0.);
let fit = OneClassSVM::new(0.5).with_kernel(kernel).fit(&rows)?;
assert_eq!(fit.model.status.n_iter, 1);
assert_eq!(fit.model.support, [1]); // Only B has a nonzero coefficient.
assert_eq!(fit.model.dual_coef, array![1.]);
# Ok::<(), sklearn_rust::Error>(())
```

Here the cost starts downhill and bends down further. Skipping this pair
would leave the scores unchanged and could select the same pair forever.
Take the whole feasible step. With B = (1, 2) the curve instead bends up
and reaches its minimum after moving about 47.4% of the weight.
[`Kernels.smo_downhill_endpoint`][kernel-proofs] proves the strict
decrease for nonpositive curvature and a positive gap in exact integer
arithmetic. It does not cover floating-point rounding or global optimality.

The [pair solver][pair-solver] ranks candidates by predicted
decrease. Training rows use `f32` values, while the diagonal for choosing a
step, the running gradient and predictions use `f64`. Near a joint bound,
even a rounding residue can turn a zero coefficient into a free one and
change the offset. The solver adds the old coefficients **before**
clipping. If that rounded sum exceeds the receiving cap, the other
coefficient keeps the difference, even when it is just one rounding unit.

For this potentially nonconvex kernel, `status.converged` means the largest
first-order violation is below tolerance. An iteration budget of zero
returns the initial feasible coefficients and their scores. Both Python
builds use `OneClassSVM::fit_with_reference_updates` for every kernel.
`max_iter=-1` selects Rust's 100,000-update ceiling. Reaching an explicit
budget, including zero, sets `fit_status_ = 1` and emits a `RuntimeWarning`;
`n_iter_` counts updates. With `shrinking=True` the solver can set bound
coordinates aside but checks the whole set again for `violation_` and
the offset, even at the limit. Python `cache_size` budgets cached rows
in MiB (default 200). A budget smaller than one row streams entries.
The `verbose` option and callable kernels are unsupported.

The [reference tests][reference-tests] check the six
datasets from [@wevonosky’s report](https://github.com/dmoliveira/scikit-learn-in-rust/issues/168),
including support indices, coefficients, offsets, scores, labels and update
counts. A separate fit uses 1,024 generated training rows and 512 independent
queries. [Binding tests][full-parity] also stop midway through
the circles fit to compare the path, not just the final labels.

```sh
cargo test --locked --test svm_linear --test svm_kernel --test svm_one_class --test svm_nu
cargo xtask reference svm_reference
```

## How much should we cache?

At 8,192 rows a square `f64` kernel would take 512 MiB. The solver
needs only a few rows at a time. Two observations make that practical:

1. The initial nonzero coefficients occupy a prefix. If those rows
   cannot all fit in cache, visit each pair in the prefix once. Use the
   same value for both scores, accumulating each score in row order.
   [`Kernels.smo_triangle_score`][kernel-proofs] shows why this
   works for a symmetric kernel without assuming addition is associative.
2. Many pair steps move both coefficients to a bound. In a large fit
   those rows may never be selected again. Stream the first selection,
   cache a row on its second selection, and recycle the least recently
   used row when the budget is full. A row selected exactly twice then
   costs two evaluations. For smaller fits the initial rows warm the cache.

The [first experiment][sigmoid-triangle] compared the bounded
solver (`269e8c7`) with packed dense dot products, `f32` cache entries and
the triangular initialization (`607f4f8`). All 16 matched fits were faster,
but at 32 features the cached fit's peak RSS rose from 13.14 to 13.67 MiB.
Half-sized entries let twice as many rows fit in the same budget.

The [second experiment][sigmoid-reuse] compares the original
bounded solver to the version that waits for reuse (`e5df047`). These are
Rust-to-Rust comparisons. Each cell shows the median of four fresh-worker
medians, before → after. Scoring covers 512 new readings.

| Features | Cache budget | Fit, ms | Score, ms | Fit peak RSS, MiB |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0 | 668.86 → 437.19 | 22.92 → 18.88 | 3.55 → 3.55 |
| 8 | 8 MiB | 698.95 → 416.43 | 25.00 → 18.05 | 11.51 → 4.10 |
| 32 | 0 | 1496.12 → 662.14 | 45.74 → 24.91 | 5.70 → 5.72 |
| 32 | 8 MiB | 1643.48 → 647.59 | 47.10 → 23.39 | 13.13 → 5.69 |

Fit and scoring times fell in all 16 pairs. With caching, fit peak RSS
fell in all eight pairs. With no cache, peak RSS changed by less than
0.03 MiB at either width. The archived runs include a slow 2,444 ms
baseline fit in round two and drift across rounds. Compare paired builds
within each experiment. The worker hashes cover the executables; a separate
digest checks the iteration count, intercept, ordered supports, coefficients
and all 512 scores bit for bit. Both cache settings and all three experiments
agreed at each width. The 8- and 32-column fits took 2,075 and 2,014 steps
and marked 259 and 272 queries outside. The synthetic rows have no ground
truth for anomalies.

**What did waiting for reuse buy on its own?** A [direct comparison][sigmoid-admission]
of `607f4f8` and `e5df047` found a memory saving with a small time cost.
With the 8 MiB cache, peak fit RSS fell in eight of eight pairs: 11.58 →
4.11 MiB at 8 features and 13.67 → 5.73 MiB at 32. Median fit times rose
from 402.26 to 404.94 ms and 581.82 to 588.75 ms respectively. At 32
features all four cached fits were slower. Scoring also varied: 21.39 →
22.03 ms with the cache and 20.68 → 21.80 ms without it, even though
scoring never consults the training cache. The large speedup in the table
comes from the earlier changes.

Apple M5 Pro, macOS 26.4.1 arm64, Rust 1.100.1 release, one thread. Each
worker profiles RSS separately, then times three calls. The runner reverses
case and build order each round. Training and query values are uniform in
`[0, 1)` with independent seeds 42 and 43; ν = 0.5 and γ = 1 / width.
Run the first command at `269e8c7` (or `607f4f8` to isolate cache admission),
then the second at the desired revision, using the same worker path and a
new report path.

```sh
cargo run --release --locked -p sklearn-bench --example sigmoid -- \
  --save-worker target/sigmoid-control
cargo run --release --locked -p sklearn-bench --example sigmoid -- \
  --baseline target/sigmoid-control --rows 8192 --threads 1 \
  --rounds 4 --repeats 3 --output target/sigmoid-pairs.json
```

[kernel-proofs]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/proofs/Kernels.lean
[kernel-tests]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/svm_kernel.rs
[linear-tests]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/svm_linear.rs
[nu-tests]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/svm_nu.rs
[nu-classification]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/nu_classification.rs
[pair-solver]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/src/svm/smo/reference.rs
[reference-tests]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/tests/svm_reference.rs
[linear-svr]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_linear_svr.py
[nu-svr]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_nu_svr.py
[kernel-svr]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_kernel_svr.py
[linear-svc]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_linear_svc.py
[nu-svc]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_nu_svc.py
[kernel-svc]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_kernel_svc.py
[one-class]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_one_class_svm.py
[full-parity]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_full_parity.py
[fitted-state]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/fitted-state.md
[shared-support]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/reliability/README.md#can-both-sides-of-a-learned-tube-share-a-support
[svr-refit]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/reliability/README.md#same-svr-scores-same-refit
[fold-labels]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/reliability/README.md#same-fold-scores-same-label
[winning-nu]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/reliability/README.md#can-an-unused-row-change-the-winning-ν
[sigmoid-triangle]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/profiles/sigmoid-triangle.json
[sigmoid-reuse]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/profiles/sigmoid-reuse.json
[sigmoid-admission]: https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/profiles/sigmoid-admission.json
