# Native cross-validation and grid search

```sh
cargo run --locked --example mixed_pipeline
cargo run --locked --example grid_search
cargo xtask reference selection_reference
```

The [mixed-data example](../examples/mixed_pipeline.rs) fits imputation,
scaling and one-hot encoding on four training rows and classifies an unseen
category. The [Adult reader](../benchmarks/src/real/adult.rs) uses the same
`ColumnTransformer` with dense output for both benchmark workers. Selecting
`Output::Sparse` keeps the categorical block in CSR. The order of branches
and the order of the columns in each branch determine the feature order.
With `full`, earlier integrations are available via `compose::backend`,
`pipeline::backend` and `model_selection::backend`.

**Which rows count toward a Python pipeline score?** Compare
[three scores for the same six predictions](research/contracts.md#which-rows-count-toward-the-score).
`ridge__sample_weight` trains the named step; `score(..., sample_weight=...)`
chooses how much each prediction counts at evaluation.

**Does a sparse branch make the whole result sparse?** In Python, four
different IDs give four one-hot columns with four stored entries in 16
cells. At the default `sparse_threshold=0.3`, `ColumnTransformer` chooses
CSR because `4/16 < 0.3`. Pass through a dense column of zeros and all
four of its cells count as stored: `8/20` now gives a dense result.
The fitted `sparse_output_` decision applies to later queries, even if
every ID is unknown. `FeatureUnion` returns CSR whenever any branch is
sparse. [Try the weighted, mixed and wide examples](../tests/test_full_coverage.py).

`FeatureUnion` accepts sparse input when every active branch can consume
it. Use `n_jobs=2` for two concurrent branch fits or transforms; the
default is serial. Each parallel branch gets a private copy of the
inputs and targets, so an in-place transformer cannot change another
branch's data. Parallel fits copy branch estimators, respecting clone hooks
so frozen steps can remain shared, and publish results only after every fit
succeeds. The serial default fits supplied transformers in place, as before.
Weights are applied in the
original branch order. Use `verbose=True` to report completed fits.
[Check ordered parallel and sparse branches](../tests/test_feature_union.py).

**Can the input itself be sparse?** Yes. Python `ColumnTransformer` indexes
sparse columns in CSR and gives each branch a sparse slice. Choose steps
that accept sparse input, including the remainder. For example, centering
would change implicit zeros, so use `StandardScaler(with_mean=False)`.
Setting `n_jobs=2` allows two branches to run concurrently during fitting
and transformation. Output order still follows the list of branches.
The default runs serially. Use `verbose=True` to see each completed fit.

`transformer_weights={"scaled": 0.5, "remainder": -2}` halves the output
of `scaled` and multiplies the remaining columns by −2. `transform` reads
the current weights. Use those same weights for `inverse_transform`.
With a zero weight, request `partial=True` to recover the other fields.
[Compare sparse inputs, branch weights and recovery](../tests/test_column_transformer.py).

**What happens to unselected columns?** Python `ColumnTransformer` drops
them by default. Set `remainder="passthrough"` to append their original
values or `remainder=StandardScaler()` to append scaled values. If the
explicit branches select column 3 and drop column 1, the scaler learns
columns 0 and 2, in that order. The fitted branch lives in `transformers_`;
changing `remainder` takes effect on the next successful fit.
[Check sparse and supervised remainders](../tests/test_column_transformer.py).

**Which output column is which?** Call `get_feature_names_out()` on a
fitted Python `Pipeline` of transformers. Each step receives the previous
step's names. For example, `ColumnTransformer([("keep", "passthrough", [1])],
remainder="passthrough")` maps `["age", "height"]` to `["keep__height",
"remainder__age"]`. `FeatureUnion` uses the same branch prefixes. Set
`verbose_feature_names_out=False` to omit them when names are unique.
`ColumnTransformer` also accepts a format string such as
`"{feature_name}@{transformer_name}"` or a callable taking those two names
in **transformer, feature** order.
[Follow the labels through a sparse union](../tests/test_composed_names.py).

**Can I get the original inputs back?** Inspect `lineage_` in Python or
`lineage()` in Rust for the fitted output slices. [Try two cities with
identical indicators](research/lineage.md#which-city-was-it). Request partial
recovery explicitly to see which values were lost. For changes to **rows**,
use Rust [`Rows::fit_resample`](research/lineage.md#what-if-a-step-changes-rows)
after splitting so validation keeps its original IDs, groups and weights.

**What does freezing a scaler preserve?** A scaler trained on `0, …, 5`
subtracts **2.5**. Feed a pipeline `100, …, 105`. An ordinary scaler
learns **102.5**, but a Python `FrozenEstimator` must keep subtracting
**2.5**. Call `transform` on the frozen step. The pipeline can still use
`fit_transform`: it calls the frozen step's no-op `fit` and then
`transform`. A supervised encoder with its own `fit_transform` still
returns cross-fitted training values. See the [four composition tests](../tests/test_frozen_composition.py).

Only freeze a mapping learned independently of your validation rows.
Otherwise its stored statistics can leak information into every fold.

`sklearn_rust::model_selection` provides seeded stratified and grouped folds,
expanding and fixed-width time splits, and `GridSearchCV`. See `examples/grid_search.rs`.
Candidates are ordered configuration values; fit, predict and scoring closures
can call any native estimator, including `Pipeline::fit` and the returned
pipeline's `predict`. Fit must construct a fresh estimator on every call and
must not read validation data or retain state across calls. Preprocessing
belongs inside that closure, not before splitting.

Scores must be finite. Specify `Direction::Minimize` or `Maximize` explicitly;
scores are not negated. Means weight folds equally, not by test-set size.
Exact ties select the first candidate. Search returns all per-fold scores and
refits the winning configuration on the entire supplied dataset. It propagates
the first fit, prediction or scoring error rather than substituting a score.

**What if the process stops between folds?** In a separate
[restart experiment](research/resume.md), save the candidate order, folds,
scores and generator state. Try interrupting after 17 fits. Each new
fit still starts from scratch, including the first one after a restart.

**Can a fold disappear in the average?** Consider two candidates with
scores `[10¹⁶, 1, −10¹⁶]` and `[0.4, 0.4, 0.4]`. The first mean is
`1/3`, so the second candidate wins when maximizing. Dividing each
score by three before adding can give the first candidate `0.5`:
the small middle term rounds to one full step between large numbers.
The native search and cutoff tuner keep the rounding residuals and
divide after adding. If the sum overflows, they retry in smaller
power-of-two units. The original fold scores stay in caller order.
[Lean checks the exact margin under permutations](../proofs/Baselines.lean);
[Rust exercises all six orders](../tests/grid_search.rs). Compensation
reduces rounding error but cannot guarantee exact sums for every input.

Stratification uses seeded MT19937 and the crate's class allocation. Group folds
shuffle equal-sized groups with the seed and greedily balance sample counts;
groups never cross a fold. Time splits require finite strictly increasing
timestamps and can exclude a gap of rows. `time_series_split` expands the
training window; `walk_forward` keeps its width fixed.
Equal timestamps are rejected, rather than potentially leaking simultaneous
observations. Split generators need not match other libraries' group allocation.
Custom `Split` values are checked for nonempty, disjoint, unique, in-range rows,
but their group and temporal semantics are the caller's responsibility.

Search is sequential (one fit at a time); an estimator may itself use threads.
Each fold copies selected training and validation rows, and fitted preprocessing
may allocate additional dense or sparse matrices. Peak memory is therefore
roughly one fold's copies plus one fitted model and its intermediates, in addition
to the original data and the stored split indices and scores. Refit uses the
original full dataset. For custom data types implement `SelectRows` with owned
row selection; its implementation is responsible for validating its own shape.
With feature `full`, the upstream backend remains at `model_selection::backend`.

### Can a depot appear in either role?

A depot can appear as an origin in one row and a destination in another.
Grouping only one column can put that depot in both training and validation.
`endpoint_groups` treats every row as an undirected edge and returns the
smallest entity ID in its connected component:

```rust
use sklearn_rust::model_selection::{endpoint_groups, group_k_fold};

fn main() -> sklearn_rust::Result<()> {
    let origin = [10, 20, 30, 50, 60, 80];
    let destination = [20, 30, 40, 60, 70, 90];
    let groups = endpoint_groups(&origin, &destination)?;
    assert_eq!(groups, [10, 10, 10, 50, 50, 80]);
    assert!(group_k_fold(&groups, 4, 17).is_err()); // Only three components.
    let folds = group_k_fold(&groups, 3, 17)?;
    assert_eq!(folds.len(), 3);
    Ok(())
}
```

Pass the same groups to `stratified_group_k_fold` when balancing labels.
The helper accepts loops, repeated edges, sparse IDs and `usize::MAX`;
the columns must be nonempty and equal length. Its observed-ID map and
disjoint-set storage use space proportional to entities and rows, not the
largest ID. Component IDs remain stable if rows are reordered or reversed.

The shared namespace is deliberate: the same numeric ID means the same
entity in either role. For distinct populations, first assign unique IDs to
`(role, original_id)` pairs; do not use an unchecked numeric offset.
Callers who only want to group one role can continue passing that column
directly to the splitters. A late bridge or a large connected network can
leave too few independent groups, so inspect component sizes before
interpreting a score. This prevents observed endpoint overlap; it does not
by itself establish generalization to future or otherwise dependent data.
[The tests](../tests/endpoint_groups.rs) check both splitters and a traversal oracle.

### Can every held-out group contribute to an AUC?

Suppose five of twenty sites have one positive each. A plain grouped split
can put two of those sites in the same fold, leaving another fold without
a positive. In Rust, `stratified_group_k_fold(&y, &groups, 5, seed)` keeps
sites intact and tries to spread rare labels first. To see the actual
counts, use `stratified_group_k_fold_with_coverage` with the same arguments.
Its `splits` work with the existing search API. `coverage` lists training
and validation counts, including absent labels, for every fold.

For binary ranking, first check that `groups_per_class.len() == 2`, then
call `require_all_classes()`. `InsufficientGroups` gives the label, number
of sites carrying it and requested folds. `MissingClass` identifies a gap
in the greedy assignment; another assignment may succeed.
[The five-site example](../tests/stratified_groups.rs) also tests a
multiclass case where the carrier counts alone cannot settle feasibility.

For a panel, build features separately in each fold. Rust's
`preprocessing::group_time_decay` sorts by entity and observation time,
then returns values in the original row positions. A gap of two half-lives
retains a quarter of the previous estimate. `ReadingTime::Current` includes
the new reading. `Previous` returns the last smoothed reading, with NaN
on a cold start. Start a new `GroupTimeDecay` stream for each fold and
feed permitted history explicitly for returning entities. Repeated or late
times within an entity and nonfinite values leave state unchanged.
[Interleaved panel example](../tests/time_decay.rs).

## How far is the nearest validation location?

Two observations on opposite sides of a grid boundary can be metres
apart. To measure how a model behaves farther from known locations,
choose the fold first, then build `SpatialBuffer::new(&xy, &fold)?`.
The two columns of `xy` must be finite Cartesian coordinates. Degrees
are not metres: project geographic coordinates before choosing a physical
radius.

`buffer.filter(radius)?` returns a `BufferedSplit`. Its `split.test`
keeps the validation rows in their original order. A training row goes
into `excluded` if any validation point is **at most** the radius away.
The other training rows stay in `split.train`. Both lists preserve the
original training order. Zero removes coincident locations, so use the
original split for an unfiltered baseline. An empty retained set is an
error.

Reuse the same index for several radii. Fit preprocessing and the model
again on each retained set, then compare predictions for the same
validation rows. This measures sensitivity to distance and the reduction
in training data. Proximity alone does not establish leakage.

The index borrows the coordinates and stores a KD-tree permutation of
validation IDs. A query stops at the first match. To measure construction
and filtering separately on 100,000 training and 40,000 validation points:

```sh
cargo build --locked --release --example spatial_buffer_profile
RAYON_NUM_THREADS=1 target/release/examples/spatial_buffer_profile uniform
RAYON_NUM_THREADS=1 target/release/examples/spatial_buffer_profile clustered
```

Each run uses seed 1061 and radius 0.001 in a unit square. The clustered
case distributes points across 16 squares of side 0.1. After one warmup,
each of seven lines reports build nanoseconds, filter nanoseconds and
retained rows. The last line reports removals. Add `--indices` to inspect
the excluded IDs. For peak process memory, run the binary under
`/usr/bin/time -l` on macOS or `/usr/bin/time -v` on Linux.

## How many indices does a fold need?

Split 11 rows three ways, without shuffling. The first two tests get
four rows each; the last gets three. Which row is at **training offset
4** in the middle fold? Count from zero.

```rust
use sklearn_rust::model_selection::k_fold;

let plan = k_fold(11, 3).unwrap();
let middle = plan.clone().nth(1).unwrap();
assert_eq!(middle.test, [4, 5, 6, 7]);
assert_eq!(middle.train, [0, 1, 2, 3, 8, 9, 10]);
assert_eq!(middle.train[4], 8);
assert_eq!(plan.len(), 3); // only the clone advanced
```

The first four training offsets are unchanged. After that, add the
width of the test block. [Lean checks the offset and length](../proofs/Baselines.lean)
for any block `[start, stop)`. Together the two arrays hold 11 indices.
Collecting all three pairs holds 33. `k_fold` remembers only sizes and
the remaining fold numbers; even `nth` skips straight to the requested
pair. Collect into a `Vec<Split>` when an API needs a borrowed `&[Split]`.

Python regression searches with `cv=3` can replay this plan for each
candidate. That saves space between folds but costs another traversal.
A caller can also keep a pair alive while requesting the next one.
Stratified classification has a different placement rule. An external
splitter might reuse its buffers or [leave out tomorrow's rows](#when-a-fold-leaves-rows-out),
so the search snapshots both sides before advancing it.

Try changing the fold count in the [Ridge experiment](../BENCHMARKS.md#what-does-an-integer-cv-search-keep-in-memory).
Which grows with the number of folds: bytes held by the plan, bytes
generated in one traversal, or both?

## When does the metric change the winner?

In Rust, compare `root_mean_squared_error` and
`root_mean_squared_log_error` on a four-row regression. Missing zero by
one gives a raw RMSE of 0.5. Missing 9,999 by 50 gives 25. After `ln_1p`
the errors are `ln(2)/2` and `ln(1.005)/2`, reversing the ranking.
Both `mean_squared_log_error` and its root accept finite values strictly
above −1, including negative predictions in (−1, 0). `LogErrorStats`
supports sample weights, per-output values, weighted averages and merging.
RMSLE takes a root per output before averaging. Even zero-weight rows
must satisfy the domain. [Worked log-error checks](../tests/log_error.rs).

Each fold below contains the same three targets: zero, zero and ten.
The mean minimizes squared error. The median minimizes absolute error.

```python
import numpy as np
from sklearn_rust import DummyRegressor, GridSearchCV

x = np.arange(12).reshape(-1, 1)
y = [0., 0., 10.] * 4
search = GridSearchCV(DummyRegressor(), {"strategy": ["mean", "median"]}, cv=4)
assert search.fit(x, y).best_params_ == {"strategy": "mean"}

search.set_params(scoring="neg_mean_absolute_error", return_train_score=True)
search.fit(x, y)
assert search.best_params_ == {"strategy": "median"}
np.testing.assert_allclose(search.cv_results_["mean_test_score"], [-40 / 9, -10 / 3])
np.testing.assert_allclose(search.score(x, y), -10 / 3)
```

Both Python searches maximize a single score. The default, `scoring=None`,
uses `estimator.score`. Losses carry a minus sign so a smaller error gets
a higher rank. `search.score(X, y)` applies the fitted rule to the refitted
winner. `search.best_estimator_.score(X, y)` still returns its own score,
R² in this example.

| Prediction task | Supported names |
|---|---|
| Classification | `accuracy`, `balanced_accuracy`, `matthews_corrcoef` |
| Binary positive label `1` | `precision`, `recall`, `f1` |
| Single-label classification | `precision`, `recall` or `f1` with `_micro`, `_macro` or `_weighted` appended |
| Binary ranking | `average_precision`, `roc_auc` |
| Class probabilities | `neg_log_loss`, `neg_brier_score` |
| Regression | `r2`, `explained_variance`, `neg_mean_absolute_error`, `neg_mean_squared_error`, `neg_root_mean_squared_error`, `neg_mean_absolute_percentage_error`, `neg_mean_poisson_deviance`, `neg_mean_gamma_deviance` |

For another metric, pass a callable `scoring(estimator, X, y)` that
returns one real number. Omit `y` for a targetless fit. For example, a
scorer can call `predict_proba` and evaluate the probabilities. Both
searches expose the callable as `scorer_`.

With `return_train_score=True`, compare `mean_train_score` to
`mean_test_score` for the same candidate. `cv_results_` also contains
`std_train_score` and each fold's `split0_train_score`, `split1_train_score`
and so on. Only held-out scores determine the winner. The default skips
the extra scoring calls and releases the training block before preparing
the validation rows. [Check a weighted kernel search](../tests/test_search_scoring.py)
where the training scores would select a different penalty.

For both searches, `error_score=np.nan` is the default: a fold whose fit
fails contributes NaN and reports a warning. Set a numeric `error_score` to
use that value instead, or `"raise"` to propagate fit and scoring exceptions.
Scorer exceptions also use the numeric fallback and issue a warning. Invalid
scorer return values still raise. If every fit fails, the search raises
instead of selecting a candidate. A full-data refit error always propagates.
When scikit-learn is installed, failed fits report its `FitFailedWarning`;
otherwise they report `RuntimeWarning`.

### What does a missed class cost?

An alert system gets nine out of ten decisions right by predicting
“normal” every time. Its recall on alerts is zero. Balanced accuracy
gives each class equal weight, so the two recalls average to 0.5.
Macro F1 averages the two F1 scores instead.

```python
from math import isclose
from sklearn_rust.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support,
)

y = ["normal"] * 9 + ["alert"]
pred = ["normal"] * 10
assert accuracy_score(y, pred) == .9
assert balanced_accuracy_score(y, pred) == .5
assert balanced_accuracy_score(y, pred, adjusted=True) == 0.
assert isclose(f1_score(y, pred, average="macro"), 9 / 19)

p, r, f, support = precision_recall_fscore_support(
    y, pred, labels=["alert", "normal"], average=None, zero_division=0,
)
assert support.tolist() == [1, 9]
assert r.tolist() == [0., 1.]
```

What if a detector catches the one alert and raises one false alarm?
Accuracy stays at 90%, but the predictions now tell us something about
the true labels. The Matthews correlation rises from zero to 2/3.

```python
from math import isclose
from sklearn_rust.metrics import accuracy_score, matthews_corrcoef

y = ["normal"] * 9 + ["alert"]
always_normal = ["normal"] * 10
detector = ["normal"] * 8 + ["alert"] * 2
assert accuracy_score(y, always_normal) == accuracy_score(y, detector) == .9
assert matthews_corrcoef(y, always_normal) == 0.
assert isclose(matthews_corrcoef(y, detector), 2 / 3)
```

Use `scoring="matthews_corrcoef"` in either search or in
`TunedThresholdClassifierCV`. The metric works with two or more classes
and needs no positive label. A constant target or prediction scores zero.
Weights must be finite, nonnegative and not all zero. Rust tracks class
totals instead of building a square confusion matrix. It centers the
calculation before scaling: for two correct labels with weights `1` and
`1e-20`, the correlation stays 1 where scikit-learn 1.10 rounds it to 0.

Use `scoring="f1_macro"` in either search to give each class equal
weight. `f1_weighted` weights each F1 by the true class support.
`f1_micro` pools counts before dividing. With all labels included,
micro F1 equals accuracy for single-label predictions. Each fold uses
only its own evaluation weights. For a custom positive label or beta,
pass a callable that scores `estimator.predict(X)` with `fbeta_score`.

The Python scores accept one label per row. `labels` controls the order
and subset of reported classes. A prediction outside the subset can
still be a miss. Set `zero_division` to `0`, `1` or `numpy.nan` to
replace undefined scores without a warning. Averages omit NaNs for each
metric separately. The [Rust reduction](../src/metrics/class_scores.rs)
returns NaN for a missing denominator and uses space proportional to
the number of distinct labels.

### How far apart are two ratings?

Two reviewers each agree with the reference on one of three tickets.
One swaps adjacent priorities. The other swaps the two extremes. With
one ticket in each class, a random pairing also agrees one third of the
time. Both reviewers therefore get a Cohen’s kappa of zero when all
mistakes cost the same.

```python
from math import isclose
from sklearn_rust.metrics import cohen_kappa_score

priority = ["low", "medium", "high"]
near = ["medium", "low", "high"]
far = ["high", "medium", "low"]
for ratings, linear, quadratic in [(near, .25, .5), (far, -.5, -1.)]:
    opts = dict(labels=priority)
    assert cohen_kappa_score(priority, ratings, **opts) == 0.
    assert isclose(cohen_kappa_score(priority, ratings, weights="linear", **opts), linear)
    assert isclose(cohen_kappa_score(priority, ratings, weights="quadratic", **opts), quadratic)
```

Pass the scale in order: the default sorts the observed labels, which
would put “high” first here. A two-step mistake costs twice as much
with linear weights and four times as much with quadratic weights.
Unused levels still count as steps. If either rating falls outside
`labels`, the entire pair drops out. At least one label must occur in
the first set of ratings.

Use `sample_weight` for finite, nonnegative weights on individual
pairs. If no positive weight remains or chance disagreement is zero,
Python warns and returns NaN. Set `replace_undefined_by` to a number
from −1 to 1 to change that value. The [Rust implementation](../src/metrics/kappa.rs)
takes an explicit label order and a `KappaWeight`. It returns NaN for
undefined agreement and stores two counts per level, so doubling the
number of levels doubles the space for counts.

### Did the right class make the shortlist?

A routing system suggests two teams for each ticket. If all three
teams tie, the last two columns get the places. A missed billing
ticket counts four times as much as a missed sales ticket here.

```python
from sklearn_rust.metrics import top_k_accuracy_score

teams = ["billing", "returns", "sales"]
scores = [[1, 1, 1]] * 3
opts = dict(k=2, labels=teams, sample_weight=[4, 2, 1])
assert top_k_accuracy_score(teams, scores, **opts) == 3 / 7
assert top_k_accuracy_score(teams, scores, normalize=False, **opts) == 3

# The second score is exactly at the probability cutoff.
assert top_k_accuracy_score([0, 1], [0., .5], k=1) == .5
# One value outside [0, 1] makes both scores margins.
assert top_k_accuracy_score([0, 1], [-1., .5], k=1) == 1
```

Pass `labels` in sorted column order when a class is missing from
`y_true`. Ties favor **higher** column indices, so even `k=1` can
disagree with `argmax`. For binary data, supply one score for the
second class. It wins only **above** the cutoff, which also depends
on rows with zero weight. Python warns when `k` covers every class.
The [Rust scorer](../src/metrics/top_k.rs) takes zero-based class
indices and counts competing columns without sorting a row.

If a row has several acceptable actions with different realized costs,
Rust's `ranked_decision_costs` reports the retained cost and excess for
each requested shortlist size. See the [five-job comparison](research/decision-cost.md);
executing additional actions has a separate cost.

### How much should you trust a probability?

Two classifiers rank four payments in exactly the same order. Both miss
the second payment, which is fraudulent. One gives it a 30% chance of
fraud, the other just 1%. Log loss penalizes that confident miss heavily.

```python
from sklearn_rust.metrics import average_precision_score, brier_score_loss, log_loss

y = [0, 1, 0, 1]
cautious = [.1, .3, .4, .8]
confident = [.001, .01, .45, .99]
assert average_precision_score(y, cautious) == average_precision_score(y, confident)
assert log_loss(y, cautious) < log_loss(y, confident)
assert brier_score_loss(y, cautious) < brier_score_loss(y, confident)
```

Both searches maximize the **negative** loss. Set `scoring="neg_log_loss"`
or `scoring="neg_brier_score"` on a classifier with `predict_proba`.
The scorer uses the fitted class order, even if a validation fold lacks
a class. For direct calls with a probability matrix, put columns in sorted
class order and pass the full `labels` list when a class is absent.

For a single Brier probability per row, `pos_label` identifies the class
being forecast. `labels` describes matrix columns and has no effect on a
vector. Suppose a model predicts the probability of class 3 and the only
validation row belongs to class 2. The indicator for class 3 is zero, so
the smaller probability should win:

```python
from sklearn_rust.metrics import brier_score_loss

for p in (0.125, 0.875):
    vector = brier_score_loss([2], [p], pos_label=3)
    matrix = brier_score_loss([2], [[1 - p, p]], labels=[2, 3])
    assert vector == matrix == p**2  # 0.015625, then 0.765625
```

Without `pos_label=3`, the vector call infers class 2 from this fold
and scores `(1 - p)**2`, reversing the comparison.

The losses accept one label and an optional nonnegative weight per row.
Log loss clips probabilities at the input precision and returns a weighted
mean, or a sum with `normalize=False`. Brier loss sums squared errors over
classes and averages over rows. By default only binary scores are halved,
so a vector gives the mean squared error for the positive class. Use
`pos_label` for a Brier vector with string labels. The
[fraud study](research/fraud-selection.md) shows why checking probabilities
alongside ranking matters.

### When do two penalties tie on log loss?

The optimizer can still distinguish two very confident mistakes after
both predicted probabilities round to zero. For model selection,
`LogisticRegressionCV` clips the observed class probability to the
float64 range `[eps, 1 - eps]`. This caps the loss of one mistake at
about 36.04. Consider two mistakes and two correct predictions:

```python
import numpy as np
from sklearn_rust import LogisticRegressionCV

X = np.array([-2., -1., 1., 2., -1000., 1000., -1500., 1500.])[:, None]
y = np.array([0, 0, 1, 1, 1, 0, 0, 1])
fold = [(np.arange(4), np.arange(4, 8))]
for metric in ("neg_log_loss", "neg_brier_score"):
    model = LogisticRegressionCV(
        alphas=[1., 10.], scoring=metric, cv=fold, refit=False, tol=1e-8,
    ).fit(X, y)
    print(metric, model.scores_[0, 0].round(6), model.alpha_)
```

| Validation score | `alpha=1` | `alpha=10` |
|---|---:|---:|
| Negative log loss | −18.021827 | −18.021827 |
| Negative Brier score | −0.5 | −0.5 |

The first penalty wins each tie. Both scores use all fitted classes,
even if a validation fold lacks a class. They include the validation
rows’ sample and class weights. A later `score` call uses its own
`sample_weight`. With binary string labels, `score` uses the fitted
class order, just like passing both columns to `brier_score_loss`.
Scikit-learn 1.10’s binary Brier scorer can require an explicit positive
label for strings.

In Rust, choose `LogisticScore::NegLogLoss` or
`LogisticScore::NegBrierScore`. Both dense and sparse paths score one
row at a time. `store_paths=False` in Python also skips saving the
coefficients for every fold and penalty.

### Which class should rank first?

Three alerts have scores `0.8, 0.4, 0.4`. The first two are real. The
last is a false alarm with twice the weight of either real alert.
The first threshold finds half the positive weight at perfect precision.
The second includes **both** tied scores, so precision drops to 2/4.
Average precision is `(1 + 1/2) / 2 = 0.75`.

```python
from sklearn_rust.metrics import average_precision_score, roc_auc_score

y = ["alert", "alert", "normal"]
scores = [0.8, 0.4, 0.4]
w = [1., 1., 2.]
assert average_precision_score(y, scores, pos_label="alert", sample_weight=w) == 0.75
# ROC AUC expects the score of the larger label, "normal".
assert roc_auc_score(y, [-s for s in scores], sample_weight=w) == 0.75
```

ROC AUC awards half credit for a tied pair. Both functions accept finite
margins or probabilities and nonnegative weights with positive total mass.
With no positive weight, AP warns and returns zero. If either class has
no weight, ROC AUC warns and returns NaN. In Rust, use
`metrics::native::average_precision_score_with_sample_weight` with 0/1
labels or `roc_auc_score_with_sample_weight` with two labels. Rust returns
an error for undefined AUC.

In a binary search, both named scorers prefer `decision_function` and
fall back to `predict_proba`. `average_precision` asks for label `1`,
even when the fitted classes are `[1, 2]`. For another positive class,
pass a callable that selects that class's probability column. `roc_auc`
uses the higher label. On the [weighted 72-row example](../tests/test_search_scoring.py),
the same four folds select Ridge `alpha=0.01` for AP and `alpha=100`
for AUC.

### Which pairs decide the ranking?

`metrics::within_group_roc_auc` compares the larger label against the
smaller one only within a group. In [the nine-row example](../tests/group_auc.rs)
one group loses its only pair. Another wins eight and ties one. Giving
the two groups equal weight yields `17/36`; giving all ten pairs equal
weight yields `17/20`. Single-class groups stay visible with `auc: None`.
Both averages are undefined when no group contains a pair.

`leave_one_group_out_roc_auc` instead compares two **pooled** AUCs. Each
omission removes one group and retains cross-group pairs among the
remaining rows. The difference is first minus second. An omission that
leaves only one class has `remaining: None`. The overlapping results show
sensitivity to individual groups and cannot serve as independent replicates.

For a binary histogram classifier, pass the chosen `Split` to
`fit_with_auc_validation(&x, &y, weights, &split)`. Only training rows
set bins and the initial score. AUC uses the larger label's probability,
half credit on ties, and positive class mass on both sides of the split.
Index zero in both histories is the baseline. Patience requires a strict
improvement over the score just before the window plus `tol`.
`best_stage` is the earliest highest AUC among fitted stages, while
`stopping_stage` counts all fitted iterations. Use `selection.predict_proba`
for the chosen prefix, `selection.model.predict_proba_at` for any prefix
including zero, or `selection.model.predict_proba` for the final model.
On [one synthetic holdout](../tests/histogram_auc.rs), validation loss
selects stage 51 and AUC selects 77. Reserve separate test rows for
estimating generalization.

### Which cutoff keeps false alarms under budget?

For the same three alerts, suppose a false alarm budget of one unit
matters more than catching every alert. Use validation data to choose
the cutoff, then measure the fixed rule on fresh data.

```python
import numpy as np
from sklearn_rust.metrics import auc, confusion_matrix_at_thresholds, precision_recall_curve

y = ["alert", "alert", "normal"]
scores = [0.8, 0.4, 0.4]
options = dict(pos_label="alert", sample_weight=[1., 1., 2.])
tn, fp, fn, tp, cuts = confusion_matrix_at_thresholds(y, scores, **options)
eligible = np.flatnonzero(fp <= 1)
# If the budget rules out every observed score, predict no alerts.
cutoff = cuts[eligible[-1]] if eligible.size else np.inf
assert cutoff == 0.8
precision, recall, thresholds = precision_recall_curve(y, scores, **options)
assert list(zip(thresholds, precision, recall)) == [(0.4, 0.5, 1.), (0.8, 1., 0.5)]
assert auc(recall, precision) == 0.875
```

`score >= cutoff` admits an entire tie. At `0.4` the second real alert
and the false alarm both qualify. The confusion counts run from high
to low scores. Precision and recall run the other way, with a final
`(1, 0)` that has no threshold. If no positive weight remains, recall
is one at every observed threshold and Python warns.

Why is the area **0.875** when average precision is **0.75**? `auc(x, y)`
joins adjacent points with straight lines. Over the second half of recall,
it uses mean precision `(1 + 0.5) / 2 = 0.75`. Average precision uses
the precision at the newly admitted threshold, `0.5`. Pass recall first
even though it decreases. The x coordinates can run in either direction
but cannot change direction. Repeated x coordinates add no area.
Rust `metrics::auc` accepts two finite vectors. When the trapezoids
have opposite signs, Rust sums their areas in exact binary units before
rounding. Python keeps a separate path for wide integer coordinates.

`roc_curve` starts at infinity and returns false and true positive
rates. Missing class mass gives a warning and NaNs for that rate.
`det_curve` needs two classes and returns false positive and false
negative rates in increasing threshold order. Pass
`drop_intermediate=False` to inspect unpruned cutoffs; only ROC prunes
by default. For adjacent integers above 2⁵³, use the original cutoffs
from the confusion counts or precision–recall curve. ROC and DET convert
cutoffs to float64 to include infinity, so distinct scores can print as
the same cutoff.

Each function sorts finite scores once and groups ties, omitting
zero-weight rows. Weights must be nonnegative with finite, positive
total mass. Specify `pos_label` for strings. In Rust,
`metrics::native::binary_threshold_counts` takes 0/1 labels and returns
the observed thresholds and cumulative false and true positives.
`metrics::native::binary_confusion_at_thresholds` also counts the rows
below each cutoff in reverse order. This keeps a single missed positive
visible even after a selected weight of `2^53`. Python keeps half-precision
cutoffs in their original dtype and uses float64 for their counts.

### Can the lower AUC model catch more alerts early?

Two of six alerts are real. Model A finds one before any false alarms
but puts the other last. Model B puts both just behind a false alarm.
The full ROC area favors B. If the false positive rate must stay below
25%, A has the larger **partial** area.

```python
from sklearn_rust.metrics import roc_auc_score

y = [1, 1, 0, 0, 0, 0]
a = [6, 1, 5, 4, 3, 2]
b = [5, 4, 6, 3, 2, 1]
assert roc_auc_score(y, a) == 0.5
assert roc_auc_score(y, b) == 0.75
assert round(roc_auc_score(y, a, max_fpr=0.25), 6) == 0.714286
assert round(roc_auc_score(y, b, max_fpr=0.25), 6) == 0.428571
```

`max_fpr` limits the horizontal axis, not the predicted probability.
The partial score integrates through that boundary, interpolating along
the ROC segment if necessary. It standardizes the area so the diagonal
scores 0.5 and a perfect ranking scores 1. An interpolated point inside a
tie need not be attainable with a single cutoff. To deploy a rule, use
the [observed thresholds](#which-cutoff-keeps-false-alarms-under-budget).

Use `None` or `1` for the full binary AUC. The positive class is the
larger label. In Rust, `metrics::native::partial_roc_auc_score` accepts
the labels, scores, optional sample weights and a limit in `(0, 1]`.

### Which penalty ranks the alerts best?

Suppose only 13 of 72 alerts are real. Average precision rewards finding
them near the top of the list. ROC AUC counts how often a real alert
outranks a false one across the whole list. Keep the rows and the
penalty grid fixed and the two metrics can still select opposite ends:

```python
import numpy as np
from sklearn_rust import LogisticRegressionCV

rng = np.random.default_rng(1)
X = rng.normal(size=(72, 4))
y = (X[:, 0] - .5 * X[:, 1] + rng.normal(size=len(X)) > 1).astype(int)
for metric in ("average_precision", "roc_auc"):
    model = LogisticRegressionCV(
        alphas=(100., 10., 1., .1), cv=3, scoring=metric, tol=1e-8, max_iter=300,
    ).fit(X, y)
    print(metric, model.alpha_, model.scores_.mean(axis=0)[0].round(4))
```

| Validation metric | Selected alpha | 100 | 10 | 1 | 0.1 |
|---|---:|---:|---:|---:|---:|
| Average precision | 0.1 | 0.6465 | 0.6447 | 0.6669 | **0.6695** |
| ROC AUC | 100 | **0.8511** | 0.8421 | 0.8421 | 0.8331 |

The path scores the decision margins on each validation fold, with
the fold's sample and class weights. This preserves distinctions even
when probabilities round to 1. AUC needs positive weight in both
classes on every validation fold. If either class has none, the fit
raises an error rather than picking a penalty from undefined scores.
An exact tie goes to the first penalty. For unweighted AUC, counting
pairs exactly can tie scores that differ in the last digit when computed
by integrating the ROC curve.

**Check the labels.** As in scikit-learn 1.10, folds encode the larger
label as `1`. The Python model's public `score` uses the original labels:
with `[1, 2]`, AP selects the penalty for class `2` but `score` reports
AP for class `1`. To evaluate the same class throughout, encode the
positive class as `1` and the other as `0` before fitting. In Rust,
`LogisticScore::AveragePrecision` and `LogisticScore::RocAuc` both
rank the larger class in validation and in `LogisticModel::score`.

## Which row won the search?

Python's `GridSearchCV` sorts parameter **names** within each dictionary
but keeps the supplied order of the **values**. For example, write
`fit_intercept` first and `alpha` second. With `[True, False]` and
`[0.1, 1]`, respectively, the grid still visits the following rows.
Give one point to a model that uses an intercept at `alpha=1` or omits
it at `alpha=0.1`. This artificial score makes the tie easy to see.

| Row | `alpha` | `fit_intercept` | Mean score | Rank |
|---:|---:|---|---:|---:|
| 0 | 0.1 | True | 0 | 3 |
| 1 | 0.1 | False | 1 | 1 |
| 2 | 1 | True | 1 | 1 |
| 3 | 1 | False | 0 | 3 |

Row **1** wins, because it's the first row with rank 1. Enumerating
the keys in insertion order would swap rows 1 and 2 and refit a
different model. `RandomizedSearchCV` instead reports rows in draw
order. For either search, check `cv_results_["params"][best_index_]`
against `best_params_`.

Read across `split0_test_score` through `split{n_splits_ - 1}_test_score`
at that index. Every fold gets one vote in `mean_test_score` and the
population deviation `std_test_score`. A missing setting in one grid
is masked in its `param_*` column. NaN scores tie for last. If **all**
means are NaN, row zero wins by order with a warning; there's no
numerical evidence that it's better.

Fold fit times include selecting training and test rows. Score times
cover the held-out scoring call. Both are reported in seconds, as
means and population deviations. `refit_time_` covers the final full-data
fit. With `refit=False` the table is available without a prediction
model or refit time. [Compare the two searches with scikit-learn](../tests/test_search_results.py).

With `refit=True`, the search exposes the winner's `n_features_in_`,
`feature_names_in_` and `classes_` when available. You can pass the search
to a threshold tuner: it uses the winner's probabilities or decision
margins in each outer fold.

Both searches accept sparse features when the estimator does. A custom
splitter sees your original sparse format. The search then uses CSR to
select training and validation rows and to refit the winner. For a model
such as `KMeans`, call `search.fit(X)` and `search.score(X)` without a
target. The [sparse and grouped examples](../tests/test_native_cv.py)
check the individual fold scores against a dense reference.

Set `n_jobs=2` to run at most two candidate/fold evaluations concurrently.
The default, or `n_jobs=1`, is serial; negative values count back from the
number of detected CPUs. Results retain candidate and fold order; with
`refit=True`, the winning estimator is refitted serially afterward. Parallel
jobs use threads, not a joblib process backend. They deep-copy fold inputs and
fit arguments, which must therefore support deep copying. This includes
mutable Python objects in pandas cells encountered directly or inside
dictionaries, lists, tuples, or NumPy object arrays. Copies can increase
memory use, and nested native or BLAS threads can oversubscribe CPUs. Custom
containers, estimator clone or copy hooks, or global state may still share
objects, so custom estimators and scorers must be thread-safe.
[Check overlap, bounds and isolation](../tests/test_search_parallel.py).

Both searches are silent by default. Set `verbose=1` to print the number
of folds and candidates, `verbose=2` for each completed fold, or `verbose=3`
to include fold numbers and scores. With `verbose=10`, start messages also
show candidate numbers. Parallel messages can arrive in a different order
from the results table. They include parameter values, so treat the output
as part of your application logs. [Compare the progress levels](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_search_verbose.py)
with scikit-learn.

For parallel searches, `pre_dispatch` limits outstanding candidate/fold
tasks. The default is `"2*n_jobs"`; use `1` to keep at most one outstanding
task, or `"all"` to queue every task, which can increase memory use.
Arithmetic expressions can use numeric literals, `n_jobs`, parentheses,
`+`, `-`, `*`, `/`, `//`, `%` and `**`; the result is truncated to an
integer and must be positive. After substituting `n_jobs`, expressions are
limited to 30 characters and each intermediate magnitude to one million;
function calls and other Python expressions are not evaluated. With one
worker, the parameter is type-checked but otherwise ignored. This is a
bounded thread window, not joblib's process scheduler.
[Compare dispatch behavior](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/test_search_pre_dispatch.py)
with scikit-learn.

For a precomputed kernel, pass the square training matrix to `fit`.
For `KernelRidge(kernel="precomputed")` or a pipeline starting with
`KernelCenterer`, each fold trains on
`K[train][:, train]` and scores on `K[test][:, train]`. Both blocks
use the same training columns in the same order. After refitting,
predict with a rectangular matrix that compares each new row to all
training rows. [The nested search example](../tests/test_native_cv.py)
checks that the outer and inner folds both respect those columns.

## Does the development gain hold up?

Suppose the reference loss is 5 on development data. Two alternatives
score 3 and 4, and a negative control scores 2. The first alternative
wins among production candidates, with a gain of 2. The control beat it,
so record that result alongside the win. On separate subjects the same
winner scores 7 against a reference loss of 6. Its gain is now −1 and
the selection gap is 2 − (−1) = 3.

Use `model_selection::selection_optimism` once per outer split. Give each
candidate a stable ID, score each block on the same rows for every
candidate, and pass the reference ID and `Direction` explicitly. In
`SelectionMode::Production`, controls are excluded from selection.
`SelectionMode::ControlsOnly` is for simulations with a reference and
only noise alternatives. Keep each split's gains before averaging.

Reshuffling the same subjects cannot provide independent confirmation.
Keep subjects together with `group_k_fold` and reserve the confirmation
block before tuning. The gap describes the observed split and supplies
no significance test. `GridSearchCV` selection and refitting are unchanged.

## Can a weight change the winner?

Each test fold contains two zeros and a one. The one has weight five.
Which constant prediction wins if the weights go to a pipeline step?

```python
import numpy as np
from sklearn_rust import DummyClassifier, GridSearchCV, Pipeline

x = np.ones((6, 1))
y = [0, 0, 1] * 2
w = [1, 1, 5] * 2
guess = DummyClassifier(strategy="constant")
direct = GridSearchCV(guess, {"constant": [0, 1]}, cv=2)
step = GridSearchCV(Pipeline([("guess", guess)]), {"guess__constant": [0, 1]}, cv=2)
direct.fit(x, y, sample_weight=w)
step.fit(x, y, guess__sample_weight=w)

assert direct.best_params_ == {"constant": 1}
assert step.best_params_ == {"guess__constant": 0}
assert direct.best_score_ == 5 / 7
assert step.best_score_ == 2 / 3
assert direct.score(x, y) == 1 / 3
```

**Zero wins in the pipeline.** Both refits learn class proportions
`[2/7, 5/7]`. Only the direct search counts the one five times during
validation. Calling `score` later gives each row one vote.
[Move the weights in a recorded randomized search](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=model_selection.RandomizedSearchCV&revision=a8136a907c1358f932828f9160bd1a6297510cea&fixture=3a1bc1a375d0249c690817d6ee9987d51b57c4045f2de111fbecdae1701690d9&route=guess__sample_weight).
It tries the constants in reverse order. The same two winners emerge.

| Argument to either Python search's `fit` | Training fold | Validation fold | Full refit |
|---|---|---|---|
| `sample_weight=w` | `w[train]` | `w[test]` if supported | All weights |
| `guess__sample_weight=w` | `w[train]` for `guess` | Unweighted | All weights for `guess` |
| `groups=g` | Splitter only | Splitter only | Omitted |

For weighted validation, the selected scorer must accept `sample_weight`.
With `scoring=None` this is the estimator's own `score`. If the scorer
cannot use weights, search warns once and scores without them.
Supply a vector with one weight per original row: some estimators accept
a scalar for training even though their score requires a vector.

Other row-aligned fit arguments follow the training positions, including
repeats. A square side array keeps **all** its columns, even when `X` is
a precomputed kernel. Pandas rows use positions, so duplicate index labels
don't multiply observations. Python lists keep the original category keys:
rounding `2**63 + 1` to `2**63` before encoding can erase a whole class.

Two safeguards go beyond scikit-learn 1.10.0's default routing. A wrong
weight-vector length fails before a random draw or a call to the splitter.
Separate `X_val`, `y_val` and `sample_weight_val` stay intact even with a
step prefix and the same row count as `X`. Keep those sets independent of
the rows used to judge candidates. [Compare both searches](../tests/test_search_fit_params.py)
and [check the winner's type](../benchmarks/search_types.py).

## Would you trust the higher score?

Two sensors each contribute 150 at the same sparse coordinate. A byte
can hold either reading but cannot hold their sum. If the entries are
combined as `uint8`, the model sees `300 − 256 = 44`. Widening **after**
that addition cannot recover the original reading.

[Switch the original entries from bytes to doubles](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=model_selection.GridSearchCV&revision=a8136a907c1358f932828f9160bd1a6297510cea&fixture=7ea35a28a65216b376f467f290271c079305e9045e45d0955f8065b8ecc3da2c&storage=uint8).
Both searches fit the same scikit-learn `RidgeClassifier`. With 44, the
best weighted accuracy is **3/4**. With 300, it falls to **1/3** and all
three predictions flip. Check the rows reaching the estimator before
crediting a better score to a better penalty.
[Work through both folds](reliability/README.md#when-do-two-readings-wrap).

## What does a draw buy?

With three penalties `[0.1, 1, 10]` and two intercept choices, a finite
search has six positions. A budget of six tries every combination once;
a budget of eight also tries six and the Python wrapper warns. Repeated
values still occupy distinct positions. For example, `[1, 1, 10]` gives
`1` two chances on the first draw.

Rust's `sample_parameter_indices` and both `RandomizedSearchCV` paths use
the same native sampler for finite grids with an integer seed. Python
sorts parameter names and decodes only the selected positions: with
`alpha` first and `fit_intercept` last,
position 3 selects the second penalty and second intercept choice.
For small budgets the sampler tracks positions already drawn instead
of shuffling the whole grid.

**What happens to the next random draw?** Give Python a shared
`RandomState` and search all six positions. They come back in grid
order, so even one seed draw would advance the stream too far. With a
budget of two, the sampler shuffles six positions and takes the first
two. Refit the search with the same `RandomState` and the shuffle
continues from there. An integer seed restarts it instead.

If any parameter supplies `rvs`, the search samples with replacement
and spends its full budget. Each draw chooses a dictionary and visits
its keys in sorted order. A distribution can use several random numbers,
so it receives the same stream as the next parameter. The [comparison](../tests/test_search_stream.py)
checks both candidate order and the next Gaussian and integer draws.

## When does a shorter history help?

Suppose the shift schedule is known ahead of time, but demand arrives
one day late. On day 15 the busier shift switches. How quickly can we
learn the new pattern? [Run the example](../examples/walk_forward.rs):

```sh
cargo run --locked --example walk_forward
```

Every two days, fit a fresh scaler and Ridge (`alpha = 1`) on the last
six reported days or on **all** days reported so far. Predict the same
two unseen days. Persistence repeats the last reported demand for both.
The first test is days 7–8: train on days 0–5 and skip day 6.

| Test days (inclusive) | Six-day Ridge MSE | Expanding Ridge MSE | Persistence MSE |
|---|---:|---:|---:|
| 7–14 | 0.1837 | **0.1056** | 18.0000 |
| 15–22 | **16.7296** | 26.8699 | 18.0000 |
| 23–30 | **0.1837** | 13.1431 | 18.0000 |

Longer history wins before the change. On days 15–16 **both** models
lose to persistence (31.0408 and 33.6400 versus 18). By day 23 the
six-day model has forgotten every old shift. The expanding model still
fits a compromise. This example uses a deliberate reversal in synthetic
data; window size is a choice to test on earlier forecasts.

`walk_forward(&times, 3, 1, 2, 2)?` starts at row zero. On ten rows the
half-open ranges are `0..3 → 4..6`, `2..5 → 6..8` and `4..7 → 8..10`.
The arguments after `times` are training width, gap, test width and
stride, all in rows. The iterator keeps constant space. Use
`.map(Split::from).collect::<Vec<_>>()` only when you need index lists.

Only [complete windows](../proofs/Baselines.lean) count. A short tail
is dropped. Stride one here predicts some days twice, from different
origins: average the window MSEs to weight each **forecast** equally.
Stride three leaves a day between tests. The [pinned comparison](../benchmarks/tests/selection_reference.rs)
checks scikit-learn's `TimeSeriesSplit` with a training cap. It can
use an early short fit and aligns its last test to the final row.
[Adding one row](research/panel.md#compare-row-windows) can shift every
test in that schedule while leaving `walk_forward` unchanged.

For repeated timestamps or labels that arrive out of order, use
[`model_selection::panel`](research/panel.md). Decide whether to include
past visits from the test cohort. On the same 24 future queries, a
random split got 21 right, but 22 of the 24 selected neighbors had
labels unavailable at the fit cutoff.

## Can you retry a one-shot split?

A sensor failed. If you correct its reading, do you need to rebuild the
folds? Try a generator that can only be read once:

```python
import numpy as np
from sklearn.model_selection import KFold
from sklearn_rust import RidgeCV

x = np.array([[0.], [1.], [2.]] * 2)
y = x[:, 0].copy()
bad = x.copy()
bad[1, 0] = np.nan
model = RidgeCV(alphas=[2., 8.], cv=KFold(2).split(x))
try:
    model.fit(bad, y, sample_weight=4.)
except ValueError as error:
    assert "NaN" in str(error)
else:
    raise AssertionError("Expected a missing reading to be rejected")

model.fit(x, y, sample_weight=4.)
np.testing.assert_allclose(model.scores_[:, 0], [.96, .75])
assert model.alpha_ == 2.
np.testing.assert_allclose(model.predict([[2.]]), [17 / 9])
```

**The same generator works here.** `RidgeCV` and `RidgeClassifierCV`
check the rows, targets, weights and penalty grid before asking for
external folds. Once splitting starts, a bad index or a fold with zero
weight can still consume the generator. Make a new one in that case.
Either rejection keeps the previous fitted model and scores.

Why `.96`? In each half the centered features are `−1, 0, 1`. A scalar
weight of four gives a weighted sum of squares of eight. The slope is
`8 / (8 + alpha)`, so the two slopes are `.8` and `.5`. Each test half
repeats the training values: R² is `1 − (1 − slope)²`. Refitting on all
six rows doubles the sum of squares to 16. At `x = 2` the prediction
is `1 + 16 / (16 + 2) = 17/9`. [Try two responses and sparse rows](../tests/test_ridge.py).

## When a fold leaves rows out

Imagine predicting tomorrow's demand from the last three days. Today's
count arrives a day late. With rows numbered from zero, a forecast for
days **4 and 5** can train on **0, 1, 2**. Row **3** is the reporting gap;
rows **6 and 7** are still in the future. Training on every row outside
the test set would leak all three.

```rust
use sklearn_rust::{array, linear_model::RidgeCV, model_selection::Split};

let x = array![[0.], [1.], [2.], [3.], [4.], [5.], [6.], [7.]];
let y = array![2., 3., 5., 9., 7., 9., 12., 15.];
let windows = [
    Split { train: vec![0, 1, 2], test: vec![4, 5] },
    Split { train: vec![2, 3, 4], test: vec![6, 7] },
];
let fit = RidgeCV::new([0.1, 1.]).fit_with_splits(&x, &y, &windows, None)?;
assert_eq!(fit.scores.dim(), (2, 1));
```

The last argument is an optional weight vector for the full dataset.
Each fold uses the supplied indices in order. Selection weights folds
equally; the final refit uses all eight rows. To test that refit, hold
back later days **before** calling `fit_with_splits`.

For a fixed candidate, changing a gap row cannot affect a score computed
only from these two lists. [Lean checks this property](../proofs/Baselines.lean)
for arbitrary ordered lists. Use `AlphaGrid::Fixed` to test it with Lasso:
an automatic penalty grid depends on correlations from the full sample.

| Rust entry point | Estimators |
|---|---|
| `fit_with_splits` | `LassoCV`, `ElasticNetCV`, both multitask variants, `RidgeCV`, `RidgeClassifierCV`, `LogisticRegressionCV` |
| `solve_with_splits` | `RidgeCV` with several responses |
| `select_with_splits` | `LarsCV`, `LassoLarsCV`, `OrthogonalMatchingPursuitCV` |
| `fit_with_splits(x, splits)` | `GraphicalLassoCV` |

These paths accept one holdout, rolling windows and repeated validation
across splits. Within a split, both sides must be nonempty, unique,
disjoint and in range. R² needs at least two validation rows. Logistic
training needs positive mass for each class. For ordinary K-fold, pass
the integer count to avoid storing every training index.

In Python, `cv` also accepts `(train, test)` pairs of integer vectors
or boolean masks, including a generator consumed once per fit. Use a
fresh generator on refit. A splitter receives the original `X`, `y`
and, if provided, `groups`. For example, keep each store in
one fold with `RidgeCV(cv=GroupKFold(4)).fit(X, y, groups=store_ids)`,
using `GroupKFold` from scikit-learn. `groups` goes to the splitter,
not to the underlying estimator. Stacking still needs exactly one
validation prediction per row; cross-fitted target encoding also
requires complementary training sets.

**When does a fold become fixed?** A splitter can fill the same two work
arrays on each iteration. We snapshot both sides before requesting the
next pair. Otherwise two complementary folds could silently become two
copies of the last one. In the [six-row Ridge example](../tests/test_native_cv.py),
that changes the selected penalty from `10` to `0.1`. Scikit-learn 1.10.0
also retains the reused buffers in its search wrapper, so the comparison
passes it independent copies. Python keeps masks as masks and preserves
integer index widths; native estimators copy into their Rust split plan.

Try the [native checks](../tests/validation_plans.rs), [Python comparisons](../tests/test_native_cv.py)
and `cargo xtask reference selection_reference`. The reference compares
weighted sparse Lasso paths with scikit-learn on grouped and gapped rows.

## Can a redundant probability change a prediction?

Suppose one binary classifier reports `[0.25, 0.75]`. Call the second
probability `p`. With a free intercept, both rows below give the same
score for **every** `p`, including `1.5` at `p = 0.75`.

| Inputs to the final model | Intercept | Coefficients | Score | Sum of squared coefficients |
|---|---:|---|---|---:|
| `p` | 0 | `2` | `2p` | 4 |
| `1−p, p` | 1 | `−1, 1` | `1 − (1−p) + p` | 2 |

The second representation costs half as much under an L2 penalty.
For coefficients `a, b`, the slope is `b−a`. The identity
`2(a²+b²) = (b−a)² + (a+b)²` shows why `a = −b` gives the lowest
cost at a fixed slope. The [Lean proof](../proofs/Baselines.lean)
`binary_stack_penalty` checks the score and the penalty together.

Python `StackingClassifier` takes just the second probability in both
the held-out training rows and future queries. The [12-row example](../tests/test_cv_splits.py)
compares those columns against independently fitted folds. With two columns,
logistic regression at `C=1` predicts like the single-column fit at `C=2`.
Multiclass members keep all their probabilities, in fitted class order.
See [how each member gets its training rows](bounded-folds.md#python-job-limits).

For Python stacking classifiers and regressors, each row must appear in
exactly one validation fold. A custom split that also trains on a validation
row raises `ValueError` before any member fits. The error gives the fold
number (starting at 1) and the row position (starting at 0). This check is
stricter than scikit-learn 1.10.0. Training sets can omit rows and can
reuse rows across folds. `cv="prefit"` uses the supplied fitted models
without creating folds.

## Can reversing a threshold list change the winner?

The Rust tuner's `fit` gives each fold equal weight. Pass
`ThresholdAveraging::ValidationSize` as the final argument to
`fit_with_averaging` to weight by validation appearances. On
[folds of size 2 and 10](../tests/threshold_weighting.rs), the cutoff
changes from 0.5 to 0.7, with 11 correct predictions in 12 appearances.
Repeated rows count each time; omitted rows contribute nothing.
`validation_counts` and `selection_scores` explain the selection.
The candidates retain their fold scores and unweighted means. For F1,
size-weighted fold scores can differ from F1 on pooled predictions.

Suppose the validation probabilities are 0.2 and 0.8, and only the
second row is positive. Cutoffs `[0.99, 0.5, 0.01]` give accuracies
`[0.5, 1, 0.5]` using `probability >= cutoff`. Reversing the list
must still select 0.5. For an exact tie, the first maximum wins.

Python `TunedThresholdClassifierCV` averages scores at each supplied
cutoff, giving each fold equal weight. This deliberately differs from
scikit-learn 1.10.0, whose interpolation assumes ascending cutoffs even
for an explicit list. With an integer count, different folds can have
different probability ranges, so interpolation onto a common grid is
still needed. [Try the six permutations and the holdout checks](../tests/test_cv_splits.py).

Rounding a slope can change the winner. Suppose one fold scores `1` at
cutoff `1` and `-(1 - 2**-53)` at cutoff `2`. At `1.5` the score is
`2**-54`, but rounding the difference to `-2` gives zero. If the other
fold contributes zero, the mean `2**-55` beats a score of zero at the
first cutoff. The tuner [combines both endpoints before rounding](../tests/test_cv_splits.py)
and extends the endpoint scores outside each fold's range. A close result
can therefore differ from scikit-learn's floating-point interpolation.

A custom scorer must return one finite scalar per call. The tuner saves
each value immediately, so the scorer can reuse a buffer. It sums the
aligned callback scores exactly before dividing by the number of folds.

By default the tuner uses `predict_proba` when available and falls back
to `decision_function` for classifiers such as `RidgeClassifier`. Set
`response_method="decision_function"` to tune a margin explicitly.
The fitted cutoff stays on the scale used during validation. With
`store_cv_results=True`, compare `cv_results_["scores"]` against
`cv_results_["thresholds"]` to see which other cutoffs scored well.

Already trained a classifier? Pass it to `TunedThresholdClassifierCV`
with `cv="prefit", refit=False` and call `fit` on a separate validation
set. All those rows score the cutoffs. The tuner uses the fitted model
directly, including when only one of its two labels appears in the holdout.

### Is a decision stable within the supplied score bounds?

Rust's fitted fixed and tuned threshold classifiers can apply
`assess_intervals` to nominal scores and their caller-supplied closed
intervals. The ordinary prediction is positive at `score >= cutoff`.
The report includes that label and whether the interval has any score
below the cutoff and any score at or above it. At cutoff 0.5,
`[0.499, 0.5]` permits both decisions, while `[0.5, 0.501]` and `[0.5, 0.5]`
are stable positives. The scores and bounds must use the fitted response
scale and positive label, including for signed margins at cutoff zero.

In the [soft-vote example](../tests/threshold_intervals.rs), the exact
blend lies at 0.5. The last bit of the computed score determines the
ordinary prediction. A caller-supplied interval containing values on
both sides flags this sensitivity without changing the prediction.

## Which rows teach the probability curve?

Train a classifier on one part of the data and ask it for probabilities
on a separate holdout. Suppose the two negative rows get `0.25` and the
two positive rows get `0.75`. Platt scaling smooths the negative target
to `1 / (2 + 2)` and the positive target to `(2 + 1) / (2 + 2)`. The
reported probabilities already match those targets. The fitted sigmoid
of the **log-odds** should therefore leave even an unseen `0.6` at `0.6`.
Using the training counts, or fitting a regularized classifier on the
raw probabilities, changes this answer.

`CalibratedClassifierCV` fits one curve per binary fold and uses the
complement for the other label. With more classes it fits one curve per
class and normalizes the row before averaging across folds. Each training
fold needs every class; the holdout can lack one. The Python wrapper
prefers `predict_proba`, as in scikit-learn 1.10, and falls back to
`decision_function`. Margins go straight to the curve. Isotonic calibration
uses probabilities directly. The wrapper defaults to logistic regression;
pass the same base classifier on both sides for a paired comparison.

In Python, `ensemble=True` keeps one model per fold. `ensemble=False`
collects exactly one held-out response per row in the original row
order, calibrates those responses together and refits the base on all
rows. With six positives and six negatives, for example, the pooled
Platt targets are `7/8` and `1/8`. The final refit supplies predictions
only after the curve is fixed. For repeated measurements, pass a
group-aware splitter and `fit(X, y, groups=ids)`.

The default `"auto"` averages the fold models unless the classifier
is a `FrozenEstimator`. In that case it pools the calibration rows
and keeps the frozen fit. Use a separate calibration set that the
frozen classifier has never seen. `n_jobs` bounds concurrent fold
fits and defaults to serial execution. With a sparse-capable base
classifier, training and held-out features stay sparse.

The [wrapper checks](../tests/test_calibration.py) exercise the example,
reversed class columns, probabilities and margins. Rust's
[`CalibrationMap`](../src/calibration.rs) also accepts precomputed holdout
responses. [Lean checks the signed correction](../proofs/Coordinate.lean)
used to evaluate the smoothed loss. Run `cargo xtask reference calibration_reference`
for the independent Rust comparison.

## What if every class gets one vote?

In a one-vs-one classifier, the pairs `(10, 20)`, `(10, 30)` and
`(20, 30)` might report margins `−0.412`, `+1.382` and `−0.043`.
A positive margin favors the larger label. The winners are `10`, `30`
and `20`: a three-way tie. Subtract each margin from the smaller label's
total and add it to the larger label's. Class `30` now has the largest
total, `1.382 − 0.043 = 1.339`.

Rust and Python add `s / (3 × (|s| + 1))` to the vote count for a class
with total `s`. The adjustment breaks this tie in favor of `30`, but
[cannot reverse a one-vote lead](../proofs/Baselines.lean). A probability-only
model contributes the larger label's probability directly; its predicted
label still determines the vote. The [shared reducer](../src/multiclass/votes.rs)
consumes one pair at a time. [Compare all three decisions](../tests/test_multiclass.py)
or run `cargo xtask reference multi_reference`.

## Why keep the size of a margin?

Suppose two class codes are `(+1, −1)` and `(−1, +1)`. For scores
`(0.1, 2)` their squared distances are `9.81` and `2.21`. Replacing
both scores with `+1` would turn that clear second-class win into a tie.
[Lean checks the comparison](../proofs/Baselines.lean) for any two
ordered rational scores.

`OutputCodeClassifier` learns one binary response per bit. A margin
model uses signed words, while a probability-only model uses `0` and `1`.
With three classes and `code_size=1.5` the book has four bits, rounding
down. Duplicate words remain valid; exact ties select the first class.
The [Rust decoder](../src/multiclass.rs) compares one code word at a
time, avoiding a queries × classes × bits array. [Check the seeded
words, individual responses and final labels](../tests/test_multiclass.py).

## One pipeline per label column

A parcel can have both a route and a bin. The route numbers and bin numbers
need not match. `MultiOutputClassifier` trains one independent classifier
for each column and returns its original labels. Give it a dense Rust
`Pipeline` to fit preprocessing separately with each classifier:

```rust
use sklearn_rust::{
    array, feature_selection::VarianceThreshold, multioutput::MultiOutputClassifier,
    neighbors::KNeighborsClassifier, pipeline::Pipeline,
};

let x = array![[0., 5.], [1., 5.], [2., 5.], [3., 5.]];
let y = array![[7, 2], [7, 8], [42, 2], [42, 8]];
let vote = KNeighborsClassifier::new().with_n_neighbors(1);
let step = Pipeline::new(VarianceThreshold(0.), vote);
let fit = MultiOutputClassifier::new(step).fit(&x, &y)?;
let q = array![[0.9, 1e6], [2.2, -1e6]];
assert_eq!(fit.predict(&q)?, array![[7, 8], [42, 2]]);
```

The second sensor was constant during training. Both pipelines discard it
even when it varies on the new rows. Check each fitted selection through
`fit.estimators()[j].transformer.indices()`.

The Rust adapter exposes label prediction. `LogisticRegression`,
`RidgeClassifier`, `KNeighborsClassifier` and `DecisionTreeClassifier`
work directly as final steps. For a label-only fit function, use
[`ClassifierStep::new`](../src/pipeline/classification.rs). A pipeline
does not infer probability or margin support from its final step.

`cargo xtask reference multi_reference` checks this pattern with one
Ridge classifier per output, 32,768 training rows and 4,097 queries.
The [test](../benchmarks/tests/multi_reference.rs) compares training
masks, sorted label sets of sizes two, three and four, and all 12,291
held-out labels with scikit-learn.

## Which neighbor gets closer after scaling?

Train on `(0, 0)`, `(2, 200)`, `(4, 0)` and `(6, 200)`. Which row is
closest to **`(0, 110)`**? The first feature hardly moves compared with
the second. Give each feature one vote in units of its training standard
deviation: the two population variances are 5 and 10,000.

| Training row | Raw squared distance | Standardized squared distance |
|---|---:|---:|
| `(0, 0)` | 12,100 | **1.21** |
| `(2, 200)` | **8,104** | 4/5 + 0.81 = 1.61 |

The other two rows are farther away in the first feature. The answer
changes for every integer second reading from 101 through 119. At 120
the scaled distances tie. See `scaled_neighbor_flip` in the
[Lean proof](../proofs/Neighbors.lean) for the strict inequalities.

```rust
use sklearn_rust::{
    array, multioutput::MultiOutputRegressor, neighbors::KNeighborsRegressor,
    pipeline::{Pipeline, Standardize},
};

let x = array![[0., 0.], [2., 200.], [4., 0.], [6., 200.]];
let y = array![[1., 100.], [2., 101.], [4., 107.], [8., 103.]];
let q = array![[0., 110.]];
let one = KNeighborsRegressor::new().with_n_neighbors(1);
let raw = MultiOutputRegressor::new(one).fit(&x, &y)?;
let scaled = MultiOutputRegressor::new(Pipeline::new(Standardize, one)).fit(&x, &y)?;
assert_eq!(raw.predict(&q)?, array![[2., 101.]]);
assert_eq!(scaled.predict(&q)?, array![[1., 100.]]);
```

Here each output owns a fitted pipeline. To **share the feature scaler**
and transform the input just once, reverse the nesting:
`Pipeline::new(Standardize, MultiOutputRegressor::new(one))`.
To scale each **target** separately, wrap `one` in
`TransformedTargetRegressor::new(StandardTargetScaler, one)`. Its inverse
returns predictions in each output's original units.

Dense pipelines can also end in linear regression, Ridge, a decision
tree, an extra tree or either forest. Use
[`RegressorStep::new`](../src/pipeline/regression.rs) for a fit closure.
The [Rust tests](../tests/regressor_pipeline.rs) include a serial model
and a vote averaging tree and neighbor predictions. Run
`cargo xtask reference multi_reference` to compare the nested pipelines
with scikit-learn on 16,384 training rows and 1,025 new rows. The
[comparison](../benchmarks/tests/multi_reference.rs) checks the five
neighbor IDs in order for both targets, then compares the predictions.

## When is a label not enough?

One-vs-rest compares the strength of several binary predictions. A hard
vote needs only labels. A soft vote averages class probabilities. Use
[`WithResponses`](../src/pipeline/classification.rs) to let all three
ask the **same dense pipeline** for the responses its classifier supports:

```rust
use sklearn_rust::{
    array, ensemble::{VotingClassifier, classifier_trainer, probability_trainer},
    linear_model::LogisticRegression, multiclass::OneVsRestClassifier,
    pipeline::{Pipeline, Standardize, WithResponses},
};

let x = array![[8.], [12.]];
let y = array![7, 42];
let q = array![[9.], [11.]];
let scaled = || WithResponses(Pipeline::new(Standardize, LogisticRegression::new()));
let ovr = OneVsRestClassifier::new(scaled()).fit(&x, &y)?;
let hard = VotingClassifier::new(vec![classifier_trainer(scaled())]).fit(&x, &y)?;
let soft = VotingClassifier::soft(vec![probability_trainer(scaled())]).fit(&x, &y)?;
assert_eq!(ovr.predict(&q)?, array![7, 42]);
assert_eq!(hard.predict(&q)?, soft.predict(&q)?);
```

Each fit learns mean 10 and scale 2 from the training data. The queries
become −0.5 and +0.5. Try replacing logistic regression with
`RidgeClassifier::default()`: its margins are −⅓ and +⅓. The hard vote
and one-vs-rest still work, but the soft vote returns an error at prediction.
A signed margin doesn't tell us the probability of class 42.

The [trainer adapters](../src/ensemble/adapters.rs) also accept fit
closures. `regressor_trainer(Ridge::new(2.))` fits a new single-target
model for each call from voting or stacking. Only the boxed predictors
require `Send + Sync`; the configurations may keep serial state. See the
[classification](../tests/classifier_pipeline.rs) and
[regression](../tests/compose.rs) comparisons with explicit fits.
