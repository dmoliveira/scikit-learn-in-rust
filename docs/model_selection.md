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
cover the estimator's `score` call. Both are reported in seconds, as
means and population deviations. `refit_time_` covers the final full-data
fit. With `refit=False` the table is available without a prediction
model or refit time. [Compare the two searches with scikit-learn](../tests/test_search_results.py).

With `refit=True`, the search exposes the winner's `n_features_in_` and,
for a classifier, `classes_`. You can pass the search to a threshold tuner:
it uses the winner's probabilities or decision margins in each outer fold.

Both searches accept sparse features when the estimator does. A custom
splitter sees your original sparse format. The search then uses CSR to
select training and validation rows and to refit the winner. For a model
such as `KMeans`, call `search.fit(X)` and `search.score(X)` without a
target. The [sparse and grouped examples](../tests/test_native_cv.py)
check the individual fold scores against a dense reference.

For a precomputed kernel, pass the square training matrix to `fit`.
For `KernelRidge(kernel="precomputed")` or a pipeline starting with
`KernelCenterer`, each fold trains on
`K[train][:, train]` and scores on `K[test][:, train]`. Both blocks
use the same training columns in the same order. After refitting,
predict with a rectangular matrix that compares each new row to all
training rows. [The nested search example](../tests/test_native_cv.py)
checks that the outer and inner folds both respect those columns.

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
fresh generator on refit. A splitter receives `X`, `y` and, if provided,
`groups` before native label encoding. For example, keep each store in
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

## Can reversing a threshold list change the winner?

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

If the base classifier accepts sparse features, pass a SciPy sparse
matrix or array to `fit`, `predict` or `predict_proba`. A custom splitter
sees the original format. The classifier receives CSR rows, and only
the responses need a dense table with one or two binary columns or one
column per class.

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
