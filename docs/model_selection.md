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

**Does a sparse branch make the whole result sparse?** In Python, four
different IDs give four one-hot columns with four stored entries in 16
cells. At the default `sparse_threshold=0.3`, `ColumnTransformer` chooses
CSR because `4/16 < 0.3`. Pass through a dense column of zeros and all
four of its cells count as stored: `8/20` now gives a dense result.
The fitted `sparse_output_` decision applies to later queries, even if
every ID is unknown. `FeatureUnion` returns CSR whenever any branch is
sparse. [Try the weighted, mixed and wide examples](../tests/test_full_coverage.py).

`sklearn_rust::model_selection` provides seeded stratified and grouped folds,
expanding time splits, and `GridSearchCV`. See `examples/grid_search.rs`.
Candidates are ordered configuration values; fit, predict and scoring closures
can call any native estimator, including `Pipeline::fit` and the returned
pipeline's `predict`. Fit must construct a fresh estimator on every call and
must not read validation data or retain state across calls. Preprocessing
belongs inside that closure, not before splitting.

`stratified_k_fold` requires at least one class with as many rows as
folds, and at least two rows in every observed class. The second rule
ensures that [every training fold retains every class](../proofs/Stratified.lean).
A class can still be absent from a **test** fold. The automatic splits
in stacking, classifier chains and target encoding allow singletons;
holding out the only example then removes that class from training.

Native Rust scores must be finite. Specify `Direction::Minimize` or `Maximize` explicitly;
scores are not negated. Means weight folds equally, not by test-set size.
Exact ties select the first candidate. Search returns all per-fold scores and
refits the winning configuration on the entire supplied dataset. It propagates
the first fit, prediction or scoring error rather than substituting a score.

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

Stratification uses seeded MT19937 and the crate's class allocation.
`group_k_fold` places whole groups from largest to smallest, using the seed
to order groups of equal size. The fold with the fewest rows wins, with the
lowest fold index breaking ties. [Lean checks](../proofs/Selection.lean)
that every row is held out once with its entire group, for any processing
order of the distinct groups. The difference between the largest and smallest
test sets is at most the size of the largest group. [Rust tests](../tests/grid_search.rs)
reconstruct both sides from group membership and check a late load tie.

Time splits require finite strictly increasing
timestamps, use expanding training windows and optionally exclude a gap of rows.
Equal timestamps are rejected, rather than potentially leaking simultaneous
observations. Split generators need not match other libraries' group allocation.
Custom `Split` values are checked for nonempty, disjoint, unique, in-range rows,
but their group and temporal semantics are the caller's responsibility.
[Lean checks the index scan and time-window arithmetic](../proofs/Selection.lean).
Clearing the visited indices after a valid split permits a later fold to reuse
those rows. [The held-out tests](../tests/validation_plans.rs) exercise both
reuse across folds and rejection of overlap within a fold.

Search is sequential (one fit at a time); an estimator may itself use threads.
Each fold copies selected training and validation rows, and fitted preprocessing
may allocate additional dense or sparse matrices. Peak memory is therefore
roughly one fold's copies plus one fitted model and its intermediates, in addition
to the original data and the stored split indices and scores. Refit uses the
original full dataset. For custom data types implement `SelectRows` with owned
row selection; its implementation is responsible for validating its own shape.
With feature `full`, the upstream backend remains at `model_selection::backend`.

## What does a draw buy?

With three penalties `[0.1, 1, 10]` and two intercept choices, a finite
search has six positions. A budget of six tries every combination once;
a budget of eight also tries six and the Python wrapper warns. Repeated
values still occupy distinct positions. For example, `[1, 1, 10]` gives
`1` two chances on the first draw.

Rust's `sample_parameter_indices` and both `RandomizedSearchCV` paths use
the same seeded sampler for finite grids. Pass an integer seed to compare
draws with scikit-learn. Python sorts parameter names and decodes only
the selected positions: with `alpha` first and `fit_intercept` last,
position 3 selects the second penalty and second intercept choice.
For a list of dictionaries each contributes a contiguous block. Even
`{}` contributes one position. If any Python parameter supplies `rvs`,
the search draws with replacement and spends the full budget.

**Which `1` won?** Suppose the penalties are `[1, 1, 10]` and the
draws are positions `[2, 1]`. If the second draw wins, Rust reports
`best_index = 1` and refits `sampled_indices[1] = 1`. Looking up the
winning value in the original grid would incorrectly give position 0,
which was never tried. An exact tie favors the first **draw**, here
position 2. A budget covering the grid preserves its original order.

The [sampler](../src/mt19937/sampling.rs) chooses a strategy by the
capped fraction requested. At most 1% uses rejection, keeping each
position on its first appearance. At least 99% starts with the requested
number of slots and replaces individual entries. In between, it shuffles
all positions before truncating. A small sample can therefore work on a
virtual grid too large to permute. If the required storage cannot be
reserved, the sampler returns an error (`ValueError` in Python).

[Lean checks](../proofs/Sampling.lean) the three strategies, the refit
index and the Cartesian decoding with bounded draws. Rejection needs
enough distinct draws to finish. [Rust checks](../src/model_selection/randomized.rs)
the original candidate reference on refit. [Python checks](../tests/test_cv_splits.py)
compare decoded positions with explicit products and exercise a virtual grid.

## Which Python search result gets refitted?

`GridSearchCV` and `RandomizedSearchCV` use the first **rank-one row**
of `cv_results_`. A rank is one plus the number of strictly better means.
For example:

| Candidate index | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| `mean_test_score` | NaN | 0.8 | 0.6 | 0.8 |
| `rank_test_score` | 4 | 1 | 3 | 1 |

Here `best_index_` is **1**. `best_params_` and `best_score_` come from
that row, even if another draw used the same parameters. With `refit=False`
the three attributes are still available. With `refit=True` the selected
parameters train a fresh model on all rows. A failed refit leaves the
previous fitted result in place.

An exhaustive search visits dictionaries in list order and sorts the
names inside each dictionary, just like a full-budget finite draw. For
`{"b": [0, 1], "a": [0, 1]}`, the order of `(a, b)` is `(0, 0)`,
`(0, 1)`, `(1, 0)`, `(1, 1)`. If the two middle rows tie for first,
`(0, 1)` wins. An empty dictionary contributes one candidate with the
estimator defaults. An empty list of dictionaries or values is rejected.

**NaN always ranks last.** If every mean is NaN, all ranks are one,
the first row wins and `best_score_` is NaN. Even negative infinity
outranks a missing mean. The [Python code](../python/sklearn_rust/model_selection.py)
groups NaNs directly. Replacing them by the smallest mean minus one
can fail: `−2⁵⁴ − 1` rounds back to `−2⁵⁴`. On `[NaN, +∞]`, scikit-learn
1.10.0 with NumPy 2.5.5 reported `[1, 2]`; this wrapper reports `[2, 1]`.

The [rank proofs](../proofs/SearchRanks.lean) assume the ordering of the
computed means and a stable sort. They connect the running group starts
to the reported ranks and the refit row. [Python tests](../tests/test_cv_splits.py)
count better scores directly and check which parameters received all rows.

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
not to the underlying estimator. [Stacking](bounded-folds.md#sharing-a-fold-across-models)
still needs exactly one validation prediction per row and member;
cross-fitted target encoding also requires complementary training sets.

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

## Which targets can change an encoding?

Suppose two red rows are held out together. The remaining rows are blue
with targets `2` and `8`. Both red rows get `5`, even if their own targets
are `100` and `200`: red is absent from the training set. An explicit
vocabulary that excludes red gives the same fallback. The returned
`TargetEncoder` map fits **all** rows for future queries. With automatic
categories and `smooth: Some(0.)`, it would encode a new red row as `150`.

The [fold-exclusion proof](../proofs/TargetEncoding.lean) fixes the fold
IDs, categories, target type and class order. Under those conditions,
changing an entire held-out fold's targets leaves its training features
unchanged whenever both fits succeed. Recomputing a stratified split or
redetecting the classes can change those conditions. A class present
only in the held fold keeps its column in a multiclass encoding, with
training probability zero.

The [Rust implementation](../src/preprocessing/target.rs) combines summaries
before and after the held fold, both for the prior and within each category.
This avoids subtracting rounded totals. A direct refit can round differently.
For adaptive smoothing, a positive scatter whose variance rounds to zero
still supplies a weight. If a required scatter overflows, fitting reports
`target moments overflow`. The [tests](../tests/target_encoding.rs) exercise
both limits alongside independent refits.

## Can reversing a threshold list change the winner?

Suppose the validation probabilities are 0.2 and 0.8, and only the
second row is positive. Cutoffs `[0.99, 0.5, 0.01]` give accuracies
`[0.5, 1, 0.5]` using `probability >= cutoff`. Reversing the list
must still select 0.5. For an exact tie, the first maximum wins.

For fixed scores, [Lean proves the first-best rule](../proofs/Selection.lean)
and that two inclusive cutoffs `lo ≤ hi` give identical predictions exactly
when no response falls in `[lo, hi)`. Raising the cutoff changes the label
at `lo` but keeps `hi` positive. [The Rust test](../tests/grid_search.rs)
tries all six orders in both scoring directions with the smaller label positive.

Python `TunedThresholdClassifierCV` averages scores at each supplied
cutoff, giving each fold equal weight. This deliberately differs from
scikit-learn 1.10.0, whose interpolation assumes ascending cutoffs even
for an explicit list. With an integer count, different folds can have
different probability ranges, so interpolation onto a common grid is
still needed. [Try the six permutations and the holdout checks](../tests/test_cv_splits.py).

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

For example, if the global classes are `[11, 37]` and the classifier
reports `[37, 11]`, the first of two probability columns belongs to 37.
A single binary response instead describes the second local label, 11.
For the curve for 37, use `1 − p` for a probability or `−s` for a margin.
The [column proof](../proofs/ClassColumns.lean) checks this reversal in
exact arithmetic and the placement of full response rows. With three
classes and only two on the holdout, all three response columns still
go to their respective curves. A missing **training** label rejects
the split before fitting that base classifier. [Stacking](bounded-folds.md#which-class-owns-a-probability-column)
can instead fill the absent column with zeros.

The [wrapper checks](../tests/test_calibration.py) exercise the example,
probabilities and margins. [Class-order tests](../tests/test_class_columns.py)
also check permutations, binary reversal and incomplete holdouts. Rust's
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
