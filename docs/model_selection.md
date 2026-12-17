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
The fitted decision reported by `sparse_output_` applies to later queries,
even if every ID is unknown. A zero-width result is dense. `FeatureUnion`
instead returns CSR whenever any active branch is sparse, including one
of width zero. [Try the mixed and wide examples](../tests/test_full_coverage.py).

**Why can a sparse result contain fewer entries than the cutoff counted?**
Suppose one row has eight columns, with `100` and `60` stored at the same
position and an explicit zero elsewhere. The density for fitting is `3/8`.
A threshold of `3/8` gives dense output; `0.4` gives CSR. Either way,
assembly sums the repeated entries to **160**, even if both were stored
as signed bytes. The CSR result has two stored positions, including the
zero. [Check the cutoff and sums](../tests/test_branch_storage.py).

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

### Which branch owns a column?

Suppose two branches return zero and two columns during fitting. If each
returns one on a query, the total still matches but the first column has
changed owners. Both composers check **each** width, including inside a
[nested Rust union](../tests/composition.rs). Python checks the number of
feature names for each branch too. A callback that swaps two features
within one block must still supply their names in the right order.

For Python `ColumnTransformer`, use the same slice for values and labels:

```python
from sklearn_rust import ColumnTransformer

columns = ColumnTransformer([
    ("pair", "passthrough", [-1, 0]),
    ("hide", "drop", [1]),
], remainder="passthrough").fit([[10, 20, 30, 40]])
pair = columns.output_indices_["pair"]
assert columns.transform([[1, 2, 3, 4]])[:, pair].tolist() == [[4, 1]]
assert columns.get_feature_names_out()[pair].tolist() == ["pair__x3", "pair__x0"]
assert columns.output_indices_["remainder"] == slice(2, 3)
```

Dropped branches, empty selections and an unused remainder get `slice(0, 0)`.
An active encoder dropping its only category after `pair` gets `slice(2, 2)`.
Both slices recover an empty block. Rust `output_indices()` returns half-open
ranges in declaration order, local to the current node. A branch's entire
width advances the next start, even when [CSR stores no entries](../tests/mixed_pipeline.rs)
for that branch in a row.

Python `FeatureUnion` keeps fitted copies in `transformer_list_`. Changes to
templates or weights apply on refit. `fit` calls each fitted transform on
the training inputs to measure its width. `fit_transform` measures the
returned training block directly, including cross-fitted values. An in-place
scaler receives a separate dense or sparse array so a passthrough branch
still returns the original features.

**Can an unrelated column change a category?** Consider the rows
`[[2**53, 0.25], [2**53 + 1, 0.75]]`. Converting both columns to double
precision first gives the same ID twice. Pass the rows directly to Python
`ColumnTransformer` or use a table with an integer ID column. The transformer
selects the original cells before choosing storage for the branch. An array
that has already rounded the IDs cannot tell them apart.
[Try the same selection in the remainder](../tests/test_column_transformer.py).

Weights apply to the sum at each sparse coordinate. A zero weight keeps
the branch's columns, so a following passthrough still starts in the same
place. Integer weights widen integer storage when needed. A product outside
the available 64-bit ranges, or a join that would round an integer ID to a
different value, raises an error. The [placement proof](../proofs/BranchStorage.lean)
uses exact arithmetic; the [Python checks](../benchmarks/check_branch_storage.py)
also cover cancellation, narrow thresholds and mixed dtypes.
Checking only the smallest and largest ID would miss the problem in
`[2**53, 2**53 + 1, 2**53 + 2]`: both endpoints fit, but the middle
value does not. The [bit test](../proofs/BranchKeys.lean) checks how many
low bits must be zero for each integer product.

Both Python composers give supervised branches private targets. If a
branch centers `[1, 2, 3]` in place, the next branch still sees a mean
of **2**. This also holds for a transformer fitted on remaining columns.
Editing a selector in `transformers_`, rearranging the fitted lists or
overwriting the reported storage choice does not redirect queries, feature
names or column recovery. The fitted transformer objects themselves are shared.
Changing a frozen template affects the next successful fit, including
when the frozen step is [inside a pipeline](../tests/test_frozen_composition.py).

**Can I get the original inputs back?** Inspect `lineage_` in Python or
`lineage()` in Rust for the fitted output slices. [Try two cities with
identical indicators](research/lineage.md#which-city-was-it). Request partial
recovery explicitly to see which values were lost. For changes to **rows**,
use Rust [`Rows::fit_resample`](research/lineage.md#what-if-a-step-changes-rows)
after splitting so validation keeps its original IDs, groups and weights.

### Training and validation

**What does freezing a scaler preserve?** A scaler trained on `0, …, 5`
subtracts **2.5**. Feed a pipeline `100, …, 105`. An ordinary scaler
learns **102.5**, but a Python `FrozenEstimator` must keep subtracting
**2.5**. Call `transform` on the frozen step. The pipeline can still use
`fit_transform`: it calls the frozen step's no-op `fit` and then
`transform`. A supervised encoder with its own `fit_transform` still
returns cross-fitted training values. See the [composition tests](../tests/test_frozen_composition.py).

Only freeze a mapping learned independently of your validation rows.
Otherwise its stored statistics can leak information into every fold.

`sklearn_rust::model_selection` provides seeded stratified and grouped folds,
expanding and fixed-width time splits, and `GridSearchCV`. See `examples/grid_search.rs`.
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

**Why process classes in first-seen order?** Suppose the first nine
examples of one class take turns across five folds. The next three
examples of a second class get turns `4, 0, 1`. Sort those IDs before
assigning them in row order: `0, 1, 4`. Restarting at zero would assign
`0, 1, 2`. Sorting the class labels themselves could also change who
goes first.

The [Python splitter](../python/sklearn_rust/model_selection.py) makes
one stable sort by label, then visits the resulting runs by their first
row. It only needs one class's allocation at a time. On 32,768 rows
with 1,024 classes and 1,024 folds, peak Python-traced allocation fell
from 17.75 MB to 0.83 MB. The [proof](../proofs/ClassRuns.lean) matches
the row and ID sequence to the native allocator, including the input
to each optional shuffle. The [comparison](../benchmarks/check_target_folds.py)
uses individual swap indices to check the NumPy shuffles separately.

Native Rust scores must be finite. Specify `Direction::Minimize` or `Maximize` explicitly;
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
divide after adding. If the next addition overflows, the [reducer](../src/reduction.rs)
halves the running sum, its correction and the units of incoming scores
together. It restores the original units after division. The stored
scores stay in caller order. Lean checks the [exact margin under
permutations](../proofs/Baselines.lean) and the [changes of units](../proofs/FoldMeans.lean)
assuming exact residual arithmetic. [Rust exercises all six orders](../tests/grid_search.rs).
Compensation reduces rounding error but cannot guarantee exact sums for every input.

Stratification uses seeded MT19937 and the crate's class allocation.
`group_k_fold` places whole groups from largest to smallest, using the seed
to order groups of equal size. The fold with the fewest rows wins, with the
lowest fold index breaking ties. [Lean checks](../proofs/Selection.lean)
that every row is held out once with its entire group, for any processing
order of the distinct groups. The difference between the largest and smallest
test sets is at most the size of the largest group. [Rust tests](../tests/grid_search.rs)
reconstruct both sides from group membership and check a late load tie.

Time splits require finite strictly increasing
timestamps and can exclude a gap of rows. `time_series_split` expands the
training window; `walk_forward` keeps its width fixed.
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

Try changing the fold count in the [Ridge experiment](../BENCHMARKS.md#what-does-an-integer-cv-search-keep-in-memory).
Which grows with the number of folds: bytes held by the plan, bytes
generated in one traversal, or both?

### Can one byte per row describe 256 folds?

Yes, for automatic stratified classification in Python. Store just the
number of the test fold for each row. To replay fold `f`, take positions
with IDs different from `f` for training and the remaining positions for
testing. Both lists are in original row order. Every row already has a
destination, so all 256 values of a byte are available. Fold 257 needs
two bytes per row.

| Rows | Folds | Keeping every pair | Keeping the IDs | Generated per traversal |
|---:|---:|---:|---:|---:|
| 8,192 | 5 | 320 KiB | 8 KiB | 320 KiB |
| 8,192 | 128 | 8 MiB | 8 KiB | 8 MiB |
| 32,768 | 256 | 64 MiB | 32 KiB | 64 MiB |

These are index payloads on a 64-bit machine. The [comparison](../benchmarks/check_fold_replay.py)
also checks row order. In the last case peak Python-traced allocation
during preparation fell from 67,733,368 to 805,872 bytes. Each traversal
still scans the IDs for each fold and builds fresh pairs.

**Why keep external splits?** Suppose a splitter yields training rows
`[4, 2, 0]` and test rows `[1, 3]`. A mask would silently change the
training order to `[0, 2, 4]`. [Lean checks](../proofs/FoldReplay.lean)
that on a complementary partition, replay preserves every list exactly
when the IDs fit and both sides of every fold are strictly increasing.
An external splitter may also [omit rows](#when-a-fold-leaves-rows-out)
or reuse a buffer, so the search captures each side as supplied.

## When do identical labels lead to different folds?

For Python searches and feature selectors with integer `cv`, the
classifier tag alone does not select stratification. The **input
representation of `y`** matters too. With four zeros followed by four
ones and `cv=2`:

| Input | First test rows | Second test rows |
|---|---|---|
| Integer array | `0, 1, 4, 5` | `2, 3, 6, 7` |
| Numeric `object` array | `0, 1, 2, 3` | `4, 5, 6, 7` |

In the second case, scikit-learn's `check_cv` does not recognize the
objects as discrete labels. It uses ordinary folds. Object strings do
qualify for stratification. For floating responses the check converts to
`int64` and back to the original precision. Even `1.e32`, which has no
fractional part, fails that test.

Here is how this can change a winner. Score one candidate by agreement
with the first training label and the other by disagreement. The integer
array gives `[0.5, 0.5]`, so the first wins. The boxed numbers give
`[0, 1]`, so the second wins. [Tests](../tests/test_cv_splits.py) exercise
both searches and two feature selectors. An [independent comparison](../benchmarks/check_fold_routes.py)
uses the reference splits, sorts neighbors by distance and counts the votes.

Calibration, stacking and threshold tuning have already validated a
discrete class axis. They can use its integer positions for automatic
stratification, including exact integer labels beyond 64 bits. External
splitters receive the original labels. The [class grouping proof](../proofs/ClassRuns.lean)
shows precisely what compact positions preserve: the ordered groups
agree if and only if every pair of rows still agrees on label equality.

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

### Which rows own the kernel columns?

Suppose a fold trains on rows `[4, 1, 3]` and scores row `2`. The first
active step of each Python candidate determines which columns to supply:

| First step | Training input | Scoring input |
|---|---|---|
| `KernelRidge(kernel="precomputed")` or `KernelCenterer` learning from this fold | `K[train][:, train]` | `K[[2]][:, [4, 1, 3]]` |
| A frozen model trained on seven references | `K[train, :]` | All seven entries of `K[[2], :]` |
| Ordinary feature input | `X[train, :]` | `X[[2], :]` |

A trainable precomputed kernel needs a square matrix at `fit`. After the
full refit, prediction uses one column per training row. A frozen model
uses its **original** references throughout. A batch comparing seven new
rows to seven references happens to be square; it still needs all seven
columns. Disabled steps and nested passthrough pipelines consume no input.
The [fold tests](../tests/test_native_cv.py) check both searches and
threshold tuning. [Frozen centering](../tests/test_frozen_composition.py)
also works inside scikit-learn cross-validation.

When nesting searches, choose a template and candidates with the same
input convention. The outer splitter sees only the template. Inner
training positions `[2, 0]` in that first example select original
columns `[3, 4]` for a trainable kernel. A frozen one keeps all seven.
Also check for duplicate training rows: if the outer list is `[4, 1, 4]`,
inner positions `0` and `2` refer to the same sample. [Lean checks](../proofs/FoldColumns.lean)
that every disjoint inner split stays disjoint in the source exactly
when the outer training list has no repeats.

### Was the default supplied or omitted?

`{}` and `{"alpha": 1.0}` can fit the same Ridge model. Only the second
row supplies `alpha`. To reconstruct either dictionary, read the outer
mask separately from the value:

```python
from sklearn_rust import GridSearchCV, Ridge

search = GridSearchCV(Ridge(), [{}, {"alpha": [1.0]}], cv=2)
result = search.fit([[0], [1], [2], [3]], [0, 2, 4, 6]).cv_results_

def candidate(i):
    return {key.removeprefix("param_"): col.data[i]
            for key, col in result.items()
            if key.startswith("param_") and not col.mask[i]}

assert result["param_alpha"].mask.tolist() == [True, False]
assert [candidate(i) for i in range(len(result["params"]))] == result["params"]
```

A supplied `None` or masked array still occupies one **present** cell.
For mixed types, read the object column directly: `1` and `1.0` can mean a
count and a fraction. In a grid containing `2**53 + 1` and `0.5`, the
scikit-learn 1.10.0 result column rounded the integer down to `2**53`
even though the selected dictionary kept the integer. This wrapper keeps
both values. Homogeneous Python integers use signed or unsigned 64-bit
storage when all entries fit, and objects otherwise.
[Lean checks](../proofs/ParameterTable.lean) recovery up to key order;
the [Python cases](../tests/test_search_results.py) exercise NumPy storage.

### Which step gets the setting?

In a single candidate, `steps`, `line` and `line__alpha` can replace a
pipeline's entire layout, fill one slot and configure that replacement.
The old pipeline need not even have a step called `line`:

```python
from sklearn_rust import GridSearchCV, Pipeline, Ridge

template = Pipeline([("old", Ridge())])
steps = [["line", "passthrough"]]
grid = {"line__alpha": [0.25, 10.0], "line": [Ridge()], "steps": [steps]}
search = GridSearchCV(template, grid, cv=3).fit([[i] for i in range(6)], [0, 2, 4, 6, 8, 10])
line = search.best_estimator_.named_steps["line"]
assert line.alpha == search.best_params_["line__alpha"] == 0.25
assert steps == [["line", "passthrough"]]
```

The Python wrappers apply constructor fields first, then named replacements
in declaration order, then nested settings. This repeats inside each
replacement. Reordering keys **within a candidate** gives the same
[destinations](../proofs/NestedParams.lean) for independent steps. Reordering
the candidates can still break a tie differently. Lists and tuples work as
entries in `steps`, `transformer_list`, `transformers` and `estimators`.
Replacing a branch in `ColumnTransformer` keeps its selector. Category
pairs are data and never introduce step names.

Use names without `__`. A [single trailing underscore](../proofs/ParameterKeys.lean)
works when the shorter name is absent: `line___alpha` sets `alpha` on
`line_`. If both `line` and `line_` exist, the first split wins and
`line` receives `_alpha`. Choose distinct prefixes to avoid that overlap.

**What if two steps share a frozen model?** Each fold and refit gets
its own wrapper for each occurrence. The trained model inside can still
be shared. Setting `b__estimator` in one candidate cannot redirect step
`a`, a later candidate using defaults, or an earlier fitted winner.
Supply a `FrozenEstimator` to reuse a fitted replacement; an ordinary
estimator in the grid supplies constructor settings. [Lean checks the
isolation condition](../proofs/FrozenSlots.lean) for fixed model references.
[Python tests](../tests/test_frozen_composition.py) exercise both wrapper
implementations and a sampler that reuses a single wrapper.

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

`GridSearchCV` and `RandomizedSearchCV` use the estimator's own `score`.
For weighted validation it must declare a `sample_weight` keyword. If
that name is absent, search warns once and scores without weights.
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
Each dictionary contributes a contiguous block. Even `{}` contributes
one position, using the estimator defaults. An empty list of dictionaries
or values is rejected.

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
The wrapper saves each `rvs` result before asking for the next key.
For instance, a sampler that repeatedly fills one array with `24, 3, 56,
72, 0, 21` must score those six settings. Waiting until all draws finish
would score `21` six times. Finite grid entries remain the supplied
templates; each fold and refit trains a fresh estimator.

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
not to the underlying estimator. [Stacking](bounded-folds.md#sharing-a-fold-across-models)
still needs exactly one validation prediction per row and member;
cross-fitted target encoding also requires complementary training sets.

**When do the training values become fixed?** The eleven CV estimators
in the table capture the solver inputs and options before reading an
external plan. A splitter still receives the original Python objects,
so its writes are visible to the caller and can influence the indices
it yields. They cannot replace the data used to score those indices
or refit the winner. Integer plans need no extra copy for a splitter.

For example, train `RidgeCV` on rows 0–2 and validate on 3–5, with
`x = y = [0, 1, 2, 0, 1, 2, 2]`. Penalties 1 and 2 score `8/9` and
`3/4`. What if the generator clears `y[6]` as it finishes? Neither
score can reveal that change. Reading the cleared target at refit
would move the slope from `34/41` to `22/41`. The [regression test](../tests/test_native_cv.py)
checks the original slope and intercept `8/41`. [Lean](../proofs/SplitInputs.lean)
characterizes which physical cells have to be saved, including views
that share storage with weights or settings.

**When does a fold become fixed?** A splitter can fill the same two work
arrays on each iteration. We snapshot both sides before requesting the
next pair. Otherwise two complementary folds could silently become two
copies of the last one. In the [six-row Ridge example](../tests/test_native_cv.py),
that changes the selected penalty from `10` to `0.1`. Scikit-learn 1.10.0
also retains the reused buffers in its search wrapper, so the comparison
passes it independent copies. Python keeps masks as masks and preserves
integer index widths; native estimators copy into their Rust split plan.

The **pair itself** can be an iterator. This one uses a single array:

```python
import numpy as np

def split():
    rows = np.arange(3)
    yield rows           # train on 0, 1, 2
    rows += 3
    yield rows           # test on 3, 4, 5
    rows.fill(0)
```

`train, test = split()` requests a third item to check the length. By
then, **both** names refer to three zeros. The [split reader](../python/sklearn_rust/model_selection.py)
copies each yield before asking for the next. For an ordinary tuple,
list or NumPy array the [native binding](../bindings/src/folds.rs) can
copy both sides together before advancing the outer iterator.
[Lean](../proofs/SplitSnapshots.lean) checks when that shortcut is valid,
which fold each candidate sees and why fixed fold summaries can be reused
when [refining a covariance grid](../src/covariance/graphical.rs).

Try the [native checks](../tests/validation_plans.rs), [Python comparisons](../tests/test_native_cv.py)
and `cargo xtask reference selection_reference`. The reference compares
weighted sparse Lasso paths with scikit-learn on grouped and gapped rows.

## Can an unused weight change the winner?

Train a Lasso slope without an intercept on `(-1, -1)` and `(1, 1)`.
For penalties below one the slope is `1 − alpha`. Validate at `x = 1`
against targets `0` and `0.75` with equal weights. The midpoint prediction
`0.375` wins:

| `alpha` | Prediction | Validation MSE |
|---:|---:|---:|
| 0.625 | 0.375 | 0.140625 |
| 0.500 | 0.500 | 0.156250 |

Now give the training rows weight `1`, the validation rows `3e-16` and a
fifth row outside both lists weight `1e308`. Scaling all five weights
together used to round the two errors to `0.2` and `0.1`, reversing the
winner. The [coordinate paths](../src/linear_model/coordinate/cv.rs)
check the sign of every weight, then normalize each side from its own
original entries. All nonzero weights must have the same sign, and each
side must contain at least one. The fifth row still affects the refit.

For several responses, divide the weighted sum of squared residuals by
the validation mass **times the number of responses**. A residual can
overflow when squared even though its weighted share fits. In those
cases the scorer applies the square roots of the weight and scale
separately and divides before the final multiplication. Ordinary rows
and these exceptional terms use the same denominator.

[Lean checks the row order and path resets](../proofs/IndexedTraining.lean)
for fixed grids and deterministic solver steps, and the [weight identities](../proofs/FoldWeights.lean)
in exact arithmetic. The [numerical tests](../tests/validation_plans.rs)
include a zero-weight outlier and a nonzero weight too small to survive
direct division by the largest one.

For `RidgeCV` with validation folds, a tiny weight can matter in **both**
the squared loss and the R² denominator. In this [two-row example](sample-weights.md#can-reversing-a-validation-pair-change-the-penalty),
losing just the denominator used to pick 3 instead of 1. The analytic
leave-one-out path uses a different criterion.

## Which penalty wins a tie?

Consider this [logistic validation fold](../tests/logistic_cv.rs). Both axes
are in the order supplied to the estimator. The cells are accuracies:

| `l1_ratio` | `alpha = 2` | `alpha = 0.5` |
|---|---:|---:|
| 1 | 0 | 1 |
| 0 | 1 | 1 |

Reading across the first row finds a perfect score at `alpha = 0.5`.
`LogisticRegressionCV` chooses **`alpha = 2`, `l1_ratio = 0`** instead.
An earlier penalty position takes precedence over an earlier ratio.
With `refit=True` the aggregate scan visits penalties first. With
`refit=False` the solver visits ratios first, replacing the current
winner on a tie if the new pair of indices is earlier. It averages the
winning coefficients, intercepts, penalties and ratios across folds.
The [two scans agree](../proofs/PathWinners.lean) on the same score table.
Different folds can have different winners.

`ElasticNetCV` and `MultiTaskElasticNetCV` give the **ratio** position
priority when mean errors tie. `LarsCV` and `LassoLarsCV` use the first
minimum in ascending penalty order. `OrthogonalMatchingPursuitCV` chooses
the smallest minimizing budget reached by every fold. If any training
path has no steps, [the common budget is zero](../tests/pursuit.rs).

**Can every candidate lose?** Repeat a Lasso holdout eight times with
residuals `1e154` and `8e153` at two penalties. Their mean squared errors
are `1e308` and `6.4e307`. Both sums overflow, but the second penalty
clearly wins. These [regression paths](../tests/validation_plans.rs) use
the scaled fold mean. Logistic refitting normally compares score totals;
if a total overflows, it switches **all** candidates to mean scores.
This handles overflow across finite folds. It still matters whether each
fold can compute a finite loss.

## Which graphical penalties can win?

`GraphicalLassoCV` reports one more row than it searches. Here the
empirical covariance scores **better** than either penalized fit:

```python
import numpy as np
from sklearn_rust import GraphicalLassoCV

block = [[1., 1.5], [1., -.5], [-1., .5], [-1., -1.5]]
fit = GraphicalLassoCV(alphas=[2., 3.], cv=2).fit(np.tile(block, (2, 1)))
assert fit.cv_results_["alphas"].tolist() == [3., 2., 0.]
assert fit.cv_results_["mean_test_score"].round(4).tolist() == [-2.9494, -2.9494, -2.8379]
assert fit.alpha_ == 2.
```

Zero is a comparison only. Among finite candidate means, a tie goes to
the **smallest positive penalty**, then to its most recent evaluation.
The [implementation](../src/covariance/graphical.rs) keeps each evaluation
with its own fold scores: the same penalty can have different warm starts.
The reported means use the same [scaled reduction](../src/reduction.rs)
as the selection scan. A failed solve contributes `-inf`. If no candidate
has a finite mean, the search fails.

With an integer grid size, each round adds candidates to the previous
ones. In descending penalty order, refine between the winner's two
neighbors. If the winner is first or has no finite score to its right,
use the winner itself for the upper end. If it is last, extend down to
one hundredth of its value, with the smallest positive float as a floor.
A failed neighbor can still supply an endpoint.

The [ordering proof](../proofs/AdaptiveGrid.lean) fixes the evaluated
penalties and score comparisons. Two nearly equal evaluations can swap
positions or change which score is larger after rounding. Even when both
searches choose almost the same penalty, their next intervals can differ.
See the [direct ranking checks](../src/covariance/graphical/tests.rs) and
[likelihood comparisons](../tests/test_covariance.py).

## Can a shared penalty win without winning a column?

Yes. Take eight rows with one feature `x = [1, 1, −1, −1]` repeated
twice, no intercept, and two responses: `x` itself and alternating
`1.5, −1.5`. Here are the leave-one-out losses from [RidgeCV](../tests/ridge.rs),
rounded for display:

| `alpha` | First response | Second response | Shared mean |
|---:|---:|---:|---:|
| 16 | 0.484 | **2.450** | 1.467 |
| 4 | 0.132 | 2.678 | **1.405** |
| 1 | **0.016** | 2.848 | 1.432 |

`alpha_per_target=True` picks `[1, 16]`. The default shared fit picks
`4`. If the second response is all zeros it ties everywhere, so its
separate winner remains `16`. The shared fit can then choose `1` at
no extra cost.

Each stored entry is the weighted squared error for one omitted row,
response and penalty. A zero-weight row contributes zero and still
counts in the denominator. [Lean](../proofs/DeletedScores.lean) shows
when skipping those rows gives the same exact mean as reading the whole
array, and when separate penalties improve on a shared one. The proof
starts with the deletion losses. [Rust checks](../tests/ridge.rs)
compare them to individual refits, including on sparse designs.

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

For an external split, `TargetEncoder` captures the training buffers
before consuming the split iterator. A splitter can reuse its copies of
`X`, `y` and `groups` as scratch. It still controls which rows are held
out. The [two native sorts](../proofs/TargetCells.lean) visit each
category in the same fold and row order as filtering the global sort.
The [saved table](fitted-state.md#which-target-table-gets-saved) keeps
the estimates from the forward scan over all folds.

**Why does the encoder reject a gap?** Give the red and blue rows above
the indices `0, 1` and `2, 3`. These two pairs assign fold IDs
`[0, 0, 1, 1]`:

```python
from sklearn_rust import TargetEncoder

colors = [["red"], ["red"], ["blue"], ["blue"]]
folds = iter([([3, 2], [0, 1]), ([0, 1], [False, False, True, True])])
encoder = TargetEncoder(cv=folds, target_type="continuous", smooth=0.)
held = encoder.fit_transform(colors, [100, 200, 2, 8])
assert held[:, 0].tolist() == [5, 5, 150, 150]
assert encoder.transform([["red"]])[0, 0] == 150
```

Reversing `[3, 2]` has no effect. But if you supply just `[3]`, the
training mean should be **8**. The same IDs would still bring back both
blue rows and give **5**. To prevent that, the [reader](../proofs/TargetSplits.lean)
checks that every pair uses each row exactly once and that the validation
sides together do too. It rejects an invalid pair before requesting the
next one. Missing final coverage can only be detected at exhaustion.

This takes one fold ID and one reusable Boolean per row, plus space
for the current pair. Each side can be a mask or integer indices. The
[refit proof](../proofs/TargetRefits.lean) connects those indices to the
actual training rows of each class column in exact arithmetic. [Run the
comparison](../benchmarks/check_target_splits.py) with a generator that
overwrites both buffers.

### Which rows does the shuffle move?

With seven rows, three folds and `random_state=73`, an automatic
continuous-target split uses the following permutation:

| Fold | Positions in the permutation | Held-out row numbers |
|---|---|---|
| 0 | 0, 1, 2 | 4, 1, 3 |
| 1 | 3, 4 | 0, 5 |
| 2 | 5, 6 | 2, 6 |

Read the IDs in **original row order**: `[1, 0, 2, 0, 0, 1, 2]`.
For row 4 the prior and category estimates can use only rows
`0, 5, 2, 6`. Moving row 4 within the first block changes neither
the IDs nor the order of the reductions. [Lean](../proofs/TargetFolds.lean)
connects these blocks to the complementary-pair reader for every
permutation. For a discrete classification response, the rows stay in
place and the encoder shuffles the allocated IDs within each class.
Specifying `target_type="binary"` for two fractional values still uses
ordinary folds: the split decision precedes binary coding.

The same distinction applies to [numeric objects](#when-do-identical-labels-lead-to-different-folds).
With one constant feature, `target_type="binary"`, `cv=2` and
`shuffle=False`, the response `[0, 0, 1, 1]` yields four `0.5` values
as an integer array, but `[1, 1, 0, 0]` as a numeric object array.
The fitted class keys and the prediction for a new row agree. In
`target_type="auto"` this library also accepts exact boxed numeric
labels that scikit-learn 1.10.0 treats as an unknown target type.

An integer seed starts from the same state on every call. A shared
`RandomState` or NumPy's global stream advances by the actual shuffles.
For example, use `X = (np.arange(22) % 4)[:, None]`, `y = np.arange(22) + .25`,
five folds and `np.random.RandomState(73)`. Drawing one seed to start a
second generator used to give `12.112765` for row zero. The direct
shuffle gives `10.387928` and leaves `2110012978` as the next unsigned
32-bit draw, matching scikit-learn. Plain `fit` uses no shuffle. With an
explicit split, only the splitter needs to draw.

For `n` rows, an ordinary shuffle makes `n−1` bounded requests. Shuffling
within `C` classes makes `n−C`; each singleton contributes zero. A
failed class-size check makes none. The [stateful proof](../proofs/TargetStream.lean)
composes two successive calls and connects each requested bound to
the swap that uses its answer. The number of generator words can be
larger: a single bounded request can discard several words.

The [successive-fit comparison](../benchmarks/check_target_streams.py)
checks the returned values, the full-data lookup and the complete NumPy
state after each fit. The [permutation checks](../benchmarks/check_target_folds.py)
include uneven blocks, one-row holdouts and repeated destinations.

**Why test the fitted map too?** With two consecutive folds, let the first
two keys be `k = 2**53` and `k + 1` and the last two both be `0`. Give the
rows targets `[0, 6, 12, 18]`. Use `target_type="continuous"`, `cv=2`,
`shuffle=False` and `smooth=0`. The held-out values
are `[15, 15, 3, 3]` even if a conversion merges the first two keys:
neither ever sees the other in training. On future queries the correct
answers for the first two keys are **0 and 6**. Merging them gives **3
for both**. An unseen key instead gets the full mean, **9**.

The Python encoder uses compact positions for keys at risk of rounding.
[Lean](../proofs/BranchKeys.lean) shows why all unknown keys can share a
miss code without changing a known key's training rows or the fallback.
On a numeric fit, `"1"` is still a miss even when `1` is known, and
`None` cannot take the value fitted for `NaN`. For example, with numeric
keys `[0, 1, NaN]`, targets `[0, 3, 12]` and no smoothing, those two
misses both give **5**, while `1` and `NaN` give **3** and **12**.
[Independent refits](../benchmarks/check_branch_keys.py) check both answers
against the original source cells.

For continuous targets the [Rust implementation](../src/preprocessing/target.rs)
combines summaries before and after the held fold, both for the prior and
within each category. This avoids subtracting rounded totals. A direct
refit can round differently.
For adaptive smoothing, a positive scatter whose variance rounds to zero
still supplies a weight. If a required scatter overflows, fitting reports
`target moments overflow`. The [tests](../tests/target_encoding.rs) exercise
both limits alongside independent refits.

### Can a class disappear from just one category?

Yes. Train on `(red, 0)` and `(blue, 1)` and hold out `(red, 1)` and
`(blue, 0)`. Red and class 1 both occur in training, but **never together**.
The held red row gets `0` for class 1 with `smooth=0` or `"auto"`.
With `smooth=1` it gets `(0 + 1/2) / (1 + 1) = 1/4`. If red itself
were missing or outside the vocabulary, all three settings would give
the training prior, `1/2`.

For complementary splits, check the validation IDs of just the rows with
that pair. **Two different IDs** suffice to keep it in every training
set. One ID tells you exactly which fold loses it. Stratification
balances whole classes. If 11 rows have class 1 and there are four folds,
the largest validation quota for that class is three. Three red ones can
all land together; four cannot. [Lean proves both directions](../proofs/TargetPairs.lean)
for arbitrary permutations of the allocated IDs. It does not assume that
every permutation occurs for some integer seed.

For classification, the encoder counts hits and rows as integers and
subtracts each held histogram before division. On `h` hits in `n` rows,
the mean is `h/n` and the sum of squared deviations is `h(n−h)/n`.
The [count proof](../proofs/TargetCounts.lean) connects both quantities
to direct refits. Four ones followed by four zeros now give exactly
`[0.5, 0.5]` in class order, so a first-maximum rule returns class 0.
An incremental mean used to put class 1 just above `0.5`.

Even a positive exact estimate can round to zero. Write `u = 2**-1074`,
the smallest positive binary64 value. In the red example, `smooth=3*u`
gives `1.5*u / (1 + 3*u)`, just below halfway between `u` and `2*u`.
The answer is `u`. Rounding the numerator first gives `2*u`.
The [integer rounding proof](../proofs/PriorUnits.lean) covers absent pairs
with positive smoothing below twice the smallest normal value. The
[comparison](../benchmarks/check_target_pairs.py) checks that boundary,
class ties and the stratified quotas against independent counts.

## Do target-encoded class columns sum to one?

With a fixed `smooth`, yes, up to rounding. With `smooth="auto"`, they
can sum to **less than one**. Each class gets a separate smoothing weight.
The columns are features; rescaling them to sum to one changes their values.

For example, train on three rows: red with class A, red with class B and
blue with class C. Red has class frequencies `[1/2, 1/2, 0]` and the prior
is `[1/3, 1/3, 1/3]`.

| Smoothing | Red: A | Red: B | Red: C | Sum |
|---|---:|---:|---:|---:|
| `0` | 1/2 | 1/2 | 0 | 1 |
| `1` | 4/9 | 4/9 | 1/9 | 1 |
| `"auto"` | 11/25 | 11/25 | 0 | **22/25** |

On the red rows, the class C indicator is always zero. Its local variance
is zero, so adaptive smoothing gives it no prior contribution. For A and
B, the local variance is `1/4` and the training variance is `2/9`. Their
ratio, `9/8`, acts as the prior count for those two classes.

For a known category with training examples, the [exact adaptive total](../proofs/TargetMass.lean)
never exceeds one. It equals one precisely when **at least one** condition holds:

- At most two classes occur in training.
- All training examples of the category have the same class.
- The category has the same class proportions as the training set.

An unknown or empty category gets the prior, which sums to one. For
`fit_transform`, apply these rules to [the rows outside the held fold](../proofs/TargetBlock.lean);
for `transform`, use the full training set. A class seen only in the held
fold has a zero column and does not count toward the two-class limit.

**Can a tiny prior matter?** With `n` examples, local mean `g`, training
mean `p` and fixed prior count `s`, the [blend](../proofs/TargetBlend.lean)
is `(n*g + s*p)/(n+s)`. For `n=1`, `g=0`, `p=1e100` and `s=2**-55`,
the answer is about `2.78e83`. Computing the prior share as `1 - n/(n+s)`
would give zero. The encoder keeps both masses. [Numerical checks](../benchmarks/check_target_blend.py)
compare held-out and later estimates with rational calculations from the original rows.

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
Multiclass members keep all their probabilities, in the stack's
[class order](bounded-folds.md#which-class-owns-a-probability-column).
See [how each member gets its training rows](bounded-folds.md#python-job-limits).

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

### Why can an automatic cutoff score differ from a direct recount?

Take two holdouts with margins `[0, 1, 2, 3]` and `[1, 2, 3, 4]`, both
with labels `[0, 1, 0, 1]`. With `thresholds=3`, each fold scores three
cutoffs spanning **its own** range. Both accuracy curves are `[.5, .5, .75]`.
On the common grid `[0, 2, 4]` the first curve stays at `.75` above `3`.
The second reaches `.75` at `4`, so **4 wins**. Rescoring both holdouts
at the three common cutoffs instead gives `[.5, .625, .625]` and selects
**2**. Supply `[0, 2, 4]` explicitly to request that second calculation.

The automatic tuner rejects a fold if `np.isclose(minimum, maximum)`.
It [interpolates](../proofs/KnotCurve.lean) linearly between adjacent
cutoffs, extends the endpoint scores beyond the fold and takes the last
score at an exact repeated location. It averages those scores with
[equal fold weights](../proofs/CutoffGrid.lean). When a finite margin span
overflows or a slope cannot be represented, the tuner uses the original
coordinates and rounds the rational result.

A custom scorer can return large signed values. For example, the mean
of `[1e308, 3, -1e308]` is `1`. To retain the `3`, the tuner adds the
aligned `float64` scores in [integer units](../proofs/CallbackMean.lean)
of `2**-1074` and divides once. The [comparison](../benchmarks/check_cutoff_grid.py)
checks the rounding and the first winning cutoff separately.

### When do two winning cutoffs disagree?

Suppose the negative rows got probabilities `0.125, 0.25` and the positive
rows got `0.5625, 0.875`. Both `0.3125` and `0.5` classify **every** row
correctly. A new row at `0.375` is positive only under the first rule.
That is why the tuner keeps the first winning **cutoff**, even when two
settings give the same validation predictions.

With ordinary cross-validation, the positive label is the second of the
two sorted target labels. With `cv="prefit"`, it is the fitted model's
`classes_[1]`. If a fold or refit reverses the columns, the tuner takes
the other probability column or negates the margin. Both threshold
wrappers compare responses on the grid's `float64` scale. For example, a
`float32` response of `0.5` is below the cutoff `0.5000000000000001` at
both validation and prediction time.

For `accuracy`, `balanced_accuracy` and `f1`, the tuner sorts the responses
once per true class per fold. Two searches count responses **strictly
below** each cutoff: true negatives and false negatives. A whole group
equal to the cutoff stays positive. [Lean checks](../proofs/ThresholdCurves.lean)
that the counts recover the scores' numerators and denominators and
preserve the first winner on an explicit grid. A [custom scorer](../tests/test_threshold_curves.py)
still receives a fresh pair of label vectors at every cutoff, including
repeated cutoffs, and must return one finite score per call.

### Can two wrong labels get a perfect score?

For `k = 2**53`, suppose the true labels are `[k, k + 1]` as signed
integers and the predictions are `[k + 1, k]` as unsigned integers.
Accuracy and balanced accuracy are both **zero**. Joining the two arrays
as `float64` would collapse both IDs and report **one** instead.

The [scorers](../python/sklearn_rust/metrics.py) compare the original keys,
including the positive key for F1. The tuner selects positions in the fitted
vocabulary before looking up the labels. [Lean](../proofs/LabelIdentity.lean)
shows that preserving hits on every possible pair requires distinct codes
for distinct keys. Exact class positions also preserve the recall counts
of every supported class and both F1 counts. With fixed responses and the
same scoring rule on those counts, the first best explicit cutoff is
unchanged. [Tests](../tests/test_label_identity.py) include both the score
and the winning cutoff.

## Which rows teach the probability curve?

Train a classifier on one part of the data and ask it for probabilities
on a separate holdout. Suppose the two negative rows get `0.25` and the
two positive rows get `0.75`. Platt scaling smooths the negative target
to `1 / (2 + 2)` and the positive target to `(2 + 1) / (2 + 2)`. The
reported probabilities already match those targets. The fitted sigmoid
of the **log-odds** should therefore leave even an unseen `0.6` at `0.6`.
Using the training counts, or fitting a regularized classifier on the
raw probabilities, changes this answer.

`CalibratedClassifierCV` uses one curve for a binary problem and the
complement for the other label. With more classes it fits one curve per
class and normalizes each row. Choose which responses teach those curves:

| `ensemble` | What gets calibrated | What predicts a new row |
|---|---|---|
| `True` (Rust default) | A separate map on each fold's holdout | The mean of the calibrated fold predictions |
| `False` | One map on all held-out responses, in original row order | One classifier refitted on all rows, paired with that map |
| `"auto"` (Python default) | Pool for a `FrozenEstimator`; otherwise fit separate maps | A frozen classifier keeps its existing fit |

Both modes check the complete split plan before training. The two sides
of each fold must be nonempty, disjoint and free of repeats. Each training
fold needs every class; its holdout can lack one. Only pooling requires
the holdouts together to contain every row exactly once.

For [automatic stratified plans](#can-one-byte-per-row-describe-256-folds)
in Python, a single histogram suffices after the split-size check. With
14 examples of one class and two of another, five folds work: the two
rare rows go to different holdouts, so each training set keeps at least
one. A singleton fails the check. The [proof](../proofs/FoldReplay.lean)
compares this rule with counting every training set individually.

The [Python wrapper](../python/sklearn_rust/calibration.py) defaults to
logistic regression. It prefers `predict_proba`, as in scikit-learn 1.10,
and falls back to `decision_function`. Margins go straight to the curve.
Isotonic calibration uses probabilities directly. A pooled fit needs the
same response method across folds and on the refit. For a precomputed
kernel, each fold uses its training columns in training order, including
at prediction time. With a frozen model, the columns still refer to its
original training set. Use separate rows to calibrate that model.

For example, if the global classes are `[11, 37]` and the classifier
reports `[37, 11]`, the first of two probability columns belongs to 37.
A single binary response instead describes the second local label, 11.
For the curve for 37, use `1 − p` for a probability or `−s` for a margin.
The [column proof](../proofs/ClassColumns.lean) checks this reversal in
exact arithmetic and the placement of full response rows. With three
classes and only two on the holdout, all three response columns still
go to their respective curves. [Stacking](bounded-folds.md#which-class-owns-a-probability-column)
can instead fill an absent training class's column with zeros.

The [wrapper checks](../tests/test_calibration.py) exercise the example,
probabilities and margins. [Class-order tests](../tests/test_class_columns.py)
also check permutations, binary reversal and incomplete holdouts. Rust's
[`CalibrationMap`](../src/calibration.rs) also accepts precomputed holdout
responses. [Lean checks the signed correction](../proofs/Coordinate.lean)
used to evaluate the smoothed loss. Run `cargo xtask reference calibration_reference`
for the independent Rust comparison.

### Why put the scores back in row order?

Suppose the targets in rows 0–3 are `[11, 37, 11, 37]`. These holdouts
arrive out of order, with the scores already oriented toward class 37:

| Training rows | Held-out rows | Scores |
|---|---|---|
| `[3, 0]` | `[2, 1]` | `[0.50, 0.25]` |
| `[1, 2]` | `[3, 0]` | `[0.75, 0.00]` |

Writing each score at its row ID gives `[0, 0.25, 0.5, 0.75]`. The
isotonic fit pools the middle two targets and returns `[0, 0.5, 0.5, 1]`.
Concatenating the batches beside the original targets would instead put
both positives at the lowest scores and fit a constant `0.5`.

The [pooled proof](../proofs/PooledCalibration.lean) traces each point to
its local row and class, then checks the single full-data refit. With fixed
folds, features, class order and a pure training procedure, changing one
target cannot change that row's held-out response. It **can** change the
curve and the refitted classifier. The [test](../tests/test_calibration.py)
also switches between one and two binary columns and reuses a response buffer.

### Can rounding change a calibrated label?

Yes. In increasing score order take the positive indicators
`[1, 1, 0, 1, 0, 0]`. Every proper prefix has more ones than zeros, so
one isotonic plateau covers all six rows. Blending intermediate averages
used to give `0.5000000000000001`, making the second label win. Keeping
the counts until the end gives `3 / 6 = 0.5`: the first label wins the tie.

The [pooling proof](../proofs/IsotonicPool.lean) checks weighted least
squares for increasing fits in exact arithmetic. With unit weights and
binary targets, comparing integer cross-products gives the same plateau
boundaries, including at tied scores. The [implementation checks](../tests/isotonic.rs)
also cover decreasing fits and the transition to general weights.

Ties can also occur **between** plateaus. For example, let `M` be the
largest finite binary64 number, with probability zero at `−M` and one at
`M`. At `M × 2⁻⁵³` the exact probability is `½ + 2⁻⁵⁴`, halfway between
`0.5` and the next larger value. Rounding to even gives `0.5`, so the
first label wins. Rounding a coordinate difference too early used to
select the other label.

The [compact table](../proofs/PlateauRead.lean) keeps the two ends of
each flat run, even when clipping joins several blocks. This preserves
all exact readings. For an interior query the implementation checks the
interpolation residual and resolves close calls by comparing exact
products at adjacent [rounding midpoints](../proofs/SegmentRound.lean).
The fast check assumes a bound on arithmetic error; the
[numerical controls](../benchmarks/check_plateau_knots.py) test the
implementation across all finite exponent fields. Weighted fits and
averages of several maps can still accumulate rounding error.

## What if every calibration curve returns zero?

Suppose the three curves from one fold report `[0, 0, 0.25]` and a second
fold reports `[0, 0, 0]` for the same query. Each fold gets one vote:

| | First class | Second class | Third class |
|---|---:|---:|---:|
| First fold, normalized | 0 | 0 | 1 |
| Second fold, uniform | 1/3 | 1/3 | 1/3 |
| Mean | 1/6 | 1/6 | 2/3 |

Normalizing the pooled values would give `[0, 0, 1]` and discard the
second fold. In general, one uniform fold guarantees every class at least
`1 / (classes × folds)` in the [exact mean](../proofs/Normalization.lean).
The [row kernel](../src/logit.rs) divides directly even for the smallest
positive total. Its reciprocal could overflow.

An absent holdout class is a different case. Its isotonic curve is zero,
while its sigmoid starts at the smoothed target `1 / (holdout size + 2)`.
The [tests](../tests/test_calibration.py) also cover a positive response
on just one fold. `SGDClassifier` uses the same uniform fallback for
multiclass probabilities, but [chooses labels from raw margins](../tests/online_classifier.rs).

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

### When does a whole row count?

Suppose two parcels go to the same route but adjacent bins. If the
predicted bins are swapped, **neither row is correct**, even though
both routes are right. The distinction still matters when the bin IDs
are too close to tell apart in double precision:

```python
from sklearn_rust import ClassifierChain, KNeighborsClassifier, MultiOutputClassifier

x = [[0.], [1.]]
k = 2**63
y = [[-3, k], [-3, k + 1]]
for model in (MultiOutputClassifier(KNeighborsClassifier(1)),
              ClassifierChain(KNeighborsClassifier(1), order=[1, 0])):
    model.fit(x, y)
    assert model.predict(x).tolist() == y
    assert model.score(x, y[::-1]) == 0.
```

An independent classifier has one sorted vocabulary and one probability
matrix per target. A chain also needs a numeric feature for the next fit.
Here the Python chain feeds positions `0` and `1` for the bins and returns
the original IDs. It keeps numeric labels as features when every key in
the column survives conversion to `float64`. The choice is fixed even
for a query containing just one bin. The Rust chain takes binary
indicators, so its hard labels already fit exactly.

The [row-count proof](../proofs/OutputColumns.lean) relates comparison
of complete rows to checking every separate output at the same index.
A single target row cannot stand in for the full batch. The
[tests](../tests/test_output_columns.py) also try an extra response
column, reversed probability columns and a reused prediction buffer.

### Which features reach the next target?

Fit `Ridge(copy_X=False)` on the column `[10, 11, 12]`. The solver can
center it in place to `[-1, 0, 1]`. A second independent fit still needs
`[10, 11, 12]`: it will receive **13**, not **2**, at prediction time.
Python multi-output models give each fit and prediction its own input.

In a chain with order `[1, 2, 0]`, the last step receives the original
features followed by the feedback for targets **1 and 2**, in that order.
Training uses their targets; prediction uses earlier answers. The
[chain buffer](../proofs/CallbackBuffers.lean) stores only those two
extra columns and rebuilds each design from the written prefix. The
answer for target **0** goes in output column **0**.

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
