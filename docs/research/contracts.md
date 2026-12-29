# What survives the next pipeline step?

Two rows that were ignored during training are both mistakes. Should the
score be **4/6**, **1** or **0.4**? [Try the six-row example](#which-rows-count-toward-the-score)
with three evaluation policies, then [check the three pipelines](#which-scikit-learn-checks-still-fail).

The [workflow tests](../../tests/test_workflow_contracts.py) at
[`d4599b3`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/d4599b3db829132a697833c20eff1318a5bdd713)
exercise these boundaries:

* **Parameters and names:** clone an ordinal encoder, set its nested unknown
  code to −1, and query a new city. `city, weather` stay in input order.
  Each fitted stage must support `get_feature_names_out`. If any does not,
  the exception identifies the first such step. A passthrough-only pipeline
  needs explicit names. The typing pilot checks subclass-preserving
  `set_params(...).fit(...)` and the names array; it makes no promise about
  statically inferring optional responses from an arbitrary step list.
   [Nested column tests](../../tests/test_composed_names.py) follow the
   fitted layout through parallel branches.
* **Data and weights:** explicit and implicit CSR zeros give the same scores
  as dense zeros for RidgeClassifier and logistic regression. NaNs are
  rejected by these fits. Dense numeric SimpleImputer fills a missing
  reading with 14/3, keeping observed zeros. That revision rejected sparse
  imputation. The [sparse follow-up](../fitted-state.md#what-does-a-blank-sparse-reading-mean)
  accepts CSR and CSC for numeric means, medians and flags.
  Negative weights and zero total class mass are errors in these solvers.
  A one-positive-weight RANSAC sample may draw a subset of zero mass (seed
  42). Selecting all four rows predicts the sole positive-weight target.
* **Restart:** a scaler and two mini-batch centers use a version-1 native
  payload. Fixed initialization leaves one empty center. The first two
  MT19937 permutations of 20 rows, seed 42, choose replacement rows 0 then
  19. A deep copy and a fresh Python process must agree on the next centers,
  step count and predictions. A reset seed would instead pick row 0 again.
  Reject truncated payloads and unknown versions. See the separate
  [fitted-state inventory](../fitted-state.md) for other models.
* **Rust adapter:** the same training-fitted scaler serves
   one-vs-rest and voting; hard labels, signed margins and positive-class
   probabilities have distinct contracts. The [adapter](../model_selection.md#when-is-a-label-not-enough)
   landed in [#352](https://github.com/dmoliveira/scikit-learn-in-rust/pull/352).

## Which step needs a dense table?

`SimpleImputer → StandardScaler(with_mean=False) → RidgeClassifier`
accepts sparse numeric readings, including stored NaNs. On the
[eight-row example](../../tests/test_sparse_imputation.py), the median
pipeline predicts `[7, 7, 99, 7]` on four queries. Its margins match the
pinned reference within `1e-12` absolute and relative tolerance. Reloading
the fitted pipeline reproduces the sparse-query margins exactly.

Try replacing the last two steps with `OneHotEncoder → LogisticRegression`.
The **encoder** needs a dense category table. Iterating a sparse matrix
as nested Python sequences could instead learn one category for an entire
row. [Both categorical encoders](../../tests/test_reference.py) now reject
sparse input explicitly. `OneHotEncoder(sparse_output=True)` controls the
**result**, not the input. `KNNImputer` and `IterativeImputer` still
require dense training and query rows.

## Why does a direct prediction work when a scorer fails?

`Pipeline` now exposes only responses the final step supports. Replace
an encoder with a Ridge classifier: `decision_function` appears and
`transform` disappears. A logistic classifier also exposes `predict_proba`.
The pinned scikit-learn scorers look up a response **by its method name**
and use that name to select the probability column or sign. An anonymous
function failed lookup; returning a private `_predict_proba` could send
both columns to a scorer expecting just one.

For classes `[3, 41]` and positive class **3**, use column zero or the
negated binary margin. In the [four-row check](../../tests/test_workflow_contracts.py)
the two positives rank first and third. Average precision is therefore
`(1 + 2/3) / 2 = 5/6`. The test also checks ROC AUC `3/4` and negative
log loss against the observed class columns. Search, threshold, stacking,
soft voting, logistic SGD and probability-enabled SVC have separate checks
against their direct responses. `SVC` margins work in both builds;
its optional probability calibration requires `full`.

## Did a training row see its own label?

In the [binary target-encoding exercise](../reliability/README.md#is-that-label-change-leakage-or-rounding),
separate `fit` and `transform` on the training rows change the ridge slope
from −1 to +8/7. Both pipelines use the cross-fitted column, yet disagree
on two labels when the exact intercept is zero.

## What can a search clone?

A subclass that defines `__init__(self, alpha=1., *, threshold=0.)`
can expose just those two settings. Previously, cloning such a subclass
of `RidgeClassifier` passed the parent's `fit_intercept` and `class_weight`
instead of preserving `threshold`. If the constructor forwards `**kwargs`
to its parent, the wrapper also includes the inherited settings. This is a
local convention for the [forwarding problem](https://github.com/scikit-learn/scikit-learn/issues/13555).
Store each setting under its own name. For a constructor that consumes
or rewrites arbitrary keywords, declare the `_params` tuple explicitly.
Positional-only arguments and `*args` do not supply a keyword layout.

In the [search example](../../tests/test_workflow_contracts.py) the
thresholds 2 and 0 give mean accuracies **0.5 and 1** over three folds.
Both search implementations refit threshold 0 without changing the original
model. When a candidate replaces the step list, a named member and a
member setting together, the list is installed first. A leading `None`
or `"passthrough"` no longer hides the actual input width or a precomputed
kernel. The fold then uses only training columns, verified against a bare
scikit-learn `KernelRidge` on the same Gram matrix.

## Which rows count toward the score?

Fit a scaled classifier. Ignore two rows **only** when fitting the ridge
coefficients. Predict all six. Before running this, which rows would you
expect to be wrong?

```python
from sklearn_rust import Pipeline, RidgeClassifier, StandardScaler

x = [[-2, 0], [-1, 1], [-1, 0], [1, 1], [2, 0], [3, 1]]
y = [3, 3, 3, 41, 41, 3]
train = [1, 0, 1, 2, 3, 0]
model = Pipeline([("scale", StandardScaler()), ("ridge", RidgeClassifier())])
model.fit(x, y, ridge__sample_weight=train)
print(model.predict(x))                                     # 3 41 3 41 41 41
print(model.score(x, y))                                    # 4/6
print(model.score(x, y, sample_weight=train))               # 7/7
print(model.score(x, y, sample_weight=[1, 1, 1, 1, 1, 5]))  # 4/10
```

The scaler saw **every** row; its first mean is 1/3. Both mistakes have
zero training weight. Reusing those weights hides both mistakes. Counting
the last row five times makes them cost six units out of ten. This is a
check on the meaning of weights, not a validation score.

Use `step__parameter` for `fit` or `fit_transform`, repeating the prefix
for nested pipelines. Each step must accept the specified argument.
Duplicate names, unknown destinations and arguments directed at a skipped
step are errors. This supports explicit destinations, not automatic
metadata routing. `score` passes evaluation weights only to the final
estimator. For single-label accuracy supply a vector of finite nonnegative
weights with finite positive sum. This also applies to Rust
`accuracy_score_with_sample_weight`. The
[paired test](../../tests/test_workflow_contracts.py) checks all six margins
against scikit-learn and separately tests two weighted distance transforms.
Keep labels distinct before adding up the mass: signed and unsigned arrays
can promote to a common floating type. For example, exchanging integer
classes `2**53` and `2**53 + 1` then looks like a perfect prediction.
The [linear checks](../../tests/test_linear_model.py) require zero accuracy
for those reversed answers, and the weighted check reverses strided
weights independently of the labels.

## Can a text pipeline keep its coordinates?

`TfidfVectorizer → TruncatedSVD` needs the fitted vocabulary, term
weights and projection. A different vocabulary order would silently
attach the weights to different words.

In the [seven-document check](../../tests/test_text_restart.py), `blue 東京`
has nonzero columns 0 and 6; `green café` has 1 and 2. A blank document and
one with no known words leave rows three and four empty. The CSR offsets
for these four queries are `[0, 2, 4, 4, 4]`. **Across fits** we compare the Gram matrices
because a singular vector can flip sign. **After reload** we require exact
coordinates, even in a fresh Python process. Copying the pipeline preserves
shared references within the copy, while refitting the original vocabulary
cannot change the copy. Counts followed by a separate IDF transform give
the same rows. For dictionary records, the test also checks a signed stored
zero and a non-alphabetic column order.

The projection check adds `red red red blue` as a fifth query. It repeats
the fresh-process comparison with `vector__binary=True`, so `red` and
`blue` each count once before weighting. [Try switching this parameter
after fitting a classifier](../fitted-state.md#can-counting-a-word-once-change-the-winner).

## Which scikit-learn checks still fail?

Counts are **passed / failed / skipped**, including repeated parameterizations.
The [baseline](pipeline-checks-c7df33e.json) and [new audit](pipeline-checks-d4599b3.json)
use the same runner, Python 3.12.16, NumPy 2.3.5 and scikit-learn 1.10.0.
Every control uses scikit-learn's own pipeline and steps. The control
records, including check names and exception messages, agree across runs.

| Pipeline | Rust bindings `c7df33e` | Rust bindings `d4599b3` | scikit-learn control |
|---|---:|---:|---:|
| SimpleImputer → OneHotEncoder → LogisticRegression | 24 / 15 / 2 · interrupted | 50 / 1 / 2 | 49 / 3 / 2 |
| TfidfVectorizer → TruncatedSVD | 15 / 31 / 1 | 1 / 0 / 0 | 13 / 33 / 1 |
| StandardScaler → RidgeClassifier | 30 / 9 / 2 · interrupted | 51 / 1 / 2 | 53 / 2 / 3 |

* The baseline classifier pipelines offered `transform` but lacked
  `transformer_tags`. Enumeration stopped after 41 checks for each.
  The runner saves those prefixes and exits unsuccessfully. The new run
  finished all six suites. The earlier research experiments
  [20a2c6c](pipeline-checks-20a2c6c.json) and [a127bce](pipeline-checks-a127bce.json)
  are separate snapshots.
* Both native classifiers now reject complex inputs before casting, including
  complex CSR data. A one-column label matrix gives a conversion warning;
  a two-column target remains invalid. Dense prefixes explain unsupported
  sparse data, missing dimensions and incorrect query widths. The tabular
  pipeline accepts NaNs because its imputer fills them. Scaling alone
  passes NaNs to Ridge, which rejects them. Infinity is rejected at the
  scaler, even when it occurs alongside a missing reading.
* Both retain `check_estimators_overwrite_params`: calling `fit` updates
  the supplied step objects. The pinned controls also fail that check.
  Use `clone(template).fit(...)` to isolate a template. Pandas was absent
  and SciPy's array API was disabled.
* **One check is not a clean bill of health for text.** The raw input is
  an iterable of strings, even though the second step consumes CSR. The
  suite now runs only the clone check and emits a recorded applicability
  warning. The pinned control still advertises a matrix. See the document
  exercises above and the [paired projection](../reliability/README.md).
  These counts have different denominators and are not a leaderboard.

## Reproduce

Check out `d4599b3` and use Python 3.12 in a fresh virtual environment.
Use `c7df33e` with the final command to reproduce the interrupted audit.
The [runner](../../benchmarks/pipeline_checks.py) builds the default release
binding and records the source revision and both runner and extension
digests. The independent workflow tests can also use `--features full`
with Maturin.

```sh
python -m pip install -r benchmarks/requirements.txt pytest mypy==2.4.1 maturin==1.16.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
maturin develop --release --locked
python -m pytest -q tests/test_workflow_contracts.py tests/test_estimator_protocol.py tests/test_fitted_state.py tests/test_composed_names.py tests/test_text_restart.py
cargo test --locked --features serde --test csr --test features --test classifier_pipeline --test compose --test classification_metrics
python -m mypy --follow-imports=silent benchmarks/pipeline_types.py
python benchmarks/pipeline_checks.py --record target/my-pipeline-checks.json
```

## Which result does a neighbor query return?

With the current Python wheel, change one flag and ask your type checker
what the next line can use:

```python
from sklearn_rust import NearestNeighbors

points = [[0.], [1.], [3.]]
index = NearestNeighbors(n_neighbors=1).fit(points)
distances, indices = index.kneighbors()              # float64 and intp arrays
only_indices = index.kneighbors(return_distance=False)
assert only_indices.tolist() == indices.tolist() == [[1], [0], [1]]
```

Omitting `X` excludes each training row from its own query. A radius can
find different numbers of neighbors per row, so `radius_neighbors`
returns object arrays of row arrays. When the flag is determined at run
time, checkers see a union of the two return forms. `fit` preserves the
concrete subclass. For `NearestCentroid`, centers are float64 but the
prediction array can contain strings, wide integers or other class labels.
The annotation leaves the label dtype open.

`kneighbors_graph` and `radius_neighbors_graph` return CSR graphs, as
do `fit_transform` and `transform` on the two graph transformers.
The [graph example](../fitted-state.md#why-does-one-neighbor-give-two-edges)
uses float64 edge values and one column per training row. SciPy can use
32- or 64-bit integers for column IDs and row offsets. The type describes
these buffers without requiring SciPy stubs.

To check the installed distribution on Python 3.12, run these commands
from the current repository root in a fresh environment:

```sh
uv pip install . -r benchmarks/requirements.txt 'mypy==2.4.1'
python -I -m mypy --follow-imports=silent \
  benchmarks/bayes_types.py \
  benchmarks/imputation_types.py benchmarks/linear_classifier_types.py \
  benchmarks/neighbor_types.py benchmarks/pipeline_types.py \
  benchmarks/projection_types.py benchmarks/search_types.py
python -I -m mypy --strict --follow-imports=silent benchmarks/cluster_types.py
python -I benchmarks/cluster_types.py
```

The [Bayes](../../benchmarks/bayes_types.py), [cluster](../../benchmarks/cluster_types.py),
[imputation](../../benchmarks/imputation_types.py),
[linear classifier](../../benchmarks/linear_classifier_types.py),
[neighbor](../../benchmarks/neighbor_types.py), [pipeline](../../benchmarks/pipeline_types.py),
[projection](../../benchmarks/projection_types.py) and [search](../../benchmarks/search_types.py)
examples check the types visible to callers, including sparse queries and
nested settings.
`--follow-imports=silent` reads package types and reports diagnostics in
the examples. Array annotations do not check feature counts, fitted
state or the number of neighbors available at runtime.

Clustering returns `intp` labels and `float64` distances. For example,
`OPTICS.xi_clustering()` returns a pair of integer arrays: one label per
sample and one interval per extracted cluster. `Birch.partial_fit()`
preserves subclasses even when the last call only groups the existing
summaries. Biclustering selects rows and columns of the supplied array,
so a `float32` submatrix retains that dtype.

For `GridSearchCV` and `RandomizedSearchCV`, follow `best_estimator_`
to see which model was refitted. With `LinearSVR` or [kernel `SVR`](../svm.md#can-a-regressor-have-no-support-vectors),
`predict` returns `float64` values. The [weighted search](../../benchmarks/search_types.py)
also checks that a `Tube(SVR)` subclass survives `set_params`, `fit` and
selection, with `intp` support IDs. A `PairwiseBoundary(SVC)` winner
keeps its label type, `float64` margins and `intp` update counts per
class pair. With `KMeans`, the same call returns `intp` cluster
indices. The checker uses the estimator's own annotations, so an untyped
method still gives `Any`. It cannot check a dynamically named parameter
such as `svm__sample_weight`, infer a replacement estimator type from
`set_params`, or ensure you requested a refit.

## Which call decides whether a fill is sparse?

Fit on sparse `float32` rows, then ask for the same readings twice.
Which result can you call `toarray()` on?

```python
import numpy as np
from scipy.sparse import csr_array
from sklearn_rust import SimpleImputer

x = np.array([[0, np.nan], [6, 2], [0, 4]], dtype=np.float32)
s = csr_array(x)
fill = SimpleImputer(add_indicator=True).fit(s)
columns = fill.transform(s)
values = fill.transform(x)
assert columns.format == "csc" and columns.dtype == np.float32
assert values.dtype == np.float64
np.testing.assert_array_equal(columns.toarray(), values)
assert values[0].tolist() == [0, 3, 1]
```

**The query decides.** The first zero is observed. Only the second
column needs a fill, `(2 + 4) / 2 = 3`, and a flag. That flag shares
the numeric output dtype. To get Boolean flags separately, check that
`fill.indicator_` is present and call `fill.indicator_.transform(np.isnan(x))`.
A standalone `MissingIndicator` takes the observations themselves.

The type checker sees a dense NumPy array or the common CSC interface
of sparse matrices and arrays. Sparse fills can be `float32` or `float64`;
standalone and attached flags are Boolean. Install SciPy stubs for the
checker to recognize sparse constructors. An input already typed `Any`
can hide the choice. `KNNImputer` and `IterativeImputer` accept dense
inputs only. [Check all four](../../benchmarks/imputation_types.py),
including the indices and fitted predictor in each iterative step.

## Can equal probabilities give different labels?

Fit without an intercept so the boundary is exactly zero. The queries
are very close together. Which ones will the classifier label `rose`?

```python
import numpy as np
from scipy.sparse import csc_array, csr_matrix
from sklearn_rust import LogisticRegression, RidgeClassifier

x = csr_matrix([[-2.], [-1.], [1.], [2.]])
y = ["rain", "rain", "rose", "rose"]
q = csc_array([[-1e-18], [0.], [1e-18]])
logit = LogisticRegression(fit_intercept=False).fit(x, y)
ridge = RidgeClassifier(fit_intercept=False).fit(x, y)

np.testing.assert_array_equal(logit.predict_proba(q), np.full((3, 2), .5))
for model in (logit, ridge):
    assert model.classes_.tolist() == ["rain", "rose"]
    assert np.sign(model.decision_function(q)).tolist() == [-1, 0, 1]
    assert model.predict(q).tolist() == ["rain", "rain", "rose"]
```

**Only the last one.** The logistic probability rounds to ½ on both
sides. The margin still has a sign. `predict` selects the second class
for a positive margin; zero selects the first. Taking `argmax` of the
rounded probabilities would label all three `rain`. Ridge makes the
same decisions here but has no `predict_proba`. Try the same example
with the imports from `sklearn.linear_model`.

The two classifiers and their `CV` variants accept dense or sparse
rows. `fit` preserves your subclass. Margins and logistic probabilities
are `float64` arrays; label arrays keep the fitted class dtype. For
grouped validation, pass `groups=` to `fit` with a splitter such as
`GroupKFold`. `RidgeClassifierCV` exposes `cv_results_` only when
storing leave-one-out errors. `LogisticRegressionCV` sets `coefs_paths_`
to `None` when `store_paths=False`. Check it before indexing.

## Can a perfect prediction score only half?

The two labels below differ by one. Train on signed integers and score
on unsigned integers. What score should you get if you reverse every
answer? And how many updates should the second copy of the penalty need?

```python
import numpy as np
from scipy.sparse import csr_matrix
from sklearn_rust import LogisticRegressionCV

x = csr_matrix([[-1.], [1.]] * 10)
y = np.array([2**53, 2**53 + 1] * 10, dtype=np.int64)
answers = y.astype(np.uint64)
model = LogisticRegressionCV(cv=2, alphas=[1., 1.], scoring="accuracy").fit(x, y)
assert model.predict(x).tolist() == answers.tolist()
assert model.score(x, answers) == 1.
assert model.score(x, answers[::-1]) == 0.
assert (model.n_iter_[:, 0, 1] == 0).all()
np.testing.assert_array_equal(model.coefs_paths_[:, 0, 0], model.coefs_paths_[:, 0, 1])
```

**Zero correct after reversal, zero new steps.** At
[`147736bc`](https://github.com/dmoliveira/scikit-learn-in-rust/blob/147736bc493bb16f1b04e84f8beda6132af3ee66/python/sklearn_rust/_base.py)
both scores were ½. Searching the signed classes for unsigned keys
promoted them to `float64`, where `2**53 + 1` rounds to `2**53`. Both
answers mapped to the first class. Looking up the original keys gives
20 hits, then none. The same distinction matters when assigning
[incremental Bayes counts](../../tests/test_bayes_weights.py) after reload.

Try `from sklearn.linear_model import LogisticRegressionCV` instead.
With scikit-learn 1.10.0 the first penalty took four steps per fold;
Rust took five. Both reused the solution without an update. This is why
the generic `check_non_transformer_estimators_n_iter` requirement of at
least one step per entry can fail for both implementations.

For this port, `score` requires known labels and accepts a vector of
finite nonnegative weights with finite positive sum. In particular, it
rejects an unseen class even for accuracy, where scikit-learn can count
it as a miss. A single label column works for both `fit` (with a warning)
and `score`. The [grouped checks](../../tests/test_logistic_cv.py)
also try an invalid fit before reusing the same one-shot split iterator.

## Can a known word disappear in a projection?

Train on three words and keep two axes. Which of `rose` and `snow`
will the inverse transform recover?

```python
import numpy as np
from sklearn_rust import CountVectorizer, TruncatedSVD

words = CountVectorizer(sparse_output=True)
rows = words.fit_transform(["goal goal goal", "rain rain", "rose"])
topics = TruncatedSVD(2, random_state=42).fit(rows)
query = words.transform(["rose", "snow"])
assert query.toarray().tolist() == [[0, 0, 1], [0, 0, 0]]
axes = topics.transform(query)
assert axes.shape == (2, 2) and axes.dtype == np.float64
np.testing.assert_allclose(axes, 0, atol=1e-12)
np.testing.assert_allclose(topics.inverse_transform(axes), 0, atol=1e-12)
```

**Neither.** The vocabulary drops `snow`. The training matrix is diagonal
with singular values 3, 2 and 1, so the two leading axes drop `rose`.
`inverse_transform` reconstructs three columns but cannot restore that
distinction. To try the same example in scikit-learn, import the classes
from `sklearn.feature_extraction.text` and `sklearn.decomposition` and
use `CountVectorizer()` for sparse output.

`TruncatedSVD`, `PCA`, `IncrementalPCA` and `KernelPCA` return dense
`float64` coordinates even for sparse rows. A type checker can follow
your subclass through `fit` and `set_params`. `IncrementalPCA.fit` can
read sparse rows in batches; `partial_fit` takes a dense batch and
returns the same instance. All four inverse methods take dense coordinates.
For `KernelPCA`, train on dense rows with `fit_inverse_transform=True`
to enable reconstruction.

## Can we predict without saved cluster labels?

Train on a sparse batch, then add two dense observations. Each cluster
starts with weight four. What happens to its center when a new point
receives weight two?

```python
from scipy.sparse import csr_matrix
from sklearn_rust import MiniBatchKMeans

rows = csr_matrix([[0., 0.], [0., 2.], [8., 0.], [8., 2.]])
model = MiniBatchKMeans(2, init=[[0., 0.], [8., 0.]], random_state=42,
                        compute_labels=False, reassignment_ratio=0.)
first = model.partial_fit(rows, sample_weight=[3., 1., 1., 3.])
assert first.cluster_centers_.tolist() == [[0., 0.5], [8., 1.5]]
second = first.partial_fit([[0., 2.], [8., 0.]], sample_weight=[2., 2.])
assert first is second and second.n_steps_ == 2
assert second.cluster_centers_.tolist() == [[0., 1.], [8., 1.]]
assert not hasattr(second, "labels_")
assert second.predict(rows).tolist() == [0, 0, 1, 1]
assert second.score(rows) == -4.
```

Both new heights are **1**: `(4 × 0.5 + 2 × 2) / 6` on the left and
`(4 × 1.5 + 2 × 0) / 6` on the right. Each original row is now one unit
from its nearest center. The unweighted score is the negative sum of four
squared distances. Both variables point to the updated estimator.

`fit` and `partial_fit` preserve the concrete class, including a user
subclass. With `compute_labels=False` a partial fit skips storing labels
and inertia. Call `predict` to obtain an `intp` array. Across `KMeans`,
`BisectingKMeans` and `MiniBatchKMeans`, `transform` returns dense
`float64` distances even for sparse input. `DBSCAN` assigns labels with
`fit_predict` and has no `predict`. Its core rows can be sparse, but when
there are no cores `components_` is an empty dense matrix. The
[runtime comparisons](../../tests/test_cluster.py) check those cases
against scikit-learn.

## Which column holds the probability of rose?

The columns count “rose” and “goal”, in that order. Declare `"rose"`
first, train on sparse word counts and add two more documents.
Does probability column zero mean “rose”?

```python
from scipy.sparse import csc_array, csr_matrix
from sklearn_rust import MultinomialNB

rows = csr_matrix([[2, 0], [0, 1], [1, 0], [0, 2]])
labels = ["rose", "goal", "rose", "goal"]
first = MultinomialNB(alpha=.5).partial_fit(
    rows, labels, classes=["rose", "goal"], sample_weight=[1., 2., .5, 1.])
assert first.classes_.tolist() == ["goal", "rose"]
assert first.class_count_.tolist() == [3., 1.5]
batch = csc_array([[0, 1], [1, 0]])
updated = first.partial_fit(batch, ["goal", "rose"], sample_weight=.25)
assert updated is first and updated.class_count_.tolist() == [3.25, 1.75]
print(updated.predict([[1, 0], [0, 0]]))              # ['rose' 'goal']
print(updated.predict_proba([[1, 0], [0, 0]])[:, 1])  # [0.83050847 0.35]
```

“Rose” is **feature zero** but **class index one** in sorted order. For the
empty query, its probability is the prior `1.75/5 = 0.35`. For one
“rose” token, multiply each class mass by the smoothed chance of that
word: `1.75 × 3.25/3.75` for rose and `3.25 × 0.5/5.25` for goal.
Normalizing gives **49/59** for rose.

Across all five Bayes classifiers, `fit` and `partial_fit` preserve your
subclass. Counts and posterior arrays are `float64`; `classes_` and
`predict` retain the label dtype, so the checker leaves that dtype open.
`BernoulliNB`, `MultinomialNB` and `ComplementNB` accept sparse rows.
`GaussianNB` and `CategoricalNB` take dense rows. Only `GaussianNB`
exposes `predict_joint_log_proba`. The [weighted checks](../../tests/test_bayes_weights.py)
also cover changing the prior after a restart.
