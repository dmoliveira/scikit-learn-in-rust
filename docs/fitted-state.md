# Can two identical lines learn different things?

Fit a line with `Ridge(alpha=1)` to each of these tiny datasets. Both
lines predict **4** at `x = 4`. Save each fit and give both the same
third point, `(3, 0)`. What will they predict now?

| First two points | Feature scatter | Cross product | Old slope | New slope | New prediction at 4 |
|---|---:|---:|---:|---:|---:|
| `(−1, −1.5)`, `(1, 1.5)` | 2 | 3 | 3/3 | 3/9 | 1 |
| `(−2, −2.25)`, `(2, 2.25)` | 8 | 9 | 9/9 | 9/15 | 1.8 |

The slope is the centered cross product divided by the feature scatter
plus the penalty. At first both means are zero. Adding `(3, 0)` moves
the feature mean to 1 and leaves the target mean at zero. Each feature
scatter grows by `2/3 × (3 − 0)² = 6`, while both cross products stay
put. The new prediction at 4 is the new slope times `4 − 1`.
The first line moves further because its original points were closer
together. The old slope and intercept alone can't tell us that.

Try the [Rust check](../tests/linear_state.rs) with
`cargo test --locked --features serde --test linear_state`.
The [Lean proof](../proofs/Streaming.lean) `ridge_resume_gap` compares
the updated slopes by cross multiplication in exact arithmetic.

## Resume a fitted Python model

```python
import pickle
from sklearn_rust import Ridge

for span, target in [(1, 1.5), (2, 2.25)]:
    line = Ridge(alpha=1).partial_fit([[-span], [span]], [-target, target])
    saved = pickle.dumps(line)
    resumed = pickle.loads(saved)
    resumed.partial_fit([[3]], [0])
    print(round(line.predict([[4]])[0], 2), round(resumed.predict([[4]])[0], 2))
# 4.0 1.0
# 4.0 1.8
```

Start with `partial_fit` to retain Ridge's running statistics.
A weighted, sparse or multioutput Ridge fit can be saved
for prediction but cannot use that incremental update.

The [round-trip tests](../tests/test_fitted_state.py) cover `pickle`,
`copy.deepcopy` and `joblib` with the same package version:

- `Ridge`, `StandardScaler` and `GaussianNB` can resume a stream. Class
  labels declared before their first observation survive the restart.
  Python `GaussianNB` keeps class weights, means, smoothed variances
  and any fixed priors. Changing `var_smoothing` before `partial_fit`
  affects the incoming batch, including after a reload.
- Python `StandardScaler` stores separate counts for [missing and sparse
  inputs](scaling.md#is-an-empty-sparse-cell-a-missing-reading). A finite
  dense fit still writes its original v1 single-count record. It can receive
  a missing or sparse batch after loading, without replaying earlier rows.
- The [dummy estimators](../tests/test_dummy.py) keep fitted class priors
  or constants as arrays. A saved `RandomState` continues from its next
  draw; an integer seed restarts the sequence at each prediction call.
- `MinMaxScaler` and `MaxAbsScaler` can resume too. `RobustScaler`,
  `VarianceThreshold`, `SimpleImputer`, `MissingIndicator`, `KNNImputer`
  and `IterativeImputer` keep their fitted transforms.
- `QuantileTransformer` and `PowerTransformer` keep the [fitted mapping](#which-rank-does-a-tie-get)
  in both directions, even after a change to the constructor settings.
- `LabelEncoder`, `LabelBinarizer` and `MultiLabelBinarizer` keep the
  [class order](#where-does-an-absent-label-go), including columns
  [absent from a batch](#can-a-new-column-recover-a-missing-label).
  `OrdinalEncoder` remembers which columns saw or declared a missing
  value. `OneHotEncoder` remembers [which category was dropped](#what-does-an-empty-indicator-block-mean).
  Both remember [which labels share the last code](ordinal.md#which-size-wins-a-tie).
- `TargetEncoder` keeps the [full-data map](#which-target-table-gets-saved),
  including the fitted class order and the fallback for an unknown category.
- `DictVectorizer`, `CountVectorizer`, `TfidfVectorizer` and
  `TfidfTransformer` keep [column identities and weights](#what-if-the-columns-trade-places).
  `PolynomialFeatures` saves one index range per fitted degree.
- `BernoulliNB`, `MultinomialNB` and `ComplementNB` save their counts
  and rebuild the probability tables on load. A [new cutoff](streams/online.md#what-survives-a-change-of-settings)
  affects new rows. `CategoricalNB` also keeps the range of valid codes,
  including those reserved but never observed. All four remember
  [weighted counts](#can-a-zero-weight-row-change-the-winner),
  [fixed class priors](#can-an-unseen-class-win) and the
  [smoothing actually used](#can-a-tiny-pseudocount-change-the-winner).
- `SGDRegressor`, `SGDClassifier`, `Perceptron` and `SGDOneClassSVM`
  retain their learning clocks. If averaging is paused, the next call can
  [resume the average](../tests/test_fitted_state.py) after loading.
- `MLPClassifier` and `MLPRegressor` keep the SGD velocity or Adam
  moments for `partial_fit`. [Try a zero gradient after a restart](mlp.md#can-a-perfect-prediction-move-after-a-restart)
  and compare a warm refit with a fresh optimizer.
- `MiniBatchKMeans` keeps effective center weights and the random
  generator used to replace low-count centers. `KMeans` and
  `BisectingKMeans` keep predictions and distances.
- `NearestNeighbors` and the fixed-k and radius classifiers, regressors
  and graph transformers keep [training row identities](#which-neighbor-is-me).
  `LocalOutlierFactor`, `KernelDensity`, `NearestCentroid` and
  `NeighborhoodComponentsAnalysis` retain scores, centers or coordinates.
- `IsolationForest` retains the [missing route at every split](../examples/anomaly_forest.md#can-a-missing-reading-be-an-outlier),
  leaf counts, effective sample size and contamination offset. The v1
  reader checks [subtree bounds and total leaf counts](../tests/isolation_state.rs)
  before scoring. A sparse fit can score dense queries after reload.
- `PCA`, `TruncatedSVD`, `NMF`, `FastICA` and `FactorAnalysis` keep their
  transforms and inverses. `IncrementalPCA`, `MiniBatchNMF` and
  `LatentDirichletAllocation` also keep [what the next batch needs](#can-identical-dictionaries-learn-differently).
- `KernelPCA`, `Nystroem` and `SparsePCA` keep their
  [fitted coordinates and names](#how-many-coordinates-should-a-worker-return).
- `RBFSampler`, `SkewedChi2Sampler` and `PolynomialCountSketch` keep
  their sampled columns. `KernelCenterer` keeps the
  [training center](#where-is-zero-for-a-new-query).
- `EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf` and `OAS`
  can [resume a stream](#what-can-a-covariance-matrix-hide). `MinCovDet`,
  `EllipticEnvelope`, `GraphicalLasso` and `GraphicalLassoCV` retain
  fitted distances, including the precision estimated by graphical lasso.
- `LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis` keep
  class order, priors and decision scores. A linear projection can have
  fewer axes than requested, including zero.
- `KernelRidge` keeps the fitted kernel, training basis and response shape.
  `IsotonicRegression` keeps the ends of each plateau and the fitted
  policy for queries outside the training range.
- The classifier and regressor versions of `DecisionTree`, `ExtraTree`,
  `RandomForest` and `ExtraTrees` keep their leaf IDs, feature importances
  and [out-of-bag votes](#when-does-zero-mean-no-votes).
- `LinearRegression`, `Lasso`, `ElasticNet`, `RidgeClassifier` and
  `LogisticRegression` keep their fitted predictions. Binary decisions
  need one margin; multiclass decisions need one per class.
- `PoissonRegressor`, `GammaRegressor` and `TweedieRegressor` keep the
  resolved link, power and slopes. `warm_start=True` uses those saved
  slopes even if you edited the displayed `coef_` array. The [worker
  checks](../tests/test_glm.py) compare predictions, D² and the next fit.
- Python [LinearSVR](svm.md#can-a-zero-weight-row-overflow) and
  [LinearSVC](svm.md#which-class-wins-a-tie) save the fitted coefficients,
  intercepts and stopping diagnostics. The classifier also keeps the class
  order. Both predict on dense or sparse rows after reload without the
  training rows or their dual coefficients. A new `fit` starts from zero.
- [SVC](svm.md#which-column-casts-the-deciding-vote) keeps class order,
  the signed coefficients and intercept for each pair, and the shared
  support rows or original Gram column indices. On reload, the native
  reader checks [pair counts and support ownership](../tests/svm_kernel.rs)
  before prediction. `probability=True` uses a separate calibrator that
  cannot be copied or saved.
- [SVR](svm.md#can-a-regressor-have-no-support-vectors) and
  [NuSVR](svm.md#how-wide-is-a-learned-tube) save the signed support
  expansion, intercept, tube width, kernel, original input shape and
  solver status. `NuSVR` recovers its learned `epsilon_` even after
  [a pipeline search](../tests/test_nu_svr.py). A constant fit can have
  no support rows. Sparse supports stay sparse. A precomputed fit needs
  one query column per original training row after [reload](../tests/test_kernel_svr.py).
- [OneClassSVM](svm.md#can-moving-an-unused-row-change-a-prediction)
  keeps the support rows, their original indices, dual coefficients,
  offset, input shape and stopping diagnostics. Sparse supports stay
  sparse. A precomputed fit saves the column indices instead of the Gram
  matrix. Supply one column per original training row, including rows
  with zero weight. [Reload checks](../tests/test_one_class_svm.py)
  include duplicate and out-of-range support indices.
- A pipeline or search can be saved when **every** component supports it.
  A shared frozen model stays shared within the copy, even when the
  [search steps](model_selection.md#which-step-gets-the-setting) have separate wrappers.

To compare two possible next batches in memory, use `copy.deepcopy(line)`
and call `partial_fit` on each branch. The copy gets its own statistics
without encoding a byte stream. [Measure the difference](../BENCHMARKS.md#does-copying-a-fitted-model-need-a-file-format)
on a narrow and a wide table.

A streaming Ridge keeps one square matrix. For `p` input features it
contains `p × p` doubles, even if the last training batch had one row.
At `p = 1,024` that's 8 MiB. When the saved sequence gives its length,
the reader can reserve up to 8 MiB before decoding those numbers.
Larger matrices and streams without a length can still grow as needed.
Try the [allocation experiment](../BENCHMARKS.md#can-a-buffer-reproduce-the-increase)
and compare [repeated loads](../BENCHMARKS.md#how-much-does-the-new-ridge-reader-save).

Python keeps the parameters and labels. Rust saves the fitted values in
a versioned binary record and checks their dimensions on load. These
records are separate from the [native workflow file](native-workflow.md).
See [#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161)
for model families still missing fitted-state support.

## Can two class IDs share a count?

Let the two IDs be `2**62` and `2**62 + 1`. The first batch can arrive as
unsigned integers even when the declaration used signed integers. Both IDs
round to the same `float64`, so a search on the promoted arrays can send
all three rows below to the first slot.

```python
import numpy as np
from sklearn_rust import MultinomialNB

k = 2**62
classes = np.array([k, k + 1], dtype=np.int64)
y = np.array([k + 1, k + 1, k], dtype=np.uint64)
m = MultinomialNB().partial_fit([[0, 2], [0, 3], [2, 0]], y, classes=classes)
assert m.class_count_.tolist() == [1., 2.]
```

The [Python lookup](../python/sklearn_rust/_base.py) compares the original
keys and checks the value at every insertion point. Repeating a label is
fine. An unknown key, including one in a gap, rejects the batch before an
update. Repeating the declaration in another order or an equivalent dtype
keeps the fitted `classes_`. Pass exact keys to begin with: a previously
rounded float cannot recover the ID it came from.

[Lean](../proofs/LabelIdentity.lean) checks the search, counts and rejection
rule assuming an exact common order. [Tests](../tests/test_label_identity.py)
compare eight incremental classifiers with the same streams coded as
small integers, including a class first seen in a later batch.

### Can padding change a score?

Yes. In a fixed-width NumPy string, a final zero byte can be padding.
As Python keys, `b"cat"` and `b"cat\0"` are different. If the last byte
disappears before comparison, two wrong predictions can look perfect:

```python
from sklearn_rust import LabelEncoder, metrics

y = [b"cat", b"cat\0"]
assert metrics.accuracy_score(y, y[::-1]) == 0.0
encoder = LabelEncoder()
assert encoder.fit_transform(iter(y)).tolist() == [0, 1]
assert encoder.inverse_transform([1, 0]).tolist() == y[::-1]
```

Give the encoder the original sequence or an object array. Python checks
the source keys before using a fixed-width dtype; it cannot reconstruct
a suffix already lost in a caller's array. The [Lean model](../proofs/KeyStorage.lean)
assumes enough space for the whole word. Two words then read back alike
exactly when they differ only in the number of trailing zeros. Interior
zeros are fine. A separate type check keeps byte keys distinct from text
and numeric keys in [mixed vocabularies](../tests/test_reference.py).
Classifiers still need labels with a common sort order.

### Where does an absent label go?

Suppose one training fold has no reports of hail. If you learn a fresh
vocabulary on that fold, `rain` may move to a different column. Declare
the labels once to reserve a position for `hail` in every fold:

```python
from sklearn_rust import MultiLabelBinarizer

rows = iter([["rain", "wind", "rain"], [], ["fog"], ["rain"]])
model = MultiLabelBinarizer(classes=["wind", "hail", "rain"], sparse_output=True)
model.fit(rows)  # A declared vocabulary needs no training rows.
z = model.transform(rows)  # One warning about "fog".
assert z.shape == (4, 3)
assert z.indptr.tolist() == [0, 2, 2, 2, 3]
assert z.indices.tolist() == [0, 2, 2]
assert model.inverse_transform(z) == [("wind", "rain"), (), (), ("rain",)]
assert model.transform([["hail"]]).indices.tolist() == [1]
```

The first row has two distinct known labels. The next two rows have
none: one is empty, the other contains only an unknown. Both get a
boundary at `2`, so the last `rain` stays in row four. The inverse
reports labels once each, in column order. It cannot reconstruct
repetitions, the original order or ignored labels.

Use distinct scalars or tuples of scalars. Without `classes`, the encoder
learns sorted keys from the rows. Python also supports empty batches and
zero classes: five empty rows produce shape `(5, 0)` and six zero offsets.
Rust's [`MultiLabelBinarizer::from_classes`](../src/preprocessing/multilabel.rs)
accepts an empty declaration for dense output. Native CSR requires both
dimensions to be positive. A nonstandard order is saved explicitly; the
sorted search index is rebuilt on [reload](../tests/test_fitted_state.py).

[Lean](../proofs/IndicatorRows.lean) checks that sorting the lookup
positions by key and mapping hits back to the declaration selects the
right columns, assuming exact comparisons and a permutation of the
original positions. Changing the declaration order can change the
column numbers but preserves every row boundary.

### Which target table gets saved?

Suppose the labels are `A`, `B` and `C`. Only the second fold contains
`C`. In the training features for that fold, the `C` column is zero for
every input field. On reload, `transform` uses **all** the training rows,
so `C` can have a positive value even on the same inputs:

```python
import pickle
from sklearn_rust import TargetEncoder

folds = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
X = [["red", 1], ["blue", 1], ["red", 2], ["blue", 2]]
enc = TargetEncoder(target_type="multiclass", cv=folds, smooth=0)
held = enc.fit_transform(X, ["B", "A", "C", "C"])
saved = pickle.loads(pickle.dumps(enc))
assert held[2].tolist() == [0, 1, 0, 0.5, 0.5, 0]
assert saved.transform([X[2]])[0].tolist() == [0, 0.5, 0.5, 0, 0, 1]
```

The first three columns belong to color; the last three belong to the
number. `encodings_[5]` lists the estimates for class `C` across the
number categories. The [column layout proof](../proofs/TargetLayout.lean)
connects this position to the feature name and both outputs, even though
the two matrices use different memory strides.

The [native map](../src/preprocessing/target.rs) stores the category keys,
tables, priors, class order and resolved target type. The loader checks
the axes, table dimensions and scalar ranges. It accepts [adaptive rows
whose sum is below one](model_selection.md#do-target-encoded-class-columns-sum-to-one).
Python keeps the labels behind compact codes and restores the lookup key
for `NaN`, distinct from `None`. Editing the public reports does not change
the saved lookup or the names of its output columns.

**How can a reload test catch every changed value?** With fixed keys and
class positions, query each declared key and one miss per field. The keys
read every table row, including unused rows initialized to the prior.
Only a miss tests the separate fallback. [Lean](../proofs/TargetTable.lean)
proves this criterion for decoded tables with valid shapes. The
[Python control](../benchmarks/check_target_layout.py) checks the byte
round trip separately: all 51,273 output cells matched bit for bit.

### Do two entries at the same coordinate count twice?

Repeated labels in a **source row** count once. A sparse **indicator
matrix** has a different rule: entries at the same coordinate add.
Two `1`s sum to `2`, which is not an indicator. Conversely, `2**54 + 1`
and `-2**54` sum to `1`. Converting each to `float64` first would lose
the positive label.

For one-hot and multilabel inverses, Python checks duplicate sums that
can cancel using exact integer or rational arithmetic on the stored
values. The result must be a real zero or one. Ordinary binary matrices
take the usual CSR path. Dense object and text inputs are also checked
before rounding: `1.0000000000000000001` as a decimal string is not a
bit. [Tests](../tests/test_one_hot.py) check both decoders and verify
that the original sparse entries survive the call.

### Can rounding erase a positive bit?

Put `1` and `2**-60` in the same sparse cell and exactly `1` in the next.
Only the first total is strictly above `1`. Converting the matrix to dense
`float64` before the comparison rounds the first total back to `1`.

```python
from scipy.sparse import csr_array
from sklearn_rust import Binarizer, Normalizer

x = csr_array(([1., 2.**-60, 1.], [0, 0, 1], [0, 3]), shape=(1, 2))
cut = Binarizer(threshold=1.)
print(cut.transform(x).toarray())         # [[1. 0.]]
print(cut.transform(x.toarray()))         # [[0. 0.]]
print(Normalizer("l1").transform(x).toarray())  # [[0.5 0.5]]
```

`Binarizer` compares repeated coordinates **before** rounding their totals.
It also distinguishes `2**60` from `2**60 + 1` in integer input. Negative
thresholds require dense input: every implicit zero would become a one.
`Normalizer` rounds each logical reading for arithmetic, divides by the
largest magnitude, then accounts for small contributions to the L1 or
L2 divisor. A zero row stays zero.

Both steps can run before fitting. `fit` records the input width. Python
`copy=False` allows writeback to compatible writable arrays or canonical
compressed storage. Use the returned object: changing format, combining
duplicates or normalizing integer readings can require new storage.
[Lean](../proofs/RowUnits.lean) checks the strict comparison and exact
changes of units. [Wide-row tests](../benchmarks/check_row_units.py)
measure the effect of rounding in both feature and TF-IDF normalization.

### Can one more training row hide a bad inverse?

Suppose the forward function returns its input, but the inverse changes
`1` to `−1` in place. With rows numbered from zero, Python's
`FunctionTransformer` warns when fitted to `0, …, 198` and misses the
error when fitted to `0, …, 199`. Why?

| Rows | Python stride | Python rows checked | Rust stride | Rust rows checked |
|---:|---:|---:|---:|---:|
| 100 | 1 | 100 | 1 | 100 |
| 101 | 1 | 101 | 2 | 51 |
| 199 | 1 | 199 | 2 | 100 |
| 200 | 2 | 100 | 2 | 100 |
| 201 | 2 | 101 | 3 | 67 |

Both checks start at row zero. Python follows the reference slice, using
`max(1, n // 100)`. [Rust](../src/preprocessing/function.rs) rounds the
stride up to keep the sample at or below 100. At 200 rows both skip row
one. [Lean](../proofs/InverseProbe.lean) proves when the two schedules
agree and when a row-local error can escape. A function that depends on
the entire batch can behave differently on a sample.

Python now retains a private control. Even if the callback overwrites
its argument, the check compares against the original readings and
requires matching shapes. With `validate=True`, `fit_transform` reuses
one validated batch and records the input names and width only after
the full transform succeeds. The same [inverse check](../tests/test_target_refit.py)
runs for function pairs in `TransformedTargetRegressor`.

### Does a full patch budget visit every window?

There are four horizontal pairs in this image. Passing `max_patches=4`
changes **how** the four positions are chosen:

```python
import numpy as np
from sklearn_rust import PatchExtractor

images = np.arange(6).reshape(1, 2, 3)
step = PatchExtractor(patch_size=(1, 2), random_state=7)
print(step.transform(images)[:, 0, 0])  # [0. 1. 3. 4.]
step.set_params(max_patches=4)
print(step.transform(images)[:, 0, 0])  # [4. 1. 4. 1.]
```

With no cap, the scan visits every valid top-left corner once. With a
cap, Python draws vertical positions first, then horizontal positions,
**with replacement** for each image. A fraction is rounded down to a
count and can give an empty batch. The native gather reads just those
windows, keeping channels together within each pixel.
[Lean](../proofs/WindowGrid.lean) relates each selected patch to the
full scan. The [reference comparison](../benchmarks/check_patch_layout.py)
also checks the next random words.

## What if the columns trade places?

Take a classifier that adds **3** per mention of `goal` and subtracts
**2** per mention of `rose`. Its training columns are `[goal, rose]`.
The query `goal goal rose` gives `[2, 1]` and a score of **4**.
Swap the columns but keep the trained coefficients. Now the score is
**−1**. A width check passes both times.

The gap is `(3 − (−2)) × (2 − 1) = 5`. The [Lean proof](../proofs/Baselines.lean)
`swapped_word_gap` shows exactly when the swap would go unnoticed: the
two counts or the two coefficients must agree. Use distinct counts when
testing a saved vocabulary. With `DictVectorizer(sort=False)`, the saved
permutation also restores the order in which keys first appeared.

### Can two columns both be called 1?

Yes. An integer sensor ID `1` and a text key `"1"` have the same
display name. They can carry different readings. Predict the columns
after selecting the text key first:

```python
import pickle
from sklearn_rust import DictVectorizer

rows = [{1: 2, "1": 3, "sky": ["rain", "rain"], "height": 0}, {}]
model = DictVectorizer(sort=False).fit(rows)
assert model.get_feature_names_out().tolist() == ["1", "1", "sky=rain", "height"]
assert model.feature_names_ == [1, "1", "sky=rain", "height"]
model.restrict([1, 0, 2], indices=True)
saved = pickle.loads(pickle.dumps(model))
x = saved.transform(rows)
assert x.toarray().tolist() == [[3, 2, 2], [0, 0, 0]]
assert saved.inverse_transform(x) == [{"1": 3, 1: 2, "sky=rain": 2}, {}]
```

Use the keys in `feature_names_` or `vocabulary_` for identity. Use
`get_feature_names_out()` for labels. `sort=False` keeps first appearances
and works even when Python cannot sort the keys together. A string value
or a tag still expands into a string key: two mentions of rain yield
`"sky=rain": 2`. An inverse query returns the expanded counts. It omits
both explicit and implicit zeros, so it cannot recover a list of tags
or distinguish a missing reading from a measured zero.

`restrict` changes the Python estimator in place. Pass a selector's
Boolean mask to retain the existing order or use `indices=True` to
choose another order. The [Rust method](../src/feature_extraction/dictionary.rs)
returns a compact, sorted dictionary and a permutation. For `[2, 0]`
it stores the keys at `[0, 2]` and reads them back at `[1, 0]`.
Apply the same selection to the names and the values.
[Lean's `dictionary_selected_nonzero`](../proofs/Baselines.lean)
shows why dropping zeros then gives the requested readings in order.
The [wide test](../tests/test_dict_vectorizer.py) selects before
requesting dense output.

**Upgrading a saved model.** Older Python wrappers converted numeric
keys to strings. They keep that lookup on reload. Refit from the
original records to separate any keys that were combined. Use
`len(model.vocabulary_)` for the number of output columns: mappings
have no fixed input width.

The [typed example](../benchmarks/pipeline_types.py) keeps the fitted
subclass through `restrict` and uses a custom `dict_type` for each
decoded row. Because `set_params` can change `sparse` after fitting,
check for a NumPy array before calling sparse-only methods.

### Can a counter go up without the matrix changing?

Two readings differ by one. At `2**53`, the next larger `float64`
is two units away. The reading in between rounds down to the even
significand. Converting the result back to an integer cannot recover
the tick. Choose the integer type **before** encoding:

```python
import numpy as np
from sklearn_rust import DictVectorizer

rows = [{"meter": 2**53}, {"meter": 2**53 + 1}]
meter = DictVectorizer().fit(rows)
assert meter.transform(rows).data.tolist() == [2**53, 2**53]
meter.set_params(dtype=np.uint64)
x = meter.transform(rows)
assert x.data.tolist() == [2**53, 2**53 + 1]
assert int(meter.inverse_transform(x)[1]["meter"]) == 2**53 + 1
```

Why can you reuse the fit? A numeric dictionary learns **names**.
It never needs to round training readings. A query skips unknown keys
before converting their numbers. Pass actual integers: if the source
already rounded a reading, changing the dtype cannot undo it.

There is a different limit when two contributions share a key.
`{"tag=x": 255, "tag": "x"}` adds one to 255. With `np.uint8`
the stored sum is **0**; with `np.uint16` it is **256**. Python
converts each contribution first. An individual Python integer of
256 is out of range for `np.uint8` and raises `OverflowError` on
NumPy 2. A rejected `fit_transform` keeps the last good dictionary.
Compare the [dense and CSR tests](../tests/test_dict_vectorizer.py)
with the [unsigned sum proof](../proofs/Baselines.lean).

### What does a repeated word weigh?

Train on `["goal goal rose", "goal"]`. Both documents contain `goal`,
but only one contains `rose`. The second `goal` in the first document
changes its term count, **not** its document frequency.

| Setting | Weights for `goal goal rose` before row normalization |
|---|---|
| Default smoothed IDF | `[2, 1 + ln(3/2)]` |
| `smooth_idf=False` | `[2, 1 + ln(2)]` |
| `sublinear_tf=True` | `[1 + ln(2), 1 + ln(3/2)]` |
| `binary=True` with or without log TF | `[1, 1 + ln(3/2)]` |
| `use_idf=False` | `[2, 1]` |

Use `norm=None` to see those numbers. With `norm="l1"` the last row
becomes `[2/3, 1/3]`; the default `norm="l2"` divides by `√5` instead.
Empty documents and queries containing only unknown words stay zero.
`TfidfVectorizer` learns the vocabulary and applies these rules directly.
`TfidfTransformer` takes a dense, CSR or CSC count matrix. Both remember
the fitted weighting until the next successful fit. Set `sparse_output=True`
for SciPy CSR. With IDF disabled the transformer only needs the input
width and settings, even for [100 million columns](../tests/test_text.py).

An input matrix can include a column absent from **all** training rows.
With IDF on and smoothing off its weight is **+∞**. If a query activates it,
unnormalized dense output, SciPy CSR and Rust `sparse_parts` can carry
the infinity. Normalization returns an error, as does `transform_sparse`
when the result would violate Rust's finite `CsrMatrix` contract.

### When does adding nothing change a weight?

Add `""` to the two training documents above. `goal` still occurs in
two documents, but there are now **three** rows. Its smoothed weight
rises from `1` to `1 + ln(4/3)`. By contrast, adding a third `goal`
to the first document leaves every IDF unchanged.

```python
import numpy as np
from sklearn_rust import CountVectorizer, TfidfTransformer, TfidfVectorizer

docs = ["goal goal rose", "goal", ""]
words = CountVectorizer(sparse_output=True)
counts = words.fit_transform(iter(docs))
assert counts.indptr.tolist() == [0, 2, 3, 3]
assert counts.data.tolist() == [2, 1, 1]
assert words.transform([]).shape == (0, 2)
assert words.transform([""]).shape == (1, 2)

staged = TfidfTransformer().fit(counts)
direct = TfidfVectorizer().fit(docs)
np.testing.assert_array_equal(staged.idf_, direct.idf_)
np.testing.assert_allclose(direct.idf_, 1 + np.log([4/3, 4/2]))
```

The count matrix has one position for each known word in a row. For
external sparse counts, sum contributions at a repeated coordinate **before**
testing whether the term occurred. For example, `[2**60, 1, -(2**60)]`
at one coordinate totals 1. Rounding after each addition can turn that
into 0 and make an unsmoothed weight infinite. Python checks the logical
count for negativity and keeps zero entries distinct from absent storage.

[Lean](../proofs/DocumentCounts.lean) shows why both paths feed the same
row count and document frequency to every weight calculation, given the
same token streams and exact counters. The [comparison](../benchmarks/check_document_counts.py)
checks the actual logarithms, normalization and saved columns. Python
`fit_transform` reads the training input once and publishes the new
vocabulary or weights only after the requested output succeeds.

### Can counting a word once change the winner?

Train on `goal` for class 7 with weight two, and `rose rose` for class
41 with weight one. Ask about **goal rose rose**. Which class wins if
the second `rose` counts only during training? What if it never counts?

```python
from sklearn.base import clone
from sklearn_rust import CountVectorizer, MultinomialNB, Pipeline

docs, y = ["goal", "rose rose"], [7, 41]
query = ["goal rose rose"]
pipe = Pipeline([("words", CountVectorizer(sparse_output=True)),
                 ("nb", MultinomialNB())])
pipe.fit(docs, y, nb__sample_weight=[2, 1])
print(pipe.predict_proba(query)[0, 0])       # 2/5
pipe.set_params(words__binary=True)
print(pipe.predict_proba(query)[0, 0])       # 2/3
refit = clone(pipe).fit(docs, y, nb__sample_weight=[2, 1])
print(refit.predict_proba(query)[0, 0])      # 27/43
```

The columns stay `[goal, rose]`. The first fit gives weighted word counts
`[2, 0]` and `[0, 2]`. With one pseudocount per word the two classes
assign probabilities `[3/4, 1/4]` and `[1/4, 3/4]`. For the original
query `[1, 2]` the odds for 7 are `2 × 3 × (1/3)² = 2/3`, so **41**
wins. Switch just the query to `[1, 1]` and the word likelihoods cancel.
The prior gives **7** probability `2/3`.

Refitting on presence changes the second class's counts to `[0, 1]`.
Now the odds are `2 × (3/4 × 1/4) / (1/3 × 2/3) = 27/16`, giving
**7** probability `27/43`. [Check the three predictions and the reload](../tests/test_word_presence.py).

`CountVectorizer` and `TfidfVectorizer` read `binary` on each transform.
It replaces positive counts with one **before** any log TF, IDF or
normalization. The fitted IDF stays the same. In Rust, call
`transform_sparse_with(&docs, true)` on either vectorizer.
`TfidfTransformer` accepts numeric counts directly.
For the scikit-learn comparison, use its `CountVectorizer()` without
`sparse_output`: it already returns sparse counts.

### What crosses the process boundary?

The [worker tests](../tests/test_text_restart.py) save a text projection
and a polynomial regression pipeline. Across independent SVD fits an axis
can flip sign, so compare the pairwise dot products. After reload the
coordinates themselves must match. A quadratic plan for 10 million inputs
has **50,000,015,000,001** output columns including the bias. A query with
two nonzeros needs only six entries: the bias, two values, their two
squares and their product. Loading the plan never asks for `powers_`.

Run `cargo xtask reference text_restart_reference` to compare held-out
documents and wide polynomial columns with scikit-learn. Try
`cargo test --locked --features serde --test text_state` to see which
[malformed records](../tests/text_state.rs) are rejected.

## What can a covariance matrix hide?

Fit `LedoitWolf` to three readings. The first feature is `−1, −1, 2`;
the second is always zero. Now reverse the signs and fit a second model.
Both have mean zero, shrinkage **1/3** and covariance `diag(5/3, 1/3)`.
Save both, then give each the same reading `[2, 0]`.

| First feature before saving | Sum of cubes | New centered values | Sum of fourth powers | New shrinkage |
|---|---:|---|---:|---:|
| −1, −1, 2 | 6 | −1.5, −1.5, 1.5, 1.5 | 20.25 | 0 |
| 1, 1, −2 | −6 | 0.5, 0.5, −2.5, 1.5 | 44.25 | 16/27 |

The new mean is **0.5** in both runs. The squared deviations still sum
to nine, but only the first model has four equal squared deviations.
Ledoit–Wolf uses their variation to decide how far to move the covariance
toward a common variance. Saving just the mean and covariance loses that
distinction.

For centered readings `x` and a mean shift `d`, the mirrored fourth sum
exceeds the original by `8 d Σx³`. Here that's `8 × 0.5 × 6 = 24`.
The [Lean proof](../proofs/Baselines.lean) `mirrored_fourth_gap` gives
the identity in integer units. The [restart tests](../tests/test_kernel_state.py)
compare both updates with fresh scikit-learn fits on all four rows.

### What does a prediction need?

- Fit `EmpiricalCovariance` on `[1, 10]`, `[2, 20]`, `[3, 30]`. The
  readings lie on a line. The squared Mahalanobis distance to `[4, 40]`
  is **6** using the pseudoinverse, but the two-dimensional Gaussian score
  is **−∞**. Both answers survive with or without a cached precision.
- For a kernel fit on 257 rows with 17 features, a new row normally needs
  17 values. With `kernel="precomputed"` it needs **257**, one similarity
  per training row in the original order. The native record needs the row
  count and coefficients in this case. Python also keeps `X_fit_`.

Run `cargo xtask reference kernel_restart_reference` to compare a resumed
4,097-row covariance fit and three versions of weighted kernel ridge
(dense, CSR and precomputed) on 521 held-out rows. Try
`cargo test --locked --features serde --test kernel_state` to see which
[inconsistent records](../tests/kernel_state.rs) are rejected before use.

## When does zero mean no votes?

Train eight regression trees on three rows. Give only the middle row a
positive sampling weight. Every bootstrap draw picks that row, so every
tree predicts its target, **0**. A tree may vote on a training row only
when it left that row out of its draw.

| Row | Target | Weight | Out-of-bag votes | Stored prediction |
|---|---:|---:|---:|---:|
| 0 | 4 | 0 | 8 | 0 |
| 1 | 0 | 1 | 0 | 0 |
| 2 | 9 | 0 | 8 | 0 |

Which prediction looks perfect? Row 1 has zero error on paper, but no
tree voted on it. Check `oob_counts_` before interpreting `oob_prediction_`.
The [Python test](../tests/test_tree_state.py) saves both arrays, changes
no draws and reads the vote counts back from the restored forest.

### How does a leaf keep its number?

`apply` returns a node's position in the tree. In a seven-node tree with
two levels of splits, the root is **0**, its left subtree occupies **1–3**
and its right subtree occupies **4–6**. If node 1 points to node 4, the
index is inside the tree but outside its own subtree. The reader checks
each subtree's range using a stack. The [Lean proof](../proofs/Baselines.lean)
`preorder_span` shows why these ranges cover each position exactly once.

A split can also separate **2, 2, missing, missing**. A cutoff at 2 would
send an unseen 3 the wrong way. The tree uses positive infinity for the
cutoff and a separate rule for missing values: every finite reading goes
left and every missing reading goes right.

- `cargo test --locked --features serde --test tree_state` tries a shared
  child, a missing-only split and a path 8,192 levels deep.
- `cargo xtask reference sensor_reference` reloads a depth-two classifier
  and five unbagged regression trees. At two chronological cutoffs, it
  checks the leaf IDs on later readings against scikit-learn.

## How many coordinates should a worker return?

A centered linear kernel on these five rows has rank two. Asking for
three axes keeps an all-zero third coordinate unless `remove_zero_eig`
is set. Changing the request after fitting affects the **next fit**.

```python
import pickle
from sklearn_rust import KernelPCA

x = [[1., 2.], [2., 5.], [3., 1.], [7., 4.], [9., 1.]]
model = KernelPCA(3, remove_zero_eig=True).fit(x)
model.set_params(n_components=1)
saved = pickle.loads(pickle.dumps(model))
print(saved.get_feature_names_out())       # ['kernelpca0' 'kernelpca1']
print(saved.transform([[4., 5.]]).shape)  # (1, 2)
```

`Nystroem(n_components=8)` on the same rows uses five landmarks. The
worker gets those rows, their original indices and the normalization
matrix in fitted order. It never draws another sample. `SparsePCA`
uses the saved ridge encoder to score new rows and the loadings to
reconstruct them. `KernelPCA` only has an inverse if it learned one;
that reconstruction is approximate.

The [restart checks](../tests/test_decomposition_state.py) require exact
coordinates on the same build. For independent fits, the small kernel
examples allow `1e-10` absolute error for rounding and sparse PCA allows
`3e-6` for differences in the iterative dictionary solver. Equal nonzero
eigenvalues can give different bases for the same subspace on a fresh fit.
On a larger holdout, `cargo xtask reference projection_restart_reference`
checks all 97 sampled row IDs and projects 521 new rows. The centered RBF
case checks the learned inverse too.

## Where is zero for a new query?

Train on `1` and `3`. Their mean is `2`. A query at `4` is two units
above that center, even if it arrives alone. Its centered dot products
with the training points are `2 × (−1)` and `2 × 1`.

```python
import pickle
from sklearn_rust import KernelCenterer

model = KernelCenterer().fit([[1., 3.], [3., 9.]])
worker = pickle.loads(pickle.dumps(model))
print(worker.transform([[4., 12.]]))  # [[-2.  2.]]
```

The worker receives the two training column means `[2, 6]`. Subtract
them from `[4, 12]`, then subtract the query row mean `8` and add the
training grand mean `4`. The [Lean proof](../proofs/Baselines.lean)
`centered_cross_kernel` shows why this gives the centered dot product
for each coordinate, without storing the training rows.

For random features, the worker needs the sampled weights and offsets
or the sketch's bucket and sign for each coordinate. A zero in a sparse
row still contributes `log(skewedness)` to a skewed chi-square map.
The [worker test](../tests/test_kernel_map_state.py) includes a completely
empty row and checks that changing the seed affects only the next fit.

Run `cargo xtask reference kernel_restart_reference` for a larger check.
Three maps project 521 sparse queries into 97 columns each. The centerer
returns one column for each of the 257 training points. The
[comparison](../benchmarks/tests/kernel_restart_reference.rs) requires
identical output after reloading and checks all 285,508 entries against
independent dense scikit-learn transforms within `1e-10`.

### Can a collision erase a feature?

With a single output bucket, every feature must land in it. The signs
decide which readings cancel. Try a small reading between two large ones:

```python
from sklearn_rust import PolynomialCountSketch

x = [[-(2.**60), 3., 2.**60]]
step = PolynomialCountSketch(degree=1, n_components=1, random_state=42)
print(step.fit_transform(x))  # [[3.]]
print(step.bitHash_)          # [[-1  1 -1]]
```

The signed sum is `2⁶⁰ + 3 − 2⁶⁰`. Rounding the first addition to
binary64 loses the three. The sketch now keeps that remainder in the
unused imaginary lane of the Fourier buffer. At degree one, the bucket
is already the answer. At higher degrees, [the exact convolution](../proofs/SketchBuckets.lean)
gives the same bucket totals as multiplying out all the terms. The
[numerical check](../benchmarks/check_kernel_units.py) expands up to four
factors directly and compares the result with the FFT.

Two other kernel maps need special care with **zero**. For a shifted log,
[the baseline](../proofs/KernelBands.lean) contributes even for absent
pixels. For `RBFSampler(gamma="scale")`, a very wide spread can make the
reported `_gamma` round to zero while its square root is still measurable.
The sampler computes frequencies before that rounding. The saved weights
remain authoritative for both dense and sparse queries.

## Can identical dictionaries learn differently?

Give two `MiniBatchNMF` models the same starting dictionary `[1, 1]`.
Use one component, squared error and no forgetting. One model sees a
row `[1, 1]`, the other `[2, 2]`. Both still have the dictionary `[1, 1]`.
Save them and give each the same new row `[2, 0]`. Which moves further?

| First row | First loading before saving | After `[2, 0]` | New dictionary |
|---|---:|---:|---|
| `[1, 1]` | 2/2 | (2 + 2)/(2 + 1) | `[4/3, 2/3]` |
| `[2, 2]` | 5/5 | (5 + 2)/(5 + 1) | `[7/6, 5/6]` |

The best weight for `[s, s]` is `s`. Starting at `1/1`, each loading
adds `s²` to both totals. The new row has weight 1: add `[2, 0]` to the
numerators and 1 to both denominators. The smaller totals move further.
The [Lean proof](../proofs/Coordinate.lean) `nmf_resume_gap` compares the
two first loadings by clearing denominators. The [restart tests](../tests/test_decomposition_state.py)
check the fractions with all three ways to save or copy.

In a longer stream, `MiniBatchNMF` also needs its original discount.
`IncrementalPCA` needs the old feature counts and scatter to combine
batches with different means. For `LatentDirichletAllocation`, the next
random draw and batch number determine the starting document weights
and how strongly the next batch changes the topics.

Two checks to try:

- `cargo test --locked --features serde --test decomposition_state` starts
  with zero variance and adds a row. It also checks that a rejected topic
  update leaves the posterior and sampler untouched.
- `cargo xtask reference continuation_reference` reloads each of the
  three Rust models before two updates, then compares against uninterrupted
  scikit-learn on 1,025 held-out rows. Try [changing the settings](streams/online.md#what-survives-a-change-of-settings).

### Which parts can be rebuilt?

`PCA` centers incoming rows. `TruncatedSVD` does not. The record keeps
that choice and the order of the learned axes. A sparse PCA query can
rebuild its centering plan from those axes and the training mean.
`cargo xtask reference pca_reference` compares both dense and sparse
queries after a restart, including 397 held-out handwritten digits.

`FastICA(whiten=False)` expects already whitened data and keeps no
whitening map. `FactorAnalysis` rebuilds the posterior map from the
loadings and noise variances. With zero factors the posterior has no
columns, but each feature still has a mean and a noise variance.

## Can one setting reverse the nearest neighbor?

Start at the origin. Row 0 is three blocks east. Row 1 is two blocks
east and two north. Which is closer? Which can you reach within three
blocks if you can only travel along the grid?

| Distance | Row 0 | Row 1 | Nearest ID | IDs at distance ≤ 3, nearest first |
|---|---:|---:|---:|---|
| Euclidean | 3 | √8 | 1 | 1, 0 |
| Manhattan | 3 | 4 | 0 | 0 |

Change the power **after fitting**. Which row will a saved copy choose?

```python
import pickle
from sklearn_rust import NearestNeighbors

x, q = [[3., 0.], [2., 2.]], [[0., 0.]]
model = NearestNeighbors(n_neighbors=1, radius=3., p=1).fit(x)
model.set_params(p=2)
saved = pickle.loads(pickle.dumps(model))
print(saved.effective_metric_, saved.kneighbors(q)[1].tolist())  # manhattan [[0]]
print(saved.radius_neighbors_graph(q, mode="distance").data.tolist())  # [3.0]
saved.fit(x)
print(saved.effective_metric_, saved.kneighbors(q)[1].tolist())  # euclidean [[1]]
```

`p` configures the **next** Minkowski fit. The index keeps its fitted
distance. Missing metric fields in older v1 records mean Euclidean.
`metric_params={"p": 1}` takes precedence over a constructor power and
warns when both are set. `w=None` means unweighted. Other powers,
feature weights and additional parameters are unsupported. Explicit
`"euclidean"` (`"l2"`) and `"manhattan"` (`"l1"`, `"cityblock"`)
select the named distance independently of `p`.

In Rust use `NearestNeighbors::new().fit_with_metric(&x, DistanceMetric::Manhattan)`
from `sklearn_rust::neighbors`. Either distance is at least the gap
along any single axis, so both can use the same KD-tree bound. A wide
Manhattan query scans rows directly: the [pixel shortcuts](pixel-neighbors.md)
use **squared Euclidean** distance.

Run `cargo xtask reference neighbor_restart_reference` to compare the
first 11 neighbors of 257 queries with scikit-learn 1.10.0 brute force.
The [Python checks](../tests/test_neighbors.py) also compare both CSR graph
modes. `sort_results` orders radius **distances**; connectivity rows
keep training-column order. With exact ties, the reference can return
different IDs depending on its search method.

The same choice applies to `KNeighborsTransformer` and
`RadiusNeighborsTransformer`. The k and radius classifiers and regressors
still use dense Euclidean search.

### Can a square root change the winner?

Measure from the origin to rows `[2**26, 1]` and `[2**26, 0]`. Their
squared distances are **2⁵² + 1** and **2⁵²**. Both are exact in float64,
but both square roots round to **2²⁶**. Euclidean search breaks the tie
by row ID. Squared Euclidean search can still distinguish the rows.

```python
from sklearn_rust import NearestNeighbors

x, q = [[2.**26, 1.], [2.**26, 0.]], [[0., 0.]]
for metric in ("euclidean", "sqeuclidean"):
    index = NearestNeighbors(n_neighbors=1, metric=metric).fit(x)
    print(index.kneighbors(q)[1].tolist())  # [[0]], then [[1]]
```

For `sqeuclidean`, a radius of `2.**52` includes only row 1. Squaring
the reported Euclidean distances would admit both. The
[scan](../src/neighbors/search.rs) compares direct sums of squares.
Very small squares can round to zero; overflow raises an error.

`algorithm="brute"` scans all rows. `"kd_tree"` uses median splits for
dense Euclidean or Manhattan rows. `"auto"` chooses that tree above
64 training rows with at most 12 columns and a compatible distance.
A compressed operand selects a scan; requesting a tree on sparse
training rows warns. In Rust, `fit_owned_with_algorithm` takes a
`SearchAlgorithm`, and `effective_algorithm()` reports the dense route
after [reload](../tests/neighbor_state.rs). Rust also supports direct
squared sums on compressed rows. The Python `sqeuclidean` option requires
dense operands and `auto` or `brute`. Ball trees, `leaf_size` and `n_jobs`
are unsupported.

### Why does one neighbor give two edges?

Imagine a graph with one column for each training row, including an
empty document. Which row wins when the query also has no known words?

```python
from scipy.sparse import csr_matrix
from sklearn_rust import KNeighborsTransformer, RadiusNeighborsTransformer

x = csr_matrix([[3., 0.], [2., 2.], [0., 0.]])
empty = csr_matrix((1, 2))
links = KNeighborsTransformer(n_neighbors=1, p=1).fit(x)
g = links.transform(empty)
print(g.shape, g.indices.tolist(), g.data.tolist())  # (1, 3) [2, 0] [0.0, 3.0]
print(links.kneighbors_graph().indices.tolist())    # [1, 0, 0]
ball = RadiusNeighborsTransformer(radius=0.).fit(x)
print(ball.transform(empty).nnz, ball.radius_neighbors_graph().nnz)  # 1 0
```

`fit_transform(x)` queries `x` explicitly. Each row can find itself.
In distance mode, asking for **k + 1** slots leaves room for the first
k other neighbors even after adding the row itself. The
[rank argument](../proofs/Neighbors.lean) (`extra_graph_edge`) allows
ties. It does not promise a diagonal edge: with three identical rows and
two slots, Rust keeps columns 0 and 1 even for row 2. The reference can
break cutoff ties differently.

The same extra slot applies to the new query `empty`. Switch to
`mode="connectivity"` to get just k entries of value 1. In contrast,
omitting the query in `kneighbors_graph()` or `radius_neighbors_graph()`
removes only the asking row. A radius includes its boundary, so a
different row at distance zero still counts. Inspect `indices` and
`indptr`: a dense display hides the difference between no edge and a
stored zero. The [mixed-input checks](../tests/test_graph_transformers.py)
also check self distances separately: direct differences give zero,
while dense norm subtraction can leave a small rounding residual.

Run `cargo xtask reference neighbor_restart_reference` for the
[compressed comparison](../benchmarks/tests/neighbor_restart_reference.rs):
4,097 training rows, 257 independent queries and eight nonzero values
per row across 65,537 features. It checks both distances and both graph
modes after a restart, including which training columns were selected.

## What is the nearest document to an unseen word?

Train on two documents and an empty string. The word *green* is outside
the saved vocabulary. How many entries does its feature row have? How
many edges does a graph with radius zero store?

```python
import pickle
from sklearn_rust import CountVectorizer, NearestNeighbors

words = CountVectorizer(sparse_output=True)
x = words.fit_transform(["red red red", "red red blue blue", ""])
search = NearestNeighbors(n_neighbors=3, p=1, radius=0.).fit(x)
encoder, saved = pickle.loads(pickle.dumps((words, search)))
q = encoder.transform(["green"])
print(q.nnz, saved.kneighbors(q)[1].tolist())  # 0 [[2, 0, 1]]
graph = saved.radius_neighbors_graph(q, mode="distance")
print(graph.nnz, graph.indices.tolist(), graph.data.tolist())  # 1 [2] [0.0]
```

An absent feature means **zero occurrences**. The query and document 2
both have no known words, so they are at distance zero. In the graph,
that zero is a **stored edge**. Removing it would discard the closest
document. Change `p` to 2 and rerun: rows 0 and 1 swap places.

SciPy inputs are converted to CSR, summing duplicate coordinates.
Values must be finite. In Rust, `NearestNeighbors::fit_sparse` and
`fit_sparse_with_metric` return a `SparseIndex` that takes dense or CSR
queries. A dense `Index` accepts CSR via `kneighbors_sparse` and
`radius_neighbors_sparse`. A sparse operand selects an exact scan, even
if a dense fit has a KD-tree. The v1 record stores the compressed rows,
their shape, the metric and defaults. The [Rust checks](../tests/sparse_neighbors.rs)
fit four rows wider than any dense allocation and reject damaged records.

### Can an empty training document change the predicted class?

Give class 99 a document containing *red* twice. Give class 7 two
documents containing *blue* once and twice. A query containing only
*green* has no known words. Predict the class, then add a blank document
to class 99 and try again.

```python
import pickle
from sklearn_rust import CountVectorizer, NearestCentroid, Pipeline

pipe = Pipeline([("words", CountVectorizer(sparse_output=True)),
                 ("means", NearestCentroid())])
docs, labels = ["red red", "blue", "blue blue"], [99, 7, 7]
pipe.fit(docs, labels)
saved = pickle.loads(pickle.dumps(pipe))
pipe.fit(docs + [""], labels + [99])
for model in (saved, pipe):
    print(model.named_steps["means"].centroids_.tolist(),
          model.predict(["green", "red", "blue"]).tolist())
```

| Training | Mean for 7 (blue, red) | Mean for 99 | Predictions |
|---|---|---|---|
| Before, after reload | (1.5, 0) | (0, 2) | 7, 99, 7 |
| Add the blank document | (1.5, 0) | (0, 1) | 99, 99, 7 |

The empty document adds zero counts **and one row** to the divisor.
The unknown word is still `(0, 0)`. Its nearest center changed.
The [restart checks](../tests/test_sparse_centroid.py) also cover a
midpoint tie, repeated integer entries and a failed refit.

`NearestCentroid` uses Euclidean distance, uniform priors and no
shrinkage. The lowest sorted class wins ties. Two classes are required.
For all-constant data Rust applies that tie rule; scikit-learn 1.10.0
rejects the fit because every feature has zero variance. Neither storage
layout accepts NaNs. In Rust use `fit_sparse` or `predict_sparse` on
compressed rows and `fit` or `predict` on dense ones, in either
combination. The [100,000-document example](../examples/sparse_text.rs)
stores two dense class rows. The saved index has the same format for
both fits. Its size grows with classes × vocabulary size.

**A rounding boundary.** Train class 99 on `[1e15, 1, -1e15]` and class
7 on `[0, 0]`. The exact mean for 99 is `1/3`, so `0.16` is on the
class-7 side of `1/6`. The pinned dense reference predicts 7. Its CSR
mean is `0.3125`, moving the boundary to `0.15625` and the prediction
to 99. Rust now [compensates the sum](#can-the-choice-of-storage-change-a-mean)
before dividing and predicts 7 in both layouts. This improves this
case without guaranteeing exact arithmetic. Reloading keeps an older
mean; **refit** to recompute it.

### Can shifting every point change a radius-zero graph?

Query `(a, 0)` against `(a, 2)`, `(a, 1)` and `(a, 0)`. Only row 2
coincides with the query. Change **only** the common coordinate:

| `a` | Spacing above `a²` in `f64` | Rust IDs at radius 0 | scikit-learn 1.10.0 Euclidean brute-force IDs |
|---:|---:|---|---|
| 2²⁶ | 1 | 2 | 2 |
| 2²⁷ | 4 | 2 | 1, 2 |
| 2²⁸ | 16 | 2 | 0, 1, 2 |

With squared norms and a dot product, `a² + 1` can round to `a²`
before the common term cancels. At the next scale even `a² + 4` rounds
away. Subtracting coordinates first keeps the gaps 2, 1 and 0 in this
example. Manhattan distance also keeps all three gaps in both libraries.
Run `python -m pytest -q tests/test_sparse_neighbors.py` with the
[benchmark pins](../benchmarks/requirements.txt) to reproduce the dense
and CSR cases and compare ordinary mixed inputs.

## Which neighbor is me?

Train on three readings: **1, 1, 4**. The first two readings have
identical coordinates but different row IDs. Ask for one neighbor.

| Query | Excluded row | Nearest row | Distance |
|---|---:|---:|---:|
| Training row 0 | 0 | 1 | 0 |
| Training row 1 | 1 | 0 | 0 |
| Training row 2 | 2 | 0 | 3 |
| A new reading of 1 | none | 0 | 0 |

Omitting `X` from `kneighbors()` excludes the row asking the question.
Passing `[[1.]]` excludes nothing. Ties go to the smaller training ID.
In a sparse distance graph, a stored zero is a real edge.

The record saves the rows in order. Loading it rebuilds the search
tree when useful. A deep copy can copy the existing tree directly.
The [Lean proof](../proofs/Neighbors.lean) `rebuild_rank` shows why a
different visit order preserves rank when the same distance and row ID
pairs are considered. The [restart tests](../tests/test_neighbor_state.py)
also return a fitted index from a separate worker.

How much memory does one more row need? With 64 features per row,
16,384 rows fill 8 MiB. Adding 512 bytes can force a full buffer to
grow. The [reload experiment](../BENCHMARKS.md#what-does-one-extra-training-row-cost)
shows why starting with **less** space can help when the next allocation
doubles the capacity.

Run `cargo test --locked --features serde --test neighbor_state` to
try duplicate rows and malformed records.
`cargo xtask reference neighbor_restart_reference` compares restored 3- and 33-feature searches
with scikit-learn's brute-force results.

### Does an outlier need a probability column?

Fit `RadiusNeighborsClassifier` with training labels `2**63` and
`2**63 + 1` and `outlier_label=-1`. The decoder needs three labels,
but the classifier has only two probability columns:

| Neighborhood | Prediction | Probabilities |
|---|---:|---|
| Only the first training point | `2**63` | `[1, 0]` |
| Only the second | `2**63 + 1` | `[0, 1]` |
| Empty | `-1` | `[0, 0]` with a warning |

Appending `-1` by converting both unsigned IDs to doubles would change
the second prediction even for an exact match. The
[Python wrapper](../python/sklearn_rust/neighbors.py) preserves the keys
when it extends the decoder. A known fallback uses its existing column;
`"most_frequent"` breaks ties in sorted label order.
[Lean](../proofs/Neighbors.lean) checks these rules for exact keys and
[restart tests](../tests/test_neighbor_state.py) check the labels and
probability rows before and after saving.

### Can a cutoff move past both neighbors?

Fit `LocalOutlierFactor` to four readings. At contamination `0.345`
the requested rank is about `1.035`. Three scores tie, including both
neighbors of that rank.

```python
from sklearn_rust import LocalOutlierFactor

model = LocalOutlierFactor(n_neighbors=3, contamination=.345)
print(model.fit_predict([[0.], [0.], [1.], [2.]]).tolist())  # [1, 1, -1, 1]
print(model.offset_)  # -0.9444444444472223
```

Multiplying each tied score by its interpolation weight before adding
used to give `-0.9444444444472222`. That one-step increase marked **all
four** readings as outliers. Interpolating from the nearer score keeps
the tie. Both this estimator and `EllipticEnvelope` compute the rank
through a percentage: for `5/12` of 13 readings it becomes
`5.000000000000001` rather than `5`. Either change can move a whole
group across the strict cutoff. [Lean](../proofs/RankInterpolation.lean)
counts the affected scores. The [percentile check](../benchmarks/check_percentile_cuts.py)
uses NumPy on each detector's own training scores.

### How far is one bandwidth?

Fit a Gaussian to a single point at zero. Moving one bandwidth away
subtracts exactly `0.5` from the mathematical log density. Try two
units in which squaring the distance first would give zero or infinity:

```python
import pickle
from sklearn_rust import KernelDensity

for h in (1e-200, 1e200):
    model = KernelDensity(bandwidth=h).fit([[0.]])
    model.set_params(bandwidth=.5)  # for a future fit
    saved = pickle.loads(pickle.dumps(model))
    origin, moved = saved.score_samples([[0.], [h]])
    print(moved - origin)  # -0.5 in both units
```

When the squares leave range, the [scorer](../src/neighbors.rs) changes
units before squaring. It also keeps a correction for tiny weights and
rescales it when a larger weight arrives. A point too far away to
contribute still counts in the training size; if every log weight is
beyond range, the log density is `-inf`. [Lean](../proofs/GaussianMass.lean)
checks the exact unit changes and mass conservation given weight ratios
and exact residuals. The [numerical check](../benchmarks/check_density_units.py)
compares reloaded scores with direct small-coordinate formulas.

### Can a distant neighbor still win?

Consider five labeled points. The center has two matching neighbors
at squared distance `a² + 1` and two mismatches at `a² + 4`. Each
outer point is just one unit from a mismatch. At large `a`, only the
center contributes appreciably to the expected number of correct
leave-one-out predictions. How much does it contribute?

```python
import math
import pickle
from sklearn_rust import NeighborhoodComponentsAnalysis

a = 1e155
x = [[0., 0.], [a, 1.], [a, 2.], [-a, 1.], [-a, 2.]]
y = [1, 1, 0, 1, 0]
model = NeighborhoodComponentsAnalysis(init="identity", tol=1., warm_start=True)
z = model.fit_transform(x, y)
assert model.n_iter_ == 0  # inspect the initial map
assert math.isclose(model.objective_, 1 / (1 + math.exp(-3)))

model.components_.fill(0.)  # edit the report
saved = pickle.loads(pickle.dumps(model))
assert (saved.fit_transform(x, y) == z).all()
```

The answer is **0.952574**, even though neither square fits in a
double. Subtract the smallest squared distance before taking the
exponential: the four weights are `1, exp(-3), 1, exp(-3)`. The
center cannot vote for itself. Mirroring the groups cancels the
horizontal gradient, so the vertical separation drives the first step.

The [solver](../src/neighbors/nca.rs) normally uses a matrix product.
When a large common distance hides the gap, it compares neighbors by
subtracting products in [integer units](../src/reduction/products.rs).
For sensitive gradient entries it contrasts matching and mismatching
neighbors before rounding. This takes extra work but stores at most one
row of weights. Public coordinates use the original inputs. A warm start
uses the saved projection and its rank; turn off `warm_start` to fit a
different rank.

[Lean](../proofs/NeighborhoodMass.lean) checks the algebra for supplied
weights. The [numerical checks](../benchmarks/check_neighborhood_mass.py)
use central differences and mirrored groups. Projected coordinates and
optimizer steps still need to be representable.

## Can a new column recover a missing label?

Two weather stations share reports. The first saves only **wind** and
**rain**. The second adds **snow**. Can the second station tell whether
it snowed yesterday from the first station's saved indicators?

| Original report | Saved `[wind, rain]` | Re-encoded `[rain, snow, wind]` | Direct from the report |
|---|---|---|---|
| rain, rain, wind | `[1, 1]` | `[1, 0, 1]` | `[1, 0, 1]` |
| snow, wind | `[1, 0]` | `[0, 0, 1]` | `[0, 1, 1]` |
| wind | `[1, 0]` | `[0, 0, 1]` | `[0, 0, 1]` |

The last two saved rows are identical. The extra zero means **no
record of snow**. To recover a one, you need the original observation.

```rust
use sklearn_rust::preprocessing::MultiLabelBinarizer;

fn main() -> Result<(), &'static str> {
    let old = MultiLabelBinarizer::from_classes(vec!["wind", "rain"])?;
    let new = MultiLabelBinarizer::from_classes(vec!["rain", "snow", "wind"])?;
    let report = [["snow", "wind"]];
    let saved = old.transform_sparse(&report)?;
    let recovered = old.inverse_transform(&saved)?;
    assert_eq!(new.transform(&recovered)?.row(0).to_vec(), [0., 0., 1.]);
    assert_eq!(new.transform(&report)?.row(0).to_vec(), [0., 1., 1.]);
    Ok(())
}
```

**Try it.** Declare `"snow"` in the first vocabulary too, even if it
never snowed during training. Which assertion changes? Reordering or
dropping columns is safe if you decode with the old names first. Adding
an unknown name can lose information. The [Lean proof](../proofs/Baselines.lean)
`multilabel_reencode` gives the exact condition for *every* report.

For **this batch**, only the labels actually missed matter. Re-encoding
the saved rows works exactly when the new vocabulary includes none of
them. Suppose you also saved the set of missed labels, `{"snow"}`.
You know the new snow column has a one somewhere. All seven nonempty
subsets of these three rows remain possible. Moving snow to any of them
preserves every old indicator, row offset and missed label.
[Lean](../proofs/DeclaredKeys.lean) proves this for any batch length;
the [small-batch check](../benchmarks/check_declared_keys.py) groups
original reports by those same observations.

In Python, `MultiLabelBinarizer(classes=["wind", "rain"], sparse_output=True)`
leaves a generator untouched during `fit`. `transform` reads it once
and warns once about ignored labels. A repeated label sets one bit.
The Rust model saves class names in output order and rebuilds a sorted
lookup index on reload. A sorted vocabulary still uses the v0.10 record.

The [reference check](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=preprocessing.MultiLabelBinarizer)
starts at ID `2⁵³`. Casting the next ID to a double would merge two
columns. After a restart we check all 131,073 names, the sparse positions
and values for 32,769 reports, then 4,097 independently generated inverse
rows. Run `cargo xtask reference preprocessing_reference` to reproduce it.

## What does an empty indicator block mean?

Two shops both show one column for **coffee** and one for **tea**.
The first also sells **cocoa** but drops its first category to save a
column. The second has never sold cocoa. Both ignore unknown drinks.

| Drink | Both shops encode | First shop decodes | Second shop decodes |
|---|---|---|---|
| coffee | `[1, 0]` | coffee | coffee |
| tea | `[0, 1]` | tea | tea |
| water | `[0, 0]` | cocoa | `None` |

Water has no column. Once the first shop has dropped cocoa, there's
no way to tell those two drinks apart from their indicators. Saving
just the visible column names would lose the rule for decoding zeros.
The model saves the full vocabulary and drop policy. On reload, it
rebuilds each block's position. Try the [Rust example](../tests/encoding.rs)
with `cargo test --locked --features serde --test encoding identical_one_hot`.
The [Lean proof](../proofs/Baselines.lean) `one_hot_zero_gap` works
for any list of retained labels.

For a **single fitted encoder**, two accepted rows give identical
indicators exactly when, in every field, their keys agree or neither key
has a visible column. In particular, an ignored unknown can match a
known key only if that key is the dropped first level. `drop="if_binary"`
does this only for fields with two fitted levels. With errors enabled,
the encoder still checks unknowns in fields that contribute no columns.

```python
from sklearn_rust import OneHotEncoder

hot = OneHotEncoder(drop="first", handle_unknown="ignore")
z = hot.fit_transform(iter([["tea", 7], ["tea", 7]]))
assert z.shape == (2, 0)
assert hot.inverse_transform(z).tolist() == [["tea", 7], ["tea", 7]]
assert hot.inverse_transform(hot.transform([["water", 9]])).tolist() == [["tea", 7]]
```

To recover only what the indicators establish, use
[`ColumnTransformer.inverse_transform(z, partial=True)`](research/lineage.md#how-can-we-check-a-recovered-category)
on the composed output or `OneHotEncoder::inverse_partial` in Rust.
Both fields above are ambiguous because the fitted encoder ignores
unknowns. With unknowns forbidden the same empty row identifies both.

**What if we kept the warning?** When enabled, it flags a field if at
least one row there was unknown. If the first shop has just one blank
drink block and the field was flagged, that row must be unknown. With
two blank blocks either row could instead be cocoa. Without a warning
in a reporting mode both are cocoa. The [ambiguity proof](../proofs/DeclaredKeys.lean)
uses the whole batch and the flag. The inverse receives only the bits.

For a nonempty batch of dropped constants the Python wrapper decodes
even a zero-width CSR or CSC result. It uses the dense empty shape,
which holds no values, since native CSR requires positive width.
Scikit-learn 1.10.0 rejects zero-width inverse inputs. In nonempty
blocks the standalone inverse requires real zeros and at most one
unit entry. A complex dtype can store these values; a nonzero imaginary
part is an error.

[Lean](../proofs/IndicatorBlocks.lean) checks the collision rule for
distinct fitted keys and shows that each column's name, dense bit and
sparse address refer to the same retained level, even after several
empty blocks. This is a position guarantee: a custom naming function
can give two levels the same string. Python reads the retained keys from
the fitted encoder before calling the naming function. Editing `categories_`
cannot relabel an indicator, and a callback that refits the wrapper cannot
mix two vocabularies in one result. [Tests](../tests/test_one_hot.py) also
cover reused row buffers and failed conversions during refit. `fit_transform`
materializes each row once and publishes the new vocabulary only after
encoding succeeds.

The [declared-order example](ordinal.md#why-do-s-and-xl-both-decode-as-s)
works even if the first shop has never sold its baseline item. A saved
encoder keeps the original catalog. For a custom order it rebuilds a
mapping from sorted rank to catalog position when loading. Old sorted
records still reject reordered or duplicate entries.

With [frequency grouping](ordinal.md#which-size-wins-a-tie), save the
**original positions** of pooled labels. Training counts are unnecessary:
loading reconstructs both directions of the compact code map. Manual
baselines are stored as compact codes and must identify retained labels.
The [checkpoint checks](../tests/category_frequency.rs) reject repeated
or out-of-range group positions and a baseline that points into the pool.
Ungrouped models with automatic drop rules keep their earlier format.

For [large order IDs](ordinal.md#which-order-did-the-customer-place),
Python keeps signed and unsigned 64-bit keys in their existing formats.
Only larger magnitudes outside both ranges need a sign and base-2³²
digits. Reload rejects a wide record for an ID that fits a compact
format. The [wheel checks](../tests/test_encoder_inputs.py) also
round-trip a tuple label with a wide member. A saved encoder remembers
its fitted column names and explicit output setting. The row index
comes from the next query. Cloning preserves the output setting but
learns column names afresh.

If unknowns reach the pool, an empty block can still uniquely identify
a dropped frequent label. In a field without a pool, an ignored unknown
can mimic that baseline. In Python, `ColumnTransformer.inverse_transform`
with `partial=True` marks pooled and ambiguous cells in `missing`. It
can still recover a real `None` or a literal `"infrequent_sklearn"`:
the [mask comes from the fitted codes](../tests/test_category_frequency.py)
before conversion to display labels.

Even a **one-member pool** returns no literal. Suppose `M` sold twice,
`S` sold once and the minimum was two. With unknowns rejected, the pool
indicator can only mean `S`, yet partial recovery marks it unavailable.
With unknowns routed to the pool, the same indicator could also mean
`XL`. The [recovery proof](../proofs/CategoryRouting.lean)
`singleton_exception` singles out the first case: it is the only way
a known level can be withheld with no other explanation for its block.
The [checks](../benchmarks/check_category_pool.py) enumerate possible
inputs for dense, CSR, CSC and COO blocks, including empty ones.

An ordinal column also needs its own vocabulary. If a training NaN
occurred only in the first column, a pair of NaNs in a new row can
encode as `[-2, -1]`: one learned missing value and one unknown.
`cargo xtask reference ordinal_reference` checks the restored codes
and sparse one-hot columns against scikit-learn on 4,097 held-out rows.

## Which rank does a tie get?

Fit nine landmarks to eight readings. Two adjacent landmarks equal `2`,
at ranks `2/8` and `3/8`. The fitted transformer uses their midpoint,
`0.3125`. A reading above the largest landmark gets rank `1`.

Why the midpoint? Count in sixteenths. The extreme ranks are `4` and `6`.
Picking `5` is at most one step from either end. Picking either end puts
you two steps from the other. The [Lean proof](../proofs/Baselines.lean)
`tied_rank_center` shows this for any interior tie interval.

```python
import pickle
from sklearn_rust import QuantileTransformer

rank = QuantileTransformer(n_quantiles=9).fit([[1.], [2.], [2.], [2.], [3.], [4.], [6.], [10.]])
rank.set_params(n_quantiles=2)  # for the next fit
saved = pickle.loads(pickle.dumps(rank))
z = saved.transform([[2.], [20.]])
print(z.ravel())                            # [0.3125 1.    ]
print(saved.inverse_transform(z).ravel())   # [ 2. 10.]
```

The inverse recovers the upper landmark `10`, not the out-of-range
reading `20`. The saved columns determine the rank grid. Sparse queries
keep their implicit zeros. A fitted `PowerTransformer` instead saves
one exponent per feature and, when standardized, its log origin, mean
and scale. The [restart checks](../tests/test_marginals.py) include a
worker that applies a power fitted on negatives to a positive reading.
The [larger comparison](../benchmarks/tests/projection_restart_reference.rs)
checks both directions on 17 columns with continuous and rounded readings.

### Can two identical readings have a different median?

Let `u` be the smallest positive binary64 value. Rounding `u/2` to
nearest even gives zero, so `u/2 + u/2` loses both halves. Computing
the midpoint once returns `u`. Dense and sparse median imputation,
the `RobustScaler` center and the unweighted `DummyRegressor` median
now agree on all 8,385 [pairs](../benchmarks/check_percentile_cuts.py)
from `-64u` to `64u`. [`split_halves`](../proofs/RankInterpolation.lean)
shows exactly when a constant is lost on this uniform grid.

## What does a scale of one mean?

Try `MinMaxScaler` on two columns. Both start at zero. One is constant;
the other already spans a full unit. Both initially transform `0.25`
to `0.25`, because the scaler uses a divisor of one for a constant column.

| Training values | Saved maximum | After adding 0.5 | New transform of 0.25 |
|---|---:|---:|---:|
| 0, 0 | 0 | 0.5 | 0.5 |
| 0, 1 | 1 | 1 | 0.25 |

The scaler saves the observed extrema and rebuilds the multiplier on
load. On these nonnegative values `MaxAbsScaler` gives the same answers.
Run `cargo test --locked --features serde --test numeric_state` for
the [worked example](../tests/numeric_state.rs). The [Lean proof](../proofs/Streaming.lean)
`extrema_resume_gap` compares the divisors in exact arithmetic. Multiply
the example by four to get `q=1`, `a=2` and `u=4`.

`RobustScaler` can also use one for a **varying** column. On
`[-9, 0, 0, 0, 10]`, the lower and upper quartiles are the second and
fourth readings. Both are zero. In general, on `n` sorted observations,
look at zero-based positions `floor((n-1)/4)` and `ceil(3*(n-1)/4)`.
The exact interquartile range is zero **if and only if** those two readings
agree. The [proof](../proofs/BatchExtrema.lean) includes interpolated
quartiles and two-row samples. The implementation also substitutes one for
positive ranges strictly below `10 * np.finfo(float).eps`. The
[enumeration](../benchmarks/check_batch_extrema.py) checks both sides of
that threshold.

### Can the inverse recover a clipped reading?

Fit on **10 and 14**. Map 10 to −1 and 14 to 1. Now try two unseen
readings. Without clipping, `16 → 2` and `20 → 4`. What can the inverse
recover if both are reported as 1?

| Training readings | Clip? | Output for 16, 20 | Inverse of that output |
|---|---|---|---|
| 10, 14 | No | 2, 4 | 16, 20 |
| 10, 14 | Yes | 1, 1 | 14, 14 |
| 10, 14, then 18 | Yes | 0.5, 1 | 16, 18 |

```rust
use sklearn_rust::{array, preprocessing::MinMaxScaler};

let mut fit = MinMaxScaler::fit_with_range(&array![[10.], [14.]], (-1., 1.))?;
let held = array![[16.], [20.]];
let clipped = fit.transform_with(&held, Some(fit.feature_range()))?;
assert_eq!(fit.inverse_transform(&clipped)?, array![[14.], [14.]]);
fit.partial_fit(&array![[18.]])?;
assert_eq!(fit.transform_with(&held, Some(fit.feature_range()))?, array![[0.5], [1.]]);
```

The inverse knows the map, but a clipped value no longer says **how far**
the reading passed the maximum. `Streaming.clipping_loses_distance`
[proves this](../proofs/Streaming.lean) for a positive training span in
exact arithmetic. A constant column instead uses a divisor of one.
Run `cargo test --locked --test preprocess clipping` to check both
[the dense and sparse examples](../tests/preprocess.rs).
When timing the inverse, prepare the scores separately. Even identical
numbers can be [stored in a different order](../BENCHMARKS.md#does-clipping-save-a-pass).

In Python, `MinMaxScaler((-1, 1), clip=True)` gives the second row.
Clipping uses the current bounds. The multiplier and offset change only
after a successful `fit` or `partial_fit`. A checkpoint keeps the
training extrema and fitted range, even if you change `feature_range`
before reloading. Older checkpoints use `(0, 1)`; they can resume, but
need a fresh `fit` to report `n_samples_seen_` because they lack a count.

For `MaxAbsScaler(clip=True)`, the bounds are always −1 and 1.
In Rust, use `transform_with(&x, true)` or `transform_sparse_with(&x, true)`.
With either Python scaler, `copy=False` allows writing results back
to writable floating arrays. Canonical CSR and CSC can also be reused
by `MaxAbsScaler`. Read-only, integer or duplicate-coordinate inputs
get separate storage. [Compare these cases with scikit-learn](../tests/test_extrema.py).

### Which clipped fields can a column transformer restore?

The standalone inverse above returns the reading at the boundary.
`ColumnTransformer` asks for the **original** reading. Even a genuine
training maximum is ambiguous once clipping is on:

```python
from sklearn_rust import ColumnTransformer, MinMaxScaler

columns = ColumnTransformer([
    ("level", MinMaxScaler((-1, 1), clip=True), [1]),
], remainder="passthrough").fit([[1., 10.], [2., 14.]])
z = columns.transform([[3., 12.], [4., 14.], [5., 20.]])
part = columns.inverse_transform(z, partial=True)
assert part.values.tolist() == [[3., 12.], [4., None], [5., None]]
assert part.missing[:, 1].tolist() == [False, True, True]
```

The default strict inverse raises for this batch. With defined units, an
interior reading or a genuine NaN survives. Use the **same clipping
settings** as when producing the matrix. If another branch widened the
output, even `0.699999988079071` can be the `float32` endpoint for `0.7`.
The decoder checks that exact rounded value only if the whole scaled block
could have had that precision. A wider join can leave the precision
ambiguous, so this check is conservative.

[Lean](../proofs/ClippedRecovery.lean) characterizes the possible sources
for a fixed exact affine map and supplied bounds. The
[independent check](../benchmarks/check_clipped_recovery.py) groups
complete dense and sparse outputs and compares the inputs in each group.

### Does an absent pixel change the scale?

For `MaxAbsScaler`, an absent CSR entry is an observed zero. Try two
features. The first has no stored entries. The second has one value, −1.
Both divisors start at 1, but only one column has actually seen a unit
value. Which column changes when a reading of 0.5 arrives after reload?

```python
import pickle
from scipy.sparse import csr_matrix
from sklearn_rust import MaxAbsScaler

saved = MaxAbsScaler().fit(csr_matrix([[0., -1.], [0., 0.]]))
query = csr_matrix([[.25, .25]])
resumed = pickle.loads(pickle.dumps(saved))
resumed.partial_fit([[.5, .5]])
print(saved.transform(query).data)    # [0.25 0.25]
print(resumed.transform(query).data)  # [0.5  0.25]
```

Only the first maximum rises. You can mix dense and sparse batches.
Python combines repeated coordinates before taking absolute values, so
`5` and `-7` at the same position contribute `2`, not `7`. Sparse
transforms return CSR by default, retaining stored zeros and empty rows.

For `MaxAbsScaler` and `StandardScaler`, even `[2**60, 1, -(2**60)]`
at one coordinate contributes **1**. A stored NaN makes that reading
missing; it cannot hide an infinite contribution. The
[sparse tests](../tests/test_sparse_scaling.py) check training, updates
and both transform directions without modifying repeated entries.

In Rust, pass `&CsrMatrix` to `fit` or `partial_fit`, then call
`transform_sparse` or `inverse_transform_sparse`. For stored NaNs use
`CsrMatrix::with_missing` with `fit_sparse` or `partial_fit_sparse`.
The fitted state needs one maximum per column. Neither operation builds
a dense rows-by-columns matrix.

### Can one missing batch change the next answer?

Compare columns `[NaN, NaN]` and `[0, NaN]`. A stored NaN means
**missing**. In the second column, zero is an observation even when
its CSR entry is absent. What scales will you get after seeing `[4, 4]`?

```python
import pickle
import numpy as np
from scipy.sparse import csr_matrix
from sklearn_rust import MaxAbsScaler

first = csr_matrix([[np.nan, 0.], [np.nan, np.nan]])
fit = MaxAbsScaler().fit(first)
print(fit.scale_)                            # [nan  1.]
resumed = pickle.loads(pickle.dumps(fit))
print(resumed.partial_fit([[4., 4.]]).scale_)  # [nan  4.]
all_rows = np.vstack([first.toarray(), [4., 4.]])
print(MaxAbsScaler().fit(all_rows).scale_)   # [4. 4.]
```

`MaxAbsScaler` and `MinMaxScaler` skip missing readings **within** each
batch. When an entire column is missing, the batch statistic is undefined.
Combining extrema **between** batches propagates that NaN, in either order,
as in scikit-learn 1.10.0. A fresh fit on the combined rows can therefore
give a different answer. `RobustScaler` learns its median and
[percentile span](scaling.md#can-one-missing-zero-change-a-score) in one
fit. Its default checkpoint still stores just the two fitted vectors.
Older Python wrappers recover the default settings on load. All three reject infinities, leave
missing inputs missing and preserve undefined statistics across reload.
JSON represents them as `null`. A one-sided missing min/max pair is
invalid. The same holds for center/scale when both are enabled. A disabled
robust statistic uses `None` in Python and the identity offset or divisor
in Rust. Rust returns undefined statistics without NumPy's
all-missing-slice warnings.

An undefined divisor also exposes a difference **at transform time**.
Dense zero divided by NaN is NaN. Sparse scaling touches only stored
values: an explicit zero becomes NaN, but an absent entry stays zero.
Use missing-aware CSR in Rust for a transform that might produce NaNs;
the finite-only type returns an error in that case. [Run the pinned
comparison](../tests/test_sparse_scaling.py) with
`python -m pytest -q tests/test_sparse_scaling.py`.

### Can a missing mean still give a usable scale?

Yes. After the first batch below, the feature has zero observations.
The next **dense** update yields a variance of 9, but the old undefined
mean still enters the running sum. With centering disabled, the only
statistic needed to invert a reading is the divisor, 3.

```python
import numpy as np
from sklearn_rust import ColumnTransformer, StandardScaler

columns = ColumnTransformer([("sensor", StandardScaler(with_mean=False), [0])])
columns.fit([[np.nan], [np.nan]])
sensor = columns.transformers_[0][1]
sensor.partial_fit([[2.], [8.]])
assert np.isnan(sensor.mean_[0]) and sensor.scale_[0] == 3
z = columns.transform([[9.], [np.nan]])
np.testing.assert_equal(z, [[3.], [np.nan]])
part = columns.inverse_transform(z, partial=True)
assert not part.missing.any()
np.testing.assert_equal(part.values.astype(float), [[9.], [np.nan]])
```

The second query reading is a known NaN. With centering enabled, the
undefined mean would erase both rows and the mask would mark both as
unavailable. A **sparse** update restarts the moments if all old feature
counts are zero. Otherwise it keeps a feature's previous scatter when
the incoming batch lacks readings. The [history check](../benchmarks/check_scale_recovery.py)
derives the mask from batch gaps and active settings across reloads.

The four Python scalers use fitted native units for transformations and
recovery. Editing exported arrays such as `scale_` does not set new units.
`fit_transform` reads the training input once and finishes the output
before replacing a prior fit. This matters when a centered reading
overflows the query dtype even though its moments fit in binary64.
[Lean](../proofs/ScaleRecovery.lean) covers the exact inverse and the
availability of the required statistics. Rounding is checked separately.

### Which columns survive a restart?

Suppose the first of three sensors never reported a value while training.
`SimpleImputer` normally drops it. A later reading from that sensor
cannot change the fitted width. With `keep_empty_features=True`, a
missing reading gets a zero instead. In a JSON checkpoint, `null` means
“drop this column” and `0` means “keep it with a zero fill.”

The choice of imputer also affects what travels with the model:

- `SimpleImputer` saves one statistic per input column. With `add_indicator=True`
  it also saves the original positions of columns with missing readings.
  A dropped sensor still gets a flag. Older checkpoints without indicators
  retain their original output width.
- `VarianceThreshold` saves its training statistics and cutoff, keeping only
  values **strictly** above that cutoff.
- `KNNImputer` needs the training rows, in order, to choose donors for
  each missing value. The file grows with the number of training rows.
- `IterativeImputer` saves the initial fills, bounds and fitted linear
  predictors in replay order. The predictors use the **retained** column
  numbers. The appended missing indicators use the **original** numbers.
  They can still flag the first sensor even when its values were dropped.

### What does a blank sparse reading mean?

The first sensor reported **0, 2, 0** across three rows. CSR can store just
the 2. What will fill the first gap tomorrow: 2, 2/3 or 0?

```python
import numpy as np
from scipy.sparse import csr_matrix
from sklearn_rust import SimpleImputer

gap = np.nan
train = csr_matrix([[0, gap, 0, gap], [2, 0, 4, gap], [0, 2, gap, gap]])
tomorrow = csr_matrix([[gap, 0, gap, 12]])
fit = SimpleImputer(add_indicator=True).fit(train)
print(fit.statistics_)                    # [2/3, 1, 2, nan] (approximately)
print(fit.indicator_.features_)           # [1, 2, 3]
print(fit.transform(tomorrow).toarray())  # [[2/3, 0, 2, 0, 1, 0]]
```

The mean divides 2 by **three**. Try `strategy="median"`: the middle
reading is **0**. Only a stored NaN is missing. Column 0 had no gaps at
fit time, so its new gap gets no flag. Column 3 has a flag but no value
column: even the new 12 is dropped. To see that value, refit with
`keep_empty_features=True`. This example expands just the six output
cells for display.

Save and reload the same fitted model to switch between dense and sparse
queries. Python returns a dense array for dense queries and CSC for sparse
ones, even for zero output columns. Duplicate coordinates are summed on a
private copy before looking for gaps. For a fitted `indicator_`, give
`transform` a Boolean mask: set `mask = tomorrow.copy()` and replace its `data` with
`np.isnan(mask.data)`. A standalone `MissingIndicator` takes the numeric
readings and by default rejects the new gap in column 0.

Rust accepts `CsrMatrix::with_missing` via `fit_sparse` or
`fit_sparse_with_options`. `transform_sparse` produces finite CSR.
Use `sparse_parts` for interchange when no columns survive. The
[Rust checks](../tests/sparse_imputation.rs) cover all 15,625 length-six
columns over five readings, including NaN. The
[Python checks](../tests/test_sparse_imputation.py) reload an imputer,
uncentered scaler and ridge classifier together in a new process.
See [what the buffers cost](research/impute-storage.md).

### Which gaps get a flag tomorrow?

Read `indicator_.features_` as original column numbers. For `[1, 2, 3]`
above, column 3 has **two** earlier flag columns. Its flag is at position
2 in the Boolean mask and at position `3 + 2 = 5` after the three retained
values. Editing the public array cannot redirect the fitted mask. Refitting
the exposed indicator makes it a standalone transformer again.

```python
from sklearn_rust import MissingIndicator

flags = MissingIndicator(error_on_new=False).fit(train)
assert flags.transform(tomorrow).toarray().tolist() == [[False, True, False]]
assert flags.get_feature_names_out().tolist() == [
    "missingindicator_x1", "missingindicator_x2", "missingindicator_x3",
]
```

The new gap in column 0 is invisible here. With `features="all"` its flag
would occupy position 0. With the defaults the new gap raises, even when
the training data had **no** missing values. On a dense object array the
standalone indicator checks for NaN before conversion. The literal string
`"nan"` and `None` are observed categories. Use `dtype=object` for mixed
categories: fixed-width strings can turn a real NaN into text.

[Lean](../proofs/MissingFlags.lean) checks that collecting and sorting
stored gaps gives the same positions as the imputer's observation counts.
It also shows that two accepted rows have identical flags exactly when
they agree on missingness in the fitted columns. The
[layout check](../benchmarks/check_missing_flags.py) compares those masks,
CSC offsets, row indices and stored values, including signed zeros. The
[refit tests](../tests/test_imputation.py) cover errors after training:
an overflowing donor distance or sparse output cast must leave the old
model and flag order available.

### Can the choice of storage change a mean?

Try `[1e15, 1, -1e15, NaN]`. The two large readings cancel, leaving
**1 divided by three observations**. The previous dense fit updated the
mean at each step and filled the gap with `0.3125`. A ridge classifier
trained on `0.30 → 7` and `0.34 → 99` puts the boundary at `0.32`.
That small error changes the prediction from **99 to 7**.

Both dense and CSR fits now keep a running sum and a correction for
rounding, then divide once. They return `1/3`, as does scikit-learn
1.10.0 in this example. Increase the large readings to `±1e16` and the
reference sum loses the unit, returning `0`. Rust still returns `1/3`.
Compensation reduces rounding error; it cannot make every floating-point
sum exact. Reloading preserves the stored mean. **Refit** to learn a new one.

The [Rust test](../tests/sparse_imputation.rs) checks the decision after
reload. The [Lean identity](../proofs/Streaming.lean) `imputed_mean_gap`
explains why repeated gaps matter. For observed sum `s`, count `n > 0`
and `g` gaps, a fill `f` moves the column mean by
`g / (n + g) × (f − s / n)`. The proof clears denominators and uses
exact arithmetic. Zeros count whether stored or implicit.

## Can an unseen class win?

Tell `MultinomialNB` to expect classes `[41, 7, 12]`, then show it just
three documents. Each column counts occurrences of one word.

| Document | First word | Second word | Class |
|---|---:|---:|---:|
| A | 0 | 1 | 41 |
| B | 1 | 0 | 7 |
| C | 1 | 1 | 7 |

The fitted order is **7, 12, 41**. By default their prior probabilities
are 2/3, 0 and 1/3. No amount of evidence in a query can rescue class
12 from a zero prior. Try `class_prior=[1, 3, 0]` instead. These masses
follow the fitted order, override `fit_prior` and exclude class 41.

With one smoothing count per word, the first word has probability
`(2 + 1) / (3 + 2) = 3/5` in class 7 and `1/2` in the unseen class 12.
For a single occurrence the scores are `3/5` and `3 × 1/2`. Normalize:
**class 12 wins with probability 5/7**. Now repeat the first word.
Each copy multiplies the odds for 7 over 12 by `6/5`. The prior applies
just once. Six copies fall short (`46,656 < 46,875`); seven suffice
(`279,936 > 234,375`). The [Lean proof](../proofs/NaiveBayes.lean)
`seventh_token` checks the switch for every nonnegative count.

In Rust use `DiscreteOptions::fit_with_prior` or
`CategoricalNB::fit_with_prior`. A plain `partial_fit` keeps the masses;
`partial_fit_with_prior` can replace them or clear them with `None`.
In Python, changing the parameter takes effect on the next successful
fit or update. `class_log_prior_` exposes the logs of the masses without
rescaling. Pass one finite, nonnegative mass per class with at least one
positive entry. `fit_prior=False` without fixed masses gives equal priors.
**Exception:** `ComplementNB` reports the same priors but omits them from
scores when comparing two or more classes. That matters when
[every word occurs equally often](#can-repeating-every-word-break-a-tie).

Run `cargo test --locked --features serde --test discrete_state` to
[reload the model](../tests/discrete_state.rs) and try the seventh word
in CSR. The [binding tests](../tests/test_text.py) compare the four
estimators with scikit-learn, including a change of prior after a restart.

## Can repeating every word break a tie?

Train on one occurrence of the second word for class 7 and an empty
document for class 41. With `norm=True`, which class wins if you ask
for three copies of **each** word? What about seven copies?

```python
from sklearn_rust import ComplementNB

model = ComplementNB(norm=True).fit([[0, 1], [0, 0]], [7, 41])
print(model.predict([[3, 3], [7, 7], [4, 3], [3, 4]]))  # [ 7  7 41  7]
print(model.predict_proba([[7, 7]]))                    # [[0.5 0.5]]
```

Each class uses the counts **outside** that class. After smoothing and
normalization the score weights are `(1/2, 1/2)` for 7 and approximately
`(0.7304, 0.2696)` for 41. Both pairs sum to one. At `[c, c]` both
scores are `c`, so the first sorted class wins. One extra copy of the
first word favors 41; one extra copy of the second favors 7.

On Apple Silicon, the [previous Rust build](https://github.com/dmoliveira/scikit-learn-in-rust/tree/2a5e74793a2a29374913b13ee087dd90573d1e26)
chose 41 at both three and seven copies. Replace `sklearn_rust` with
`sklearn.naive_bayes`: scikit-learn 1.10.0 chose 7 then 41 on the same
host. Rounding each product before summing can make one score slightly larger.
Rust now cancels the common term before multiplying. This also prevents
overflow at the largest finite count. Try `model.predict_proba([[1e100, 1e100]])`:
the earlier Rust result was `[0, 1]` and the reference returned `[1, 1]`.
The common offset is so large that adding `log(2)` to it in binary64
loses the entire correction. Cancel first and the result is `[0.5, 0.5]`.

The [dense and CSR checks](../tests/discrete.rs) require exact equality
across the entire query. Even one omitted word counts as a zero.
Near ties still depend on floating-point arithmetic. With `norm=False`
the weights need not sum to one: `[3, 3]` really does favor 41.
Try [changing that setting across a restart](../tests/test_bayes_weights.py).
In the [recorded CSR comparison](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.ComplementNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=a9d1dc3e9a73ae418056ef28a09850cd05bfe2b4c08cc5b5022f9dd8b8a3e0fa&query=2),
the empty document has half weight. It still contributes no words.

## Can a tiny pseudocount change the winner?

Yes. Train `MultinomialNB` on two documents: class 7 contains `n` copies
of “rose” and class 41 contains `n` copies of “goal”. Set the prior
masses to `[1, 1e11]`. A query contains just **one** “rose”. Both
classes have the same denominator `n + 2α`. Cancel it and compare:

| Effective α | Class 7 score | Class 41 score | First `n` where 7 wins |
|---|---:|---:|---:|
| `1e-12` | `n + 1e-12` | 0.1 | 1 |
| `1e-10` | `n + 1e-10` | 10 | 10 |

Try `alpha=1e-12, force_alpha=False` on one copy of each word. The
binding warns and uses `1e-10` for the fit. Class 41 wins. Now set
`force_alpha=True`, save the model, then reload it. **41 still wins**:
the saved counts and fitted smoothing reconstruct the same likelihoods.
Add one more copy per class with `partial_fit`. The new smoothing
applies to all counts, so **7 wins** with probability about `2 / 2.1`.
The constructor's `alpha` reads `1e-12` throughout. Compare the
[restart test](../tests/test_bayes_smoothing.py) with the exact
thresholds in [`smoothing_switch`](../proofs/NaiveBayes.lean).

The default `force_alpha=True` keeps the requested scalar, including
zero. Setting it to `False` raises values below `1e-10` to that floor
in all four count models. Rust takes the effective scalar directly.
Per-feature smoothing arrays are not supported.

With **zero smoothing**, a feature can be compulsory. If every document
in a class has “rose”, `BernoulliNB` rules out that class when “rose”
is missing. For CSR queries, Rust counts the required hits rather than
adding infinite log odds to a negative-infinite score. See
[`mandatory_hits`](../proofs/NaiveBayes.lean). A zero word count in
a multinomial query contributes nothing, even for an impossible word.
These rules can yield a finite result where the reference computes
`0 × −∞` or `∞ − ∞` and returns NaN.

Each fitted distribution needs a positive denominator. A normalized
complement table also needs finite weights. Rust rejects a fit or
update that fails these checks and keeps the previous fit usable.
Predictions fail if every class is impossible or a complement score
is infinite. Choose positive smoothing if such cases can arise.

## Can a zero-weight row change the winner?

Fit `CategoricalNB` on code 0 for class 7 and code 1 for class 41.
Give the second row three times the weight. Query code 0. What changes
if you add a third row with **code 3 and weight zero**?

[Try the two recorded fits](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.CategoricalNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=d3345aa750b985f138e7c67ebacad4262618870a8614b8994eb219fd22f2f3ca&batch=omit&query=1)
and [inspect the next batch](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.CategoricalNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=d3345aa750b985f138e7c67ebacad4262618870a8614b8994eb219fd22f2f3ca&batch=update&query=1).

```python
import pickle
from sklearn_rust import CategoricalNB

short = CategoricalNB().fit([[0], [1]], [7, 41], sample_weight=[1, 3])
wide = CategoricalNB().fit([[0], [1], [3]], [7, 41, 7], sample_weight=[1, 3, 0])
for model in (short, wide):
    print(model.class_count_, model.n_categories_, model.predict([[0]]))
# [1. 3.] [2] [7]
# [1. 3.] [4] [41]

again = pickle.loads(pickle.dumps(wide))
again.partial_fit([[0]], [7], sample_weight=0.5)
print(again.n_categories_, again.predict_proba([[0]])[0, 0])  # [1] 0.614035...
```

The priors stay at 1/4 and 3/4. The highest code sets the range for
smoothing, including gaps. With one pseudocount per code and width `m`,
the two scores at code 0 are proportional to `2/(1+m)` and `3/(3+m)`.

| Largest code | Width | Class 7 score | Class 41 score | Probability of 7 |
|---:|---:|---:|---:|---:|
| 1 | 2 | 2/3 | 3/5 | **10/19** |
| 3 | 4 | 2/5 | 3/7 | **14/29** |

The update reports one code in the new batch, but the fitted width is
still four. With mass 1.5 for class 7 its score becomes `1.5 × 2.5/5.5`.
The probability of 7 rises to **35/57**. To compare with row repetition,
fix the vocabulary first: `min_categories=4` gives the short fit the same
denominators as the wide fit.

`BernoulliNB`, `MultinomialNB`, `ComplementNB` and `CategoricalNB` accept
a scalar or one weight per row on both `fit` and `partial_fit`. Each batch
needs finite nonnegative weights with a positive finite sum. One class can
have zero mass. `BernoulliNB` applies the threshold **before** weighting.
In a text pipeline, `nb__sample_weight` reaches the classifier; the
vectorizer still learns the vocabulary from every document.

In Rust, use `fit_with_sample_weight` and `partial_fit_with_sample_weight`.
To declare classes and supply a fixed prior as well, use
`DiscreteOptions::fit_with_prior_and_weights` or
`CategoricalNB::fit_with_prior_and_weights`; the prior follows **sorted**
labels and weights follow input rows. Legacy unweighted checkpoints keep
their integer checks. A weighted checkpoint needs a reader that understands
fractional counts. An invalid batch leaves the fitted counts usable.

Run the [native checks](../tests/weighted_bayes.rs) with
`cargo test --locked --features serde --test weighted_bayes --test discrete_state`
and the [paired Python cases](../tests/test_bayes_weights.py) with
`python -m pytest -q tests/test_bayes_weights.py`. The first three models
accept dense and CSR rows. `CategoricalNB` requires dense integer codes:
two scikit-learn 1.10.0 weight checks supply continuous features, which
the reference truncates and Rust rejects. The tests repeat the row and
single-positive-class checks on integer codes. Negative weights can yield
negative counts in the reference and are rejected here.

## Does an unused category matter?

Train two `CategoricalNB` models on the same four rows. In the first
batch, reserve **4** codes for one model and **8** for the other. In
the second, set both minima to 4. Use `alpha=0.5` for that update.

| Batch | Codes | Classes |
|---|---|---|
| First | 0, 2 | 0, 1 |
| Second | 1, 0 | 1, 1 |

Both models now report `n_categories_ = [4]` for the latest batch.
They have identical counts and neither saw code 3. Should the models
give it the same probability of class 0?

No. With `m` reserved codes and `n` rows of a class, the smoothed
likelihood of that unseen code is `0.5 / (n + 0.5 × m)`. Weighting by
the class frequencies 1/4 and 3/4 and normalizing gives
`P(class 0 | code 3) = (m + 6) / (4m + 12)`. The first model gives
**5/14**, the second **7/22**. A restart needs the cumulative width
even for queries that fit inside the latest batch's range.

The [Rust checks](../tests/discrete_state.rs) reload both models and
also save codes 0 and 1,000,000,000 without storing the gaps. Run
`cargo test --locked --features serde --test discrete_state`.
The [Lean proof](../proofs/NaiveBayes.lean) `reserved_category_gap`
compares the two probabilities for any pair of ordered widths.

## Why save the intermediate centers?

Fit `BisectingKMeans` to `0, 0, 4, 4, 20, 20`. Suppose the first
split gives centers **2** and **20**. The left group splits again,
leaving three centers: **0**, **4** and **20**.

Now try **11.5**. Which center gets it?

- `predict` starts at the original split. The midpoint of 2 and 20 is
  11, so the point goes to the group at 20.
- `transform` gives distances to all three final centers. The nearest
  is 4, at distance 7.5. The group at 20 is 8.5 away.

Saving only the three final centers would silently change predictions
between 11 and 12. The [Lean proof](../proofs/Streaming.lean)
`bisect_route_gap` covers the open interval between the two midpoints.
Double the coordinates to use integers: `left=4`, `leaf=8`, `right=40`,
`q=23`. The [native checks](../tests/online_state.rs) also try a cycle,
two parents sharing a child and a leaf that disagrees with its center.
Run them with `cargo test --locked --features serde --test online_state`.
