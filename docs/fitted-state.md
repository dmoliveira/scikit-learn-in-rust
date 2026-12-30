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
  [class order](#can-a-new-column-recover-a-missing-label).
  `OrdinalEncoder` remembers which columns saw or declared a missing
  value. `OneHotEncoder` remembers [which category was dropped](#what-does-an-empty-indicator-block-mean).
  Both remember [which labels share the last code](ordinal.md#which-size-wins-a-tie).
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
- `MLPClassifier` and `MLPRegressor` keep the output kind and width,
  SGD velocity or Adam moments for `partial_fit`, including
  [matrix targets](../tests/multi_mlp.rs). [Try a zero gradient after a restart](mlp.md#can-a-perfect-prediction-move-after-a-restart)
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
- `PLSSVD`, `CCA`, `PLSCanonical` and `PLSRegression` retain the centers,
  scales and fitted directions for both blocks. `PLSRegression` also needs
  its [training scores](../tests/test_cross_decomposition.py): projecting
  the original targets can give different coordinates. Saving and scoring
  need no new targets-by-features coefficient matrix.
- `KernelPCA`, `Nystroem` and `SparsePCA` keep their
  [fitted coordinates and names](#how-many-coordinates-should-a-worker-return).
- `RBFSampler`, `SkewedChi2Sampler` and `PolynomialCountSketch` keep
  their sampled columns. `KernelCenterer` keeps the
  [training center](#where-is-zero-for-a-new-query).
  Rust `GroupKernelCenterer` keeps group membership and a global reference for
  [independent kernel queries](research/group-kernel-centering.md).
- `EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf` and `OAS`
  can [resume a stream](#what-can-a-covariance-matrix-hide). `MinCovDet`,
  `EllipticEnvelope`, `GraphicalLasso` and `GraphicalLassoCV` retain
  fitted distances, including the precision estimated by graphical lasso.
- `LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis` keep
  class order, priors and decision scores. A linear projection can have
  fewer axes than requested, including zero. Their Python constructors,
  fitted state and responses are typed, and `fit` preserves subclasses.
  Linear covariance is an array; quadratic covariance is a list of arrays.
  Annotations do not make solver-dependent or optional attributes available.
  The [downstream caller](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/discriminant_types.py)
  checks Python 3.10 and 3.12 types.
- `KernelRidge` keeps the fitted kernel, training basis and response shape.
  `IsotonicRegression` keeps the ends of each plateau and the fitted
  policy for queries outside the training range. Its Python constructor,
  fitted thresholds, predictions and transforms are typed, and `fit`
  preserves subclasses. The [downstream caller](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/isotonic_types.py)
  checks Python 3.10 and 3.12 types.
- Native SAMME and AdaBoost.R2 store the retained trees and their
  weights and errors. The reader checks tree widths, class columns,
  early stopping and the [first R2 tree](../tests/sparse_adaboost.rs)
  retained with zero weight when its normalized error reaches one half.
- `GradientBoostingClassifier` and `GradientBoostingRegressor` retain
  the initial scores, learning rate, ordered trees and per-stage losses,
  including any out-of-bag history. Binary classification and regression
  use one tree per stage. Multiclass models use one per class. The
  [Rust reader](../tests/tree_state.rs) checks these counts and each
  tree's feature width. A fresh call to `staged_predict` starts at the
  first stage, even if you saved the model partway through a prediction.
- `BaggingClassifier` and `BaggingRegressor` save each tree's column
  selection in draw order. A repeated column is valid. The reader checks
  every index against the original width and each tree against the width
  of its selection. When requested, [out-of-bag votes](#when-does-zero-mean-no-votes)
  are saved with their counts and score. [Try a corrupted selection](../tests/sparse_bagging.rs).
- The classifier and regressor versions of `DecisionTree`, `ExtraTree`,
  `RandomForest` and `ExtraTrees` keep their leaf IDs, feature importances
  and [out-of-bag votes](#when-does-zero-mean-no-votes). A model trained
  on finite CSR rows can score dense rows after reload, and vice versa.
  The training column index is discarded before the model is returned.
  For [multiple outputs](../tests/multi_trees.rs), a regression leaf stores
  one mean per column. A classification leaf stores consecutive distributions
  in target order. Reload checks each distribution against the corresponding
  class vocabulary, including in the forest's out-of-bag votes. Single-output
  models keep their existing checkpoint layout.
- `RandomTreesEmbedding` checks the partition, leaf ranks and training
  counts on reload, then reconstructs the indicator offsets. Dense and
  finite CSR queries share the same [column names](../examples/anomaly_forest.md#which-tree-owns-column-three).
- `LinearRegression`, `Lasso`, `ElasticNet`, `RidgeClassifier` and
  `LogisticRegression` keep their fitted predictions. Binary decisions
  need one margin; multiclass decisions need one per class.
  For independent `Lasso` and `ElasticNet` targets, Rust callers can
  serialize `MultiCoordinateFit::model` as a `MultiLinearModel`.
  Python [also saves the iteration counts and gaps](../tests/test_multi_coordinates.py).
  A single target column still produces vector predictions in Python.
  For multilabel ridge, each indicator column keeps its own signed margin.
  A [two-column membership table](../tests/test_multilabel_ridge.py) still
  has two margins after reload. A zero margin leaves that label out.
  Python `LogisticRegression` pickles from before `l1_ratio` reload with
  `l1_ratio=0` and `solver="auto"`; previously fitted models report
  `solver_="lbfgs"`. Pickles without a `warm_start` setting default to
  `False`. With `warm_start=True`, a refit reads the public coefficient
  rows and the enabled intercept. It can finish in zero steps if the
  initial gradient already meets `tol`. It rechecks the data and penalty
  even in that case. [Try a refit after reload](../tests/test_fitted_state.py).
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
  A frozen step shared within a search stays shared within the copy.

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

### Can I search a saved corpus?

`TfidfTransformer.fit_index(counts)` fits the weights and returns a
separate search index. To search another collection with those same
weights, use `transformer.index(other_counts)`. Both accept raw counts
in the original column order. Refitting the transformer or editing the
source counts later does not change either index.

Keep the fitted count vectorizer and index together when saving text
search state. The index stores the term weights and postings, not the
words or document labels. Save the labels in corpus order if you need
them. `index.top_k(query_counts, k)` returns two arrays of shape
`(n_queries, k)`: dot products and zero-based document indices. With
L2 normalization, nonempty rows use cosine similarity. Empty rows score
zero. Choose `1 <= k <= index.n_documents`.

The [Rust equivalent](../src/feature_extraction/retrieval.rs) is
`TfidfTransformer::fit(&docs)?.index(&docs)?`. Dense or CSR inputs
work independently of how the counts were fitted. [Restart checks](../tests/text_state.rs)
include a 100-million-column hashed vocabulary with IDF disabled.

For BM25, build the index directly from corpus counts. Keep the same
fitted vocabulary for queries and pass their raw counts:

```python
from sklearn_rust.feature_extraction import BM25Index

index = BM25Index([[3, 0], [1, 2], [0, 0]])
scores, ids = index.top_k([[0, 1]], k=2)
assert ids.tolist() == [[1, 0]]
```

`BM25Index` uses `k1=1.2`, `b=0.75` and `ln((n + 1)/(df + 0.5))`.
Repeated query terms contribute proportionally. Empty documents count
toward mean length. Both indexes break ties in corpus order. The Rust
constructor is `TfidfIndex::bm25(&docs)`. The saved postings contain the
document weights; restoring them requires no access to the original corpus.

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

For separate sensor cycles, [fitted covariance log coordinates](research/covariance-log-coordinates.md)
use a calibration-only arithmetic reference and preserve Frobenius inner
products. Fit that reference inside each group-held-out fold.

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

For `BaggingClassifier` and `BaggingRegressor`, use `fit_with_oob` in Rust
or `oob_score=True` in Python. These require bootstrap. A zero-weight row
receives a vote from every tree. Sampling weights affect the draws; every
row counts equally in the score.

Try four identical rows with labels `[1, 2, 3, 4]`, one tree and seed 0.
The draw `[0, 3, 2, 0]` leaves out only row 1. Its probabilities are
`[0.5, 0, 0.25, 0.25]`. The other three rows have no votes. Rust stores
zeros in those rows, and Python displays `NaN` in `oob_decision_function_`.
The score uses the first class for tied totals, including empty rows.
Only row 0 is counted as correct, giving accuracy **0.25**. For regression
the prediction for a row with no votes is zero in both APIs. A bag that
contains every row casts no votes. With one training row the regression
score is undefined (`NaN`), as it is for forests.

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

With a linear kernel, the fitted basis can include a shared feature
offset. For example, shifting timestamps before multiplying them keeps
one-second differences visible. The record saves that offset as one
sparse row and applies it to each new query, including implicit zeros.
Older records without an offset still use their original basis. Refit
if large timestamps distorted the original spectrum.

Python `SparsePCA` and `MiniBatchSparsePCA` expose typed constructors,
fitted state and transforms; `fit` preserves subclasses. Their training
inputs are dense, while transforms also accept sparse queries. The
[downstream caller](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/sparse_pca_types.py)
checks these types for Python 3.10 and 3.12.

`SparseCoder`, `DictionaryLearning` and `MiniBatchDictionaryLearning`
also expose typed constructors, fitted state and transforms. A fixed
`SparseCoder` can transform before fitting, though feature names require
a fit. The
[dictionary caller](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/dictionary_types.py)
checks subclasses and both Python typing targets.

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
Whitening divides scores by the larger of the fitted standard deviation
and `f64::EPSILON`. Reconstruction multiplies by that same scale, even
when a retained coordinate is constant.
`cargo xtask reference pca_reference` compares both dense and sparse
queries after a restart, including 397 held-out handwritten digits.

Sparse `TruncatedSVD` starts with a sketch of `n_components + n_oversamples`
columns, capped at the smaller input dimension. More columns can improve
the estimated leading directions at the cost of more fitting workspace.
Python defaults to ten extra columns, including for older saved fits.
Rust's `fit_matrix_with_oversamples` also accepts zero extra columns.
Dense training uses the ordinary full SVD regardless of this option.

`FastICA(whiten=False)` expects already whitened data and keeps no
whitening map. `FactorAnalysis` rebuilds the posterior map from the
loadings and noise variances. With zero factors the posterior has no
columns, but each feature still has a mean and a noise variance.

The Python `FastICA` and `FactorAnalysis` constructors, fitted arrays,
transforms and scores are typed, and `fit` retains a subclass's type.
`FastICA.mean_` and `whitening_` are available only when whitening is
enabled; annotations do not change that runtime condition. The
[downstream caller](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/latent_types.py)
checks callable contrasts, sparse queries and Python 3.10/3.12 types.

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

These settings also apply to the k and radius transformers, classifiers,
regressors and `LocalOutlierFactor`. Give rows 0 and 1 the labels 7 and 4.
For a one-neighbor classifier, changing the distance changes the answer:

```rust
use sklearn_rust::{array, neighbors::{DistanceMetric, KNeighborsClassifier, NearestNeighbors}};

let x = array![[3., 0.], [2., 2.]];
let q = array![[0., 0.]];
let y = array![7, 4];
let vote = KNeighborsClassifier::new().with_n_neighbors(1);
assert_eq!(vote.fit(&x, &y)?.predict(&q)?, array![4]);
let index = NearestNeighbors::new().fit_with_metric(&x, DistanceMetric::Manhattan)?;
assert_eq!(vote.fit_index(index, y)?.predict(&q)?, array![7]);
```

`fit_index` takes ownership of a dense or CSR index. It keeps the distance
and search algorithm, and sets the limit from the receiving estimator.
Supply targets in the original training order. For several outputs use
`fit_multiple_index`. Local outlier detection takes just the index:
training and novelty scores use the same metric. In Python, pass `p=1`
or `metric="manhattan"` directly to the estimator. In both APIs the
[fitted distance](../tests/neighbor_metrics.rs) governs the graph, the
inclusive radius cutoff and any inverse-distance weights.

### How many searches does a second target need?

The same neighbors vote for every target. A fit with two target columns
stores one search index and two response columns. Each row of `predict`
contains the two decisions. In this example the first pair of neighbors
agree on the first label and tie on the second. The smaller label wins.

```python
from pickle import dumps, loads
from scipy.sparse import csr_matrix
from sklearn_rust import KNeighborsClassifier

x = csr_matrix([[0.], [1.], [2.], [6.]])
y = [[1, 7], [1, 2], [4, 7], [4, 9]]
fit = loads(dumps(KNeighborsClassifier(2).fit(x, y)))
assert fit.predict([[.3]]).tolist() == [[1, 2]]
first, second = fit.predict_proba([[.3]])
assert first.tolist() == [[1., 0.]]        # classes [1, 4]
assert second.tolist() == [[.5, .5, 0.]]  # classes [2, 7, 9]
```

For multilabel indicators, Python `score` counts a row as correct when
all labels match. Score multiclass outputs separately, as in scikit-learn. Regressors
return a column for each target, including a single-column matrix.
Classifiers flatten a single label column. With a radius cutoff, an empty
neighborhood gives NaN for each regression target. For classification,
set `outlier_label` to a common value, a list of labels or `"most_frequent"`.
Each output uses its own training counts. The
[Rust reader](../src/neighbors/exact/multiple.rs) checks class order, codes,
target shapes and the fallback count against the shared index.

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
dense operands and `auto` or `brute`. Ball trees and `n_jobs` are unsupported.

### How many rows does a leaf scan?

`NearestNeighbors::fit_owned_with_leaf_size` sets a positive upper limit
on the rows in each KD-tree leaf. A smaller limit lets the search prune
smaller groups, at the cost of visiting more split nodes. Try limits of
1 and 100 for the same 100-row training set. The second tree scans every
row in one leaf. [Both must keep the same ties](../tests/neighbors.rs)
and include neighbors exactly on the radius. A brute-force scan ignores
this setting, as do queries with a sparse operand.

The existing Rust fitting methods keep a limit of 32. Older records
without a `leaf_size` field use 32 when they rebuild the tree. In Python,
the constructor default is 30 for search, graph transformers, k and radius
classifiers and regressors, and `LocalOutlierFactor`. Calling `set_params`
on a fitted estimator changes the next fit. A reload keeps the fitted
limit, even if that next fit would use a different one.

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

`NearestCentroid` defaults to Euclidean distance, uniform priors and no
shrinkage. The lowest sorted class wins ties.
Two classes are required.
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

### When does a class median change the prediction?

Train class 3 on `[0, 0, 9]` and class 7 on `[5, 6, 7]`. The means
are `3` and `6`, so a query of `4` goes to class 3. Switch to
`NearestCentroid::fit_with_metric(&x, &y, DistanceMetric::Manhattan)`
in Rust or `NearestCentroid(metric="manhattan")` in Python. The class
centers are now the medians `0` and `6`. The same query goes to class 7.
A query of `3` ties and goes to class 3.

Each feature has its own median. Missing entries in CSR count as zeros.
For an even number of samples in a class, Rust takes the midpoint of
the two middle values. The [fitted model](../tests/centroid_metric.rs)
keeps the distance rule with the centers. Older models without this
setting still use Euclidean distance.

### How do priors and shrinkage move a decision boundary?

Train class 2 on `[0, 2]` and class 7 on `[6, 8, 7, 7]`. Their means
are 1 and 7. At 4 the distances tie. With equal priors class 2 wins.
Empirical priors give class 7 twice the probability of class 2, so it
wins at 4. With shrinkage the smaller class moves farther toward the
overall mean of 5:

| Priors | Threshold | Class centers | Labels at 3.9, 4.0, 4.1 |
|---|---:|---|---|
| Uniform | None | 1, 7 | 2, 2, 7 |
| Empirical | None | 1, 7 | 7, 7, 7 |
| Empirical | 0.5 | 1.57735, 6.71132 | 2, 2, 7 |

Use `NearestCentroid::fit_with_options` with `CentroidPriors::Empirical`
or `CentroidPriors::Explicit(&[1., 2.])` in Rust. In Python use
`NearestCentroid(priors="empirical", shrink_threshold=0.5)`. The fitted
`class_prior()` or `class_prior_` gives normalized weights in sorted
class order. A weight of zero rules out that class.

For each feature, `s` is the square root of the sum of squared residuals
around the original class centers divided by `n - classes`. In a class
with `m` rows, move each center toward the overall feature mean by
`threshold × sqrt(1/m - 1/n) × (s + median(s))`, stopping at the mean.
The median uses all features, including those with zero spread. If all
classes are singletons, Rust takes each spread as zero.

For unequal priors, divide each feature difference by its positive `s`
and leave zero-spread coordinates in their original units. Choose the
smallest `distance² - 2 log(prior)`, using the fitted Euclidean or
Manhattan distance. As in scikit-learn 1.10.0, positive probabilities
within `1e-8 + 1e-5 / classes` of equal shares use ordinary distances.
The [saved model](../tests/centroid_options.rs) keeps the adjusted
centers and any unequal priors and spreads. Dense and CSR fits both
count absent coordinates as zeros.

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

### Which columns survive a restart?

Suppose the first of three sensors never reported a value while training.
`SimpleImputer` normally drops it. A later reading from that sensor
cannot change the fitted width. With `keep_empty_features=True`, a
missing reading gets zero for the mean, median or most frequent strategy,
or the chosen constant for `strategy="constant"`. A later observed
reading passes through. In a JSON checkpoint, `null` means “drop this
column” and a finite number means “keep it with this fill.”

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
  A fully missing row starts with the same fills and runs the same
  predictors whether you submit it alone or with other rows. A model
  trained with `max_iter=0` has no predictors, so it returns the fills.
  Chains that retain empty features with a nonzero constant also save
  `empty_fill`. Use a reader with constant-fill support for those records.
  Earlier chains keep their zero fallback.

### Which values count as missing after reload?

The fitted marker applies to every query. Old snapshots use NaN. With a
finite marker such as `-9`, the training and query matrices must be finite.
In the following dense example, the first query matches a donor with
reading 7. The second query has no observed coordinates, so it receives
the column means 2 and 5. Only the second column had a training gap.

```python
from sklearn_rust import KNNImputer

train = [[1, -9], [2, 3], [3, 7]]
fit = KNNImputer(missing_values=-9, n_neighbors=1, add_indicator=True).fit(train)
assert fit.transform([[3, -9], [-9, -9]]).tolist() == [[3., 7., 1.], [2., 5., 1.]]
```

Rust `KNNImputer` and `IterativeImputer` both provide
`fit_with_marker(&rows, -9.)`. The fitted model exposes `missing_value()`.
KNN skips missing coordinates on both sides of a distance calculation.
Chained imputation excludes the marker from observed targets and from
the scale used to check convergence. A predicted value equal to `-9` is
still a prediction: the original inputs determine which entries get updated.

### Is there an observed backup reading?

Use Rust's `impute::select_backup_columns` before fitting an imputer when
explicitly ordered columns report the same quantity in the same units.
For `[NaN, 40]`, `[8, 8]`, `[12, 99]`, `[NaN, NaN]`, primary-first
selection produces `[40, 8, 12, NaN]`. The original source indices are
`[1, 0, 0, None]`; only the third row has a conflict. The audit compares every
later nonmissing value with the selection, even if an earlier backup agreed.

Filling the primary column first would choose its mean of 10 on the first
row and lose the observed 40. Fit the imputer after selection and only on
the training rows. In this example the selected training mean is 20.
[Run the Rust example and held-out check](../tests/backup_columns.rs).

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

For a standalone indicator, use `missing_values=-99` to flag the sentinel
`-99` in finite readings. `features="all"` emits a flag for every column.
The default `sparse="auto"` follows the query; `True` always returns a CSC
matrix and `False` always returns a dense Boolean array. These settings and
the marker are saved at fit time, including across reloads. Object arrays
can use a string or `None` as the marker. Unrelated NaNs are rejected.

Rust `MissingIndicator::fit_with_marker` and `fit_sparse_with_marker`
take the input, the marker, `all_features` and `error_on_new`. Pass
`f64::NAN` for the original behavior. A zero marker requires dense input,
since implicit zeros in CSR represent observed readings.

`SimpleImputer` uses the same convention for numeric data. In Rust, call
`rule.fit_with_marker(&rows, -99., true)` or
`rule.fit_sparse_with_marker(&csr, -99., true)` to learn the fill values
and append flags. For a Python example:

```python
from sklearn_rust import SimpleImputer

fill = SimpleImputer(missing_values=-99, add_indicator=True)
fill.fit([[-99, 2], [4, 6]])
assert fill.transform([[-99, -99]]).tolist() == [[4., 4., 1.]]
```

The means are 4 and 4. Only the first feature had gaps in training.
With a finite marker, the model rejects NaNs. The Python binding checks
wide integer markers before converting observations to double precision.
Adjacent integers above `2**53` can share the same output value while
retaining different missingness flags.

Rust accepts `CsrMatrix::with_missing` via `fit_sparse` or
`fit_sparse_with_options`. `transform_sparse` produces finite CSR.
Use `sparse_parts` for interchange when no columns survive. The
[Rust checks](../tests/sparse_imputation.rs) cover all 15,625 length-six
columns over five readings, including NaN. The
[Python checks](../tests/test_sparse_imputation.py) reload an imputer,
uncentered scaler and ridge classifier together in a new process.
See [what the buffers cost](research/impute-storage.md).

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
