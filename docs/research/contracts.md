# What survives the next pipeline step?

At `20a2c6c` a classifier-ended `Pipeline` offers its final estimator's
responses, without advertising a transform that cannot run. Replacing
the final step changes what `hasattr` finds. The [workflow tests](../../tests/test_workflow_contracts.py)
exercise the following boundaries.

* **Parameters and names:** clone an ordinal encoder, set its nested unknown
  code to −1, and query a new city. `city, weather` stay in input order.
  Each fitted stage must support `get_feature_names_out`. If any does not,
  the exception identifies the first such step. A passthrough-only pipeline
  needs explicit names. The typing pilot checks subclass-preserving
  `set_params(...).fit(...)` and the names array; it makes no promise about
  statically inferring optional responses from an arbitrary step list.
  A [nested column exercise](lineage.md) also compares names and transforms
  against scikit-learn for one-hot categories, an empty selection and a
  fitted scaler on the remaining columns. The output order there follows
  the fitted layout; the inverse restores the original order.
* **Data and weights:** explicit and implicit CSR zeros give the same scores
  as dense zeros for RidgeClassifier and logistic regression. NaNs are
  rejected by these fits. Dense numeric SimpleImputer fills a missing
  reading with 14/3, keeping observed zeros. Sparse imputation is unsupported.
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
* **Rust adapter:** independently verified the overlapping contribution
  [#352 at 8babf23](https://github.com/dmoliveira/scikit-learn-in-rust/pull/352)
  in an isolated source archive. All six classifier-pipeline and seven
  composition tests passed there. The same training-fitted scaler serves
  one-vs-rest and voting; hard labels, signed margins and positive-class
  probabilities have distinct contracts. The [adapter](../model_selection.md#when-is-a-label-not-enough)
  landed on main in `1268d66`, after the original `20a2c6c` checks.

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

## Can a text pipeline keep its coordinates?

The old `TfidfVectorizer → TruncatedSVD` pipeline raised `TypeError`
when pickling its vocabulary. The projection alone could already be saved.
At `40c8f22`, the version-one reader requires strictly increasing keys,
one smoothed IDF per term and weights in the range attainable with a finite
document count. Sorting a damaged vocabulary on reload would silently
attach the old weights to different words.

In the [seven-document check](../../tests/test_text_restart.py), `blue 東京`
has nonzero columns 0 and 6; `green café` has 1 and 2. A blank document and
one with no known words leave the last two rows empty. The resulting CSR
offsets are `[0, 2, 4, 4, 4]`. **Across fits** we compare the Gram matrices
because a singular vector can flip sign. **After reload** we require exact
coordinates, even in a fresh Python process. Copying the pipeline preserves
shared references within the copy, while refitting the original vocabulary
cannot change the copy. Counts followed by a separate IDF transform give
the same rows. For dictionary records, the test also checks a signed stored
zero and a non-alphabetic column order.

## Which scikit-learn checks still fail?

Counts are **passed / failed / skipped**, including repeated parameterizations.
The [initial run](pipeline-checks-20a2c6c.json) used scikit-learn 1.10.0.
The [second run](pipeline-checks-a127bce.json) includes the input tags, all
scheduled checks and a control using scikit-learn's own pipeline and steps.

| Pipeline | Rust bindings `20a2c6c` | Rust bindings `a127bce` | scikit-learn control |
|---|---:|---:|---:|
| SimpleImputer → OneHotEncoder → LogisticRegression | 39 / 13 / 2 | 50 / 1 / 2 | 49 / 3 / 2 |
| TfidfVectorizer → TruncatedSVD | 13 / 33 / 1 | 1 / 0 / 0 | 13 / 33 / 1 |
| StandardScaler → RidgeClassifier | 39 / 13 / 2 | 51 / 1 / 2 | 53 / 2 / 3 |

* Both native classifiers now reject complex inputs before casting, including
  complex CSR data. A one-column label matrix gives a conversion warning;
  a two-column target remains invalid. Dense prefixes explain unsupported
  sparse data, missing dimensions and incorrect query widths. The tabular
  pipeline advertises that its imputer handles NaN. This removes one
  inappropriate rejection check. Infinity is still rejected.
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

After the [binding setup](performance.md#reproduce):

```sh
python -m pip install pytest mypy==2.4.1
python -m pytest -q tests/test_workflow_contracts.py tests/test_estimator_protocol.py tests/test_fitted_state.py tests/test_column_recovery.py tests/test_text_restart.py
cargo test --locked --features serde --test csr --test features
python -m mypy --follow-imports=silent benchmarks/pipeline_types.py
python benchmarks/pipeline_checks.py
# On the separate adapter revision 8babf23:
cargo test --locked --test classifier_pipeline --test compose
```
