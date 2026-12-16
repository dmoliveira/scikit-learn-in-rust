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

## Which scikit-learn checks still fail?

[Per-check outcomes and reasons](pipeline-checks-20a2c6c.json) from
scikit-learn 1.10.0, including repeated parameterizations and skipped checks:

| Pipeline | Passed | Failed | Skipped |
|---|---:|---:|---:|
| SimpleImputer → OneHotEncoder → LogisticRegression | 39 | 13 | 2 |
| TfidfVectorizer → TruncatedSVD | 13 | 33 | 1 |
| StandardScaler → RidgeClassifier | 39 | 13 | 2 |

Many generic checks feed numeric arrays to a text vectorizer. For the
classifier pipelines, failure reasons include in-place fitted steps, complex
input losing its imaginary part, input tags and validation messages. These
failures remain visible even though the narrower [operation
fixtures](../reliability/README.md) pass. Pandas was absent and SciPy's
array API was disabled.

After the [binding setup](performance.md#reproduce):

```sh
python -m pip install pytest mypy==2.4.1
python -m pytest -q tests/test_workflow_contracts.py tests/test_estimator_protocol.py tests/test_fitted_state.py tests/test_column_recovery.py
python -m mypy --follow-imports=silent benchmarks/pipeline_types.py
python benchmarks/pipeline_checks.py
# On the separate adapter revision 8babf23:
cargo test --locked --test classifier_pipeline --test compose
```
