# Reliability evidence inputs

## Can I rely on this operation?

[Research results and reproduction guide](../research/README.md) ·
[Pipeline contracts and remaining failures](../research/contracts.md) ·
[Performance and quality controls](../research/performance.md) ·
[Forecast replication](../streams/replication.md)

Open [RidgeClassifier](./?model=linear_model.RidgeClassifier) or the
[weighted comparison](./?model=linear_model.RidgeClassifier&revision=e91f7e1fec83c6ac0247df476a764fdf5f07e6fa&fixture=55e28130804b4b103bbd4eb1f643657cb36d482f9fcaa8f6fab46e16e962d22d).
The earlier
[pipeline result](runs/classifier-pipeline-2026-12-16.txt) checked final class
spaces and labels after variance filtering, separately for each output.
It did not check the individual estimator's scores. In the new
[standalone case](../../benchmarks/fixtures/ridge-classifier.json), the
zero-weight row `[500, -800]` should have no leverage. The column order is
`[3, 41, 97]`, the four predictions are `[3, 97, 41, 41]` and the largest
absolute difference across twelve margins was `5.55e-16` (limit `1e-10`).
The [native reference test](../../benchmarks/tests/ridge_classifier_reference.rs)
also checks that swapping two class IDs alone breaks the comparison.

Search the viewer for a response such as `decision_function`, an input
representation such as `CSR`, a fixture digest or a source revision.
Open an operation to see the recorded values side by side. The gap uses
the unrounded values; the table rounds for display. Numbered outputs are
flattened in the operation's named order, and `null` denotes a numeric
missing value in the input. **Link to this result** keeps the estimator,
fixture digest and revision together. The runner link uses the measured
revision; general source links follow the main branch.

At revision `f9bf9427caf20fa7ae1339d04da42f3f680b8a7e`, the new
[operation archive](runs/operations-f9bf942.json) covers **10 of 207 paths**
directly, up from zero with this revision-and-digest format. Nine were
previously unmapped; logistic regression already had dated checks.
**One** existing composition check was linked to another estimator. Two
new end-to-end comparisons exercise five more pipeline memberships. The
187 earlier check mappings did not record operation scope consistently;
they are not counted again as direct evidence. A link, a Python export,
a theorem, a timed benchmark and a successful numerical comparison measure
different things. Every result here is historical, including after a rebuild.

The [second archive](runs/operations-e91f7e1.json), revision
`e91f7e1fec83c6ac0247df476a764fdf5f07e6fa`, repeats the 33 comparisons.
It labels all 295 output values and checks the actual CSR row boundaries, stored
column indices and feature names for TF-IDF and one-hot encoding. A blank
document and a document containing only unseen words give repeated offsets
`[0, 2, 2, 2]`. MiniBatchKMeans is now reloaded before its weighted
second step. The probability discrepancy remains. Repeating a fixture
at a second revision does not double the number of covered estimators.

Run from that second checkout with CPython 3.12 and a Rust compiler:

```sh
cargo test --locked --test ridge
cargo xtask reference ridge_classifier_reference
cargo xtask reference multi_reference
# In a virtual environment with the benchmark pins installed:
python -m pip install -r benchmarks/requirements.txt
python benchmarks/operations.py --fixture 55e28130804b4b103bbd4eb1f643657cb36d482f9fcaa8f6fab46e16e962d22d
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/operations.py
```

`--record docs/reliability/runs/operations-NEW.json` writes a new file only
from committed model, binding and fixture sources. Add the path to the
`operation_reports` allowlist in `curated.json`; keep older revisions.
The runner builds the release extension and records the canonical JSON
input string (`null` means numeric NaN), its UTF-8 SHA-256, operation,
representation, versions, commit, tolerance and both response vectors.
Vectors concatenate the named outputs in order, row-major. Discrete labels
are integer-valued and all tolerances are below one. For invalid input,
`1` means the expected `ValueError`; the reference must reject. The validator
recomputes both the digest and maximum absolute error. An unexplained
excess is a failure. An explained excess is a **known difference**, not a pass.
Format 2 requires distinct output labels and supports the single-fixture
command. The viewer verifies the archived file's SHA-256 against the index
before showing values. A missing or changed revision cannot satisfy a link.

**Which call rejected the input?** The [fourth archive](runs/operations-ab9c0a3.json)
at `ab9c0a3ac2d02b77472eb2f8c7d42f262de38682` keeps all 34 previous
fixture digests. The 24 non-rejection records repeated exactly. Both
engines rejected all ten invalid inputs again, this time with the failing
call isolated. Format 3 saves the condition and both diagnostics.

| Call checked for `ValueError` | Invalid input |
|---|---|
| `fit` | RidgeClassifier: two weights for six rows; logistic regression: one class; TF-IDF: empty vocabulary; SVD: too many components; forest: missing label; RidgeCV: zero leave-one-out penalty |
| `transform` | SimpleImputer: wrong query width; [OneHotEncoder](./?model=preprocessing.OneHotEncoder&revision=ab9c0a3ac2d02b77472eb2f8c7d42f262de38682&fixture=6d5499dac17bdc6a4cc9d7d1cdab327c4ee89866688cb131f67d323bd79e1382): unseen category with errors enabled |
| `fit_transform` | TargetEncoder: two targets for six rows |
| `partial_fit` | MiniBatchKMeans: one initial sample for two clusters |

Only the named call is inside the exception handler. An error constructing
the estimator, preparing its input or fitting before `transform` aborts the
experiment. Messages can differ. Earlier archives checked for a `ValueError`
anywhere in the sequence, so their stage remains unknown. Run
`python benchmarks/test_operations.py` for the negative controls.

Limitations: numeric dense imputation only in the tabular pipeline; TF-IDF
uses word unigrams and compares vocabulary before weights. SVD compares
Gram matrices to avoid assuming a sign for each axis. The `1e-6` probability
tolerance allows different L-BFGS stopping paths; ridge and projection
tolerances allow small floating-point roundoff. Target means cross-fit three
ordered folds. Mini-batch centers start fixed, with reassignment disabled.
For a separate fresh-process test with random center replacement, see
[restart](../research/contracts.md). With all rows
and features the forest fixtures agree. With seven bootstrap trees and seed
42 they return identical labels but differ by **1/7** in probability. Equal
seed integers do not specify identical draw sequences.

### How small is a negligible weight?

In [query 4](./?model=linear_model.RidgeClassifier&revision=69aa35bc795b72db9ed54843d2be8f37c4cf933f&fixture=98871824c4b1db21f8c89134f79f7f4132609cb831583e7e67d912d878135de7&weight=0.000010&query=4),
change the weight of `[500, −800]` from **0.000010** to **0.000011**.
It has class 3. Does 3 take the lead?

| Last row | Margin for 3 | For 41 | For 97 | Predicted class at `[0.25, −0.5]` |
|---|---:|---:|---:|---:|
| Removed | −0.75791 | −0.03202 | −0.21007 | 41 |
| Weight 0 | −0.75791 | −0.03202 | −0.21007 | 41 |
| 0.000010 | −0.56628 | −0.21419 | −0.21953 | 41 |
| 0.000011 | −0.55417 | −0.22570 | −0.22013 | **97** |
| 0.001 | −0.21526 | −0.54789 | −0.23686 | **3** |

The large coordinates matter even at a tiny weight: `0.000010 × 800²`
already adds **6.4** to an uncentered diagonal, versus the ridge penalty
of one. The margin for 3 rises, but 41 loses ground faster than 97.
The first change is **between two other classes**. With the last row
removed or masked, all three classes are still present. Labels agree;
five Rust margins differ at the rounding scale (maximum `2.23e-16` or
less), while all twelve scikit-learn margins are bit-identical here.

The [exact calculation](../../benchmarks/ridge_weights.py) augments each
row with an intercept, codes a class as +1 against −1 and adds `diag(1,1,0)`
to the weighted normal matrix. Adding weight `w` to the final row `z`
adds `w zzᵀ` to that matrix and a multiple of `w z` to each right-hand
side. In Cramer's rule every determinant is affine in `w`: terms with two
updated columns vanish because they are proportional. The common denominator
is positive. Interpolate each numerator at weights 0 and 1, solve for
pairwise crossings and keep only ties for the largest score.

| Query | Change | Exact weight at the tie |
|---|---|---:|
| 4 | 41 → 97 | 951 / 90735908 |
| 3 | 41 → 3 | 1059 / 25923139 |
| 4 | 97 → 3 | 1463 / 4580641 |

The [third report](runs/operations-69aa35b.json), from
`69aa35bc795b72db9ed54843d2be8f37c4cf933f`, reproduces all 33 earlier
records unchanged and adds one eight-fit comparison. Both engines matched
the rational predictions at every sampled weight. Maximum margin differences
from exact arithmetic were `2.21e-14` (Rust) and `9.34e-13` (scikit-learn)
or less. No floating-point winner at the exact ties is asserted. The new
archive has **33 passes, one known difference, 447 named values** and the
same ten directly compared paths. The offline validator also checks that
the masked slice reproduces the standalone operation, class order is
preserved and each prediction wins its own margin comparison.

```sh
python benchmarks/ridge_weights.py
python benchmarks/operations.py --fixture 98871824c4b1db21f8c89134f79f7f4132609cb831583e7e67d912d878135de7
```

### Is that label change leakage or rounding?

Open [the binary pipeline at α = 1](./?model=preprocessing.TargetEncoder&revision=ab9c0a3ac2d02b77472eb2f8c7d42f262de38682&fixture=82b9cfaf142773f33892fb9f2ce02d31627ea992a8e131123fbb9a78ceff50a6&training=Cross-fit&alpha=1).
The training levels are `[1,1,2,2,3,3]`, labels `[3,3,41,41,3,3]`.
Each pair is a fold. For training, estimate the frequency of class 41
without that fold. The held-out level is absent, so the unsmoothed
encoder uses the other four rows' mean. Both engines give exactly
`[½,½,0,0,½,½]`. At prediction time the full training map gives
`[0,1,0,⅓]` for levels 1 through 4, including an unseen fourth level.

With signed targets −1 and +1 and an unpenalized intercept, the cross-fitted
column has centered sum of squares ⅓ and centered target product −4/3.
The ridge slope is `−4 / (1 + 3α)` and the intercept is
`(1 − α) / (1 + 3α)`. **Levels 1 and 3 have encoding zero**, so their
margin is the intercept. Both classifiers select 41 only for a strictly
positive margin. At α = 1 the exact decision is 3.

| Penalty | Rust margin | scikit-learn margin | Rust / Python labels at either level |
|---|---:|---:|---:|
| 0.99999999 | +2.50e−9 | +2.50e−9 | 41 / 41 |
| Float immediately below 1 | +2.22e−16 | +5.55e−17 | 41 / 41 |
| 1 | +5.55e−17 | 0 | **41 / 3** |
| Float immediately above 1 | +5.55e−17 | 0 | **41 / 3** |
| 1.00000001 | −2.50e−9 | −2.50e−9 | 3 / 3 |

The [unseen level's mean](../../src/preprocessing/target.rs) differs by
one binary64 step (`0.33333333333333337` versus `0.3333333333333333`).
Replacing both query columns with the same correctly rounded means
changes no labels. The two problematic levels have identical inputs.

Now [let each training row encode its own label](./?model=linear_model.RidgeClassifier&revision=ab9c0a3ac2d02b77472eb2f8c7d42f262de38682&fixture=82b9cfaf142773f33892fb9f2ce02d31627ea992a8e131123fbb9a78ceff50a6&training=Full&alpha=1).
This deliberately leaky `fit` followed by `transform` yields `[0,0,1,1,0,0]`.
At α = 1 the slope changes from −1 to **+8/7**, the intercept becomes
−5/7 and both engines predict `[3,41,3,3]`. The real pipelines agreed
with independent fits on the cross-fitted rows at all seven penalties.

The [rational calculation](../../benchmarks/ridge_crossfit.py) solves for
the actual binary64 penalties. Across both paths and all queries the
largest margin difference was `3.34e−16` or less. The runner checks
numerical differences separately, then reports a changed positive-class
indicator as a gap of **1**. The offline validator checks each label
against its own margin and both lines against their closed forms.
The fourth report contains **35 comparisons, 33 passes, two known
differences and 603 named pairs**. The forest difference belongs to a
direct check; the new one belongs to a two-step pipeline. The three
affected inventory paths include both pipeline members. Ten paths were
directly compared; seven have pipeline evidence.

```sh
python benchmarks/ridge_crossfit.py
python benchmarks/operations.py --fixture 82b9cfaf142773f33892fb9f2ce02d31627ea992a8e131123fbb9a78ceff50a6
```

### Is the same probability the same vote?

Open the [original draws](./?model=ensemble.RandomForestClassifier&revision=e91f7e1fec83c6ac0247df476a764fdf5f07e6fa&fixture=e10142a97792ae42c60bc1d78d8d191bdac44685263625f6f3e355c2f297e159&trace=17c5f355b98d85678710a723c7c01be61be653fc&counts=own&query=1).
Both forests assign class 41 probability 1/7 on `[2, 1]`. The one tree
voting for it is **2** in Rust and **6** in Python (counting from zero).
Across all three queries **6 of 21** tree–query pairs disagree: two on
the first query, three on the second and one on the third.

Now choose **Both use Python draws**. What happens to that first gap?
It grows from zero to 1/7, while both other gaps disappear. On `[5, 1]`
the [two 3/7 results](./?model=ensemble.RandomForestClassifier&revision=e91f7e1fec83c6ac0247df476a764fdf5f07e6fa&fixture=e10142a97792ae42c60bc1d78d8d191bdac44685263625f6f3e355c2f297e159&trace=17c5f355b98d85678710a723c7c01be61be653fc&counts=sklearn&query=2)
still conceal two changed votes. [Trace tree 4](../forest-draws.md#trace-the-first-split-in-tree-4)
to see how changing which feature gets considered first can change the leaf.
Only pure leaves permit counting votes in place of averaging probabilities.

These are recorded interventions from a [separate experiment](../profiles/forest-votes.json)
at `17c5f355b98d85678710a723c7c01be61be653fc`. The browser selects among
the recorded trees. `cargo xtask reliability` checks the trace hash, fixture,
scikit-learn version and all four vote totals, then reconstructs class order,
labels and both probability columns for each allowlisted operation revision.
A new revision requires an explicit match. Repeating the two reference tests
at `19d6cad4c148876e339b923d993998af473ff9e8` reproduced the vote report
byte for byte:

```sh
SKLEARN_FOREST_VOTES_REPORT="$PWD/target/votes.json" cargo xtask reference forest_reference
cmp target/votes.json docs/profiles/forest-votes.json
cargo test --locked -p xtask --bin xtask evidence_viewer -- --ignored
```

## Archive format

`curated.json` is an explicit allowlist keyed by the same `module` and `name`
as `../estimators.json`. Each estimator may contain:

| Field | Meaning |
|---|---|
| `source` | Optional repository-relative source paths. By default the same Rust declaration scan as `catalog` links core definitions. |
| `tests` | Repository-relative test file paths. A test-file link is not a test result. |
| `theorems` | Objects with a Lean `path`, exact declaration `name` and plain-language `scope`. The validator checks the declaration text. Run `cargo xtask proofs` to build the proofs and validate the dashboard together. |
| `benchmarks` | Objects with the exact `case` identifier from a report. Optional `report` selects an archived `docs/reliability/runs/<name>.json`; when omitted it uses `../benchmarks/report.json`. Include `revision` for a matched before/after comparison. The report's estimator name must match the inventory entry. |
| `checks` | Dated outcomes. Each requires a Rust `test` function, `status` (`passed` or `failed`), ISO date, tool/library `version`, positive `samples` (training rows), `options`, exact `cargo xtask reference SUITE` command and raw test output `report`. The test must exist in a listed suite and its result line must match the log. Optional `scope: "pipeline"` labels composition evidence. Missing revisions remain unknown. |

All paths are checked offline and must resolve to files inside the checkout.
Archived reports are restricted to `docs/reliability/runs/`. Benchmark
metadata (run date, runtime/reference versions, train/test/features, seed,
threads, repeats, optional training prefix, batch size and averaging option)
comes from the referenced raw report; the dashboard links it directly. The
quality table uses all recorded scores, with Rust, upstream and optional
dummy values shown alongside the output comparison. A missing
dummy is labeled “Not reported,” never inferred. Reproduction commands are
derived from the job fields; run them at the indicated commit when comparing
revisions. `--average` is emitted only when averaging is
enabled, while false is the CLI default. Full method and limitations are
documented in [`../../BENCHMARKS.md`](../../BENCHMARKS.md). Timings are
checked against the individual trials. The peak and incremental RSS include
the model worker, while shared dataset preparation runs in a separate process.

`evidence.json` is generated from the curated map, estimator inventory, and
benchmark report. Run `cargo xtask reliability --write` after editing inputs.
Run `cargo xtask reliability` to check references and confirm generated data
is current. The status counts are deliberately exclusive: an unmapped path
is `unknown`; a mapped path without a pass or failure is `untested`.
Take the most recent dated result for each legacy suite and test name,
plus the archived operations. Any failure in that set means `failed`;
otherwise any pass means `passed`. Scope counts overlap.
“Imported” counts mapped paths, not positive results.

The December 14, 2026 [reference log](runs/reference-2026-12-14.txt)
records `cargo xtask reference`. A check can cover multiple estimators;
the number of paths and the number of tests are different. The named
commands rerun individual suites. Historical results document those
fixtures at that date; regenerating the index does not rerun them.
Record a fresh dated log and update the associated mappings to publish
new outcomes. See [coverage](../coverage.md) for option boundaries and
[scaling](../scaling.md) for how to read the memory measurements.

`cargo xtask reference continuation_reference` checks
[eleven estimators in eight comparisons](runs/continuation-2026-12-16.txt).
Each receives a batch under different settings. The tests compare learned
state and fresh predictions or transforms with the same sequence of calls
in scikit-learn 1.10.0. The [rain gauge example](../streams/online.md#what-survives-a-change-of-settings)
explains why replaying every row with the final settings would answer a
different question.

For `DictVectorizer`, `cargo xtask reference dictionary_reference`
checks [stored values and row boundaries](runs/dictionary-2026-12-16.txt)
on 16,385 new records. A dense comparison alone cannot distinguish an
absent key from a stored zero.

For `HDBSCAN`, `cargo xtask reference hdbscan_reference` checks
[four pairs on a line](runs/hdbscan-2026-12-16.txt). Rust receives a
NaN and an infinity between the eight observations. Compare each finite
point's group, membership, centroid and medoid to scikit-learn fitted
only on the finite rows. The pin can raise `IndexError` when asked for
both centers on the mixed input. The second check isolates edge ordering
on three two-feature inputs. The [original comparisons](../../BENCHMARKS.md#when-does-hdbscan-disagree)
retain the two disagreements with the public estimator. Passing the
stable-order replay does not imply identical default behavior.

For coordinate descent, `cargo xtask reference coordinate_reference`
checks [five change-of-origin cases](runs/coordinate-2026-12-16.txt)
across four estimators. See [the three-reading example](../scaling.md#should-moving-the-zero-change-a-slope)
for the arithmetic and [the measured slope changes](../scaling.md#how-much-does-centering-cost).

For histogram boosting, reproduce the [eight comparisons](runs/histogram-2026-12-16.txt)
with `cargo xtask reference histogram_reference`. The [fourth row](../sample-weights.md#can-a-row-with-zero-weight-unlock-a-split)
explains why a masked reading can change the predictions. Lean checks the
weighted sum, the integer rank calculation and the routing of 64 queries
given the decisions at each split. The reference tests exercise floating-point
cuts, seeded draws and missing-value routing.
For Adult and Bike, `a674098` is the corrected binning control and
`b2ab6fd` changes the training loop. The earlier reports are retained
to show the effect of the cut correction on held-out predictions.
The [paired prediction study](../../BENCHMARKS.md#can-several-trees-share-a-prediction-step)
compares two Rust executables against each other on those holdouts.

For the streaming experiments, start with the [one-row checks](runs/online-2026-12-15.txt)
and the [benchmark notes](../streams/online.md). Some checks cover metrics
or order statistics rather than an estimator, so they appear in the log
without adding an import to the dashboard. The [field guide](../streams/README.md#which-readings-count)
explains when the different forecast comparisons start.

The [overnight reference and restart log](runs/streams-2026-12-15.txt)
uses the [completed recording](../streams/capture/manifest.json), including
the eight-minute gap. Here a training row is an eligible answered question:
88 for weather, 387 for traffic and 590 for bikes. The two classification
models use only the 977 transport answers. Each model sees a separate
history per feed. The [scorecard](../streams/SCORES.md) uses smaller counts
because warm-up and earlier issues train without contributing to the score.

The [traffic exercise](../streams/README.md#five-frozen-models-on-one-road)
uses the first 12 and 24 answered questions from the same small CSV.
The [five checks](runs/sensor-2026-12-15.txt) report 24 training rows:
the shorter prefix is contained in the longer one. Agreement with a
reference and lower prediction error are two different questions.
