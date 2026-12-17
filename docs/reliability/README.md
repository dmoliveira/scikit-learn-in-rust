# Reliability evidence inputs

## Can I rely on this operation?

[Options and formats](../coverage.md) ·
[Sample weights](../sample-weights.md) ·
[Performance and quality controls](../benchmarks/README.md) ·
[Forecast replication](../streams/replication.md)

Open [RidgeClassifier](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifier) or the
[weighted comparison](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifier&revision=e91f7e1fec83c6ac0247df476a764fdf5f07e6fa&fixture=55e28130804b4b103bbd4eb1f643657cb36d482f9fcaa8f6fab46e16e962d22d).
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

**Share a setting.** Use the link inside the experiment to include the
weight and query, training mode and penalty, flag and reading, blank row
or storage layout and query, Bayes batch and query, MLP step (and query
for a classifier), SVM tolerance and query, search weight destination or
storage type, Ridge CV layout and penalty, support layout or zero-weight
position (and ε or ν where recorded), or tree replay, counts and query.
A repeated, missing or mixed setting can change
the answer. For example, query 4 gives class 41 at weight `0.000010`
but 97 at `0.000011`. A link specifying both weights is rejected. If
the separate tree replay cannot load, the original probabilities remain
visible. **Retry report** fetches and verifies the requested archive
again without resetting the filters.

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
| `transform` | SimpleImputer: wrong query width; [OneHotEncoder](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=preprocessing.OneHotEncoder&revision=ab9c0a3ac2d02b77472eb2f8c7d42f262de38682&fixture=6d5499dac17bdc6a4cc9d7d1cdab327c4ee89866688cb131f67d323bd79e1382): unseen category with errors enabled |
| `fit_transform` | TargetEncoder: two targets for six rows |
| `partial_fit` | MiniBatchKMeans: one initial sample for two clusters |

Only the named call is inside the exception handler. An error constructing
the estimator, preparing its input or fitting before `transform` aborts the
experiment. Messages can differ. Earlier archives checked for a `ValueError`
anywhere in the sequence, so their stage remains unknown. Run
`python benchmarks/test_operations.py` for the negative controls.

**Does the same rejection mean the same message?** Select an operation
revision to limit the results and badges to one run. Compare the
[main-based build](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=impute.SimpleImputer&revision=ab7a597c6d4076a5ef7693f9497e3b550036cbb2&fixture=59f9f4fca6d89cc44636b6cc632170ce686eb53b9ad124c2a484fb27349ef28d)
with the [research build](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=impute.SimpleImputer&revision=dc690657623c59dff0b0d4eb027859b69b3f4697&fixture=59f9f4fca6d89cc44636b6cc632170ce686eb53b9ad124c2a484fb27349ef28d).
Both rejected the one-column query at `transform`. Only the research build
named the imputer and reported both column counts. The single-class logistic
fit also gave different Rust diagnostics. All **603 paired values** and
all ten rejection stages agreed across the [main-based run](runs/operations-ab7a597.json),
the [research run](runs/operations-dc69065.json) and `ab9c0a3`.
These are repeated fixtures, not additional estimator coverage.

The [pipeline integration](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=impute.SimpleImputer&revision=d4599b3db829132a697833c20eff1318a5bdd713&fixture=59f9f4fca6d89cc44636b6cc632170ce686eb53b9ad124c2a484fb27349ef28d)
reproduced [all 35 records](runs/operations-d4599b3.json) of `dc69065`,
including both diagnostics. Read the [six-suite check](../research/contracts.md#which-scikit-learn-checks-still-fail)
for a different question: can scikit-learn discover and use the methods of
the assembled pipeline?

Limitations: numeric dense imputation only in the tabular pipeline; TF-IDF
uses word unigrams and compares vocabulary before weights. SVD compares
Gram matrices to avoid assuming a sign for each axis. The `1e-6` probability
tolerance allows different L-BFGS stopping paths; ridge and projection
tolerances allow small floating-point roundoff. Target means cross-fit three
ordered folds. Mini-batch centers start fixed, with reassignment disabled.
See [which fitted state survives a restart](../fitted-state.md). With all rows
and features the forest fixtures agree. With seven bootstrap trees and seed
42 they return identical labels but differ by **1/7** in probability. Equal
seed integers do not specify identical draw sequences.

### Can both sides of a learned tube share a support?

Open [NuSVR on CSR rows](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.NuSVR&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=7ff3f97088800b993d77074a4f7da86ffc79e43934b37b0354663b6bf2f841bc&layout=CSR&nu=0.5).
Fit `y = 2x` on `−1, 0, 1, 2` with weights `¼, ½, 1, 0` and `C = 1`.
At ν = ½ each side has mass `ν × sum(weights) / 2 = 7/16`.
The signed coefficients are `−¼, −3/16, 7/16`. Their absolute values
sum to `7/8`. [Raise ν to 1](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.NuSVR&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=7ff3f97088800b993d77074a4f7da86ffc79e43934b37b0354663b6bf2f841bc&layout=dense&nu=1).
Why does the sum rise to `3/2` instead of doubling to `7/4`?

Both sides now use `x = 1`. Subtracting their coefficients cancels
`1/8` **on each side**. The [half-width](../svm.md#how-wide-is-a-learned-tube)
falls from `21/32` to zero. Rust exposes `epsilon_`. Scikit-learn 1.10.0
does not, so its column shows a **reconstruction**. Overlap forces the
width to zero. Otherwise, in these fits a support strictly inside its cap
touches an edge, fixing the width. The recorder refuses to guess when all
supports are capped and the width could be ambiguous. The two mass rows
are derived for both engines. [Zero total weight](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.NuSVR&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=8cb710fe1a7eccfbe742236d36ded90aad9e660fee8be6f6e5f8d37f15a682ef)
is rejected at fit.

**Can a correct width give a wrong prediction?** [Move the unused row first](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.NuSVR&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=fda06b7b93724553efddbfb12ce41cbc4b8f5b323b017646bdb47fccf7733d10&zero=first).
At ν = ½ the training optimum is unchanged. At query 2 the kernel row is
`[4, −2, 0, 2]`. Rust reads columns 1, 2, 3 and predicts `65/32`.
The reference reads 0, 1, 2 and predicts `1/32`.

Now hold out `−2, 2` with targets `−2, 2`. Route `reg__sample_weight`
only to the regression step. Their weights `1, 2` enter the refit, not
the validation score. At ν = ¾ the validation line `(58x + 35)/64`
gives R² `1 − ((47/64)² + (23/64)²) / 8 = 15015/16384`.

| Inputs and unused row | R² at ν = ⅛, ¼, ½, ¾, 1 | Winner | Refit at −2, 2 |
|---|---|---:|---|
| [CSR](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=pipeline.Pipeline&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=f76156e7d3b1e1a1ff66cfa5c8792f33e12902a5222bf1032d1f7a6e57bd06a4&zero=first&nu=0.75), both engines, all three orders | 399/1024, 175/256, 3255/4096, 15015/16384, ¾ | ¾ | −2, 2 |
| Precomputed, Rust all three orders or Python [last](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.NuSVR&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=5837068a953dde2f624f41e52d6d5ff764582196aaa7877736250dbebd56b35a&zero=last&nu=0.75) | Same as CSR | ¾ | −2, 2 |
| Precomputed, Python [fourth](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.NuSVR&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=5837068a953dde2f624f41e52d6d5ff764582196aaa7877736250dbebd56b35a&zero=fourth&nu=0.75) | Same as CSR | ¾ | −3, 3 |
| Precomputed, Python [first](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=model_selection.GridSearchCV&revision=e9d996c79b9410a6b3423e4ffbb78a7423101041&fixture=5837068a953dde2f624f41e52d6d5ff764582196aaa7877736250dbebd56b35a&zero=first&nu=1) | −497/1024, −273/256, −3401/4096, −4441/16384, −¼ | 1 | −⅛, ⅛ |

Fourth is last during validation. Only the refit has supports after
the unused row. Reading `2, −2` instead of `−2, 2` for coefficients
`−5/16, −7/16` changes the slope by `−20/16 + 28/16 = ½`.
These refit predictions are in-sample. Inspecting a different ν in
the viewer changes the candidate, not the recorded winner.

The [recorder](../../benchmarks/epsilon_tube.py) checks signed feasibility
and exact primal–dual equality. The [offline check](../../tools/src/reliability/operations/epsilon.rs)
fills the two weighted tails, reconstructs each edge and evaluates both
column lookups. Use the [pinned environment](../../benchmarks/requirements.txt)
at `e9d996c79b9410a6b3423e4ffbb78a7423101041`:

```sh
python benchmarks/operations.py --fixture 5837068a953dde2f624f41e52d6d5ff764582196aaa7877736250dbebd56b35a
python benchmarks/test_operations.py
```

The [twentieth archive](runs/operations-e9d996c.json) repeats the previous
92 comparisons and adds 373 pairs. **97 comparisons, 2,171 paired values,
84 passes, 13 known differences.** Direct coverage rises from **26 to 27
of 207**. This run has 16 pipeline paths and 13 paths with differences.
Across the twenty runs those counts are 17 and 15. The earlier native
`NuSVR` check already counted toward imported coverage.

### Same SVR scores, same refit?

Start with the [zero-weight row fourth](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.SVR&revision=f5f2ec356c249b06512407ee8fde691e4dd54a2c&fixture=f4deab3c42d391368c4c252fc2ad553580a36bce37250c6005b0374ce7f301ac&zero=fourth&epsilon=0.25).
Both searches pick ε = ¼. Both score **55/64** on the held-out rows.
After a six-row refit, the prediction at 2 is **2.25 in Rust and 3.25
in scikit-learn 1.10.0**. Why did the difference appear only then?

Train on `x = [−1, 0, 1, 2]`, `y = 2x`, weights `[¼, ½, 1, 0]`.
For validation, add two rows `x = [−2, 2]` with targets `[−2, 2]`.
Each implementation runs its own `GridSearchCV` and `Pipeline`.
`reg__sample_weight` trains the step. The validation score counts both
errors equally; weights `1, 2` on the new rows enter only the refit.
The four-row fit at ε = ¼ predicts `x + ¾`, so R² is
`1 − (¾² + ¾²) / 8 = 55/64`. Inspecting another ε leaves the winner in place.

| Kernel input and position of unused row | R² at ε = 2, 1, ¼, 0 | Winner | Refit at −2, 2 |
|---|---|---:|---|
| [CSR features](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=pipeline.Pipeline&revision=f5f2ec356c249b06512407ee8fde691e4dd54a2c&fixture=06d9939f243339acc433998a0fa0182f80035510f3546013ec5fe631ce7282a3&zero=fourth&epsilon=0.25), all three orders, both engines | 0, 11/16, 55/64, ¾ | ¼ | −1.75, 2.25 |
| Precomputed, Rust in all three orders or Python [last](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.SVR&revision=f5f2ec356c249b06512407ee8fde691e4dd54a2c&fixture=f4deab3c42d391368c4c252fc2ad553580a36bce37250c6005b0374ce7f301ac&zero=last&epsilon=0.25) | 0, 11/16, 55/64, ¾ | ¼ | −1.75, 2.25 |
| Precomputed, Python fourth | 0, 11/16, 55/64, ¾ | ¼ | −2.75, 3.25 |
| Precomputed, Python [first](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=model_selection.GridSearchCV&revision=f5f2ec356c249b06512407ee8fde691e4dd54a2c&fixture=f4deab3c42d391368c4c252fc2ad553580a36bce37250c6005b0374ce7f301ac&zero=first&epsilon=0.25) | 0, −21/16, −9/64, −¼ | 2 | 0, 0 |

With the unused row fourth, it comes **after** the three training
supports but **before** the two new supports. At ε = ¼ both refits put
coefficients `−1/16, −3/16` on these last two. Rust reads columns 4 and 5
of the precomputed kernel. Python reads 3 and 4, using `2, −2` in place
of `−2, 2`. The slope increases by `−4/16 + 12/16 = ½`. The intercept
stays at ¼. Refit predictions are now in-sample.

With the unused row **first**, the [signed sum already changes in the fold](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.SVR&revision=f5f2ec356c249b06512407ee8fde691e4dd54a2c&fixture=1859163d2ea36706c834595fae7a953308dfbca65b4af1b03c0af7c63e5b3da9&zero=first).
Python selects a constant with zero supports. The largest gap of **5**
is a difference in support counts. Even an empty fit [requires every
kernel column at prediction](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.SVR&revision=f5f2ec356c249b06512407ee8fde691e4dd54a2c&fixture=1c6d7b74cb12115e71a9c6c31652068b48705bb5944ecd49e09ec2c1eeb17177).
In a separate [unweighted fit](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.SVR&revision=f5f2ec356c249b06512407ee8fde691e4dd54a2c&fixture=11a6e57be4e07e9703d75aac938fdca827e6626bae20568f697600849e2f6f97&layout=CSR&epsilon=3),
widen ε from 0.1 to 3: the [line through the tube](../svm.md#can-a-regressor-have-no-support-vectors)
becomes the constant 1. Counts use the length of `support_`; the pinned
sparse reference can report `n_support_ = [1]` for an empty expansion.

The [recorder](../../benchmarks/epsilon_tube.py) checks equality of the
primal and dual objectives using small fractions, then checks the actual
column lookup separately. The [offline verifier](../../tools/src/reliability/operations/epsilon.rs)
reconstructs the lines, scores and refits. With the [benchmark pins](../../benchmarks/requirements.txt)
at `f5f2ec356c249b06512407ee8fde691e4dd54a2c`:

```sh
python benchmarks/operations.py --fixture f4deab3c42d391368c4c252fc2ad553580a36bce37250c6005b0374ce7f301ac
python benchmarks/test_operations.py
```

The [nineteenth archive](runs/operations-f5f2ec3.json) repeats all 87
previous comparisons and adds 209 pairs: **92 comparisons, 1,798 paired
values, 81 passes and 11 known differences**. Direct coverage rises from
**25 to 26 of 207**. This run covers 15 pipeline paths and 12 paths with
differences. Across all records, 16 paths have pipeline evidence and 14
have a known difference. `SVR` and `GridSearchCV` already had archived checks.

### Can an unused row change the winning ν?

Fit [`OneClassSVM` to 0, 4, 1, 2](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.OneClassSVM&revision=6da7e9b02f65414248f2321ae12752e364d7f34b&fixture=1e600774c6d10d515c20a534c1a07a24880eaf05999912cb548be34b51c2e8d1&zero=first)
with weights `0, 1, ½, 1½`. The first row contributes nothing to the
optimum. Should moving it to the end change the decision at **2**?

At ν = ½, both fits put coefficients `½` and `1` on **1** and **2**.
The [offset is 5](../svm.md#can-moving-an-unused-row-change-a-prediction).
For a precomputed linear kernel, multiply the query by every training
reading. In the original order that gives `[0, 8, 2, 4]`.

| Lookup after reload | Zero-based columns | Decision at 2 | Label |
|---|---|---:|---:|
| Original training IDs (Rust) | 2, 3 | `½ × 2 + 4 − 5 = 0` | −1 |
| IDs after dropping 0 (scikit-learn 1.10.0) | 1, 2 | `½ × 8 + 2 − 5 = 1` | +1 |
| [Move 0 last](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.OneClassSVM&revision=6da7e9b02f65414248f2321ae12752e364d7f34b&fixture=1e600774c6d10d515c20a534c1a07a24880eaf05999912cb548be34b51c2e8d1&zero=last), both | 1, 2 | `½ × 2 + 4 − 5 = 0` | −1 |

Only a **positive** decision gives +1. The gap of 2 is between labels.
Even with that zero weight, both reloaded models [reject a missing column
at prediction](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.OneClassSVM&revision=6da7e9b02f65414248f2321ae12752e364d7f34b&fixture=036e0e902caafc0988d6b13f843231a63f80fe669911f4512c75770a18ce93b8).
As a separate [unit-weight control](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.OneClassSVM&revision=6da7e9b02f65414248f2321ae12752e364d7f34b&fixture=71c0e25837a9b8644a1260ac4f6d849c009b52e1475e5e02501799afaf9507e2&layout=CSR),
train on `3, 1, 2, 0`: both supports reach their caps. Both implementations
use the midpoint of `[1, 2]`, labeling **1.5** an outlier in dense and CSR.

Now [hold out two new rows, 2 and 3](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.OneClassSVM&revision=6da7e9b02f65414248f2321ae12752e364d7f34b&fixture=1070f9623879bac74d2c30ef17e0e69954eac09ea6f67f484f1bdbd0b92838c3&zero=first&nu=0.5),
with labels `−1, +1`. Both pipelines use **scikit-learn’s** `GridSearchCV`
with `scoring="accuracy"`. Each test row gets one vote. The training
weights go to `detector__sample_weight`. Each score below comes from a
four-row fit; the winner is then refitted on all six rows, with weights
`1, 2` for the added rows.

| Representation | Accuracies at ν = ¾, ½, ⅛ | Winner | Refit offset | Refit labels at 2, 3 |
|---|---|---:|---:|---|
| [CSR features](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=pipeline.Pipeline&revision=6da7e9b02f65414248f2321ae12752e364d7f34b&fixture=39f514f3ba8d1c4cac26713193936042e7a9bfe12e8fa806da5945fd11a45ad6&zero=first&nu=0.5), both orders and engines | ½, 1, ½ | ½ | 13.75 | −1, +1 |
| Precomputed, Rust in either order or Python with 0 last | ½, 1, ½ | ½ | 13.75 | −1, +1 |
| Precomputed, Python with 0 first | ½, ½, ½ | ¾ | 30 | −1, −1 |

The first maximum wins the tie. The final offset gap of **16.25** comes
from fitting different winners. Refit labels are no longer held out.
The [recorder](../../benchmarks/support_columns.py) checks the two grids
against separate fits using exact fractions. The [offline verifier](../../tools/src/reliability/operations/one_class.rs)
reconstructs the coefficients, the two lookup rules and every decision.
This example compares the pipelines and their detectors; it supplies no
new evidence about the Rust search implementation.

With the [benchmark pins](../../benchmarks/requirements.txt) at
`6da7e9b02f65414248f2321ae12752e364d7f34b`:

```sh
python benchmarks/operations.py --fixture 1070f9623879bac74d2c30ef17e0e69954eac09ea6f67f484f1bdbd0b92838c3
python benchmarks/test_operations.py
```

The [eighteenth archive](runs/operations-6da7e9b.json) has **87 comparisons,
1,589 paired values, 78 passes and nine known differences**. The 1,438
previous pairs repeated exactly. Two Rust empty-vocabulary diagnostics
now include the reference explanation. Five new comparisons add 151 pairs.
Direct coverage rises from **24 to 25 of 207** paths. This run covers 13
pipeline paths, including `Pipeline` and `OneClassSVM`, and eleven paths
with differences. Across the 18 reports, thirteen paths have a historical
difference. Both newly compared paths already had archived checks.

### Same final labels, same penalty?

Start with [seven rows in CSR](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifierCV&revision=fc56490e75005066e199e13e0a3a52142ad15312&fixture=61e1f0abe1765fd8a69c7d5c4d94e9654ad885c988626090df9e0c4e878a5b1b&layout=CSR&alpha=1).
`RidgeClassifierCV` tries α = 1, then 2. After refitting on all seven
rows, both engines predict `[3, 97]` at `+1, −1`. Did they choose the
same penalty? Inspect the scores **before** the refit:

| Unit weights | Label at +1 for α = 1, 2 | Accuracy for α = 1, 2 | Selected α | Refitted slopes |
|---|---|---|---:|---|
| Earlier Rust, dense | 41, 41 | ½, ½ | 1 | `[3, 1, −5] / 10` |
| Earlier Rust, CSR | 41, 3 | ½, 1 | 2 | `[3, 1, −5] / 11` |
| [Corrected Rust](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifierCV&revision=f128103954fcf58061c718e7f035d56b39796881&fixture=61e1f0abe1765fd8a69c7d5c4d94e9654ad885c988626090df9e0c4e878a5b1b&layout=CSR&alpha=1), both layouts | 3, 3 | 1, 1 | 1 | `[3, 1, −5] / 10` |
| scikit-learn 1.10.0, both layouts | 3, 3 | 1, 1 | 1 | `[3, 1, −5] / 10` |

The last two rows are held out. At `−1` everyone gets 97. At `+1`,
classes 3 and 41 [tie at `1 / (7 + α)`](../sample-weights.md#can-the-penalty-break-a-class-tie).
The earlier CSR fit at α = 1 gave `0.12499999999999999` and `0.125`.
The gap of **38** in the archive is `41 − 3`, the difference between
label IDs. Switch to α = 2 to see the tie restored in CSR. Switching
the inspected line leaves the recorded two-penalty selection in place.

[Give row five weight 2](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifierCV&revision=fc56490e75005066e199e13e0a3a52142ad15312&fixture=7e49cb1d18241a14e96a75ade5b510e8ac13a0bf8a79198876a1af1f764cf273&layout=CSR&alpha=1).
Its extra `+2` reading for class 3 changes the training slopes to
`[3, −1, −5] / (11 + α)`. Now 3 wins outright at `+1`. Every fit gets both
rows right and picks the first penalty. Separately, changing the second
reading from zero to NaN makes both engines reject `fit` with the
[single split still available](../model_selection.md#can-you-retry-a-one-shot-split).

The [recorder](../../benchmarks/ridge_slopes.py) recovers each reference
accuracy by fitting that penalty alone. It checks each score against a
separate five-row `RidgeClassifier`, then saves and reloads the two-penalty
fit. The [offline verifier](../../tools/src/reliability/operations/ridge_slopes.rs)
checks the slopes, labels, both accuracies, first best penalty and refit.
The corrected Rust slopes equal the rounded fractions on these inputs.
The `1e-14` comparison tolerance applies to slopes, never to class ties.

Run this command with the [benchmark pins](../../benchmarks/requirements.txt)
at each recorded revision, `fc56490e75005066e199e13e0a3a52142ad15312`
and `f128103954fcf58061c718e7f035d56b39796881`:

```sh
python benchmarks/operations.py --fixture 61e1f0abe1765fd8a69c7d5c4d94e9654ad885c988626090df9e0c4e878a5b1b
```

The [earlier](runs/operations-fc56490.json) and [corrected](runs/operations-f128103.json)
runs each contain **82 comparisons and 1,438 paired values**. All 79
previous records repeated exactly. Passes rose from 74 to 75 and known
differences fell from eight to seven. Direct coverage rose once, from
**23 to 24 of 207** paths. Eleven paths have pipeline comparisons. Across
all 17 reports, eleven paths have a historical difference.

### When do two readings wrap?

Start with [six repeated coordinates](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=model_selection.GridSearchCV&revision=a8136a907c1358f932828f9160bd1a6297510cea&fixture=7ea35a28a65216b376f467f290271c079305e9045e45d0955f8065b8ecc3da2c&storage=uint8).
Each row has two identical entries in its only column. Add them:
`[60, 60, 180, 60, 60, 300]`. The labels alternate `0, 1` and each
half has weights `[1, 2, 3]`. Hold out the first three rows, then the
last three. Which penalty wins if the last entry wraps to 44?

| α | Test first half, 300 | Test second half, 300 | Test first half, 44 | Test second half, 44 |
|---:|---:|---:|---:|---:|
| 1 | 1/6 | 1/6 | 2/3 | 2/3 |
| 10,000 | 1/6 | 1/6 | 5/6 | 2/3 |
| 1,000,000 | 1/3 | 1/3 | 1/3 | 1/3 |

Each fold has six votes. In the first fold the last reading changes
**training**. In the second it changes **validation**. With 44, α = 10,000
wins with `(5/6 + 2/3)/2 = 3/4`. With 300, α = 1,000,000 wins with just
**1/3**. The viewer's maximum gap of **990,000** is the distance between
those penalties. Read the refits separately:

| Last sum | Margins at 60, 180, 300 | Labels (positive margin → 1) |
|---:|---|---|
| 300 | `[-81, 27, 135] / 2797` | `0, 1, 1` |
| 44 | `[663, -2397, -5457] / 2866` | `1, 0, 0` |

The **outer search** changes. Both sides use scikit-learn 1.10.0's
`RidgeClassifier`. Converting the `uint8` coordinates to CSR in the
reference adds in bytes. The Rust package's Python wrapper widens the
values before combining repeats. [Start from the same triples in `float64`](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=model_selection.RandomizedSearchCV&revision=a8136a907c1358f932828f9160bd1a6297510cea&fixture=268f02bda212c2a658f7bcc023efef383b391e5f397dc05e4fa198fee179d23d&storage=float64)
and both recover 300. The grid uses table order. With seed 23 the
randomized search draws positions 1, 0, 2 from `[1, 10000, 1000000, 10]`.
The [Python calculation](../../benchmarks/search_weights.py) centers
the weighted rows using fractions. The [Rust check](../../tools/src/reliability/operations/search.rs)
solves the two normal equations with integers and checks every saved
score, rank and label exactly, allowing `1e-12` for margins.

The [other experiment](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=model_selection.GridSearchCV&revision=a8136a907c1358f932828f9160bd1a6297510cea&fixture=58824a65de02c00df0646c13b97837321b801bcb040c0944b3a630727591c38c&route=sample_weight)
holds scikit-learn's `DummyClassifier` fixed. [Move the weights to a
pipeline step](../model_selection.md#can-a-weight-change-the-winner):
the selected constant changes from one to zero, but the fitted priors
stay the same. Both wrappers and both references reject two weights for
six rows at `fit`. The reference reports the three training rows; the
wrapper checks all six rows before splitting.

To replay the sparse grid from `a8136a907c1358f932828f9160bd1a6297510cea`
with the [benchmark pins](../../benchmarks/requirements.txt):

```sh
python benchmarks/operations.py --fixture 7ea35a28a65216b376f467f290271c079305e9045e45d0955f8065b8ecc3da2c
```

The [fifteenth archive](runs/operations-a8136a9.json) adds 134 pairs after
the previous 1,227. All previous values repeated; the unknown-category
error now names the value and column. **79 comparisons, 1,361 pairs,
72 passes and seven known differences** cover nine affected paths here,
ten across all fifteen reports. Direct coverage rose from **21 to 23 of
207**. Both searches already had archived checks. Pipeline coverage
remained **11**.

### Same fold scores, same label?

Both searches tried `C = 0.025, 0.1, 0.4` in that order. Every penalty
scored **82%, 88%, 86%** on the three folds, so both selected the first.
Now ask about an **unknown hue** with tone **dark**. Will tightening the
solver tolerance make the predictions agree?

| Query | `tol` | Rust margin | scikit-learn margin | Rust / scikit-learn |
|---|---:|---:|---:|---|
| [unknown / dark](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.LinearSVC&revision=4b44bc8a3fbda0bc877bbcf4bbf9dde73bd24a4a&fixture=2720b5fe613255b890583ce853858e4cd91a0f4a3bca37d3c6f4b90e9147c1ef&tol=1e-4&query=5) | 1e-4 | −4.89e-5 | +4.21e-13 | ash / sky |
| [unknown / dark](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.LinearSVC&revision=4b44bc8a3fbda0bc877bbcf4bbf9dde73bd24a4a&fixture=2720b5fe613255b890583ce853858e4cd91a0f4a3bca37d3c6f4b90e9147c1ef&tol=1e-9&query=5) | 1e-9 | −3.81e-13 | +6.72e-13 | ash / sky |
| [missing / light](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.LinearSVC&revision=4b44bc8a3fbda0bc877bbcf4bbf9dde73bd24a4a&fixture=2720b5fe613255b890583ce853858e4cd91a0f4a3bca37d3c6f4b90e9147c1ef&tol=1e-4&query=2) | 1e-4 | +4.48e-5 | −1.02e-13 | sky / ash |
| [missing / light](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.LinearSVC&revision=4b44bc8a3fbda0bc877bbcf4bbf9dde73bd24a4a&fixture=2720b5fe613255b890583ce853858e4cd91a0f4a3bca37d3c6f4b90e9147c1ef&tol=1e-9&query=2) | 1e-9 | +3.52e-13 | +2.44e-13 | sky / sky |

The encoder ignores `unknown`. It reserves a column for the literal
string `missing`, but no training row activates it. Compare queries 5
and 7: the two sparse rows differ, yet each model gives them identical
margins. Only a **strictly positive** margin predicts sky. A smaller
gap between scores need not resolve a disagreement. Even agreement can
be misleading: both fits predict sky for `missing / light` at `1e-9`,
while the exact optimum gives zero and therefore ash.

**Check the optimum.** Give `hue_sky` weight +1, `hue_ash` weight −1
and every other column and the bias weight zero. Correctly labelled rows
sit at the hinge; each can contribute anywhere from zero to its full
penalty. Flipped labels contribute their full penalty against that hue.
The class masses are 79.5 for sky and 66.25 for ash, giving penalties
`11/480` and `11/400` per unit of sample weight at `C = 1/40`.
In each of the six hue/tone groups, the available correct penalty minus
the flipped penalty is at least `671/1920 > 1/3`. Choose the correct
contributions to leave exactly 1/3 per group. The three tones sum to
one for each hue, and opposite hues cancel for every tone and the bias.
This balances the gradient of the squared norm. The regularized hinge
objective has its unique minimum here, with value `2377/1200`.

**Replay.** The [recorder](../../benchmarks/linear_margins.py) uses
scikit-learn's `GridSearchCV` around each engine's nested pipeline.
Both use the same 150 rows, saved fold assignments and fit weights;
test accuracy is unweighted. PCG64 seed 164 draws tones before weights.
The stratified splitter and reference dual solver each use seed 42.
Rust shuffles active coordinates from seed zero. After reload the
recorder checks column names, CSR entries, dense scores and predictions.
The [offline check](../../tools/src/reliability/operations/linear_svm.rs)
reconstructs the margins from the active columns and checks their signs.
Use the pinned environment above at `4b44bc8a`:

```sh
python benchmarks/operations.py --fixture 2720b5fe613255b890583ce853858e4cd91a0f4a3bca37d3c6f4b90e9147c1ef
```

The largest absolute margin gap fell from `9.17e-5` to `1.52e-12`;
the fitted labels disagreed on **3/7** and **2/7** probes respectively.
These are boundary probes, not an estimate of the population error.
The report uses the larger tolerance `1e-4` for the whole grid; both
validators also enforce `1e-9` on the tighter fit. A gap of one means
the binary decision changed. The encoder shares this pipeline result;
the feature names and sparse rows agreed.

The [fourteenth archive](runs/operations-4b44bc8.json) also includes
[weighted class costs and ties](../svm.md#which-class-wins-a-tie),
[both regression losses](../svm.md#can-a-zero-weight-row-overflow)
and two all-zero weight rejections at `fit`. All 53 direct pairs agreed
exactly. The grid adds 64 pairs. The previous 1,110 pairs repeated;
only the Rust wording for an unknown category changed. Overall:
**73 comparisons, 1,227 pairs, 68 passes and five known differences**
covering seven paths at this revision, eight across the archives.
Direct coverage rises from **19 to 21 of 207** and pipeline coverage
from **10 to 11**. Both SVMs already had archived checks; each now
links the shared native test and its own Python test.

### Can the same loss give two different labels?

Train a classifier on `−1 → 7` and `1 → 41` for one step. Save it.
Ask about **−1**. Both engines predict 41. Now reload twice and train on
the same two rows. Will keeping the previous velocity change the answer?

| Call from the saved fit | Last loss | P(41) at −1 | Label |
|---|---:|---:|---:|
| [Saved state](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPClassifier&revision=5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310&fixture=8496788a7e9be211e7d642b62e627e0f33a219166c57a9c7bc7b82f2e07bb7ad&step=saved&query=1) | 1.202035 | 0.753164 | 41 |
| [Warm `fit`](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPClassifier&revision=5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310&fixture=8496788a7e9be211e7d642b62e627e0f33a219166c57a9c7bc7b82f2e07bb7ad&step=fit&query=1) | 0.812577 | 0.589620 | 41 |
| [`partial_fit`](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPClassifier&revision=5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310&fixture=8496788a7e9be211e7d642b62e627e0f33a219166c57a9c7bc7b82f2e07bb7ad&step=partial_fit&query=1) | 0.812577 | 0.480562 | **7** |

There is no hidden layer. The score at −1 is `bias − weight`. Both calls
measure the loss **before** the update. Warm `fit` starts a new optimizer
and leaves the score positive. `partial_fit` adds half the old velocity,
so the weight overtakes the bias. A negative score selects 7. Try **+1**
as a control: the score is now `bias + weight` and stays positive.
With [one zero feature and a zero gradient](../mlp.md#can-a-perfect-prediction-move-after-a-restart),
momentum alone moves a regression prediction from 2 to 2.21934.

**Does Adam remember the first batch?** [Ask about x = 5](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPClassifier&revision=5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310&fixture=bd15ea9321f8fbfccbaf59385fd33f55f7f52919132b55b5b34f759fbdc22a36&step=partial_fit&query=3).
The second CSR batch moves P(41) from 0.472232 to 0.576920. For either
parameter, call the two weighted mean gradients `g` and `h`. With decay
rates ¾ and ⅞, the corrected moments after two updates are `(3g + 4h)/7`
and `(7g² + 8h²)/15`. The [offline calculation](../../tools/src/reliability/operations/mlp.rs)
uses these directly to check both engines. The two invalid updates test
an unseen class and a changed feature count. Fitting and reloading must
succeed before the recorder checks `partial_fit` for `ValueError`.

**Can the engines disagree even when a restart is exact?**
[Four zero rows](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPRegressor&revision=5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310&fixture=62e008640f33c295850769d61501b8b325ca3bf04cedf943f1ee959fe7b49d09&step=fit)
give identical validation scores. Both new scores are below the previous
best. At `5d5d67ce`, Rust selected the better new epoch; scikit-learn
1.10.0 returned the last one. [Work through the split and replay the fix](../mlp.md#what-if-the-next-validation-split-is-harder).
The [recorder](../../benchmarks/mlp_restart.py) repeats every valid next
call without reloading and checks the results exactly within each engine.

The [twelfth archive](runs/operations-5d5d67c.json) repeats all 60 records
of `07f7910` exactly. Six new comparisons add 97 pairs. The selected
bias and prediction differ by **0.804835** in the validation example;
the other 95 pairs agree within `5.56e-17`. Overall: **66 comparisons,
1,110 pairs, 61 passes and five known differences**. One pipeline
discrepancy covers two paths, giving six affected paths. Direct coverage
rises from **17 to 19 of 207**, pipeline coverage stays at ten. Both MLPs
already had archived checks. Each now links the same two new restart
test files, [Rust](../../tests/mlp_state.rs) and [Python](../../tests/test_mlp_state.py).

**What changed after the fix?** [Open the same warm fit at `e2461938`](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPRegressor&revision=e2461938dde54b1fafeee365f8c878329c47eb9f&fixture=62e008640f33c295850769d61501b8b325ca3bf04cedf943f1ee959fe7b49d09&step=fit).
Both engines now return **3.195165**. Use “Same step” to switch revisions
without changing the inputs. The [thirteenth archive](runs/operations-e246193.json)
repeats all 66 comparisons. Only the two Rust values for the selected
bias and its prediction changed. All 1,110 reference values repeated.
That gives **62 passes and four known differences** covering five paths
at this revision. Direct and pipeline coverage stay at 19 and ten paths.
The full history still shows six paths with a difference.

Run at [`5d5d67ce`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310)
or [`e2461938`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/e2461938dde54b1fafeee365f8c878329c47eb9f)
with the benchmark pins installed:

```sh
python benchmarks/operations.py --fixture 8496788a7e9be211e7d642b62e627e0f33a219166c57a9c7bc7b82f2e07bb7ad
python benchmarks/operations.py --fixture 62e008640f33c295850769d61501b8b325ca3bf04cedf943f1ee959fe7b49d09
python benchmarks/test_operations.py
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/operations.py
```

### Does zero weight mean the row is gone?

Ask `CategoricalNB` about **code 0**. Class 7 has one example of that
code; class 41 has a single example of code 1 with weight three.
[Omit the last row](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.CategoricalNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=d3345aa750b985f138e7c67ebacad4262618870a8614b8994eb219fd22f2f3ca&batch=omit&query=1),
then [include code 3 at zero weight](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.CategoricalNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=d3345aa750b985f138e7c67ebacad4262618870a8614b8994eb219fd22f2f3ca&batch=include&query=1).
The class masses stay put. Which label wins?

| Recorded step | Masses (7, 41) | Batch width | Retained width | P(7 given code 0) | Winner |
|---|---:|---:|---:|---:|---:|
| Omit the row | 1, 3 | 2 | 2 | 10/19 | 7 |
| Keep it with zero weight | 1, 3 | 4 | 4 | 14/29 | 41 |
| Reload, add half a row of code 0 to class 7 | 1.5, 3 | 1 | 4 | 35/57 | 7 |

Smoothing gives one pseudocount to every code through the largest,
including unused code 2. [Calculate both denominators](../fitted-state.md#can-a-zero-weight-row-change-the-winner)
to see why the smaller class pays more. `n_categories_` describes the last
batch. The experiment infers the retained width from the full history.
[Ask for code 3 after the update](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.CategoricalNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=d3345aa750b985f138e7c67ebacad4262618870a8614b8994eb219fd22f2f3ca&batch=update&query=2):
both models still accept it and give class 7 probability **7/18**.

For sparse words, give **class 99** zero mass, reload and add a document
containing three copies of word one at half weight. The class gains
`0.5` in [Bernoulli presence counts](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.BernoulliNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=bd0e41bd995a4b70e28dfc63e13db8e1273c21b94a34648fb61393a1c93ca5c7)
but `1.5` in [multinomial word counts](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.MultinomialNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=6f49f376d4e310b4644f34c50d375fd68edd9e3dec7451bb2901f8cf3a628fd1).
Ask for the same document. Only the multinomial label changes, from
7 to 99. The recorder copies the counts before `partial_fit` can change
them in place. A **whole batch** of zero weights raises `ValueError` in
all four models. The initial fit and reload must succeed first.

**Where do the engines disagree?** With [seven copies of both words](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.ComplementNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=a9d1dc3e9a73ae418056ef28a09850cd05bfe2b4c08cc5b5022f9dd8b8a3e0fa&query=2),
normalized `ComplementNB` ties mathematically. Rust picks 7. On this
host the rounded scikit-learn scores select 41. The gap of 34 is a
difference between **class IDs**. At [10¹⁰⁰ copies each](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.ComplementNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=a9d1dc3e9a73ae418056ef28a09850cd05bfe2b4c08cc5b5022f9dd8b8a3e0fa&query=5),
both pick 7, but the reference returns `[1, 1]`. Rust subtracts the
[common score](../fitted-state.md#can-repeating-every-word-break-a-tie)
before multiplying and returns `[0.5, 0.5]`.

The [eleventh archive](runs/operations-07f7910.json) repeats all 48
records of `327ad62` exactly. Twelve new comparisons add 216 paired
values: **60 comparisons, 1,013 pairs, 56 passes and four known
differences**. Three of the new pairs exceed `1e-14`, all in the
complement example. The other 213 agree within `5.56e-16`.
The [offline validator](../../tools/src/reliability/operations/bayes.rs)
checks both sides against independent scores. Direct coverage rises
from **13 to 17 of 207**. Pipeline coverage stays at ten. Five paths
have known differences; a pipeline can count toward more than one path.
All four Bayes models already had archived checks. No test links were added.

From [`07f79102`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/07f79102cc5d9eb961340d359872ca5912312d66)
with the benchmark pins installed, reproduce the fractions, the two
interventions and the full comparison:

```sh
python benchmarks/bayes_counts.py
python benchmarks/operations.py --fixture d3345aa750b985f138e7c67ebacad4262618870a8614b8994eb219fd22f2f3ca
python benchmarks/operations.py --fixture a9d1dc3e9a73ae418056ef28a09850cd05bfe2b4c08cc5b5022f9dd8b8a3e0fa
python benchmarks/test_operations.py
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/operations.py
```

### Can an empty document change the winner?

Start with [three documents](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=feature_extraction.CountVectorizer&revision=327ad628f992d953a780c52cdebdb03f9be8b4c3&fixture=565372c01e7cca7d93a26ee2173a28d62de2d80c29bb2d8c1581a9f17c6857f6&blank=omit&query=1):
“red red” in class 99, “blue” and “blue blue” in class 7. Neither
class has seen “green”. Before you [add an empty document to class 99](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neighbors.NearestCentroid&revision=327ad628f992d953a780c52cdebdb03f9be8b4c3&fixture=565372c01e7cca7d93a26ee2173a28d62de2d80c29bb2d8c1581a9f17c6857f6&blank=include&query=1),
predict which mean will move closer to `[0, 0]`.

| Training rows | Mean 7 `[blue, red]` | Mean 99 | green | red | blue | blank |
|---|---|---|---:|---:|---:|---:|
| Three | `[1.5, 0]` | `[0, 2]` | 7 | 99 | 7 | 7 |
| Four | `[1.5, 0]` | `[0, 1]` | 99 | 99 | 7 | 99 |

The [standalone counts](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=feature_extraction.CountVectorizer&revision=327ad628f992d953a780c52cdebdb03f9be8b4c3&fixture=bbc5ebe9bcb41fe0c3e87af13eb561683c7db820370c510ad1e853221a1aad62)
have CSR offsets `[0, 0, 1, 2, 2]`. Both “green” and the blank query
store no values. The blank **training** row contributes no tokens either,
but the red total is now divided by two. Both engines return the labels
above after a pickle round trip of each fitted pipeline. The invalid
fixtures isolate an empty vocabulary at `fit` and a one-column CSR
query at `predict` after a successful two-column fit.

### Why does 0.16 change class?

In the [dense comparison](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neighbors.NearestCentroid&revision=327ad628f992d953a780c52cdebdb03f9be8b4c3&fixture=dcfa8db4bf344e430431d065fe43d4fb6101e73a18127158ff47086bf96c75e3&layout=dense&query=3),
class 7 has two zeros and class 99 has `[10¹⁵, 1, −10¹⁵]`. The exact
means are 0 and 1/3. Both engines place 0.16 below the midpoint 1/6
and predict 7. Change only the [storage to CSR](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neighbors.NearestCentroid&revision=327ad628f992d953a780c52cdebdb03f9be8b4c3&fixture=dcfa8db4bf344e430431d065fe43d4fb6101e73a18127158ff47086bf96c75e3&layout=CSR&query=3).
The pinned reference divides before adding, rounding the second mean
to 5/16. Its midpoint falls to 5/32 and it predicts **99**. Rust still
predicts **7**. The gap of 92 is a difference between class IDs, not a
measure of prediction quality. At 0.15625 the reference ties and both
choose 7. [Compare the cost of the two layouts](../research/centroid.md).

The [tenth archive](runs/operations-327ad62.json) preserves all 41 records
of `a818efc` exactly. Seven comparisons add 73 paired outputs: **48
comparisons, 797 pairs, 45 passes and three known differences**. Direct
coverage rises from 11 to 13 paths, pipeline coverage from 8 to 10.
The two new paths also link six distinct test files. Those links do
not contribute outcomes. The class-mean [Lean result](../../proofs/Streaming.lean)
requires `total = count × mean` in integer units. It does not establish
which rounded mean the implementations return.

With the [benchmark pins](../../benchmarks/requirements.txt) at
[`327ad628`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/327ad628f992d953a780c52cdebdb03f9be8b4c3),
compare the rational calculation with each recorded result:

```sh
python benchmarks/empty_documents.py
python benchmarks/operations.py --fixture 565372c01e7cca7d93a26ee2173a28d62de2d80c29bb2d8c1581a9f17c6857f6
python benchmarks/operations.py --fixture dcfa8db4bf344e430431d065fe43d4fb6101e73a18127158ff47086bf96c75e3
python benchmarks/test_operations.py
```

From the current checkout, `cargo xtask reliability` also checks the
word counts, column order, row offsets, class means and decisions
[independently](../../tools/src/reliability/operations/documents.rs).

### Can filling a gap with zero change a prediction?

Try the [stored zero](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=impute.SimpleImputer&revision=a818efcc6a491fa5d2b91a9366acf6db5fc7bb3c&fixture=15b540154df454a97183f16008db8e8485c672bce306f9868f4322a427330b84&flags=on&reading=zero)
in `[1, −3, 0, 0]`. The last column's training median is zero. If that
sensor goes offline and the imputer fills the gap with **the same value**,
will class 99 still win? Change just the last reading, then repeat with
[flags off](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifier&revision=a818efcc6a491fa5d2b91a9366acf6db5fc7bb3c&fixture=15b540154df454a97183f16008db8e8485c672bce306f9868f4322a427330b84&flags=off&reading=missing).

| Last reading | Stored inputs | Value after fill | Last flag when enabled | Margin without flags | Margin with flags |
|---|---:|---:|---:|---:|---:|
| Absent coordinate | 2 | 0 | 0 | −0.049446 | +0.008464 |
| Stored zero | 3 | 0 | 0 | −0.049446 | +0.008464 |
| Stored NaN | 3 | 0 | 1 | −0.049446 | −0.133170 |

A positive margin selects **99**; otherwise the label is **7**. Within
the flagged fit, only one flag changes. It lowers the margin by about
0.142 and reverses the decision. Switching flags off **refits** the
classifier. That changes the other coefficients too. All three queries
then receive 7. This is a designed boundary example, not an accuracy gain.

The eight training rows have no observed `x2`. The
[median projection](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=impute.SimpleImputer&revision=a818efcc6a491fa5d2b91a9366acf6db5fc7bb3c&fixture=a618fbdc00e87e091cc93b579d027f9b944942d9fdb1263d9d58f05cb049ea7e)
keeps `x0, x1, x3`, followed by flags for `x1, x2, x3`. The two stored
zeros in the result survive: the CSC offsets are `[0,3,6,8,8,8,9]`.
The [standalone mask](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=impute.MissingIndicator&revision=a818efcc6a491fa5d2b91a9366acf6db5fc7bb3c&fixture=a729bcda5d0e38ec948c7b099f1a98a527673d84dd989349968bb7928eef482a)
stores only one true flag. Change the first query's `x0` to NaN and the
[standalone default rejects it at transform](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=impute.MissingIndicator&revision=a818efcc6a491fa5d2b91a9366acf6db5fc7bb3c&fixture=afad482c1552c4913eeb44dc8b619a1a4060d7d9f65c68434d2d07fc702dce7f):
`x0` was complete in training. The [mean example](../fitted-state.md#what-does-a-blank-sparse-reading-mean)
shows how the attached imputer handles a new gap.

`stored_query_zeros` lists zero-based `[row, column]` coordinates. Dropping
`[1,3]` would leave the dense numbers unchanged but change the fixture
digest. Each engine fits `SimpleImputer → StandardScaler(with_mean=False)
→ RidgeClassifier`, saves and reloads it in memory, and checks the
projections, labels and scores. The [rational calculation](../../benchmarks/sparse_readings.py)
solves in the original feature units. At α = 1, dividing by a feature's
standard deviation before fitting is equivalent to penalizing its
unscaled coefficient squared times the population variance. A constant
uses scale one. The intercept is unpenalized. The two engines' margins
differed by at most `3.34e−16` (limit `1e−12`).

The [ninth archive](runs/operations-a818efc.json) repeats all 35 earlier
records exactly. Six new comparisons add 121 paired outputs for a total
of **724**, with **39 passes and two known differences**. Direct coverage
grows from ten to eleven paths through `MissingIndicator`. Pipeline coverage
grows from seven to eight through `StandardScaler`, which has no direct
operation here. No older revision inherits either change.

With the [benchmark pins](../../benchmarks/requirements.txt) at
[`a818efcc`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a818efcc6a491fa5d2b91a9366acf6db5fc7bb3c):

```sh
python benchmarks/sparse_readings.py
python benchmarks/operations.py --fixture 15b540154df454a97183f16008db8e8485c672bce306f9868f4322a427330b84
python benchmarks/test_operations.py
```

### How small is a negligible weight?

In [query 4](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifier&revision=69aa35bc795b72db9ed54843d2be8f37c4cf933f&fixture=98871824c4b1db21f8c89134f79f7f4132609cb831583e7e67d912d878135de7&weight=0.000010&query=4),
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

**Does it repeat on the main branch?** At `6f041fc` the two valid encoder
fixtures stopped at `get_feature_names_out`: that method did not yet exist.
The other 32 comparisons ran. With [fitted names](https://github.com/dmoliveira/scikit-learn-in-rust/pull/394)
at [`d5a4ec1`](runs/operations-d5a4ec1.json), all 34 records matched
`69aa35b` exactly, including the 50 numeric encoder entries. Try the
[same fourth query](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifier&revision=d5a4ec1ab57f975635ae519a71b9c8d58b39be4a&fixture=98871824c4b1db21f8c89134f79f7f4132609cb831583e7e67d912d878135de7&weight=0.000010&query=4)
in this independent build. The weight sweep uses the default class weights.
With [class balancing](../sample-weights.md), deleting a zero-weight row
can change the weights on the remaining rows.

```sh
python benchmarks/ridge_weights.py
python benchmarks/operations.py --fixture 98871824c4b1db21f8c89134f79f7f4132609cb831583e7e67d912d878135de7
```

### Is that label change leakage or rounding?

Open [the binary pipeline at α = 1](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=preprocessing.TargetEncoder&revision=ab9c0a3ac2d02b77472eb2f8c7d42f262de38682&fixture=82b9cfaf142773f33892fb9f2ce02d31627ea992a8e131123fbb9a78ceff50a6&training=Cross-fit&alpha=1).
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

Now [let each training row encode its own label](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifier&revision=ab9c0a3ac2d02b77472eb2f8c7d42f262de38682&fixture=82b9cfaf142773f33892fb9f2ce02d31627ea992a8e131123fbb9a78ceff50a6&training=Full&alpha=1).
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

Open the [original draws](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=ensemble.RandomForestClassifier&revision=e91f7e1fec83c6ac0247df476a764fdf5f07e6fa&fixture=e10142a97792ae42c60bc1d78d8d191bdac44685263625f6f3e355c2f297e159&trace=17c5f355b98d85678710a723c7c01be61be653fc&counts=own&query=1).
Both forests assign class 41 probability 1/7 on `[2, 1]`. The one tree
voting for it is **2** in Rust and **6** in Python (counting from zero).
Across all three queries **6 of 21** tree–query pairs disagree: two on
the first query, three on the second and one on the third.

Now choose **Both use Python draws**. What happens to that first gap?
It grows from zero to 1/7, while both other gaps disappear. On `[5, 1]`
the [two 3/7 results](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=ensemble.RandomForestClassifier&revision=e91f7e1fec83c6ac0247df476a764fdf5f07e6fa&fixture=e10142a97792ae42c60bc1d78d8d191bdac44685263625f6f3e355c2f297e159&trace=17c5f355b98d85678710a723c7c01be61be653fc&counts=sklearn&query=2)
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
| `checks` | Dated outcomes. Each requires a Rust `test` function, `status` (`passed` or `failed`), ISO date, tool/library `version`, positive `samples`, `options`, exact `cargo xtask reference SUITE` command and raw test output `report`. The test must exist in a listed suite and its result line must match the log. |

For a test in a submodule, use the full name from the log, such as
`vocabulary::filters_and_declared_columns_preserve_both_splits` in
[the word comparison](runs/vocabulary-62131dc.txt). List both
`benchmarks/tests/SUITE.rs` and `benchmarks/tests/SUITE/MODULE.rs` in
`tests`. The suite must declare that file with `#[path = "SUITE/MODULE.rs"]`
followed by `mod MODULE;`. The command still names the suite.

Count training rows by default, including `scope: "pipeline"` for a
composition. Count **input rows** for `scope: "stateless"` (no fit)
or `scope: "declared"` (a fixed vocabulary with no training rows).
For example, the [multilabel probe](runs/multilabel-d226b46.txt)
declares 131,073 labels, transforms 32,769 input rows and checks a
separate inverse probe. Only the 32,769 forward rows count as `samples`.

For a step shared by many estimators, a top-level `shared_proofs` entry
lists explicit `module.name` strings in `paths`, one `test` file naming
each consumer, and the same scoped `theorems` for all of them. These links
expand into existing estimator rows before validation. For example, the
[public R² control](../../benchmarks/check_estimator_scores.py) checks
scoring given each model's predictions. An estimator's own row is where
to link additional uses such as choosing a penalty. Only the individual
rows can carry benchmark references and dated checks.

For new text logs, run the reference check on committed sources and put
`Source revision: ` followed by the full 40-character commit ID on a line
of its own, as in the [sparse row comparison](runs/preprocessing-reference-2026-12-17.txt).
The viewer reads the revision from the log. Older logs without that line
keep an unknown revision. The operation selector still filters only
reports with per-fixture digests and paired outputs.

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

The [Lean verification map](../../proofs/README.md) lists the next priority
for each inventory path and explains the assumptions behind the proofs.
`cargo xtask reliability` checks that every path appears once in P1, P2
or P3 and has a scoped theorem among the examples in its row. It also
checks that every example belongs to at least one path in that row.
One theorem can support several estimators, and shared metrics such as ROC AUC
have proofs without an estimator entry.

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

The [next run of the same command](runs/continuation-2026-12-17.txt)
also checks `MinMaxScaler` and `MaxAbsScaler`. Both transform 4,097
held-out rows and invert the results before and after enabling clipping.
[Why do two different readings come back as 14?](../fitted-state.md#can-the-inverse-recover-a-clipped-reading)
For sparse `MaxAbsScaler`, the test compares row boundaries, column
indices and stored values too. A dense view would hide a lost stored zero.

For `DictVectorizer`, `cargo xtask reference dictionary_reference`
checks [stored values and row boundaries](runs/dictionary-2026-12-16.txt)
on 16,385 new records. A dense comparison alone cannot distinguish an
absent key from a stored zero.
The [selection check](runs/dictionary-18fd7e3.txt) learns 32,768 keys
from one record. Keep the **last** column, then the **first**. Of
16,384 stored readings in the query, 4,096 are negative zeros. Both
implementations recover 12,288 nonzero readings. [Can two different
keys have the same label?](../fitted-state.md#can-two-columns-both-be-called-1)
Then try [two adjacent integer counters](../fitted-state.md#can-a-counter-go-up-without-the-matrix-changing).
The [installed-wheel tests](../../tests/test_dict_vectorizer.py) compare
the integer buffers before decoding. Converting either side to `float64`
would make a missing tick at `2**53` invisible. For repeated tags,
compare the reference after summing duplicate coordinates in its
requested dtype. The Rust wrapper stores one entry for that sum.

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
[weighted sum and integer ranks](../../proofs/Baselines.lean), then connects
[ordered bins and raw decisions](../../proofs/Histogram.lean) to scalar
and packed traversal for any sequence of leaf expansions. The
[partial-block checks](../sample-weights.md#can-64-queries-share-a-split)
compare the last 1–64 queries and the class index across tree blocks.
The [stopping proofs](../../proofs/Stopping.lean) identify the first
unsuccessful window and the last retained prediction. The [tolerance
example](../sample-weights.md#which-stage-ends-the-fit) shows how the
same decision rule can give different stage counts on rounded losses.
The reference tests exercise floating-point cuts, seeded draws and
missing-value routing.

The [softmax proofs](../../proofs/LogitTail.lean) explain why a
[rounded unit probability](../solver-stress.md#can-a-probability-of-one-still-have-a-gradient)
can conceal a gradient or a positive second derivative. The
[gain proofs](../../proofs/NewtonGain.lean) start from the two child
statistics and compare the factored expression with the optimal
quadratic costs. The [light-child example](../sample-weights.md#can-a-small-improvement-disappear)
shows why the starting prediction must match in numerical comparisons.

For Adult and Bike, `a674098` is the corrected binning control and
`b2ab6fd` changes the training loop. The earlier reports are retained
to show the effect of the cut correction on held-out predictions.
The [paired prediction study](../../BENCHMARKS.md#can-several-trees-share-a-prediction-step)
compares two Rust executables against each other on those holdouts.

Histogram boosting and MLP share the [validation splitter](../../src/holdout.rs).
[Lean](../../proofs/Holdout.lean) checks the quota arithmetic, including
how much rounding error each pass permits, and the row lists consumed by
training. The [split examples](../sample-weights.md#does-stratification-put-every-class-on-both-sides)
show why a class can disappear from one side. The [MLP checks](../mlp.md#which-labels-count-for-validation)
distinguish a sole fitted class from one observed label in a binary vocabulary.

For stacking, chains and feature selection, the [fold buffer proofs](../../proofs/FoldBuffers.lean)
compare whole sequences of training and validation inputs with fresh row
gathers. The [seven-reading example](../bounded-folds.md#can-the-next-fold-see-a-stale-target)
shows which targets must be reloaded. [Selector tests](../../tests/selectors.rs)
check row alignment when selecting columns before or after splitting.
For [external splitters](../model_selection.md#when-a-fold-leaves-rows-out),
the [snapshot proofs](../../proofs/SplitSnapshots.lean) track mutations
on every yield, including the final call that checks the length of a pair.
The [Python tests](../../tests/test_native_cv.py) exercise all 20 consumers
with work arrays reused for both training and validation.

For sparse `VarianceThreshold`, the [column proofs](../../proofs/SparseVariance.lean)
separate the ordered entry scan, the exact variance and the decision on a
measured statistic. The [one-step cutoff](../scaling.md#can-one-rounding-step-keep-a-sparse-feature)
compares the latter with the local reference. The [overflow tests](../../tests/variance_threshold.rs)
instead use known finite answers where a reference intermediate can overflow.
The [mask proofs](../../proofs/FeatureMask.lean) apply after selection, including
to univariate tests: the number of earlier survivors gives the same position
for the name, the dense value and the stored CSR entry.

For Python voting and stacking, the [member-order proofs](../../proofs/MemberOrder.lean)
follow each active name through indexed worker results, rejection and
publication. The [weight example](../bounded-folds.md#which-member-finished-first)
shows why fitting and prediction must use the same drop mask. The
[callback tests](../../tests/test_ensemble_members.py) check the actual
thread pool and the fitted attributes retained after a failed refit.

The [buffer proof](../../proofs/CallbackBuffers.lean) lets a callback
edit its private input and return a view of shared storage. Saving the
answer immediately preserves it through later writes. Agreement with
independent calls additionally requires the answer to be insensitive to
earlier scratch contents. The model assumes a stable read, not a race
between workers. [Target scaling](../scaling.md#what-if-the-target-is-a-view-of-a-feature)
shows how even a single regressor can encounter overlapping arrays.

The [class-column proof](../../proofs/ClassColumns.lean) checks the
explicit Python stack partition and follows each probability to its
global label. The [three-label example](../bounded-folds.md#which-class-owns-a-probability-column)
contrasts padding in stacking with the [training class requirement](../model_selection.md#which-rows-teach-the-probability-curve)
in calibration. The [normalization proofs](../../proofs/Normalization.lean)
start at the curve values. They explain [why one uniform fold counts](../model_selection.md#what-if-every-calibration-curve-returns-zero)
and distinguish it from an all-zero training row in label propagation.

For [voting](../bounded-folds.md#inspecting-member-predictions), Lean
connects both [class layouts](../../proofs/ClassColumns.lean) to a
[weighted lookup](../../proofs/Voting.lean) and compares the signed
hard-vote loop to an independent row-local scan. The [reference
log](runs/class-order-2026-12-16.txt) checks members in sorted order.
[Reordered Python voters](../../tests/test_class_columns.py) use an
explicit code-to-column check, since scikit-learn 1.10.0 assumes the
columns are already ordered.

For the Python search wrappers, [Lean](../../proofs/SearchRanks.lean)
links the rank table and the selected row under a stable sort of computed
scores. The [refit examples](../model_selection.md#which-python-search-result-gets-refitted)
include repeated values, undefined scores and a nonfinite case where
scikit-learn 1.10.0 disagrees with the NaN-last rule.

For native validation, the [path proofs](../../proofs/PathWinners.lean)
specify [which index wins a tie](../model_selection.md#which-penalty-wins-a-tie)
at fixed finite score ranks. The [fold proofs](../../proofs/FoldMeans.lean)
assume exact residual arithmetic and scaling. Test overflow separately
on [finite regression losses](../../tests/validation_plans.rs) and
[negative log scores](../../tests/logistic_cv.rs). The [Ridge proofs](../../proofs/DeletedScores.lean)
connect the optional deleted-error array to the streamed criteria and
the [shared or separate refit](../model_selection.md#can-a-shared-penalty-win-without-winning-a-column).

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
