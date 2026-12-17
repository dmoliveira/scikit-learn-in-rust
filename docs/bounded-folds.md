# Bounded cross-validation folds

`PathOptions::parallel_folds` (Lasso, ElasticNet and their multitask variants)
and `LogisticRegressionCV::parallel_folds` cap simultaneous fold workspaces
per fit. The default is 2. Use 1 to run folds serially; 0 is invalid.

The [private Rayon helper](../src/parallel.rs) runs consecutive batches of
at most `min(parallel_folds, cv)` folds in the current pool. It merges each
batch in fold order before starting the next. This keeps score placement,
winner averaging and tie breaking independent of completion order. If several
folds fail, the lowest failing index determines the error. Other jobs in its
batch finish, and later batches never start.

The cap includes temporary fold results waiting to merge. Shared inputs,
full-data solver state and final outputs such as `store_paths` still need
separate memory. Concurrent fits each have their own cap.

### What happens when two folds fail?

Take eight folds numbered from zero. Folds 4 and 5 both have invalid
inputs. Even if fold 5 fails sooner, the caller sees the error from **fold 4**.
Changing the width changes how much work finishes:

| Width | Batches evaluated | Folds merged |
|---:|---|---|
| 1 | `0`, `1`, `2`, `3`, `4` | `0–3` |
| 3 | `0–2`, `3–5` | `0–3` |
| 4 | `0–3`, `4–7` | `0–3` |

At width one, fold 5 never runs. In general, for a first failure at
index `i`, width `w` and `n` jobs, `min(n, (i // w + 1) * w)` jobs
finish. Only the first `i` results reach the merge. A fit returning an
error does not publish those partial results.

The [Lean model](../proofs/Bounded.lean) assumes fixed outcomes and one
completion per started job. It shows why reading indexed results in order
works even when updates depend on earlier values, as in logistic coefficient
averaging. The [column proof](../proofs/NativeColumns.lean) also tracks
where a coordinate path goes: the errors for each ratio are unpacked in
penalty order into the **original fold's column**.

## Python job limits

`n_jobs` counts different things depending on where you set it. For
[coordinate and logistic CV](../python/sklearn_rust/linear_model.py),
count fold workspaces per fit (`F` folds). For [voting](../python/sklearn_rust/_voting.py)
and [stacking](../python/sklearn_rust/ensemble.py),
count concurrent member fits (`M` estimators after removing `"drop"`).
Let `C` be `os.cpu_count()` or 1 if unavailable.

| `n_jobs` | LassoCV, ElasticNetCV, their MultiTask variants and LogisticRegressionCV | Voting and stacking classifiers and regressors |
|---|---|---|
| `None` | Up to `min(2, F)` folds | One member at a time |
| `1` | One fold at a time | One member at a time |
| Positive `k` | Up to `min(k, F)` folds | Up to `min(k, M)` members |
| `-1` | All `F` folds allowed | Up to `min(C, M)` members |
| Below `-1` | Rejected | Up to `min(M, max(1, C + 1 + n_jobs))` members |
| `0` | Rejected | Rejected |

With `cv=5`, the default fold batches are `[0, 1]`, `[2, 3]`, `[4]`.
One workspace follows a penalty path through its fold. The older
`LogisticRegressionCV(parallel_folds=2)` sets the same limit as
`n_jobs=2`. `parallel_folds` takes positive integers only; leave
`n_jobs=None` when using it.

Try nesting three five-fold fits inside one voter:

```pycon
>>> import numpy as np
>>> from sklearn_rust import LassoCV, VotingRegressor
>>> x = np.arange(20.)[:, None]
>>> y = 2 * x[:, 0] + 1
>>> members = [(str(i), LassoCV(cv=5, alphas=[a, a / 2]))
...            for i, a in enumerate([0.1, 1., 10.])]
>>> serial = VotingRegressor(members).fit(x, y)
>>> pair = VotingRegressor(members, n_jobs=2).fit(x, y)
>>> pair.transform([[20.]]).shape
(1, 3)
>>> np.testing.assert_array_equal(pair.predict([[20.]]), serial.predict([[20.]]))

```

The default voter runs one member at a time, allowing up to two fold
workspaces. The second voter permits two active members and thus up to
four fold workspaces. On an eight-CPU host, `n_jobs=-1` on the voter
would allow all three members, each still limited to two folds. Voting
keeps fitted members in declaration order; its `n_jobs` applies to fit,
not prediction.

For Python stacking, each worker trains one member and handles its folds
one at a time. On automatic stratified splits, workers share
[one fold ID per row](model_selection.md#can-one-byte-per-row-describe-256-folds).
Each receives its own ordered training and test indices for the current fold.
The final estimator learns from held-out predictions. With
`cv="prefit"` the supplied members instead predict directly on the provided
rows; use a separate training set for the members. `get_feature_names_out()`
lists prediction columns in member order, then input names if
`passthrough=True`. For binary probabilities, only the second column is
needed. See [examples checked against scikit-learn](../tests/test_stacking.py).

For a member learning from a [precomputed kernel](model_selection.md#which-rows-own-the-kernel-columns)
or distance matrix, both sides of a fold use only the training columns,
in training target order. A frozen member needs all its original reference
columns. The [two members](../tests/test_stacking.py) can read different
columns of the same matrix. Ordinary features and `passthrough=True` keep
all input columns.

These limits don't cap total threads or RAM. Both ensembles use Python worker
threads; a native fit can itself use Rayon. Set `RAYON_NUM_THREADS` before
starting the process to size its default Rayon pool. BLAS libraries can
also have their own pools. Each member needs space for inputs and fitted
state beyond its temporary fold buffers. Compare the [measured fit widths](#does-fitting-more-members-at-once-help)
before increasing both levels of concurrency.

### Which member finished first?

Suppose a voting regressor has three slots: `west`, `east`, `offline`.
The last one is `"drop"`. Its weights are `[3, 1, 100]`. If `east`
finishes first, does it get weight 3? **No.** Both the order and the
drop mask come from the slots validated before training.

| Slot | Worker finishes | Query prediction | Weight used |
|---|---|---:|---:|
| `west` | second | 1 | 3 |
| `east` | first | 0 | 1 |
| `offline` | never submitted | — | — |

The transform is `[1, 0]` and the prediction is `3/4`. A callback
that reverses the caller's list changes `named_estimators` but
`named_estimators_` still describes this fit. Future calls can change
the weights; supply them in the fitted slot order, including the drop.
Stacking also saves the response method of each member and the choice
to append the inputs. The final estimator trains on that same layout.

If two members raise exceptions, Python reports the first in **active
declaration order**. A `StopIteration` inside a member raises a
`RuntimeError` naming that member, with the original exception as its
cause. Otherwise it could end the result iterator prematurely. A failed
member or final estimator leaves the previous fitted schema in place.
Other workers may already have run; this does not undo callback effects.

[Lean](../proofs/MemberOrder.lean) compares indexed completions with
serial collection for fixed outcomes. The [Python tests](../tests/test_ensemble_members.py)
exercise the executor, callback changes and rejection during a refit.

### Can one member overwrite another's answer?

Suppose `west` writes **1** into a work array and returns it. Then `east`
writes **0** into the same array. Keeping two references until the end
would give `[0, 0]`. Python voters and stacks [save each response](../proofs/CallbackBuffers.lean)
before calling the next predictor. The weighted prediction above stays
**3/4**. A callback used concurrently by different workers still needs to
keep its result stable until the worker can read it.

The same issue arises on input. An in-place scaler in `west` must not
center the data for `east`. Each member gets private training and query
arrays. Stacks also isolate external splitters and keep the original
columns for `passthrough=True`. Budget for a copy of the training data
per active worker, including targets and any sample weights.

To change a frozen voter, set `west__estimator` on the ensemble and fit
again. Each fitted clone has its [own wrapper](../proofs/FrozenSlots.lean)
around the same trained model. Replacing the template's model takes
effect on a successful refit. This applies to the final estimator of a
stack too. With `cv="prefit"`, the stack uses the supplied base estimators
directly, so changes to those objects are immediately visible.

## How many copies does a fold need?

Suppose the training rows are `[4, 0, 2]`. The solver wants a feature
column in that order. One approach copies three whole rows into a new
matrix, then transposes it. Instead, read the original rows and write
each value directly into its final column. In CSR, the new row numbers
are **0, 1, 2** in the requested order. A stored value from row 4 goes
to position 0, even when the next few positions are implicit zeros.

The [coordinate solver](../src/linear_model/coordinate/design.rs) copies
contiguous tiles when possible. The [sparse transpose](../src/csr.rs)
counts entries only in selected rows. Both gather targets and weights in
the same order and score directly on the held-out rows. See the
[reversed-window test](../tests/multitask.rs) and
[example with a reporting gap](model_selection.md#when-a-fold-leaves-rows-out).

### Fixed penalties, two simultaneous folds

Here are weighted `LassoCV` fits on 200,003 rows and 16 features. The
**integer** and **explicit** cases use identical folds: three validation
sets of 40,001 rows and two of 40,000. **Shuffled** changes membership
and access order, so compare builds within a row. The CSR dataset zeros
features with absolute value below 0.8, retaining about one in five.

| Input / plan | Fit ms · copy → direct, delayed refit | Faster pairs | Peak RSS MiB | Extra RSS MiB |
|---|---:|---:|---:|---:|
| Dense / integer | 57.65 → 44.50 | 6/6 | 160.30 → 102.34 | 130.75 → 72.82 |
| Dense / explicit | 58.98 → 46.19 | 6/6 | 167.02 → 107.83 | 128.11 → 68.97 |
| Dense / shuffled | 75.61 → 61.80 | 6/6 | 168.25 → 107.83 | 129.34 → 68.97 |
| CSR / integer | 53.14 → 40.00 | 6/6 | 121.76 → 80.87 | 67.74 → 26.38 |
| CSR / explicit | 55.55 → 42.00 | 6/6 | 126.65 → 85.59 | 66.60 → 24.66 |
| CSR / shuffled | 89.56 → 80.42 | 5/6 | 124.84 → 84.92 | 65.04 → 24.66 |

[Dense](profiles/cv-combined-dense.json) and [CSR](profiles/cv-combined-sparse.json)
trials compare `3395d82` with `1e4ce0a`. Peak and extra RSS fell in all
36 pairs. The clock excludes index construction. Explicit plans already
hold `5 × 200,003 × 8 = 8,000,120` bytes of indices at entry, excluding
container overhead. Integer CV builds training indices for active folds
only. That is why extra RSS alone can make explicit folds look smaller.

**Which change helped?** Direct packing alone (`0f6c9f8`) reduced time
and peak RSS in 36/36 pairs ([dense](profiles/cv-packed-dense.json),
[CSR](profiles/cv-packed-sparse.json)). Waiting until all folds finish to
pack the final refit then reduced peak RSS in another 36/36 pairs, but
improved time in only 20/36. Shuffled dense fits got slower in 5/6 pairs,
with medians of 62.72 and 64.67 ms ([dense](profiles/cv-refit-dense.json),
[CSR](profiles/cv-refit-sparse.json)). Automatic grids still use the
full-data solver up front to find the first penalty.

**Check the answers.** All 216 workers reproduced their plan's 15 validation
errors, chosen penalty (0.005), refit coefficients, intercept and 50,000
independent predictions bit for bit. Shuffling changed the errors but
selected the same penalty. Holdout MSE was 0.083253 dense and 0.083400
for the sparse experiment. Seeds: 156 training, 157 holdout, 158 shuffle.

Medians across six alternating rounds, five timed calls per worker after
a separate RSS pass. Sampling every 0.5 ms can miss brief allocations.
Apple M5 Pro, macOS 26.4.1 arm64, Rust 1.100.1 release, four Rayon threads,
16 December 2026. [Reproduce and check the reports](../BENCHMARKS.md#what-does-a-validation-plan-cost-during-fit).

## Native buffer check

```sh
CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0 cargo test --locked -j 2 --offline --lib parallel::tests::
```

Seven jobs on three Rayon workers each return a 64 KiB buffer. The test
counts live payload bytes from allocation through ordered merge, including
the last partial batch. It checks peaks of 64 KiB at width 1 and 128 KiB
at width 2, and zero bytes after merging. This measures buffer payloads,
not process RSS.

The [same suite](../src/parallel.rs) forces a later failure to arrive
first and checks all success/failure masks through eight jobs on one and
three workers. Across eight widths, including `usize::MAX`, the 8,176
plans checked 38,404 job calls and 8,032 merges against a sequential scan.

## Does fitting more members at once help?

Try [Soham Gangopadhyay’s voting experiment](https://github.com/dmoliveira/scikit-learn-in-rust/pull/123).
It holds the Rayon pool at **four threads** and changes how many member
fits can be active at once. An individual forest can already use the pool,
even at width one.

```sh
cargo run --release --locked -p sklearn-bench --example voting_regressor
```

The [example](../benchmarks/examples/voting_regressor.rs) starts a fresh
process for each width. Two Ridge regressors, three random forests and
three gradient boosting regressors train on the same 4,096 × 32 matrix
(seed 42). The worker checks every one of 1,024 weighted predictions
against the serial API, then the driver compares checksums across widths.

| Width | Fit ms | Fit RSS MiB · start / peak / extra | Predict ms | Predict RSS MiB · start / peak / extra |
|---:|---:|---:|---:|---:|
| 1 | 1,261.14 | 3.41 / 6.02 / 2.61 | 1.56 | 6.34 / 6.36 / 0.02 |
| 2 | 722.38 | 3.39 / 6.33 / 2.94 | 1.25 | 7.00 / 7.02 / 0.02 |
| 4 | 607.28 | 3.39 / 6.70 / 3.31 | 1.59 | 7.36 / 7.38 / 0.02 |

On an Apple M5 Pro (macOS 26.4.1, Rust 1.100.1, [c84edb2](https://github.com/dmoliveira/scikit-learn-in-rust/commit/c84edb2),
15 December 2026), all three workers matched the serial predictions bit
for bit. Going from one to two saved about 539 ms; going from two to four
saved another 115 ms. Four used 0.70 MiB more extra fit memory than one.
Prediction uses the same ordered average at every width.

Each phase has a [separate RSS pass](../benchmarks/src/lib.rs) followed
by five timed calls. The table reports medians. Sampling about every
0.5 ms can miss peaks, especially in prediction. Fit the serial reference
**last**: otherwise the allocator can reuse its memory and make extra RSS
look small. Compare the [contributor’s repeat](https://github.com/dmoliveira/scikit-learn-in-rust/pull/123#issuecomment-7725697633)
to see how these measurements vary by host.

Use `VotingRegressor::fit_bounded` with `SyncTrainer<f64>` and a
`NonZeroUsize` width for independent training closures. The serial
`VotingRegressor::fit` accepts `Trainer<f64>` closures that keep local
state in `Rc` or `RefCell`. Both return the same fitted type.

## How many totals does a vote need?

Two models pick bins **7** and **41**. Each vote counts against its choice:
the weights are −1 and −2. Which bin wins? First ask which classes were in
training. If the classes are `[7, 12, 41]`, the models predicted codes
`[0, 2]`. The tally includes code 1, so **12 wins with zero**.

| Member choices | Eligible scores in sorted class order | Winner |
|---|---|---:|
| 7, 12 | −1, −2 | 7 |
| 7, 41 | −1, 0, −2 | 12 |
| 7, 41 with the second weight set to zero | −1, 0, 0 | 12 |
| 7 alone after dropping the second member | −1 | 7 |

The last eligible code is the highest one predicted **on this row**.
An unvoted class below it scores zero. Smaller codes win ties.
[Play the notebook](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/signed-votes.html)
to see the second weight cross zero, or
[move both weights in 3D](https://dmoliveira.github.io/scikit-learn-in-rust/#models/signed-votes).
The slider gives bin 12 a vote of its own.

### Inspecting member predictions

`VotingClassifier` in Rust trains members on the original labels. Its
`transform_hard` returns sorted class **indices** and `transform_soft`
returns one block of probabilities per member. `predict` returns the
original label. `VotingRegressor::fit` produces a model whose `transform`
returns one column per regressor.

The Python classifiers train on integer codes. Use `le_.inverse_transform`
to read an individual member’s predictions in the original labels.
`transform` and `fit_transform` return unweighted outputs in declaration
order. A `"drop"` entry has a weight slot but no output column. With `m`
active members, `n` samples and `k` classes:

| Mode | Shape | Values |
|---|---|---|
| Hard classification | `n × m` | Class indices |
| Soft classification | `n × (m × k)` | All `k` probabilities from member one, then member two, … |
| Soft, `flatten_transform=False` | `m × n × k` | The same numbers with a member axis |
| Regression | `n × m` | Individual predictions |

Suppose the training labels are `ant, bear, cat`. A soft voter reports
`classes_ = [2, 0, 1]` and probabilities `[0.7, 0.2, 0.1]`. Its strongest
vote is for **cat**. The [Python wrapper](../python/sklearn_rust/_voting.py)
puts `[0.2, 0.1, 0.7]` in **both** layouts before applying any weights.
The value for code `c` from active member `j` is in flat column `j*k + c`.
A one-label binary link contributes just `[1]`. Unlike a held-out
[stack member](#which-class-owns-a-probability-column), each soft voter
must report the entire encoded vocabulary. Scikit-learn 1.10.0 averages
positions directly, which gives different results for reordered voters.

Hard voters and regressors supply one value per query. The wrapper checks
each member's shape before combining the outputs. Hard class codes are
checked and converted to a common integer type first, so mixing signed
and unsigned predictions cannot turn them into floating-point values.

`get_feature_names_out` describes the two-dimensional outputs. Python
`n_jobs` bounds simultaneous member fits, with one by default. Sparse and
missing inputs depend on the active estimators. `sample_weight` goes to
each member at fit time; `weights` combines their answers at prediction.
Soft voting and regression divide by the sum of the active weights. If
it is zero, Python can still transform but cannot average. Native Rust
regression checks this at fit. Negative weights can put the soft result
outside `[0, 1]`; use nonnegative weights for probability estimates.

### Wide class spaces

With 262,144 queries and 128 classes, an eight-byte total for every
query and class costs **256 MiB**. Five member indices per query take
**10 MiB**. When there are more classes than members, the
[Rust classifier](../src/ensemble/voting_classifier.rs) keeps those
indices and reuses one row of totals. A positive winner must be among
the visited bins. Otherwise check for a first zero in the eligible range.
Clearing only visited bins prepares the next row. For a small class space
and nonnegative weights the dense table can be smaller, so it stays in use.
[Lean](../proofs/Voting.lean) shows why both paths choose the same label
for nonnegative totals. The signed path agrees with a fresh count over
the eligible bins on every query, assuming the same order of additions
and comparable totals. [Tests](../src/ensemble/voting_classifier.rs)
cover every four-voter row over six codes with weights from −2 to 2.

| Classes | Median predict ms, before → after | Median peak RSS MiB | Extra RSS MiB |
|---:|---:|---:|---:|
| 2 | 1.7904 → 1.7905 | 19.844 → 19.859 | 6.031 → 6.031 |
| 128 | 97.553 → 7.565 | 271.844 → 25.844 | 258.031 → 12.031 |

The [24 workers](profiles/hard-votes.json) used 32,768 training rows and
262,144 independent queries, seeds 173 and 174, five precomputed member
columns and weights `[2, 1, 2, 1, 1]`. Each worker checked every winner
against an ordered map in original label space. Digests matched across
both builds for each class count. With 128 classes, time and peak RSS
fell in all six pairs. The binary control was effectively flat.

These are medians of six worker medians, each from five timed predictions
after a separate memory pass. Peak RSS is sampled and can miss brief
allocations. Run on Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, one thread,
16 December 2026. [Reproduce the experiment](../BENCHMARKS.md#bounded-ensemble-fitting).
The [independent scikit-learn checks](../benchmarks/tests/ensemble_meta_reference.rs)
use a fitted tree and prior for signed cases, and Ridge and a training mean
for regression. They check the member outputs as well as the final answer.

## Sharing a fold across models

Suppose you want to estimate a missing sensor reading. One model has
already seen the answer; the other trained on the remaining sensors.
Which prediction should teach a third model? Try the
[leave-one-out notebook](../notebooks/ridge-cv.ipynb), then run **Stack
predictions** in the [playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).

`StackingRegressor` trains the final estimator on one **held-out**
prediction per row per member. With seven readings and three folds,
scikit-learn's integer `cv` gives the extra row to the first block.
Try **Trace a fold** in the playbook. A model that always predicts its
training mean makes it easy to check which readings it saw:

| Held-out readings | Training readings | Prediction for each held-out row |
|---|---|---:|
| 1, 2, 3 | 4, 5, 6, 7 | 5.5 |
| 4, 5 | 1, 2, 3, 6, 7 | 3.8 |
| 6, 7 | 1, 2, 3, 4, 5 | 3.0 |

To go from the second fold to the third, swap `4, 5` with `6, 7`.
The first three readings stay put. The [split code](../src/folds/rows.rs)
rebuilds the arrays only when the block size changes, at most once
per pass. After training, `transform` uses models refitted on **all**
rows. The mean is now 4 for every row.

* `fit` works member by member, including the refit, for `Trainer` closures
  that may share local state.
* `fit_bounded` visits one fold at a time. Independent `SyncTrainer`
  closures share its matrices, even at width one. Refits come last.
  Within each batch the lowest failing member determines the error.
* Choose a separate `NonZeroUsize` width for `transform_bounded` or
  `predict_bounded`. They keep member order and cap the number of completed
  blocks waiting to merge. The final estimator runs once per `predict`.

`StackingClassifier` uses unshuffled `StratifiedKFold`. Classes receive
their shares in order of first appearance. Both halves of each split
preserve input order. The native classifier records hard votes in one-hot
columns in **sorted label order**. This column order is independent of
the order used to allocate folds. The [allocation proof](../proofs/Stratified.lean)
follows the labels through the per-class assignments and back to the
original row positions. It supplies the unique holdout needed to place
each vote, including when a small class wraps back to fold zero.

For keys `[7, 11, 40]`, if the second member predicts `11`, its three
columns are `[0, 1, 0]` and the one goes at zero-based column **4**.
The [address proof](../proofs/NativeColumns.lean) follows that column
from training to prediction even if you change the query width. The
final classifier must return an original key such as `11`; returning its
position `1` is an error here. Native regressors must return one finite
value per query. Invalid base outputs stop before the final estimator
receives the features.

The [reference](../benchmarks/tests/stacking_reference.rs) passes `cv=3`
to scikit-learn and lets it choose both splitters. It selects hard votes
and puts `OneHotEncoder` before the final classifier. Before
[Will Evonosky’s correction](https://github.com/dmoliveira/scikit-learn-in-rust/pull/149),
22 of 22 regression values and 34 of 66 one-hot entries differed. The
[new check](reliability/runs/stacking-kfold-2026-12-15.txt) also compares
refits and predictions on unseen inputs. The [split proofs](../proofs/Baselines.lean)
cover intervals and block exchange. The [scatter proof](../proofs/CrossFit.lean)
follows the predictions into the final training matrix. For either loop
order, every cell is written once, from the matching row of a held-out
block with the expected shape. With fixed splits, features, class encoding
and independent pure trainers, changing a target cannot change that row's
held-out features. Recomputing stratification can change the split.

The [Rust tests](../tests/stacking.rs) encode the training rows and query
index in six hard votes. Decoding them checks every training cell for
both schedules across 1,080 six-row, three-class plans. A regression
test changes each answer in turn: the held-out block stays fixed while
the full-data refit changes.

### Which class owns a probability column?

Suppose the labels are **10, 20, 30**. A Python stacking member sees only
10 and 30 in one training fold and reports `[0.8, 0.2]` in code order `[2, 0]`.
The final estimator must see **`[0.2, 0, 0.8]`** for this row. On a new
query the refitted member has all three columns. During both fitting and
prediction, the [Python stack](../python/sklearn_rust/ensemble.py) places
probabilities in `classes_` order. That includes `predict_proba` from a
final estimator that reports its own classes in a different order.
Newly trained members and the final estimator learn integer codes.
With `cv="prefit"`, members instead report the original labels. In a binary
stack, alignment happens **before** [dropping the first probability](model_selection.md#can-a-redundant-probability-change-a-prediction).
A single margin changes sign if its positive class was reversed.

Only a shorter list matching the actual training labels gets zero padding.
A one-label MLP or histogram fit still reports two binary probabilities.
The stack assigns all their mass to the sole fitted label. With just 30
observed, the result is `[0, 0, 1]`. [Calibration](model_selection.md#which-rows-teach-the-probability-curve)
instead requires all classes in training.

An insertion point alone cannot identify a class: 19 would go into 20's
column. The [position check](../python/sklearn_rust/_base.py) compares the
label there and rejects repeated destinations. With mixed signed and
unsigned integers, it compares the original values to avoid merging
adjacent labels above 2⁵³. Wrong response shapes are rejected before
NumPy can copy one row or column across several destinations.

Explicit splits must also hold out each row **once**, without training
on it in the same fold. The stack marks validation rows with the current
fold number and checks the training rows against that mark. If every row
has a mark at the end and there were exactly as many writes as rows, no
row could have appeared twice. [Lean](../proofs/ClassColumns.lean) connects
this check to the location and label of each held-out probability.
[Python tests](../tests/test_class_columns.py) cover permutations, missing
classes, overlapping splits and failed refits.

For `stack_method="predict"` a prefit member can supply a hard label
instead of a probability. Numeric labels such as 3 and 7 keep their scale
when the whole vocabulary is exactly representable in `float64`. For
strings or adjacent IDs such as `2**62` and `2**62 + 1`, the feature is
the fitted class position. The choice uses the entire vocabulary even
when a query contains a single class. A newly trained final estimator must
return one integer index per row: `-1` is an error, not the last class. See the
[decoding tests](../tests/test_label_identity.py) and
[checked inverse](../proofs/LabelIdentity.lean).

### Is 1 a label or an index?

Suppose your targets are **1 and 2**. A frozen classifier always predicts
`1`. To interpret that answer, Python voting and cross-validated stacking
read the classifier's whole `classes_` at fit time:

| Frozen `classes_` | Meaning of `1` | Hard feature | Decoded label |
|---|---|---:|---:|
| `[2, 1]` | Original label | 0 | 1 |
| `[1, 0]` | Index from an earlier ensemble | 1 | 2 |
| `[1]` | Incomplete vocabulary | Fit fails | — |

Each frozen classifier must report every original label once or every
index once. If both checks pass, [the two interpretations agree](../proofs/MemberLabels.lean).
The [same rule](../python/sklearn_rust/_members.py) locates probability
columns and orients margins, including for a frozen final estimator.
In a pipeline, look at the **last** step: freezing only a scaler still
lets a new classifier learn indices. The **first** active step determines
[which input columns to supply](model_selection.md#which-rows-own-the-kernel-columns).

Use a separate training set for a frozen predictor. Holding out a row
during stacking cannot remove it from a model you fitted earlier.

### Can the next fold see a stale target?

In the seven-reading example, the first split copies four training
targets. The second needs five, so it rebuilds. The third can reuse
the first three entries and load just `4, 5` from the original targets.
That's **11 copies instead of 14**. The split keeps test row IDs, so
it can restore targets even though it never buffered the test answers.

The [buffer proof](../proofs/FoldBuffers.lean) follows the whole visit,
including the first callback error. Each step agrees with gathering the
training and test rows afresh. For `n` rows, `k` folds and `q = floor(n/k)`,
one complete contiguous pass copies `2(n − q)` training targets if the
blocks are equal and `3n − 4q − 2` otherwise. Both are below `3n` and
never exceed the fresh count `(k − 1)n`. These counts exclude feature
traffic, work inside the trainer and the final refit.

The [Rust test](../src/folds/rows/tests.rs) counts actual clones on all
496 choices of `2 ≤ k ≤ n ≤ 32` with four matrix layouts and reversed,
strided targets. It measured 104,468 copies against 534,688 for fresh
gathers on the same inputs. The stratified path fills new arrays in input
order; its check covers 5,856 plans. Both checks compare feature bits,
including signed zero and distinct NaN payloads.

### Does the extra work pay off on music data?

```sh
cargo xtask reference stacking_reference
cargo xtask dataset fetch year
cargo xtask profile-stacking --rounds 4 --output target/stacking.json
```

Use a new output path for each run. The [driver](../benchmarks/src/real/profile_stacking.rs)
checks the YearPredictionMSD archive and prepares the artist-disjoint split
once: 463,715 training rows × 90 features and 51,630 held-out songs. Four
Ridge models (α = 1, 10⁵, 10⁷, 10⁹) teach a final Ridge (α = 1) using
five folds. Only the coordinator reads the test years.

**Would you keep all four models?** The training-mean baseline missed
by 10.852464 years RMSE. The best individual model scored 9.510161
and the stack 9.509864. The difference is under 0.0003 years on this
split. The smallest penalty alone is a reasonable starting point.

### How much does reusing the split save?

Both builds use the same five contiguous blocks. The first (`068d3b5`)
collects all training and validation indices, then copies each split.
The second (`fda31e2`) rotates one split. All 32 fresh workers matched
every one of the 51,630 predictions and 206,520 refitted features bit for
bit. See the [paired report](profiles/stacking-kfold.json) and
[worker snapshot commands](../BENCHMARKS.md#bounded-ensemble-fitting).

| API / width | Fit ms · copy → rotate | Median paired speedup | Faster fits | Peak fit RSS MiB · copy → rotate | Extra fit MiB · copy → rotate |
|---|---:|---:|---:|---:|---:|
| Serial | 1,310.56 → 1,191.54 | 1.140× | 4/4 | 747.56 → 710.74 | 383.34 → 346.55 |
| Bounded 1 | 1,314.60 → 1,131.03 | 0.987× | 2/4 | 748.14 → 711.79 | 383.92 → 347.62 |
| Bounded 2 | 1,153.76 → 1,069.12 | 1.057× | 3/4 | 752.34 → 716.97 | 388.12 → 352.80 |
| Bounded 4 | 1,235.74 → 1,259.69 | 1.053× | 3/4 | 761.43 → 724.16 | 397.21 → 359.98 |

Peak fit RSS fell in all 16 pairs. Timing was less consistent. At width
four, rotating won three pairs, yet its overall median was slower. The
last round included several fits over 1.5 seconds. To keep each comparison
local in time, the speedup column divides the two worker times **within**
each pair before taking the median.

| API / width | Transform ms · copy → rotate | Predict ms · copy → rotate |
|---|---:|---:|
| Serial | 4.986 → 4.929 | 5.148 → 5.170 |
| Bounded 1 | 5.726 → 5.128 | 5.781 → 5.311 |
| Bounded 2 | 3.047 → 3.311 | 3.175 → 3.401 |
| Bounded 4 | 2.359 → 2.528 | 2.402 → 2.705 |

The rotating build had its lowest median fit time at width two and
lowest median prediction time at width four. Compared with the copying
build, width-four prediction was slower in all four pairs. Inference
uses only the full-data refits; no split is constructed during prediction.

Each of four rounds reversed the previous width and build order. Times
summarize four worker medians (five timed calls per phase); RSS comes
from separate passes, with extra measured from phase entry. Prediction
ran before transform. Allocator reuse and sampling can hide short-lived
allocations. Timings exclude parsing and scoring. Apple M5 Pro, macOS
26.4.1, Rust 1.100.1 release, four Rayon threads, 15 December 2026 UTC.

**Earlier experiment.** The [original serial run](profiles/stacking-original.json)
(`0a11cd9`) and [first bounded runs](profiles/stacking-full.json) (`3c15e06`)
used interleaved folds. Replacing those folds changed the final predictions
(previous RMSE 9.510070) while preserving the refitted features exactly.
