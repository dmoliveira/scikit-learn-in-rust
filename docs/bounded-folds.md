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
one at a time. The final estimator learns from held-out predictions. With
`cv="prefit"` the supplied members instead predict directly on the provided
rows; use a separate training set for the members. `get_feature_names_out()`
lists prediction columns in member order, then input names if
`passthrough=True`. For binary probabilities, only the second column is
needed. See [examples checked against scikit-learn](../tests/test_stacking.py).

For a member that uses a [precomputed kernel](model_selection.md#which-row-won-the-search)
or distance matrix, both parts of a fold use only the training columns,
in training target order. Other members and `passthrough=True` keep all
input columns. At prediction time, supply one column per original training row.

These limits don't cap total threads or RAM. Both ensembles use Python worker
threads; a native fit can itself use Rayon. Set `RAYON_NUM_THREADS` before
starting the process to size its default Rayon pool. BLAS libraries can
also have their own pools. Each member needs space for inputs and fitted
state beyond its temporary fold buffers. Compare the [measured fit widths](#does-fitting-more-members-at-once-help)
before increasing both levels of concurrency.

## Which features does a random sweep visit?

Lasso and ElasticNet visit columns in order by default. With
`CoordinateOrder::Random(0)` in Rust or `selection="random", random_state=0`
in Python, the first four draws for a four-column design are `1, 2, 2, 3`.
Column 2 gets two updates and column 0 waits for a later sweep. The solver
checks the dual gap over **all** columns before declaring convergence.

For the identity matrix, no intercept and `alpha=1/16`, each visited
coefficient shrinks from its target by `4 × alpha = 0.25`. The first
coefficient remains zero after one sweep. See the
[one-sweep calculation and fold errors](../tests/coordinate_order.rs).

Use `fit_with_order` in Rust, or `fit_multiple_with_order` for independent
responses. A joint fit updates a whole feature block at once. Independent
fits restart the seed for each response. In cross-validation, each fold
and L1 ratio gets the same initial seed. The seed advances once per penalty
on the descending path. The final fit restarts from the original seed, so
changing the fold limit leaves the results unchanged.

In Python, `random_state` can also be a NumPy `RandomState` or `None` for
the global stream. Random selection takes one seed per fit from that stream.
Cyclic selection consumes no draws. Rust samples from all columns, including
zeros. Solvers that screen out features can take different steps and stop
at different iterations, even with the same integer seed.

## What does a warm start keep?

Take two features with rows `[1, 1]`, `[1, 0]`, `[0, 1]`, `[0, 0]` and
responses `4, 2, 1, 0`. Fit Lasso with `alpha=0.125` and no intercept.
Each column has squared norm two. For the first slope, subtract `0.5`
from the partial correlation and divide by two. Starting from zero
gives `(6 − 0.5) / 2 = 2.75`. The second slope becomes `0.875`.
Start another sweep from that pair and the first slope becomes
`(6 − 0.875 − 0.5) / 2 = 2.3125`.

In Rust, pass `Some(&first.coef)` as the last argument to `fit_from`,
or to `fit_multiple_from` for independent responses. A matrix has one
row per response. Python `warm_start=True` reads `coef_` on the next
fit. Cloning the estimator keeps the setting and drops the fitted slopes.
The [two-sweep tests](../tests/coordinate_warm.rs) also change the
weights and the intercept setting between fits.

Each fit prepares the new rows, recomputes the intercept and starts a
fresh iteration budget. Feature and target counts must match. Slopes
on zero-norm columns start at zero. With `positive=True`, negative
initial values also start at zero, even if random selection skips the
column. An integer seed repeats the draws, so two short random fits
can visit different columns from a single longer fit.

A nonzero start keeps a copy of the centered, scaled response until the
first dual-gap check. This lets the solver recompute the residual if a
large initial prediction obscured a small target. Independent fits keep
one response at a time. Cross-validation still starts each fold from
zero and reuses coefficients only along its own descending penalty path.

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
CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0 cargo test --locked -j 2 --offline --lib parallel::tests::bounded_buffers_merge_in_order
```

Seven jobs on three Rayon workers each return a 64 KiB buffer. The test
counts live payload bytes from allocation through ordered merge, including
the last partial batch. It checks peaks of 64 KiB at width 1 and 128 KiB
at width 2, and zero bytes after merging. This measures buffer payloads,
not process RSS.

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
[Lean checks the winner rule](../proofs/Baselines.lean) in integer weight units.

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
the order used to allocate folds.

The [reference](../benchmarks/tests/stacking_reference.rs) passes `cv=3`
to scikit-learn and lets it choose both splitters. It selects hard votes
and puts `OneHotEncoder` before the final classifier. Before
[Will Evonosky’s correction](https://github.com/dmoliveira/scikit-learn-in-rust/pull/149),
22 of 22 regression values and 34 of 66 one-hot entries differed. The
[new check](reliability/runs/stacking-kfold-2026-12-15.txt) also compares
refits and predictions on unseen inputs. [Lean](../proofs/Baselines.lean)
checks interval coverage, exclusion, placement and block exchange;
[Rust tests](../tests/stacking.rs) exercise the trainers with strided
inputs and uneven folds.

### Keeping repeated readings together

Suppose you measure four objects twice in the same order. A model that
copies the label of an identical reading scores **zero error** in two
consecutive folds. Every query has a twin in training. Hold out whole
objects and the same model falls back to zero. For labels −1, 1, 1, −1,
the held-out column now has RMSE 1. After refitting, `transform` on the
training rows reproduces the labels again. These are checks on the
**features** supplied to the final model. The stack's test error is a
separate measurement.

```rust
let folds = group_k_fold(&groups, 2, 71)?;
let model = stack.fit_with_splits(&x, &y, &folds, Some(&groups))?;
```

Both Rust stacking estimators accept `&[Split]` from
`model_selection::group_k_fold` or a custom partition. These methods
override the integer fold count. Every split needs two nonempty,
complementary sets of distinct, in-range indices. Each row must appear
in exactly one test set. `Some(&groups)` also requires one key per row
and puts every reading of an object in the same test fold. `None`
skips the key check. Validation finishes before the first trainer runs.
The base models see each split in the supplied order. The final model
gets the columns in original row order. Classifiers keep global sorted
one-hot columns even when a fold lacks a class. A base model that needs
more classes can still reject that fold.

`fit_bounded_with_splits` takes the splits and optional keys in place of
the first `fit_bounded` argument. It shares one pair of dense training
and test matrices across members. The serial path gathers the current
fold again for each member to preserve the order of stateful trainers.
Both paths borrow the index plan and release one fold before the next.

**Build the inner folds again for each outer fit.** Select only the
outer training rows of `x`, `y` and `groups`, in the same order. Generate
inner indices relative to these shorter arrays. Fit any preprocessing
inside each trainer. Predict the outer test set with the refitted stack.
In the [six-object check](../tests/stacking.rs), each object has two
readings. A mean trained on five other objects shifts by `(10 + 10) / 5 = 4`
when both outer test labels increase by 10. Slicing those precomputed
features down to the four training objects still leaks the change.
Recomputing inside the four-object training set gives means 2, 5/3, 4/3
and 1 before and after the change, and 1.5 on the outer queries.

### What does grouping by day cost?

The [Bike Sharing calendar](../benchmarks/src/real/bike.rs) has 8,645
training hours in 2011 and 8,734 query hours in 2012. We held each of
the 365 training days together in five folds (seed 71). The 68 calendar
columns exclude dates, weather and rental counts. This checks group
isolation; inner training days can fall after an inner test day.
The outer year stays in the future.

Four Ridge members (penalties 1, 10, 100, 1,000) make 20 fold fits and
four refits. A final Ridge with penalty 1 brings the total to **25 fits**.
Across [24 fresh processes](research/stacking-splits.jsonl) the maximum
absolute difference between serial and bounded runs was zero for all
34,580 held-out features and 8,734 forecasts. Against scikit-learn 1.10.0
on the same folds the largest differences were 6.31 × 10⁻¹¹ and
2.90 × 10⁻⁹ respectively (absolute tolerance 10⁻⁷). Forecast MAE was
108.146 rentals per hour. The experiment compares scheduling for a
fixed model; it does not select penalties on 2012.

| Rayon workers · path | Fit ms | Predict ms | Process CPU ms | Peak MiB |
|---|---:|---:|---:|---:|
| 1 · serial | 98.406 [85.349, 116.280] | 1.329 [1.203, 1.487] | 392.255 | 30.742 |
| 1 · bounded | 86.318 [80.265, 89.705] | 1.416 [1.207, 1.580] | 358.341 | 29.945 |
| 2 · serial | 92.222 [74.546, 95.563] | 1.401 [1.225, 1.527] | 405.003 | 31.047 |
| 2 · bounded | 49.317 [45.794, 55.691] | 0.995 [0.846, 1.327] | 376.761 | 31.711 |

On this busy Apple M5 Pro (rustc 1.100.1, release), the width-two
path fit faster in all six pairs at both worker counts. With one worker
its median prediction time increased. With two it used more peak memory
in every pair. The table shows median [range] of six within-process
elapsed medians, reversing order on alternate rounds. Each process
warms up once and times three fits and full query batches. Fit includes
split validation and recording the held-out matrix. Process CPU and peak
RSS are medians across whole Rust processes including setup, warm-up
and output. The [worker](../examples/stacking_splits.rs) receives no
2012 labels. The [driver](../benchmarks/stacking_splits.py) checks the
[UCI archive](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
against the pinned digest. On macOS or Linux with the
[benchmark dependencies](../benchmarks/requirements.txt), use a fresh output:

```sh
cargo test --locked --test stacking
cargo build --locked --release --example stacking_splits
python3 -B benchmarks/stacking_splits.py target/release/examples/stacking_splits \
    "$BIKE_ZIP" "$OUT/stacking-splits.jsonl"
```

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
