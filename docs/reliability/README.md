# Reliability evidence inputs

`curated.json` is an explicit allowlist keyed by the same `module` and `name`
as `../estimators.json`. Each estimator may contain:

| Field | Meaning |
|---|---|
| `source` | Optional repository-relative source paths. By default the same Rust declaration scan as `catalog` links core definitions. |
| `tests` | Repository-relative test file paths. A test-file link is not a test result. |
| `theorems` | Objects with a Lean `path`, exact declaration `name` and plain-language `scope`. The validator checks the declaration text. Run `cargo xtask proofs` to build the proofs and validate the dashboard together. |
| `benchmarks` | Objects with the exact `case` identifier from a report. Optional `report` selects an archived `docs/reliability/runs/<name>.json`; when omitted it uses `../benchmarks/report.json`. Include `revision` for a matched before/after comparison. The report's estimator name must match the inventory entry. |
| `checks` | Dated outcomes. Each requires a Rust `test` function, `status` (`passed` or `failed`), ISO date, tool/library `version`, positive `samples` (training rows), `options`, exact `cargo xtask reference SUITE` command and raw test output `report`. The test must exist in a listed suite and its result line must match the log. |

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
is current. The status counts are deliberately exclusive: an uncurated path
is `unknown`; a curated path without an explicit result is `untested`.
Take the most recent dated result for each suite and test name. Any failure
in that set means `failed`; otherwise a nonempty set means `passed`.
“Imported” counts curated paths, not positive results.

The [Lean verification map](../../proofs/README.md) lists the next priority
for each inventory path and explains the assumptions behind the proofs.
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

For Python voting and stacking, the [member-order proofs](../../proofs/MemberOrder.lean)
follow each active name through indexed worker results, rejection and
publication. The [weight example](../bounded-folds.md#which-member-finished-first)
shows why fitting and prediction must use the same drop mask. The
[callback tests](../../tests/test_ensemble_members.py) check the actual
thread pool and the fitted attributes retained after a failed refit.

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
