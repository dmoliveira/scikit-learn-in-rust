# Release notes

Each version covers the Rust library, `cargo ml` and the optional Python
bindings. **Unreleased** collects changes on `main` since the last tag.
[Published versions](https://github.com/dmoliveira/scikit-learn-in-rust/releases)
· [How to add a note](CONTRIBUTING.md#release-notes)

## Unreleased

**Rust migration:** if you initialize every field of `TreeOptions`, add
`min_weight_fraction_leaf: 0.0`, `ccp_alpha: 0.0` and `max_leaf_nodes: None`.
Builders and `..Default::default()` keep the existing behavior.

### Added

- Fit binary logistic corrections with `LogisticRegression::fit_with_offsets`.
  Predictions require fresh baseline log odds for each query row
  ([#1116](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1116)).

- Bound paired group score changes with `metrics::group_mean_bounds` and
  inspect the group weights that attain each endpoint
  ([#1117](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1117)).

- Match rows and columns one-to-one in a rectangular score matrix with
  `metrics::pairwise::linear_sum_assignment`. Minimize costs or maximize
  similarity without padding to a square
  ([#1085](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1085)).
- Count corrected, lost and tied positive-negative pairs between two rankings
  with `metrics::roc_auc_transitions`
  ([#1092](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1092)).

- Build selected spline interactions in Rust with `SplineTransformer::fit_interactions`.
  Optionally center marginal bases using training means. `row_tensor_product`
  also accepts two existing basis blocks of different widths
  ([#1076](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1076)).

- Compare multiclass prediction shares by row and by group with
  `metrics::grouped_prediction_shares`. Count repeated groups whose
  predictions disagree without supplying labels
  ([#1046](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1046)).
- Compare two classifiers on aligned rows with `metrics::prediction_transitions`.
  Count fixes, regressions and switches between wrong labels overall and by
  true class, including changes hidden by identical confusion matrices
  ([#1064](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1064)).
- Apply [shrinkage and class priors](docs/fitted-state.md#how-do-priors-and-shrinkage-move-a-decision-boundary)
  to dense or sparse `NearestCentroid` fits with `fit_with_options`
  in Rust or `shrink_threshold` and `priors` in Python
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Control coordinate descent initialization in `GraphicalLasso` and
  `GraphicalLassoCV` with `fit_with_eps` in Rust or `eps` in Python.
  Python defaults to float64 machine epsilon; set `eps=0` to reproduce
  the previous initialization
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Reuse [previous slopes](docs/bounded-folds.md#what-does-a-warm-start-keep)
  in Lasso, ElasticNet and their multitask variants. Use `fit_from` or
  `fit_multiple_from` in Rust and `warm_start=True` in Python
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Break response ties in `Lars` and `LassoLars` with `fit_with_jitter`
  in Rust or `jitter` and `random_state` in Python. Multiple targets
  share one uniform perturbation per row
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Choose [random coordinate updates](docs/bounded-folds.md#which-features-does-a-random-sweep-visit)
  in Lasso, ElasticNet and their multitask and cross-validation variants.
  Use `CoordinateOrder::Random(seed)` in Rust or `selection="random"`
  with `random_state` in Python. The default remains cyclic
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Fit [weighted kernel densities](docs/sample-weights.md#what-changes-when-a-kernel-has-more-weight)
  with Gaussian, exponential, top-hat, Epanechnikov, linear or cosine
  kernels. Rust and Python support fixed, Scott and Silverman bandwidths
  and total log likelihood
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Set the sparse PCA residual tolerance with `PCA::with_tolerance` in Rust
  or `tol` in Python. Zero keeps the existing tolerance and dense fits
  still use a full SVD
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Fit `NearestCentroid` with [Manhattan distance to class medians](docs/fitted-state.md#when-does-a-class-median-change-the-prediction)
  on dense or CSR rows. Use `fit_with_metric` in Rust or `metric="manhattan"`
  in Python. The default remains Euclidean distance to class means
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Choose [DBSCAN distances](docs/sample-weights.md#how-far-is-the-border)
  with `partition_with_metric` in Rust or `metric` in Python. Dense and
  sparse features support Manhattan, Minkowski, squared Euclidean and cosine
  alongside Euclidean. Precomputed distances require a dense matrix
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Preserve float32 components and outputs for Gaussian and sparse random
  projections fitted and queried with float32 data. Rust callers can
  round a fitted map with `RandomProjection::into_f32_components`
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Limit the leaves in a decision tree, extra tree, forest or gradient
  boosting stage with `with_max_leaf_nodes` in Rust or `max_leaf_nodes`
  in Python. [See which branch gets the last split](docs/sample-weights.md#which-branch-gets-the-last-split)
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Use `with_ccp_alpha` in Rust or `ccp_alpha` in Python to
  [prune branches](docs/sample-weights.md#when-is-a-branch-worth-keeping)
  in decision trees, extra trees, forests and gradient boosting
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- `BaggingClassifier` and `BaggingRegressor` report [out-of-bag votes and
  scores](docs/fitted-state.md#when-does-zero-mean-no-votes) with
  `fit_with_oob` in Rust or `oob_score=True` in Python
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- `RandomTreesEmbedding` accepts sample weights and minimum leaf counts
  and weight fractions in Rust and Python. [Try a weighted split](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/examples/anomaly_forest.md#can-a-single-row-carry-half-the-weight)
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Decision trees, extra trees, forests and gradient boosting can require a
  [minimum share of training weight](docs/sample-weights.md#how-much-weight-must-each-leaf-carry)
  in each leaf with `with_min_weight_fraction_leaf` in Rust or
  `min_weight_fraction_leaf` in Python
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Rust k and radius classifiers, regressors and `LocalOutlierFactor` accept
  a fitted dense or CSR index via `fit_index`. For multiple targets use
  `fit_multiple_index`. Python exposes `metric`, `p`, `metric_params` and
  `algorithm` on all five estimators. See the [distance example](docs/fitted-state.md#can-one-setting-reverse-the-nearest-neighbor)
  (#162, #166, #167).
- Set the [KD-tree leaf size](docs/fitted-state.md#how-many-rows-does-a-leaf-scan)
  with `NearestNeighbors::fit_owned_with_leaf_size` in Rust or `leaf_size`
  in Python. Fitted indexes preserve the limit across reloads
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- `SimpleImputer` and the initial pass of `IterativeImputer` support numeric
  modes and finite constants. In Python, use `most_frequent` or `constant`
  with `fill_value`. In Rust, add `Strategy::MostFrequent` and
  `Strategy::Constant(value)` arms to exhaustive matches
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Standalone `MissingIndicator` supports finite missing markers in Rust
  and Python. Python also accepts strings or `None` on object arrays and
  can force dense or CSC Boolean output. [Examples](docs/fitted-state.md#what-does-a-blank-sparse-reading-mean)
  (#162, #166, #167).
- `SimpleImputer` can use a finite missing marker for means, medians and
  appended flags in Rust and Python. A zero marker requires dense input
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- `KNNImputer` and `IterativeImputer` accept a finite marker for dense
  readings via `fit_with_marker` in Rust and `missing_values` in Python.
  [Saved models](docs/fitted-state.md#which-values-count-as-missing-after-reload)
  retain that choice ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- The k and radius neighbor classifiers and regressors can learn several
  targets with one index in Rust and Python. Each output keeps its own
  [class order and fallback label](tests/test_multi_neighbors.py) (#162).
- `MLPClassifier` supports multilabel indicators and `MLPRegressor` fits
  multiple responses. Both share hidden layers and retain the optimizer
  across `partial_fit` and reloads in [Rust and Python](docs/mlp.md)
  (#162, #166).
- The [probability guide](docs/model_selection.md) shows how to specify the
  positive label for a Brier vector when a validation fold contains one class
  ([#875](https://github.com/dmoliveira/scikit-learn-in-rust/issues/875)).
- Rust `TargetEncoder` adds weighted fitting and assigned-fold cross-fitting
  for continuous targets with fixed smoothing (#832).
- Rust `CountEncoder` sums category weights without a target column.
  [Exclude a whole visit](docs/sample-weights.md#how-often-was-a-part-used-on-other-visits)
  when generating training features and use the full map for future rows
  ([#980](https://github.com/dmoliveira/scikit-learn-in-rust/issues/980)).
- Rust `Kernel::Cosine.row_pairs` evaluates [selected dense or CSR row pairs](tests/cosine_pairs.rs),
  keeping their order and repetitions without allocating a full kernel matrix
  ([#1007](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1007)).
- Rust `TargetEncoder::fit_transform_with_folds_and_support` reports the
  category weight outside each held fold. The optional `WeightedTargetMap`
  also returns full training support for future rows
  ([#836](https://github.com/dmoliveira/scikit-learn-in-rust/issues/836)).
- `RidgeClassifier` and `RidgeClassifierCV` accept dense binary membership
  matrices with dense or CSR features. Each label has its own signed
  margin. See [weighted validation examples](tests/multilabel_ridge.rs)
  (#162, #166).
- Rust `WeightedTargetMap::transform_with_priors` can shrink each query
  toward a different estimate using the original weighted category sums
  ([#859](https://github.com/dmoliveira/scikit-learn-in-rust/issues/859)).
- `OneVsRestClassifier` accepts [sparse label indicators](src/multiclass/indicators.rs)
  in Rust and Python. Each label keeps its own probability, including when
  there are only two columns. Python also accepts dense indicators
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- `GradientBoostingClassifier` and `GradientBoostingRegressor` support
  finite CSR rows for fitting, leaf IDs and staged predictions in Rust
  and Python. The [iterators](tests/boosting.rs) retain the original
  queries even if the estimator is refitted (#162, #166).
- Save and reload fitted gradient boosting classifiers and regressors
  with Rust's `serde` feature or Python's `pickle`, `deepcopy` and joblib.
  [Staged predictions](tests/test_boosting.py) use the fitted learning rate
  even after a parameter change
  ([#967](https://github.com/dmoliveira/scikit-learn-in-rust/issues/967)).
- Rust crossed paired-regression plans can report the fixed-forecast change
  after leaving out each observed intersection or axis group (#824).
- Rust `PairedRegressionBootstrap` evaluates optional row-weighted MSE
  changes on the [same whole-item draws](docs/research/grouped-statistics.md#how-does-the-mse-margin-change)
  ([#1003](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1003)).
- Compare row-pooled MAE, MSE and RMSE changes for selected groups and their
  complement with `PairedRegressionBootstrap::paired_partition`. Exact
  squared-error comparisons distinguish reversals from ties
  ([#1080](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1080)).
- Opt in to paired R² changes on those draws, with each draw's own target
  variance and explicit undefined positions
  ([#1020](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1020)).
- Check how omitting each group changes paired mean loss with
  `metrics::leave_one_group_out_loss`. Each retained row has equal weight
  ([#1059](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1059)).
- Measure the squared-error share of the largest misses with
  `metrics::squared_error_tail`. Compare a second ranking with fractional
  membership at tied cutoffs
  ([#1087](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1087)).
- `DecisionTree`, `ExtraTree`, `RandomForest` and `ExtraTrees` classifiers
  and regressors learn shared splits for matrix targets via Rust
  `fit_multiple` and Python `fit`. Multi-output classifiers return one
  probability matrix per output. See the [example](tests/multi_trees.rs)
  (#162, #166).
- `Lasso` and `ElasticNet` accept multiple targets in Rust and Python,
  with a [separate convergence check](tests/multi_coordinates.rs) for
  each column. Python also advertises the existing multi-output support
  in `RANSACRegressor` (#162, #166).
- Rust `LogisticRegression::fit_with_preconditioner` can center and scale
  search directions for binary CSR L2 fits. The experimental method reports
  the selected preconditioner and objective evaluation count
  ([#835](https://github.com/dmoliveira/scikit-learn-in-rust/issues/835)).
- Python `LogisticRegressionCV`, `LinearSVC` and `OneClassSVM` expose typed
  constructors. The [downstream classifier example](benchmarks/linear_classifier_types.py)
  passes strict checks for Python 3.10 and 3.12 (#166).
- `RandomTreesEmbedding` accepts finite CSR inputs in Rust and SciPy sparse
  inputs in Python. Serde and pickle preserve the fitted partitions and
  indicator order. See the [example](examples/anomaly_forest.md#which-tree-owns-column-three)
  (#162, #166).
- Rust `ranked_decision_costs` reports realized shortlist costs and per-row
  excess against an observed oracle. See the
  [five-job example](https://dmoliveira.github.io/scikit-learn-in-rust/research/decision-cost.md)
  for ranking ties, weights and limitations (#822).
- `PLSRegression`, `PLSCanonical`, `CCA` and `PLSSVD` preserve both fitted
  projections in Rust with Serde and in Python with pickle. The three
  regressors also support [weighted validation scores](tests/cross_decomposition.rs)
  (#162, #166).
- Rust `NuSVC::fit_with_reference_updates` supports two fixed class masses,
  shrinking and an optional kernel diagonal. Python `NuSVC` now uses this
  solver for dense, sparse and precomputed fits with sample weights in the
  default build. Short fits may change, and a nonpositive normalization
  margin raises an error. Probability calibration still needs `full` and
  dense unweighted features. See the
  [four-row example](docs/svm.md#how-much-weight-must-each-class-supply)
  (#162, #166, #167).
- Rust paired ROC AUC plans report within- and between-group pair
  contributions and expose directional cells from prepared draw tables.
  The report describes fixed predictions, not future-fit uncertainty (#821).
- Reuse ordered group pairs with `PairedAucBootstrap::prepare_mixes` to
  compare both ROC AUCs and their signed difference under real-valued
  group weights ([#1068](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1068)).
- Rust `endpoint_groups` builds stable connected-component IDs for rows
  whose entities can appear in either endpoint column, for use with grouped
  cross-validation (#818).
- Keep validation rows fixed and [exclude nearby training locations](docs/model_selection.md#how-far-is-the-nearest-validation-location)
  with `model_selection::SpatialBuffer`. Reuse the index across radii
  ([#1061](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1061)).
- Rust `StratifiedCircularBlocks` converts supplied starts into
  [group counts within time windows](docs/research/grouped-statistics.md#how-can-six-minutes-give-eight-readings)
  for paired bootstrap draws
  ([#988](https://github.com/dmoliveira/scikit-learn-in-rust/issues/988)).
- Rust and Python `DecisionTree`, `ExtraTree`, `RandomForest` and `ExtraTrees`
  classifiers and regressors now fit and query finite sparse inputs. Absent
  entries count as zeros, including during weighted and out-of-bag scoring
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162),
  [examples](tests/sparse_tree.rs)).
- `BaggingClassifier` and `BaggingRegressor` now use native Rust CART in
  both Python builds. They accept finite CSR rows, dense NaNs and weighted
  sampling. The change from FerroLearn can change seeded predictions.
  [Inspect repeated columns and row counts](tests/test_bagging.py) (#162, #166).
- `AdaBoostClassifier` (SAMME) and `AdaBoostRegressor` now use the Rust
  estimators in both Python builds. They accept finite CSR input and
  sample weights and support [fitted-state reload](tests/sparse_adaboost.rs).
  Seeded predictions can change. Dense SAMME.R still requires `full` (#162, #166).
- Rust `CrossedPairedRegressionBootstrap` compares fixed forecasts while
  independently resampling two group axes over observed intersections. See
  the [method and limits](https://dmoliveira.github.io/scikit-learn-in-rust/research/crossed-regression-bootstrap.md)
  (#814).
- Rust `PairedStratifiedRateBootstrap` compares pooled rates using paired
  whole-group draws within strata, retaining undefined draws. See the
  [method and limits](https://dmoliveira.github.io/scikit-learn-in-rust/research/paired-stratified-rates.md)
  (#811).
- Rust `GroupKernelCenterer` produces within-group training contrasts and
  independently centered query kernels. See the
  [method and limits](https://dmoliveira.github.io/scikit-learn-in-rust/research/group-kernel-centering.md)
  (#812).
- Rust `CovarianceLogTransform` fits an arithmetic covariance reference and
  returns symmetric log coordinates, with strict SPD validation and an
  explicit optional eigenvalue floor. See the
  [method and limits](https://dmoliveira.github.io/scikit-learn-in-rust/research/covariance-log-coordinates.md)
  (#810).
- Rust `CommonSpatialPatterns` learns binary spatial filters from trials
  or covariances with [equal trial or equal group weights](docs/research/spatial-patterns.md)
  within each class
  ([#991](https://github.com/dmoliveira/scikit-learn-in-rust/issues/991)).
- `CommonSpatialPatterns` reports the adjacent retained and discarded eigenvalues
  at each [truncation boundary](docs/research/spatial-patterns.md)
  ([#1002](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1002)).
- Group-weighted `CommonSpatialPatterns` fits report per-class counts and
  shared training group coverage
  ([#1005](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1005)).
- Rust `PairedAveragePrecisionBootstrap` compares fixed binary rankings over
  whole-group draws, retaining exact win/tie/loss signs and undefined draws.
  See the [matched study](docs/research/paired-ap-matched.md) (#802).
- Rust `RiskSet::endpoint_rows` yields known cumulative failure labels for
  scoring held-out forecasts, including failures at earlier cuts
  ([#860](https://github.com/dmoliveira/scikit-learn-in-rust/issues/860)).
- Rust `metrics::group_bootstrap_draws` shares seeded whole-group
  multiplicities across paired metrics without storing every draw
  ([#861](https://github.com/dmoliveira/scikit-learn-in-rust/issues/861)).
- Rust survival concordance reports comparable, concordant, discordant and
  tied pairs within strata, including supported-only and complete-coverage
  summaries. See the [worked example](docs/research/grouped-statistics.md#do-risks-rank-events-within-each-fleet) (#803).
- Rust `DocumentHasher::push_tokens` streams [literal text tokens](docs/hashing.md)
  with the same signing, binary occupancy and normalization as documents
  ([#1011](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1011)).
- Rust `PairedBalancedAccuracyBootstrap` compares fixed predictions while
  resampling whole groups, retaining the original class set and reporting
  undefined draws. See the [worked example](docs/research/balanced-bootstrap.md) (#797).
- Rust `PairedMacroF1Bootstrap` compares macro F1 on shared whole-group
  draws with fixed class coverage ([#1009](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1009)).
- Opt in to resumable frozen three-engine BenchAtlas recordings with
  `--resumable` and recover verified prefixes with `--resume-from` into a fresh output.
  [Resume a frozen run](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/benchatlas-resume.md) ([#694](https://github.com/dmoliveira/scikit-learn-in-rust/issues/694)).
- Python `metrics` can count correct predictions and mistakes, build weighted
  confusion matrices and compute one-vs-rest multiclass ROC AUC.
  See the [worked examples](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/iteration-parity.md#single-label-metrics).
- `sklearn_rust.prepare_input` lets callers reuse an owned feature matrix
  for logistic regression, Ridge and RidgeClassifier predictions, and
  count-based naive Bayes. Rebuild after editing the source. For one
  prediction, [prefer the original array](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/iteration-parity.md#when-does-reuse-help)
  ([#749](https://github.com/dmoliveira/scikit-learn-in-rust/issues/749)).
- Rust `CsrMatrix::hstack` joins borrowed [text and numeric feature blocks](tests/csr.rs)
  without expanding sparse columns and retains each block's declared width
  ([#998](https://github.com/dmoliveira/scikit-learn-in-rust/issues/998)).
- Rust `GroupedRidge` fits a trend with a shared error per bench. The
  `survival` module builds discrete risk sets and converts hazards to
  survival curves (#766, #767).
- Rust `Ridge` fits and predicts directly from [borrowed indicator codes](tests/indicator_codes.rs)
  without building a unit-valued CSR design
  ([#1001](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1001)).
- `GroupedRidge::fit_conditional` estimates training-only offsets for
  [future device readings](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/grouped-statistics.md#future-readings-from-known-devices).
  New devices use the population trend. A mask identifies each fallback (#784).
- Rust callers can resample paired AUC differences by group, rank
  reference and pool rows out of fold, and keep query items fixed across
  support masks. See the [worked examples](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/grouped-statistics.md)
  (#768, #769, #770).
- Rust `PairedAucBootstrap::prepare_draws` builds an optional group-pair
  table for [repeated AUC draws](docs/research/grouped-statistics.md#when-does-a-group-pair-table-pay-off)
  with few groups. It gives the same results as the sorted scan (#789).
- Rust `PairedRegressionBootstrap` resamples whole items to compare MAE
  and RMSE together at fixed predictions. It reports paired draws, joint
  outcomes and [leave-one-item changes](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/grouped-statistics.md#two-errors-on-the-same-items)
  (#776).
- Rust `SignFlipReport` enumerates one shared sign per independent item
  to compare several fixed candidates on the same loss. See the
  [eight-item example](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/grouped-statistics.md#one-sign-per-item)
  for the assumptions and limits (#778).
- Rust stacking estimators accept explicit train/test splits and can check
  that each group stays in one test fold. See the [nested validation example](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/bounded-folds.md#keeping-repeated-readings-together)
  (#774).
- Rust `SoftVotingWeights` learns nonnegative weights from
  [out-of-fold binary probabilities](docs/research/voting-weights.md).
  Penalize departures from equal weighting and reuse the fitted blend on
  held-out rows ([#994](https://github.com/dmoliveira/scikit-learn-in-rust/issues/994)).
- Pool aligned class probabilities with `ensemble::hellinger_pool` or
  `VotingClassifier::hellinger`. Arithmetic soft voting stays the default
  ([#1074](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1074)).
- Rust histogram classifiers can select a fitted prefix by validation ROC
  AUC on an explicit split. The default loss monitor is unchanged (#754).
- Rust model selection adds seeded stratified group folds with coverage
  diagnostics and validation-size weighting for threshold searches
  (#755, #758).
- Fitted Rust threshold classifiers can [report score intervals that span
  both decisions](docs/model_selection.md#is-a-decision-stable-within-the-supplied-score-bounds)
  ([#1016](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1016)).
- Compare the development winner against a shared reference on disjoint
  [confirmation groups](docs/model_selection.md#does-the-development-gain-hold-up)
  with `model_selection::selection_optimism`
  ([#1057](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1057)).
- Rust metrics add MSLE and RMSLE with mergeable log-error summaries,
  within-group binary AUC and leave-one-group-out AUC comparisons
  (#757, #759, #760).
- Rust preprocessing adds group-aware time decay in batch and streaming
  form, including a strict lag for unavailable current readings (#763).
  See [validation examples](docs/model_selection.md).
- Rust `select_backup_columns` picks a reading from explicitly ordered columns
  and reports its source and conflicts before [imputation](docs/fitted-state.md#is-there-an-observed-backup-reading)
  ([#1019](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1019)).
- `cargo xtask live --file PATH` rechecks one Pages download against the
  checkout after an interrupted audit ([#740](https://github.com/dmoliveira/scikit-learn-in-rust/issues/740)).
- Compare two models' Brier scores and log losses on the same resampled
  customers with `PairedBinaryLossBootstrap`, including single-class draws
  ([#828](https://github.com/dmoliveira/scikit-learn-in-rust/issues/828)).

### Changed

- Python random projections preserve subclasses through `fit` and expose
  typed dense and sparse results. The [caller checks](benchmarks/random_projection_types.py)
  cover float32 maps, CSR coordinates and inverse transforms (#166).
- Python cluster estimators expose typed constructors, fitted arrays and
  chained calls. The [caller checks](benchmarks/cluster_types.py) cover
  density cuts, incremental summaries and spectral partitions
  ([#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166)).
- Kernel approximation and centering methods now expose typed fitted
  attributes, subclass-preserving fits, dense outputs and sparse chi-squared
  bands ([#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166)).
- Python `GridSearchCV` and `RandomizedSearchCV` accept `pre_dispatch` to
  bound outstanding parallel search tasks (#167).
- Python linear and quadratic discriminant analysis expose typed
  constructors, fitted state and responses; `fit` preserves subclasses (#166).
- Python `SGDRegressor`, `SGDClassifier`, `SGDOneClassSVM` and `Perceptron`
  expose typed constructors, fitted attributes and dense or sparse calls.
  `fit` and `partial_fit` preserve subclass types (#166).
- Python `GridSearchCV` and `RandomizedSearchCV` accept `verbose` for
  cross-validation progress, including fold scores when requested (#167).
- Python `IsotonicRegression` exposes typed constructors, fitted thresholds,
  predictions and transforms; `fit` preserves subclasses (#166).
- Python `GridSearchCV` and `RandomizedSearchCV` now default to
  `error_score=np.nan`, reporting failed folds instead of immediately raising.
  Use `error_score="raise"` for the previous behavior; all-failed searches
  and full-data refit errors still raise (#167).
- Python `SparseCoder`, `DictionaryLearning` and `MiniBatchDictionaryLearning`
  expose typed constructors, fitted state and transforms (#166).
- `MiniBatchSparsePCA` caches a ridge encoder with Rust `fit_with_ridge`
  or Python `ridge_alpha`. Saved Python models retain the fitted encoder
  for dense and CSR queries
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Disable epoch shuffling in `MiniBatchDictionaryLearning` and
  `MiniBatchSparsePCA` to process rows and features respectively in input
  order after seeded initialization
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Start mini-batch dictionary learning from supplied atoms with
  `MiniBatchDictionaryLearning::fit_with_init` in Rust or `dict_init`
  in Python ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Choose the coding algorithm, sparsity budget, penalty, iteration limit and
  sign splitting for new rows in `MiniBatchDictionaryLearning`. New Python
  estimators default to `omp`; set `transform_algorithm="lasso_cd"` for
  previous results. Rust callers can use `SparseCoder::transform_with`
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Choose LARS or coordinate descent and constrain mini-batch dictionary atoms
  or coefficients with `MiniBatchTraining` and `fit_with_options`. Python
  exposes `fit_algorithm`, `positive_dict` and `positive_code`. New Python
  estimators default to LARS; set `fit_algorithm="cd"` for prior training behavior
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Select the loading solver with `MiniBatchSparsePCA::fit_with_method`.
  New Python estimators default to `method="lars"`; use `method="cd"` for
  the previous coordinate descent behavior
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Python `SparsePCA` and `MiniBatchSparsePCA` expose typed constructors,
  fitted arrays and transforms; `fit` preserves subclasses (#166).
- Python `FastICA` and `FactorAnalysis` expose typed constructors, fitted
  arrays, transforms and scores; `fit` preserves subclasses (#166).
- Python `GridSearchCV` and `RandomizedSearchCV` accept `n_jobs` for bounded,
  ordered candidate/fold workers. Parallel folds copy inputs and fit arguments;
  refitting remains serial (#167).
- Python `TransformedTargetRegressor` accepts `check_inverse` and warns when
  a sampled target round trip fails. Disabling the outer check leaves a
  supplied transformer's own policy unchanged (#167).
- A matched-wheel [histogram study](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/histogram-matched.md)
  records seven frozen cases and native phase controls. The sampled-cut
  pilot remains experimental after a response regression (#667).
- Python decision trees, extra trees, random forests and extra forests
  expose typed constructors, subclass-preserving fits, predictions and
  leaf indices for downstream callers (#166).
- Python `FeatureUnion` supports bounded branch workers (`n_jobs`) and
  fit progress (`verbose`). It advertises sparse input only when all
  active branches accept it and retains branch order. Parallel fits publish
  copied branches after all succeed, respecting frozen steps; serial fits retain
  the original transformer objects. Its fitted and transform methods are typed for
  downstream callers (#162, #166, #167, #795).
- Python `ColumnTransformer` accepts sparse input with compatible branches,
  including the remainder. `n_jobs`, `verbose` and `transformer_weights`
  control [branch execution and weighting](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/model_selection.md).
  Type checkers distinguish dense and CSR outputs (#162, #166, #167).
- Python `CalibratedClassifierCV` accepts sparse features with a compatible
  base classifier and supports `n_jobs` and `ensemble`. The default pools
  held-out responses for frozen classifiers and averages fold models for
  other classifiers. See the [calibration guide](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/model_selection.md#which-rows-teach-the-probability-curve)
  (#162, #166, #167).
- Python `OneVsRestClassifier`, `OneVsOneClassifier`, `OutputCodeClassifier`,
  `MultiOutputClassifier` and `MultiOutputRegressor` accept `n_jobs` for
  independent fits. Multi-output label and value predictions use the same
  limit. The default stays serial. `OneVsRestClassifier(verbose=1)` reports
  completed class fits (#167).
- Type checkers now preserve the fitted subclass for Python multiclass and
  multi-output models, including chains, and distinguish a probability
  matrix from a list of per-output matrices (#166).
- Python multiclass and multi-output wrappers, prediction chains, `RFE`,
  `RFECV`, `SelectFromModel` and `SequentialFeatureSelector` now accept
  sparse features when their inner estimator does. Chain steps keep
  appended columns sparse and selectors return sparse subsets (#162).
- Euclidean neighbor classifiers, regressors and `LocalOutlierFactor`
  accept sparse training and query rows, including after a checkpoint reload.
  Python type checkers retain the fitted subclass and distinguish labels,
  probabilities and numeric scores (#162, #166).
- `LocalOutlierFactor` exposes only the response methods available in its
  current `novelty` mode, including when used inside a pipeline (#162).
- Python linear regressors retain the subclass type through `fit`.
  Type checkers also distinguish the mean from the `(mean, std)` pair
  returned by Bayesian regression with `return_std=True` (#166).
- Least-squares, Ridge, pursuit, least-angle, kernel and multi-task
  regressors advertise their target matrix support. Poisson and Gamma
  declare their target domain. `TransformedTargetRegressor` follows the
  configured regressor for multi-output support. Its fitted methods and
  those of `KernelRidge` are typed for callers (#162, #166).
- `RidgeCV` and `RidgeClassifierCV` reuse centered training products across
  penalties on eligible dense folds. Weak penalties keep the SVD solver.
  See the [model selection study](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/model-search.md).
- Python `KMeans.predict` uses a bounded copy for wide contiguous `float64`
  inputs while preserving label ties and whole-query inertia checks
  ([#688](https://github.com/dmoliveira/scikit-learn-in-rust/issues/688)).

### Fixed

- `TfidfTransformer` keeps float32 weights for float32 training counts
  and returns float32 for float32 queries. Rust callers can inspect
  per-term document counts with `TfidfTransformer::document_frequencies`
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- `LinearRegression`, Ridge regressors and classifiers (including CV), and
  `RANSACRegressor` return a fit error when a CSR width would overflow
  least-squares storage. Python raises `ValueError` and keeps the previous fit
  ([#985](https://github.com/dmoliveira/scikit-learn-in-rust/issues/985)).
- Sparse PCA returns a fit error when the input width and retained rank
  require an unrepresentable dense workspace. Python raises `ValueError`
  and preserves the previous model
  ([#1044](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1044)).
- Fit classic gradient boosting with absolute or quantile loss. Python
  `GradientBoostingRegressor` accepts `alpha` for the target quantile
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Monitor `MiniBatchSparsePCA` convergence over feature batches and expose
  `n_iter_`. New Python fits use `tol=0.001` and `max_no_improvement=10`;
  set these to `0` and `None` for fixed epochs ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Add `MiniBatchDictionaryLearning::fit_with_stopping` and report actual batch
  and epoch counts. New Python fits use `tol=0.001` and `max_no_improvement=10`;
  set these to `0` and `None` to run all epochs ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Type `Isomap` and `LocallyLinearEmbedding` constructors, fitted arrays and
  transformations ([#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166)).
- Support `Isomap(path_method="auto" | "D" | "FW")` with Dijkstra and
  Floyd-Warshall training paths ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Retain float32 topic posteriors and document outputs across online updates
  in `LatentDirichletAllocation` ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Preserve float32 `BisectingKMeans` split and leaf centers for routing,
  inertia and distances ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Preserve the first batch's `Birch` center precision through updates and
  final grouping ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Preserve float32 `Isomap` paths and coordinates across dense, sparse and
  precomputed inputs ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Fit `KernelPCA` projections and optional inverse maps from float32 axes
  on float32 input ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Preserve float32 `FastICA` maps and source estimates for float32 fits and
  queries ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Preserve float32 weights, biases and activations after `BernoulliRBM.fit`,
  including subsequent updates ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Preserve float32 dictionaries and training codes in `NMF` and `MiniBatchNMF`.
  Online updates retain the first batch's dictionary precision
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Type `KernelPCA` and `IncrementalPCA` constructor options for strict callers
  ([#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166)).
- Preserve float32 axes and statistics for `PCA` and `TruncatedSVD` and return
  float32 scores when both fit and query use float32. Rust callers can use
  `Projection::into_f32_basis` ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Keep dense query dtypes during univariate column selection and restoration.
  Rust `Selected` supports float32 queries with `transform_f32` and
  `inverse_transform_f32` ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Preserve float32 atoms in dictionary learning and select sparse code
  precision by algorithm. Rust callers can round fitted atoms with
  `LearnedDictionary::into_f32_atoms` or `SparseCoder::into_f32_atoms`
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Preserve float32 centers, loadings and scores for `SparsePCA` and
  `MiniBatchSparsePCA` fitted on float32 rows. Rust callers can round a
  fitted basis and rebuild its encoder with `SparseProjection::into_f32_basis`
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- `RBFSampler` and `SkewedChi2Sampler` preserve float32 sampled weights,
  offsets and query outputs. Rust callers can round a sampled map with
  `RandomFeatures::into_f32_basis`
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Preserve float32 landmark rows, normalization and output for `Nystroem`
  fitted and queried with float32 data. Laplacian normalization and output
  remain float64. Rust callers can round the fitted coefficients with
  `LandmarkMap::into_f32_normalization`
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Lasso, ElasticNet and their multitask variants reject CSR widths and
  validation paths that overflow the solver's array sizes. In Python,
  `alphas=sys.maxsize` now raises `ValueError`
  ([#981](https://github.com/dmoliveira/scikit-learn-in-rust/issues/981)).
- Logistic, generalized linear, Huber, quantile, SGD, Perceptron, least-angle
  and matching pursuit fits reject CSR widths that overflow their work arrays.
  Rust `LogisticRegressionCV::try_grid` reports oversized penalty grids.
- Rust and Python `TruncatedSVD` reject unrepresentable sparse workspaces
  before allocating the randomized sketch
  ([#1024](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1024)).
- Configure the sparse `TruncatedSVD` sketch width with Python
  `n_oversamples` or Rust `fit_matrix_with_oversamples` (#167).
  Python raises `ValueError` for these sizes
  ([#986](https://github.com/dmoliveira/scikit-learn-in-rust/issues/986)).
- `RandomTreesEmbedding` and `IsolationForest` keep valid splits when
  sampling with replacement on dense or CSR rows whose finite endpoints
  are too far apart to subtract. This can change leaf counts and outlier
  labels at extreme scales
  ([#978](https://github.com/dmoliveira/scikit-learn-in-rust/issues/978)).
- `LinearSVC` and `LinearSVR` return a fit error if a CSR matrix is too
  wide for their dense coefficients. Python raises `ValueError` and keeps
  the previous fit
  ([#989](https://github.com/dmoliveira/scikit-learn-in-rust/issues/989)).
- The last charts in the [fourth row](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/notebooks/fourth-row.ipynb)
  and [repeated sensor](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/notebooks/repeat-sensor.ipynb)
  Rust notebooks now reflect changes to the learning rate or the readings
  ([#957](https://github.com/dmoliveira/scikit-learn-in-rust/issues/957)).
- The [SVM guide](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/svm.md)
  links to proofs, tests, fitted state and measurement data from both the
  repository and the [Rust API](https://dmoliveira.github.io/scikit-learn-in-rust/api/sklearn_rust/svm/)
  ([#956](https://github.com/dmoliveira/scikit-learn-in-rust/issues/956)).
- The [local notebook reader check](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/research/anchors.md#reproduce-from-the-repository-root)
  runs after `cargo xtask notebooks`. The separate gallery check runs
  against the full site ([#964](https://github.com/dmoliveira/scikit-learn-in-rust/issues/964)).
- The Rust library archive omits three [traffic profiling examples](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/streams/online.md#reproduce-the-measurements)
  that need a CSV from the separate CLI package. Run them from a checkout
  ([#959](https://github.com/dmoliveira/scikit-learn-in-rust/issues/959)).
- `LocalOutlierFactor` keeps finite training and novelty scores when
  intermediate sums overflow in dense or CSR neighborhoods. A final score
  outside the `f64` range now returns an error
  ([#966](https://github.com/dmoliveira/scikit-learn-in-rust/issues/966)).
- `KernelDensity` preserves finite Gaussian log densities when squaring
  the distance before scaling by the bandwidth would overflow or underflow
  ([#976](https://github.com/dmoliveira/scikit-learn-in-rust/issues/976)).
- Gradient boosting keeps finite training and out-of-bag losses when
  multiplying row losses by very large or small weights would overflow
  or round away the error
  ([#969](https://github.com/dmoliveira/scikit-learn-in-rust/issues/969)).
- Random forests, Extra Trees and gradient boosting reject `n_estimators`
  values whose fitted tree table cannot fit in a Rust allocation. Failed
  Python refits raise `ValueError` and preserve the earlier model
  ([#992](https://github.com/dmoliveira/scikit-learn-in-rust/issues/992)).
- `RandomForestRegressor` and `ExtraTreesRegressor` keep finite predictions
  when the sum of the tree responses overflows, including out-of-bag
  predictions. `BaggingRegressor` also preserves tiny contributions that
  would round to zero before addition
  ([#973](https://github.com/dmoliveira/scikit-learn-in-rust/issues/973)).
- `GaussianProcessRegressor` with `normalize_y` preserves uncertainty
  when closely spaced readings share a large offset. The
  [repeated sensor example](https://github.com/dmoliveira/scikit-learn-in-rust/issues/955)
  gives the same variance after swapping readings. When the mean falls
  between adjacent floats, results can differ from scikit-learn's rounded mean.
- Native `GaussianNB` and the CSV CLI retain class odds when a varying
  sensor has identical fitted means and variances across classes
  ([#952](https://github.com/dmoliveira/scikit-learn-in-rust/issues/952)).
- `Workflow::score` rejects identical decimal targets and scores varying
  targets even when their squares underflow
  ([#951](https://github.com/dmoliveira/scikit-learn-in-rust/issues/951)).
- `NMF` and `MiniBatchNMF` include small predictions at implicit CSR zeros
  in the Frobenius loss even when large stored entries dominate a row
  ([#946](https://github.com/dmoliveira/scikit-learn-in-rust/issues/946)).
- Linear `KernelPCA` preserves gaps between large timestamps by shifting
  shared offsets before forming products. Refit affected models to update
  the spectrum ([#942](https://github.com/dmoliveira/scikit-learn-in-rust/issues/942)).
- Dense `PCA` assigns zero variance to identical decimal rows and rejects
  variance-fraction requests on constant data
  ([#943](https://github.com/dmoliveira/scikit-learn-in-rust/issues/943)).
- Inverse whitening uses the forward scale for tiny and constant scores
  ([#944](https://github.com/dmoliveira/scikit-learn-in-rust/issues/944)).
- `IncrementalPCA` keeps the noise variance of the stacked design when
  the latest batch has one row per retained component
  ([#945](https://github.com/dmoliveira/scikit-learn-in-rust/issues/945)).
- `r_regression`, `f_regression` and `f_classif` preserve small differences
  on top of large timestamps in dense and CSR data
  ([#940](https://github.com/dmoliveira/scikit-learn-in-rust/issues/940)).
- `RFECV` and `SequentialFeatureSelector` compare exact totals of validation
  scores, preserving ties when fold scores arrive in a different order
  ([#941](https://github.com/dmoliveira/scikit-learn-in-rust/issues/941)).
- `PLSRegression` and `PLSCanonical` try another response when the first
  has zero projection onto the predictors
  ([#938](https://github.com/dmoliveira/scikit-learn-in-rust/issues/938)).
- `FactorAnalysis` evaluates likelihood on the fitted covariance, including
  directions with zero loadings. At the iteration limit, the returned
  noise variances now match the last likelihood in the history
  ([#939](https://github.com/dmoliveira/scikit-learn-in-rust/issues/939)).
- Dense median fills in `SimpleImputer` and `IterativeImputer` preserve
  identical readings down to the smallest positive `f64`, matching CSR
  ([#935](https://github.com/dmoliveira/scikit-learn-in-rust/issues/935)).
- `IterativeImputer` replays fitted predictions for a fully missing row
  even when it is the only row in the query. Scikit-learn 1.10.0 can
  return the initial fills in that case
  ([#937](https://github.com/dmoliveira/scikit-learn-in-rust/issues/937)).
- Balanced `NuSVC` fits at `nu=1` keep feasible class weights when the
  minority row comes first
  ([#933](https://github.com/dmoliveira/scikit-learn-in-rust/issues/933)).
- The [automatic SVM kernel scale](docs/svm.md) uses `gamma=1` for
  identical decimal readings. Refit affected models to update the scale
  ([#934](https://github.com/dmoliveira/scikit-learn-in-rust/issues/934)).
- `KNeighborsClassifier` and `RadiusNeighborsClassifier` keep the smaller
  class ID when different inverse distances give both labels the same vote
  ([#931](https://github.com/dmoliveira/scikit-learn-in-rust/issues/931)).
- `LabelPropagation` and `LabelSpreading` preserve class probabilities on
  distant queries when RBF weights underflow
  ([#932](https://github.com/dmoliveira/scikit-learn-in-rust/issues/932)).
- Classification trees keep zero-gain splits that enable later predictions,
  such as the first split in XOR with equal sample weights. These splits
  contribute zero feature importance
  ([#928](https://github.com/dmoliveira/scikit-learn-in-rust/issues/928)).
- `SimpleImputer`, the `KNNImputer` fallback and `NearestCentroid` keep
  small readings when large values cancel at multiple scales. Refit to
  update stored means and class centers
  ([#927](https://github.com/dmoliveira/scikit-learn-in-rust/issues/927)).
- Neighbor regressors and `KNNImputer` preserve finite means when large
  responses cancel, constant donors approach the limits of `f64`, or a
  small inverse distance still contributes to the answer
  ([#925](https://github.com/dmoliveira/scikit-learn-in-rust/issues/925)).
- Native `BayesianGaussianMixture` applies the documented prior correction
  to dependent features even when Cholesky returns a tiny positive pivot.
  `GaussianMixture` preserves relative component weights in the tails
  ([#920](https://github.com/dmoliveira/scikit-learn-in-rust/issues/920),
  [#921](https://github.com/dmoliveira/scikit-learn-in-rust/issues/921)).
- KMeans preserves small distances to implicit zeros in CSR queries and
  copies weighted singleton centers exactly. MiniBatchKMeans falls back to
  the full batch when an initialization draw has too few positive weights
  ([#917](https://github.com/dmoliveira/scikit-learn-in-rust/issues/917),
  [#918](https://github.com/dmoliveira/scikit-learn-in-rust/issues/918),
  [#919](https://github.com/dmoliveira/scikit-learn-in-rust/issues/919)).
- MeanShift keeps coincident seeds fixed, BIRCH retains the low part of
  each updated mean for radius checks, and average linkage preserves equal
  heights across strict cuts
  ([#911](https://github.com/dmoliveira/scikit-learn-in-rust/issues/911),
  [#912](https://github.com/dmoliveira/scikit-learn-in-rust/issues/912),
  [#913](https://github.com/dmoliveira/scikit-learn-in-rust/issues/913)).
- DBSCAN resolves ambiguous signed neighborhood masses exactly. OPTICS
  starts clusters at unreached roots even at infinite radius, and HDBSCAN
  compares epsilon with the original split distances
  ([#914](https://github.com/dmoliveira/scikit-learn-in-rust/issues/914),
  [#915](https://github.com/dmoliveira/scikit-learn-in-rust/issues/915),
  [#916](https://github.com/dmoliveira/scikit-learn-in-rust/issues/916)).
- `Ridge.partial_fit` leaves the previous statistics intact if solving
  the combined batches fails. Rust callers can use
  `RidgeStats::partial_fit_and_solve` for the same guarantee
  ([#904](https://github.com/dmoliveira/scikit-learn-in-rust/issues/904)).
- Python estimator tags now distinguish nonnegative features from positive
  targets and describe categorical inputs, one-dimensional features and
  label vectors. `SparseCoder` reports that its fixed dictionary allows
  transformation before fitting
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Batch and streaming `Ridge` split a slope evenly across identical
  centered features even if the penalty rounds away on the diagonal.
  `RidgeStats` reports an error for unresolved pivots in the reduced system
  ([#898](https://github.com/dmoliveira/scikit-learn-in-rust/issues/898)).
- `RidgeStats::solve_standardized` fits with training-only scales from merged
  statistics and returns a model in original units
  ([#1013](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1013)).
- Penalize correlated feature directions with `RidgeStats::solve_with_factor`.
  Reuse centered training statistics and predict with the original features
  ([#1086](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1086)).
- `LinearRegression` and `Ridge` keep constant CSR columns centered,
  preserve fractional means after a large translation, and retain rows
  whose relative weight underflows before taking its square root
  ([#894](https://github.com/dmoliveira/scikit-learn-in-rust/issues/894),
  [#897](https://github.com/dmoliveira/scikit-learn-in-rust/issues/897),
  [#900](https://github.com/dmoliveira/scikit-learn-in-rust/issues/900)).
- `RidgeCV` refits a held-out row when near-unit leverage makes the
  deleted error unreliable. Small errors can still differ by rounding
  when subtracting two large predictions
  ([#896](https://github.com/dmoliveira/scikit-learn-in-rust/issues/896)).
- Weighted F-beta scores retain the proportions of very small class
  counts, including for fractional beta
  ([#866](https://github.com/dmoliveira/scikit-learn-in-rust/issues/866)).
- Sparse `Lasso` and `ElasticNet` keep the contribution of small positive
  weights when a feature's zero entries are omitted
  ([#901](https://github.com/dmoliveira/scikit-learn-in-rust/issues/901)).
- PA-I regression and classification keep the same averaging start when
  zero-norm rows arrive in separate `partial_fit` calls or before a restart
  ([#895](https://github.com/dmoliveira/scikit-learn-in-rust/issues/895)).
- Tweedie D² retains the baseline after a large common translation.
  Deviance keeps small errors at power 1.5 and avoids an overflowing
  intermediate square at power 3
  ([#864](https://github.com/dmoliveira/scikit-learn-in-rust/issues/864),
  [#867](https://github.com/dmoliveira/scikit-learn-in-rust/issues/867),
  [#873](https://github.com/dmoliveira/scikit-learn-in-rust/issues/873)).
- `BayesianRidge` retains coefficient and prediction uncertainty when
  unused features make a design wide. Zero-weight observations are
  validated and excluded before computing the initial target variance
  ([#899](https://github.com/dmoliveira/scikit-learn-in-rust/issues/899),
  [#903](https://github.com/dmoliveira/scikit-learn-in-rust/issues/903)).
- `BayesianRidge` checks the fitted directions of a rank-deficient
  design and retries an inaccurate decomposition. Reordering the
  [three example rows](https://github.com/dmoliveira/scikit-learn-in-rust/issues/907)
  now changes predictions only by rounding.
- Linear predictions retry nonfinite results with exact products and
  sums, including the intercept. Borrowed rows, dense and CSR batches,
  and multiple responses report an overflow error if the result still
  exceeds the finite range ([#902](https://github.com/dmoliveira/scikit-learn-in-rust/issues/902)).
- Python `OneVsRestClassifier` fits a single binary member, returns complementary
  probabilities, and exposes margins and probabilities to ranking scorers when
  supported by its members
  ([#850](https://github.com/dmoliveira/scikit-learn-in-rust/issues/850),
  [#851](https://github.com/dmoliveira/scikit-learn-in-rust/issues/851)).
- Python `OneVsOneClassifier` selects the same training columns for each
  precomputed pair kernel and its queries, including during cross-validation
  ([#854](https://github.com/dmoliveira/scikit-learn-in-rust/issues/854)).
- Python `TunedThresholdClassifierCV` and `FixedThresholdClassifier` keep the
  cutoff precise when comparing `float16` or `float32` probabilities and margins
  ([#845](https://github.com/dmoliveira/scikit-learn-in-rust/issues/845)).
- Python `GridSearchCV` and `RandomizedSearchCV` score fresh training rows when
  `return_train_score=True`, so an in-place scaler runs once per prediction
  ([#847](https://github.com/dmoliveira/scikit-learn-in-rust/issues/847)).
- Python stacking preserves duplicate sparse readings when slicing training
  and held-out rows, even when their sum exceeds the input dtype
  ([#846](https://github.com/dmoliveira/scikit-learn-in-rust/issues/846)).
- Python voting, stacking, calibration, threshold tuning, dummy and multi-output
  classifiers keep adjacent wide integer labels distinct when fitting from lists
  ([#848](https://github.com/dmoliveira/scikit-learn-in-rust/issues/848)).
- `MultiOutputClassifier` and `ClassifierChain` require a matching target
  matrix before scoring subset accuracy
  ([#855](https://github.com/dmoliveira/scikit-learn-in-rust/issues/855)).
- Python stacking now rejects a custom fold that trains on any of its own
  validation rows, reporting the fold and an overlapping row before fitting
  ([#858](https://github.com/dmoliveira/scikit-learn-in-rust/issues/858)).
- Rust `TargetEncoder` uses exact fold totals for continuous targets with
  fixed smoothing. Reordering cancelling targets now preserves the prior and
  held-out means ([#839](https://github.com/dmoliveira/scikit-learn-in-rust/issues/839)).
- `SplineTransformer` uses the last nonempty interval at a repeated maximum
  quantile. The endpoint keeps its basis values in dense and sparse output,
  unlike scikit-learn 1.10.0 ([#841](https://github.com/dmoliveira/scikit-learn-in-rust/issues/841)).
- Rust `GroupKernelCenterer` preserves fractional training, query and target
  contrasts after a large shared offset. Refit older JSON checkpoints to
  store the more precise query reference
  ([#840](https://github.com/dmoliveira/scikit-learn-in-rust/issues/840)).
- Rust `binary_confusion_at_thresholds` and Python confusion and DET
  curves count missed samples directly. Half-precision cutoffs keep
  full-precision counts
  ([#862](https://github.com/dmoliveira/scikit-learn-in-rust/issues/862),
  [#865](https://github.com/dmoliveira/scikit-learn-in-rust/issues/865)).
- Rust `metrics::auc` and Python `auc` retain a small area after large
  signed trapezoids cancel, in either direction
  ([#872](https://github.com/dmoliveira/scikit-learn-in-rust/issues/872)).
- Python `log_loss` clips probabilities at the input precision in either
  byte order ([#871](https://github.com/dmoliveira/scikit-learn-in-rust/issues/871)).
- Python `TargetEncoder` returns the fitted prior for unseen strings,
  `None` and adjacent integer keys after a numeric fit
  ([#838](https://github.com/dmoliveira/scikit-learn-in-rust/issues/838)).
- Python `OrdinalEncoder` preserves wide integer missing and unknown
  codes through inverse transformation. It rejects codes that would
  wrap or lose precision in the chosen dtype during fit
  ([#837](https://github.com/dmoliveira/scikit-learn-in-rust/issues/837)).
- Python type checkers retain the `Ridge` subclass through `fit` and `partial_fit`
  and infer NumPy `float64` predictions for single and multiple targets
  ([#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166)).
- `RegressionStats` keeps tiny squared errors and variances through weighted
  updates, merges and checkpoints. RMSE and R² can remain meaningful even
  when MSE rounds to zero (#756).
- `RegressionStats` keeps differences between targets after a distant,
  low-weight first row and between residuals under a large prediction bias
  ([#863](https://github.com/dmoliveira/scikit-learn-in-rust/issues/863),
  [#869](https://github.com/dmoliveira/scikit-learn-in-rust/issues/869)).
- Small positive weights preserve absolute, pinball and percentage errors.
  Uniform averages retain both large and tiny equal scores
  ([#868](https://github.com/dmoliveira/scikit-learn-in-rust/issues/868),
  [#870](https://github.com/dmoliveira/scikit-learn-in-rust/issues/870)).
- Python regression and Tweedie metrics reject complex inputs before
  conversion to real numbers
  ([#874](https://github.com/dmoliveira/scikit-learn-in-rust/issues/874)).
- Python `ColumnTransformer` keeps wide integer keys from mixed Python rows
  intact when selecting, transforming and recovering columns
  ([#849](https://github.com/dmoliveira/scikit-learn-in-rust/issues/849)).
- `ColumnTransformer` rejects ambiguous branch names and invalid positions
  before fitting, including mixed Boolean and integer selectors
  ([#856](https://github.com/dmoliveira/scikit-learn-in-rust/issues/856),
  [#857](https://github.com/dmoliveira/scikit-learn-in-rust/issues/857)).
- Continuous `TargetEncoder` keeps empirical Bayes smoothing finite for
  small responses, using only each training complement for its scale (#761).
- Dense positive-penalty Ridge and `RidgeStats` retain fractional feature and
  response means through centering, later merges and reloads (#762).
- Rust `paired_sites` preserves small differences between the two scores
  when gains and losses cancel, regardless of site order
  ([#852](https://github.com/dmoliveira/scikit-learn-in-rust/issues/852)).
- `OutputCodeClassifier` can distinguish the nearest code word even when
  a large shared margin hides a difference in the other bits
  ([#853](https://github.com/dmoliveira/scikit-learn-in-rust/issues/853)).
- Rust `GroupTimeDecay` keeps the contribution of a large reading across
  gaps where the retention factor alone would round to zero
  ([#844](https://github.com/dmoliveira/scikit-learn-in-rust/issues/844)).
- `KBinsDiscretizer` follows NumPy's order of operations for Hazen and Weibull
  percentiles so values at the edge enter the intended bin
  ([#842](https://github.com/dmoliveira/scikit-learn-in-rust/issues/842)).
- Weighted quantile landmarks, bin edges and spline knots compare cumulative
  weights at exact grid fractions. Without resampling, equal positive weights
  retain the median and endpoints even where scikit-learn 1.10.0 rounds the
  boundary differently ([#843](https://github.com/dmoliveira/scikit-learn-in-rust/issues/843)).

**Checkpoint migration:** Older JSON summaries load directly. For binary
`RegressionStats` and positional binary `RidgeStats` saved with 0.14.0,
use the corresponding `deserialize_legacy` adapter on the old field, then
save in the new format. Keep the writer version with positional records;
their layout cannot be detected reliably from the bytes. Refit if an old
summary has already lost precision. At very large offsets the fitted
intercept and predictions are still limited by `f64` precision.

## 0.14.0 — 2026-12-21

**Rust migration:** exhaustive matches on `DistanceMetric` need a
`SquaredEuclidean` arm. Use squared units for its radius and results.
Exhaustive matches on `LogisticScore` need `AveragePrecision` and
`RocAuc` arms for binary rankings and `NegBrierScore` for probabilities.

All 60,000 MNIST training images leave the same 67 pixels blank.
On macOS, K-means can skip 64 of those columns and still produce the
same 10,000 predictions. [Inspect the six paired rounds](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=products&case=mnist-cluster-pixels#results):
the new build used 52.18% less training CPU at the median against the
previous Rust wheel. Scikit-learn still answered faster in every round.

For classifiers, you can now select a model by ranking quality, tune
a cutoff and score a shortlist. [Try a tie at the last spot](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#did-the-right-class-make-the-shortlist).

### Added

- Check whether the correct class appears in a [shortlist](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#did-the-right-class-make-the-shortlist)
  with `top_k_accuracy_score` in Rust and Python. Choose a weighted count
  or fraction. Tied scores favor the higher column index.
- Compare [ordered ratings](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#how-far-apart-are-two-ratings)
  with `cohen_kappa_score` in Rust and Python. Choose equal, linear or
  quadratic disagreement costs without allocating a square table.
- Score binary and multiclass predictions with weighted `matthews_corrcoef`
  in Rust and Python. [Compare two 90%-accurate classifiers](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#what-does-a-missed-class-cost)
  or use the score to select search candidates and tune a binary cutoff.
- Replay archived BenchAtlas Extra Trees response comparisons offline with
  `python3 -S benchmarks/benchatlas_forest_lanes_replay.py docs/research/forest-lanes.jsonl` ([#686](https://github.com/dmoliveira/scikit-learn-in-rust/issues/686)).
- Replay the BenchAtlas ECG training decision grid offline with
  `python3 benchmarks/benchatlas_ecg_replay.py` ([#592](https://github.com/dmoliveira/scikit-learn-in-rust/issues/592)).
- Integrate increasing or decreasing curve coordinates with Python
  `metrics.auc`. [Compare precision–recall area with average precision](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#which-cutoff-keeps-false-alarms-under-budget).
- `roc_auc_score(max_fpr=...)` and Rust’s `partial_roc_auc_score` measure
  standardized binary ROC area under a false positive rate limit.
  [See when two rankings switch places](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#can-the-lower-auc-model-catch-more-alerts-early).
- Inspect weighted binary decisions with `confusion_matrix_at_thresholds`,
  `precision_recall_curve`, `roc_curve` and `det_curve`. Rust exposes
  `metrics::native::binary_threshold_counts`.
  [Choose a cutoff under a false alarm budget](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#which-cutoff-keeps-false-alarms-under-budget).
- Compare weighted binary and multiclass probabilities with log loss or
  Brier loss. Select classifiers with `neg_log_loss` or `neg_brier_score`
  in `LogisticRegressionCV` or either Python parameter search.
  [Try two models with the same ranking](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#how-much-should-you-trust-a-probability).
- Score single-label predictions with weighted precision, recall, F-beta
  and adjusted balanced accuracy. Both Python searches accept `f1_macro`
  and related scores. [See how missing a class affects each score](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#what-does-a-missed-class-cost).
- Select a `LogisticRegressionCV` penalty with `average_precision` or
  `roc_auc` on dense or sparse data. [See why the two scores can select different penalties](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#which-penalty-ranks-the-alerts-best).
- Measure weighted binary average precision and ROC AUC in Rust and
  Python. Select models by `average_precision` or `roc_auc` in either
  Python search. Adjacent integer scores above 2⁵³ retain their order.
  [Work through a tied alert](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#which-class-should-rank-first).
- Select Python `GridSearchCV` and `RandomizedSearchCV` winners with a
  named metric or a callable. `return_train_score=True` adds training
  scores for each fold. [See when switching from R² to MAE changes the winner](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#when-does-the-metric-change-the-winner).
- Refit binary and multiclass logistic regression from previous coefficients
  with Rust `fit_from` or Python `warm_start=True`. Each fit recomputes
  class weights, penalties and convergence. [Older pickles](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/fitted-state.md)
  keep the default cold start.
- Fit Python `LogisticRegression` with `l1_ratio=1` for L1 or a fraction
  for elastic net. `solver="auto"` uses orthant-wise L-BFGS for a positive
  L1 penalty and L-BFGS otherwise. [Compare weighted predictions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/tests/test_linear_model.py)
  with scikit-learn, which can use a different solver and iteration count.
- Set `bootstrap=False` on Python `IsolationForest` to sample without
  replacement on dense or CSR inputs. [The default and older pickles](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/examples/anomaly_forest.md#does-the-storage-format-matter)
  keep the existing sampling with replacement.
- [Explore BenchAtlas v9](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v9#results)
  on 36 datasets. Compare scores, training time, response time and peak memory.
  Find [recurring memory gaps](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v9#memory)
  even when Rust had the lower whole-worker peak.
  Estimate the time for one fit and 1, 10 or 100 full batches against
  scikit-learn or historical Rust. [Replay the measurements](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/benchatlas-v9/README.md)
  or try the [hourly Bike Sharing calendar](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/bike-calendar.md)
  and [California Housing price maps](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/housing-neighborhood.md).
- Python `SVC` can train, search and reload weighted dense and sparse
  models in the default build. [Move a zero-weight row](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/svm.md#which-column-casts-the-deciding-vote)
  to see why precomputed predictions can differ from scikit-learn.
  Probability calibration still requires `full`.
- Build [neighbor graphs](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/fitted-state.md#why-does-one-neighbor-give-two-edges)
  from dense or sparse rows with `KNeighborsTransformer` and
  `RadiusNeighborsTransformer`. Choose Euclidean or Manhattan distance
  with `metric`, `p` and `metric_params`. Both return typed CSR graphs
  and keep zero-distance edges. Transformers saved with v0.13.0 use
  Euclidean distance until refitted. With tied distances, Rust favors
  earlier training rows and the reference may select different columns.
- Choose `algorithm="auto"`, `"brute"` or `"kd_tree"` on `NearestNeighbors`
  and both graph transformers. Dense `metric="sqeuclidean"` uses a scan
  and [compares squared distances directly](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/fitted-state.md#can-a-square-root-change-the-winner).
  Existing saved searches default to automatic selection.

### Changed

- Dense binary logistic training applies four residuals in sample order
  in one pass through the gradient. [Nine binary datasets](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/ordered-gradients.md)
  used less fit CPU than previous Rust in 50 of 54 comparisons. The two
  fresh-worker runs on IEEE-CIS split evenly.
- The [histogram cut study](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/histogram-bins.md)
  includes both clocks and repeated predictions from resident models.
  The candidate saved 7.39% training CPU on Fraud but increased response
  CPU on HAR and Concrete, so we kept the existing implementation.
- Histogram boosting skips cuts that cannot produce a large enough
  right child and handles binary columns together. Fits on Bike, Housing
  and Bank were faster in [18 of 18 paired comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/histogram-scans.md)
  with identical Rust predictions.
- `QuantileRegressor` can fit disjoint one-hot groups independently on
  dense or CSR data. Disable the intercept and use at most one unit
  entry per row. Sample weights and the L1 penalty still apply.
  [Compare group fits and Taxi duration errors](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/disjoint-quantiles.md).
- Extra Trees skips repeated scans of constant columns and counts
  class labels directly for unweighted Gini splits with 2–32 classes.
  Random Forest and Extra Trees now process batches of queries in
  blocks while preserving the order of every tree's vote.
  [Nine Extra Trees comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/extra-trees.md)
  reproduced every prediction with faster median fits and responses.
- Random Forest and Extra Trees walk eight dense queries together even
  when one reaches a leaf early. [Six rounds on nine Extra Trees holdouts](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/forest-lanes.md)
  used 31% less response CPU at the median than the previous Rust build.
  All 188,456 predictions and probabilities matched.
- `IsolationForest` shares the path correction among queries reaching
  the same leaf in batches of 128 rows or more. [Six AnnThyroid and Shuttle splits](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/isolation-paths.md)
  reproduced all 33,789 scores with 72.9% less response time at the median.
- Large SciPy CSR inputs can pass signed indices directly to Rust.
  [Peak worker memory](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/csr-input-buffers.md)
  fell by 48 MiB on Rossmann and 28 MiB on IMDb, with identical predictions.
- [Dense K-means](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/dense-lloyd.md)
  can group center comparisons for wide rows and update centers using
  contiguous slices. Distances retain the original feature order and
  equal distances still select the first center. MNIST pixel fit took
  6.28 s instead of 20.30 s on an Apple M5 Pro with the same assignments.
  [Later paired runs](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/lloyd-bounds.md)
  saved another 36.3% of pixel fit time against the previous wheel by
  skipping center scans when no rival can tie or beat the winner.
  On macOS, [blocked center comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/lloyd-products.md)
  and a smaller training copy saved 52.18% fit CPU against the v8 wheel
  on MNIST pixels. Scikit-learn still answered faster in every round.
- Tall dense `RidgeClassifier` and multi-output `Ridge` fits can share a
  Cholesky factor across targets when the penalty bounds conditioning.
  The [large macOS fits](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/tall-dense-ridge.md)
  compute only the half of the feature product that the factorization needs.
  Fashion-MNIST fit fell from 43.09 s to 237 ms on an Apple M5 Pro,
  with the same predicted labels.
- On macOS, `RidgeClassifier` scores large dense multiclass batches with
  Accelerate. [Fashion-MNIST and Arxiv](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/dense-ridge-response.md)
  responses were about 1.9× faster in an eight-round repeat with the same
  labels. Rounding can affect nearly tied scores.
- `RidgeClassifier` and `RidgeClassifierCV` now copy large, wide
  row-major queries in aligned blocks. Predicting 10,000 [Fashion-MNIST
  labels](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/ridge-query.md)
  added 0.29 MiB of resident memory instead of 60.16 MiB in a repeat
  run. The wrappers agreed on every label and margin.
- Choosing the first maximum in a contiguous row now keeps the winning
  score beside its index. On [48,603 Arxiv queries](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/first-maximum.md),
  `RidgeClassifier` used 24.95% less prediction CPU than previous Rust
  at the paired median. Both ten-class controls split the six rounds.
- Tall dense `Ridge` fits center multiple targets in blocks. On macOS,
  large multi-output linear predictions also use Accelerate. In the
  [M5 forecast](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/ridge-products.md),
  fit fell from 9.45 to 2.59 ms and peak worker RSS from 120.4 to
  113.5 MiB. Each forecast agreed with an independent solve within 10⁻⁸.
- Tall, unweighted sparse `Ridge` fits with indicator columns can count
  column co-occurrences once instead of revisiting the training rows
  at every solver step. [The Rossmann fit](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/rossmann-ridge.md)
  took 54 ms instead of 1,016 ms in four one-thread rounds with the same RMSPE.
- Sparse `MultinomialNB` visits each term's class weights together.
  On [20 Newsgroups](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/sparse-multinomial.md),
  `predict_proba` took 15.5 ms instead of 52.5 ms with identical probabilities.
  For two-class models it now keeps both scores local to each row.
  On [25,000 IMDb reviews](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/binary-counts.md),
  response time fell from 16.62 to 6.83 ms with identical probabilities.
- [Dense multinomial logistic regression](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/dense-logistic-batches.md)
  batches adjacent training rows and queries, preserving the order of
  additions in the scores and gradients. On HAR, fit and response each
  improved about 3× with identical probabilities.
  [Scoring adjacent classes together](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/softmax-tiles.md)
  cut paired fit time another 28% on HAR and 24% on CoverType. Peak worker
  memory rose by 3–4 MiB in the six-round comparison.
- [Binary logistic regression](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/binary-logistic.md)
  now scores four rows together during training and prediction on wide,
  row-major inputs. Each score still adds features in order, and each
  gradient still adds samples in order.
- Python logistic models copy large dense queries in 4 MiB blocks and
  Rust checks wide dense inputs while scoring them. On [Santander](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/research/logistic-query.md)
  the median extra memory for 40,000 predictions fell from 61.39 to 4.77 MiB.

### Fixed

- `metrics.auc` preserves differences between large signed integer heights
  and handles finite areas even when a width overflows or a half-height
  underflows in float64.
- `LogisticRegressionCV` clips log scores at probability precision during
  selection and in `score`. Previously, [two penalties with identical
  probabilities](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#when-do-two-penalties-tie-on-log-loss)
  could get different scores and change the winner.
- Dense `LinearRegression` and multi-output `Ridge` check the solve when
  columns are linearly dependent. On [Energy Efficiency](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?case=energy-ridge-fold3#results),
  an inaccurate fit had a slightly better held-out score despite failing
  the normal equations.
- Feature-name errors now report the expected and supplied input widths
  in the form used by scikit-learn's estimator checks.
- [Notebook charts](https://dmoliveira.github.io/scikit-learn-in-rust/#notebooks)
  retry one temporary HTTP failure. If playback is still unavailable,
  the saved figure stays visible. Use **Retry** to load just that chart
  and return to the linked frame.
- `cargo xtask live` checks linked forecast files as bytes. A temporary
  HTTP error now names the file and status and gets one retry unless
  the server asks the client to wait.
- `TunedThresholdClassifierCV` now keeps [small differences between cutoff scores](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/docs/model_selection.md#can-reversing-a-threshold-list-change-the-winner)
  when interpolating across folds, even when a scorer reuses its output.
  A close winner can differ from scikit-learn's rounded interpolation.

### Known limits

- A lower memory peak can coexist with a larger increase during a call.
  The [71-case comparison](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v9#memory)
  reports both. Its single round per case is best used to choose
  workloads for repeated measurements.
- The wide K-means product path uses macOS Accelerate. Other platforms,
  weighted fits and ambiguous assignments use the ordinary Lloyd loop.
- For a local `full` wheel on macOS, follow the [OpenBLAS instructions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.14.0/CONTRIBUTING.md#local-checks).
  A wheel built with `--auditwheel skip` depends on that local installation.

Thanks to @MDiniz-AI for the offline ECG and Extra Trees replays and
the [recording prefix checks](https://github.com/dmoliveira/scikit-learn-in-rust/pull/708),
and to @wevonosky for the [API parity report](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).
This experimental, community-driven release includes AI-assisted work.

## 0.13.0 — 2026-12-17

Can two searches pick the same model, earn the same score and still
make different predictions? [Put the unused row fourth](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.SVR&revision=f5f2ec356c249b06512407ee8fde691e4dd54a2c&fixture=f4deab3c42d391368c4c252fc2ad553580a36bce37250c6005b0374ce7f301ac&zero=fourth&epsilon=0.25).
Both searches pick ε = ¼ and score **55/64**. After refitting, Rust
predicts **2.25** and scikit-learn 1.10.0 predicts **3.25**. Follow
the kernel columns to see why. This release brings weighted kernel
models to the default Python build and adds ways to turn text, images
and named readings into features.

**Upgrading Python:** check count dtypes, single-image batches and
hash keys under **Changed**. Hash collisions can now increase CSR
`nnz` even after reloading a saved vectorizer. For dictionary width
use `len(model.vocabulary_)` instead of `n_features_in_`.

### Added

- Select dictionary columns with `DictVectorizer.restrict` and recover
  nonzero readings with `inverse_transform`. Python accepts a mask or
  ordered indices. Rust returns a compact dictionary and a permutation.
  [Follow the columns through a reload](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/fitted-state.md#can-two-columns-both-be-called-1).
- Extract [image patches](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/patches.md) from a batch with Rust `PatchExtractor::transform_batch`
  or Python `PatchExtractor`. Scan all positions or draw a count or
  fraction per image with replacement. Color channels stay together.
- Learn a vocabulary in one pass with Rust `VocabularyBuilder` or Python
  `CountVectorizer` and `TfidfVectorizer`. Filter by document frequency,
  limit the number of words or declare columns in advance. Python also
  accepts files, callbacks and character windows.
  [Which word gets the only column?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/vocabulary.md)
- Stream documents through `HashingVectorizer`. Choose word or character
  windows, signs, binary presence and normalization. Python also accepts
  byte streams, files, custom analyzers and output dtypes.
  [Count a hit even when two signs cancel](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/hashing.md#does-a-cancelled-word-still-count-as-present).
- Stream mappings, repeated pairs or token lists through `FeatureHasher`.
  Python adds `input_type`, `alternate_sign` and `dtype`. Rust adds
  `transform_pairs` and `hash_bytes`. [Try two names in one column](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/hashing.md).
- Pass weights and other fit arguments through Python `GridSearchCV` and
  `RandomizedSearchCV`. Keep named columns and original category keys in
  each fold. [See why moving a weight to a pipeline step changes the winner](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/model_selection.md#can-a-weight-change-the-winner).
- [Learn the tube width](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/svm.md#how-wide-is-a-learned-tube)
  with Python `NuSVR` in the default build. Fit weighted dense, sparse or
  dense precomputed rows, inspect `epsilon_` and reload the fitted model.
  The previous `full` solver required a positive limit for linear and
  polynomial fits. Both builds now use the same Rust solver.
- Fit and reload weighted Python `SVR` on dense or sparse rows in the
  default build. The previous `full` solver could predict zero on a
  straight line. [Widen the epsilon tube](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/svm.md#can-a-regressor-have-no-support-vectors)
  to see when a constant is correct and why precomputed predictions
  can differ from scikit-learn.
- [Change the width of a sparse reading](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=model_selection.GridSearchCV&revision=a8136a907c1358f932828f9160bd1a6297510cea&fixture=7ea35a28a65216b376f467f290271c079305e9045e45d0955f8065b8ecc3da2c&storage=uint8)
  in the evidence viewer. Trace a higher validation score to a byte
  overflow that reverses all three predictions.
- Check [whether an imputer returns sparse columns or a dense array](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/research/contracts.md#which-call-decides-whether-a-fill-is-sparse)
  in typed Python calls. Follow the fitted subclass, Boolean flags and
  individual `IterativeImputer` steps.
- Fit and reload weighted Python `OneClassSVM` on dense or sparse rows
  in the default build. The native solver corrects the boundary when all
  supports reach their limits. [Move a zero-weight row](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/svm.md#can-moving-an-unused-row-change-a-prediction)
  to see why precomputed predictions can differ from scikit-learn.

### Changed

- Python `DictVectorizer.fit` now collects distinct names from ordinary
  numeric dictionaries. Queries read those mappings directly and write
  only known features. In the [matched wheel study](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/BENCHMARKS.md#does-a-numeric-dictionary-need-the-training-values),
  peak memory fell in all 40 pairs. Extra memory measured from the
  lower query baseline rose in 19 of 20 queries. Verify the reports
  with `cargo xtask dictionary-repeat --check`.
- Python `PatchExtractor` now treats `(1, height, width)` as a batch
  and returns `(patches, h, w)`. The batch default is one tenth of each
  side, rounded down. Set `patch_size` for sides under ten. To keep the
  old flat rows and half-size default, pass `batch[0]`.
- New Python `CountVectorizer` instances return `int64` counts. Pass
  `dtype="float64"` to keep floating-point counts. Older pickles keep
  their floating-point default. Use `sparse_output=True` for SciPy CSR.
- Dense `CountVectorizer` and `TfidfVectorizer` queries on Python lists
  and tuples can now write straight into the result in blocks of 256
  notes. This avoids a second dense array for default integer counts.
  [Trace the first count after 256 empty rows](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/vocabulary.md#where-does-the-first-word-after-a-blank-block-go).
- `FeatureHasher` and `HashingVectorizer` store a zero when opposite
  signs cancel. At width one, `cat dog` and an empty document both
  score zero, but only the first has a stored entry. For the previous
  compact layout, call `X.eliminate_zeros()` on the SciPy CSR result.
- Python `FeatureHasher` hashes bytes directly, treats string values as
  `name=value`, and requires string or byte names for numeric entries.
  Convert numeric names with `str` to keep their old keys.
- `cargo xtask profile-summary` now splits seeded time ratios by which
  build started first. [Read the two columns](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/BENCHMARKS.md#comparing-two-native-builds)
  to see whether a speedup holds in both launch orders.

### Removed

- Python `DictVectorizer` no longer sets `n_features_in_`. Mappings can
  contain different keys in each row. Use `len(model.vocabulary_)`
  for the number of output columns, including after selection.

### Fixed

- Python `DictVectorizer` keeps [adjacent integer readings above `2**53`](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/fitted-state.md#can-a-counter-go-up-without-the-matrix-changing)
  distinct with `dtype=np.int64` or `np.uint64`. Rerun `transform` on
  the original integers to recover lost precision. Individual readings
  must fit the requested integer type; repeated tags can wrap at its limit.
- Python `DictVectorizer(sort=False)` now distinguishes keys such as `1`
  and `"1"`. Use `sort=False` when keys cannot be sorted together.
  Earlier pickles keep string lookup until you refit.
- [Keep tied Ridge classes together across penalties](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/sample-weights.md#can-the-penalty-break-a-class-tie).
  With one feature and no intercept, `RidgeClassifier` and
  `RidgeClassifierCV` use a shared denominator when the weighted sums
  are exact. Rounding a tie differently on dense and sparse rows could
  change a prediction or the selected penalty.
- [Retry a rejected Python Ridge CV fit with the same generator](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/model_selection.md#can-you-retry-a-one-shot-split).
  `RidgeCV` and `RidgeClassifierCV` now check inputs before taking the
  first fold. `RidgeCV` also accepts scalar sample weights, reports
  multi-output support and checks query width and complex values.
- The [forecast replay](https://dmoliveira.github.io/scikit-learn-in-rust/streams/)
  retries a temporary HTTP error once for the affected study file and
  shows which chart recovered. Other charts keep their loaded data.
- [Sparse RBF and Laplacian kernels](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/tests/kernels.rs)
  now sum in column order. Grouping the last few terms could make a
  symmetric Gram matrix fail its own symmetry check.

### Known limits

- For precomputed kernels, keep one column per original training row,
  including rows with zero weight. Rust uses the original column IDs.
  [Trace the refit by hand](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/docs/reliability/README.md#same-svr-scores-same-refit)
  to see how compressed IDs change a prediction in the pinned reference.
- `NuSVR` initialization can take quadratic work even with a short
  update budget. Repeating rows and using integer weights can give
  different results here and upstream. Check the kernel scale and
  solver tolerance before comparing.
- For local `full` wheels on macOS, see the [Homebrew OpenBLAS instructions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/CONTRIBUTING.md#local-checks).
  A wheel built with `--auditwheel skip` depends on that local installation.

Thanks to @wevonosky for the sparse input, typing and parameter reports
[#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162),
[#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166) and
[#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).
This experimental, community-driven release includes AI-assisted work.
The [Lean proofs](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.13.0/proofs/Baselines.lean)
cover signed collisions, patch coordinates and integer sums.

## 0.12.0 — 2026-12-17

What happens when a customer orders a color you never saw in training?
[Trace the sparse row](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=svm.LinearSVC&revision=4b44bc8a3fbda0bc877bbcf4bbf9dde73bd24a4a&fixture=2720b5fe613255b890583ce853858e4cd91a0f4a3bca37d3c6f4b90e9147c1ef&tol=1e-9&query=5)
from a one-hot encoder to a weighted linear classifier. All 18 fold
scores match across three penalties and two tolerances. For the unseen
color, the margins fall on opposite sides of zero: Rust predicts **ash**,
scikit-learn predicts **sky**. You can now reserve a column for a color
before it sells, pool rare colors or ignore unseen ones.

**Upgrading Python:** linear SVM fits use new solvers by default.
Check predictions near zero. If your code treats warnings as errors,
review how your encoder handles unknown values when dropping a column.

### Added

- Keep [order IDs wider than 64 bits](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/docs/ordinal.md#which-order-did-the-customer-place)
  exact in Python categorical encoders. Use `set_output(transform="pandas")`
  with the optional `pandas` extra to keep named columns and query
  indices. For one-hot frames also set `sparse_output=False`.
- Group rare labels in `OrdinalEncoder` and `OneHotEncoder` with Rust
  `CategoryOptions` or Python `min_frequency` and `max_categories`. Choose
  a one-hot baseline per field after grouping. [Which size wins a tie?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/docs/ordinal.md#which-size-wins-a-tie)
- Reserve `OrdinalEncoder` codes and `OneHotEncoder` columns for levels
  absent from training with `from_declared_categories` in Rust or
  `categories=` in Python. [Why do S and XL both decode as S?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/docs/ordinal.md#why-do-s-and-xl-both-decode-as-s)
- Fit Python L2 one-vs-rest `LinearSVC` with sparse rows and sample
  weights in the default build. [Check the class weights and margin](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/docs/svm.md#which-class-wins-a-tie).
- Fit Python `LinearSVR` on dense or sparse rows with sample weights in
  the default build. [Compare the two losses](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/docs/svm.md#can-a-zero-weight-row-overflow)
  and [save the fitted coefficients](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/docs/fitted-state.md).

### Changed

- A zero binary `LinearSVC` margin now selects the first sorted class.
  Native L2 one-vs-rest and `LinearSVR` fits can take a different number
  of iterations from the former FerroLearn solver. Check `converged_`
  and `violation_` after short fits. L1 and Crammer–Singer training
  still require `full`, dense inputs and no sample weights.
- Python `OneHotEncoder` warns once per transform about unknown values
  when using a drop policy with `handle_unknown="ignore"`. Use `"warn"`
  for a warning even without dropping a column. [Check the affected columns](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/tests/test_declared_categories.py).

### Fixed

- Python encoders [identify conflicting missing codes and empty indicator blocks](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/tests/test_encoder_inputs.py)
  by feature. Sparse one-hot inverses report the affected rows without
  expanding the matrix.
- Python `LinearSVC` and `LinearSVR` reject [complex solver settings](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/tests/test_linear_svr.py)
  instead of warning and fitting with only the real part. Use a boolean for
  `fit_intercept` and a positive `intercept_scaling` even when it is off.
- `cargo xtask live` [retries a temporary Pages error once](https://github.com/dmoliveira/scikit-learn-in-rust/issues/528)
  for the affected download. [Raw timing logs](https://github.com/dmoliveira/scikit-learn-in-rust/issues/534)
  now get one check across three screen widths. A wrong SHA-256 still
  fails immediately.
- `xtask` tests that read the checkout now [detect stale test binaries](https://github.com/dmoliveira/scikit-learn-in-rust/issues/536)
  when two worktrees share Cargo build directories.

### Known limits

- The wheel passed [all 267 encoder cases](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/CONTRIBUTING.md#replay-the-encoder-suite)
  from scikit-learn 1.10.0. A separate grouped ordinal inverse with a
  missing marker returns NaN here and raises `IndexError` upstream.
- Both pipelines used scikit-learn’s `GridSearchCV` for the weighted
  search. Tightening the solver tolerance reduced disagreements on seven
  [boundary probes](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/docs/reliability/README.md#same-fold-scores-same-label)
  from three to two. These deliberately difficult probes measure
  behavior near a tie, not population accuracy.

Thanks to @wevonosky for the sparse input, typing and parameter reports
[#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162),
[#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166) and
[#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).
This experimental, community-driven release includes AI-assisted work
and [Lean proofs](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.12.0/proofs/Baselines.lean)
about catalog order, pooled labels and wide integer comparisons.

## 0.11.0 — 2026-12-17

Can the same saved model, rows and loss give **two different labels**?
[Try a warm `fit`](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPClassifier&revision=5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310&fixture=8496788a7e9be211e7d642b62e627e0f33a219166c57a9c7bc7b82f2e07bb7ad&step=fit&query=1)
and [switch to `partial_fit`](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPClassifier&revision=5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310&fixture=8496788a7e9be211e7d642b62e627e0f33a219166c57a9c7bc7b82f2e07bb7ad&step=partial_fit&query=1).
Both report **0.812577** before the update. Only `partial_fit` carries
the previous velocity forward, changing the prediction from **41 to 7**.
If you resume training, you can now save that velocity with the model.
**Python migration:** multilabel indicators now use integers and unknown
labels trigger a warning.

### Added

- Save `MLPClassifier` or `MLPRegressor` and resume `partial_fit` with
  the SGD or Adam optimizer intact. [Can a perfect prediction move after a restart?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/docs/mlp.md#can-a-perfect-prediction-move-after-a-restart)
- Set `MultiLabelBinarizer` column order before reading any rows with
  `from_classes` in Rust or `classes=` in Python.
  [Can a new column recover a missing label?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/docs/fitted-state.md#can-a-new-column-recover-a-missing-label)
- Choose `RobustScaler` percentiles, scale sparse columns without
  centering, or reuse writable arrays with `copy=False`. [Why does one
  missing zero change a score from 10 to 2?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/docs/scaling.md#can-one-missing-zero-change-a-score)
- Follow `TruncatedSVD`, `PCA`, `IncrementalPCA` and `KernelPCA` from
  sparse inputs to dense coordinates in a Python type checker.
  [Which word disappears in a two-axis projection?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/docs/research/contracts.md#can-a-known-word-disappear-in-a-projection)
- Check Python types through `RidgeClassifier`, `LogisticRegression` and
  their `CV` variants, from sparse rows to labels and margins.
  [Can equal probabilities give different labels?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/docs/research/contracts.md#can-equal-probabilities-give-different-labels)

### Changed

- `RobustScaler` can [select percentiles without sorting every reading](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/BENCHMARKS.md#does-a-median-need-a-full-sort).
  Shuffled fits beat full sorting in all 44 hosted pairs. Ordered fits
  lost 16 of 22 Linux pairs and extra fit memory rose on both hosts.
- Packed multi-feature queries now center and scale in one loop,
  [keeping both roundings](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/BENCHMARKS.md#can-one-pass-keep-two-roundings).
  The loop won 132/132 Linux and 115/132 virtual M1 query pairs. One M1
  result depended on launch order. Replay with `cargo xtask profile-robust --check`.

### Fixed

- `LogisticRegressionCV` accepts a single label column and checks rows
  before drawing folds. Scoring and incremental class counts now
  distinguish large signed and unsigned IDs. [Why did 20 correct
  predictions score only 50%?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/docs/research/contracts.md#can-a-perfect-prediction-score-only-half)
- A warm `fit` of `MLPClassifier` or `MLPRegressor` with early stopping
  now keeps the last update if no validation score beats the earlier
  record, including after reload. [Which epoch supplies the prediction?](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/docs/mlp.md#what-if-the-next-validation-split-is-harder)
  Training rejects non-finite optimizer updates.
- Type checks now cover all 42 installed Python modules as well as
  [six downstream examples](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/CONTRIBUTING.md#local-checks).

### Upgrading

- Python `MultiLabelBinarizer` returns integer indicators, including
  after loading a v0.10.0 model. Use `result.astype(float)` for floating
  output. A tuple of scalars is one label. Unknown labels are still
  ignored, with one warning per batch. Declare them to keep their columns.
- Sparse `RobustScaler` training requires `with_centering=False`.
  For `unit_variance=True` with scaling enabled, choose distinct
  percentiles strictly between 0 and 100.

Thanks to @wevonosky for the reports
[#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162),
[#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166) and
[#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).
This experimental, community-driven release includes AI-assisted work
and Lean proofs about [label recovery](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/proofs/Baselines.lean)
and [sparse percentile ranks](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.11.0/proofs/Streaming.lean).

## 0.10.0 — 2026-12-17

Can a row with **zero weight** change a prediction?
[Try the two-row fit](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.CategoricalNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=d3345aa750b985f138e7c67ebacad4262618870a8614b8994eb219fd22f2f3ca&batch=omit&query=1)
and add code 3 with weight zero. The class counts stay at 1 and 3,
but `CategoricalNB` now smooths
over four codes instead of two. The probability of class 7 drops from
**10/19 to 14/29**, so class 41 wins. You can now follow weighted counts
through a restart, try sparse row transforms and replay the comparisons
in Rust.

### Added

- `BernoulliNB`, `MultinomialNB`, `ComplementNB` and `CategoricalNB`
  accept `sample_weight` on `fit` and `partial_fit`, including after a
  restart. [Work through the fractions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/docs/fitted-state.md#can-a-zero-weight-row-change-the-winner)
  or [add half a sample after reloading](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.CategoricalNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=d3345aa750b985f138e7c67ebacad4262618870a8614b8994eb219fd22f2f3ca&batch=update&query=1).
- Set `binary=True` on `CountVectorizer` or `TfidfVectorizer` to count
  each word once per document, before weighting and normalization.
  [Compare changing only the query with refitting the pipeline](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/docs/fitted-state.md#can-counting-a-word-once-change-the-winner).
- Python type checkers now track all five Naive Bayes classifiers through
  `fit` and `partial_fit`. [Find the right probability column](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/docs/research/contracts.md#which-column-holds-the-probability-of-rose)
  after two weighted batches.
- `Normalizer` and `Binarizer` now accept sparse rows in Rust and Python.
  Python also supports `copy=False` for either transform.
  [Try a threshold of −1](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/docs/scaling.md#when-can-we-skip-the-zeros)
  to see why sparse thresholds must be nonnegative.
- Choose a `feature_range` for `MinMaxScaler`. Both it and `MaxAbsScaler`
  support `clip` and Python `copy=False`. [Try two readings beyond the training maximum](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/docs/fitted-state.md#can-the-inverse-recover-a-clipped-reading)
  to see why the inverse recovers only one endpoint after clipping.
- Run `cargo xtask streams decisions` to replay delayed forecasts in Rust.
  [Skip one failed weather request](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/docs/streams/replication.md#replay-the-decision-in-rust)
  to see two synthetic wins disappear with every prediction intact.
  `--rehearsal` runs a 36-day study offline. `--check-pairs FILE` compares
  each answer with a reference log, including warm-up.
- Run `cargo xtask profile-extrema --check` to replay the
  [MinMaxScaler layout experiments](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/BENCHMARKS.md#does-clipping-save-a-pass).
  Twelve recordings separate training, extrapolation, clipping and
  inverse transforms on identical inputs.

### Changed

- In the [33-feature comparison](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/BENCHMARKS.md#can-two-single-pass-loops-take-different-times),
  `MinMaxScaler` clipped packed rows faster in all 44 hosted pairs.
  Median paired speed ratios were 1.18–1.21 on Linux and 1.51–1.57 on
  a virtual M1. Column clipping was inconclusive. One Linux inverse run
  lost 4.1 µs per batch. Try `cargo xtask profile-extrema --packed NEW_DIR`.
- Python `Binarizer` keeps integer input dtypes. Both row transforms and
  both extrema scalers preserve `float32` inputs. Use `float64` for
  fitting and queries if downstream code needs double precision.

### Fixed

- `ComplementNB(norm=True)` now gives equal probabilities when every
  word has the [same count](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/docs/fitted-state.md#can-repeating-every-word-break-a-tie).
  The [recorded label](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=naive_bayes.ComplementNB&revision=07f79102cc5d9eb961340d359872ca5912312d66&fixture=a9d1dc3e9a73ae418056ef28a09850cd05bfe2b4c08cc5b5022f9dd8b8a3e0fa&query=2)
  differs from scikit-learn when rounding breaks a mathematical tie.
- `MinMaxScaler` now multiplies before adding the offset, and sparse
  `MaxAbsScaler` uses the rounded reciprocal. This matches [scikit-learn’s operation order](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/benchmarks/tests/continuation_reference/numeric.rs)
  and can change rounded results, especially for readings near a large common origin.

### Upgrading

- Python models saved in v0.9.0 keep their defaults: vectorizers count
  occurrences, row transforms copy, and extrema scalers extrapolate.
  Older scalers did not save the training row count. Refit if you need
  `n_samples_seen_`.
- Use v0.10.0 to read new checkpoints with fractional Bayes counts.
  Each weighted batch needs finite, nonnegative weights with a positive
  finite sum. `CategoricalNB` still requires dense integer codes.

Thanks to @wevonosky for the parity reports
[#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162),
[#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166) and
[#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).
This experimental, community-driven release includes AI-assisted work
and [Lean proofs about implicit zeros and clipping](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.10.0/proofs/Streaming.lean).

## 0.9.0 — 2026-12-17

Can an empty document change a prediction? [Add one to class 99](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=feature_extraction.CountVectorizer&revision=327ad628f992d953a780c52cdebdb03f9be8b4c3&fixture=565372c01e7cca7d93a26ee2173a28d62de2d80c29bb2d8c1581a9f17c6857f6&blank=omit&query=1).
The word counts stay the same, but the class now has twice as many
documents. Its mean moves closer to zero, so an unknown word changes
the prediction from **7 to 99**. You can now follow sparse word counts
through a centroid classifier or change how a Bayes model weighs them.

### Added

- Fit `NearestCentroid` on [sparse word counts](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/fitted-state.md#can-an-empty-training-document-change-the-predicted-class)
  and predict on dense or compressed rows. In Rust, mix `fit_sparse`
  and `predict_sparse` with their dense counterparts. The fitted model
  stores one dense row per class.
- Set `class_prior` on `BernoulliNB`, `CategoricalNB`, `MultinomialNB`
  and `ComplementNB` in sorted class order. Try the [seventh word](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/fitted-state.md#can-an-unseen-class-win)
  to see a document overturn a prior after a restart. `ComplementNB` also
  accepts `fit_prior`. It reports priors but omits them from scores when
  comparing two or more classes.
- Choose `force_alpha=False` in Python to raise scalar smoothing below
  `1e-10` to that floor. The default preserves the requested value,
  including zero. [Try changing it across a restart](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/fitted-state.md#can-a-tiny-pseudocount-change-the-winner).
  New priors and smoothing take effect on the next successful fit or update.
- Type-check chained `NearestNeighbors` and `NearestCentroid` calls.
  [Try both query forms](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/research/contracts.md#which-result-does-a-neighbor-query-return):
  `return_distance=False` gives indices alone. The default gives distances and indices.
- Run `cargo xtask centroid-summary` to [replay the document study offline](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/research/centroid.md#reproduce).
  Add `--grid` to [compare counts with fractions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/research/centroid-grid-c71316e3/README.md#replay-the-measurements)
  or `--grid --details` to see when a faster prediction repays a slower
  fit, with same-build controls and memory measurements.
- Run `cargo xtask impute-repeat --check` to [compare two builds with each executable timed against itself](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/research/impute-storage.md#is-a-small-change-larger-than-the-controls).
  The median paired cost of a row-major fit rose by 16–39 µs on macOS.
  None of the four comparisons established a slowdown beyond the controls.

### Changed

- `NearestCentroid` uses compensated class means. **Refit** to recompute
  them. Reloading keeps the saved means. Near a decision boundary, the
  Rust and scikit-learn labels can differ. [Switch to CSR at 0.16](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neighbors.NearestCentroid&revision=327ad628f992d953a780c52cdebdb03f9be8b4c3&fixture=dcfa8db4bf344e430431d065fe43d4fb6101e73a18127158ff47086bf96c75e3&layout=CSR&query=3)
  to see why only the reference label changes.
- Sparse prediction can reuse class norms when squared distances are
  exact. On [512 queries with 2,048 columns](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/research/centroid-grid-c71316e3/README.md),
  Rust beat its earlier scan in 19 of 20 rounds, but fitting slowed on
  Linux. Replacing a count with `1/3` restored the scan and scikit-learn
  won all 20 rounds.
- `benchmarks/replication.py --pairs` now records the answer count and
  SHA-256 in the summary, including warm-up. [Check answers and decisions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/streams/replication.md#can-the-clocks-match-when-the-scores-are-wrong)
  with `benchmarks/check_replication.py` after regenerating older summaries.
- Python type checkers now preserve the fitted class instead of returning
  `Any` for `KMeans`, `BisectingKMeans`, `MiniBatchKMeans` and `DBSCAN`.
  [Update two clusters](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/docs/research/contracts.md#can-we-predict-without-saved-cluster-labels)
  with weighted batches and predict without saving training labels.

### Known limits

`NearestCentroid` uses Euclidean distance, uniform priors and no
shrinkage. Count models accept scalar smoothing. With zero smoothing,
a distribution can have no observations or a query can be impossible
in every class. Use positive smoothing in those cases.

Thanks to @wevonosky for the sparse input, typing and parameter reports
in [#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162),
[#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166) and
[#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).
This experimental, community-driven release includes AI-assisted work
and Lean proofs for the [count-model examples](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/proofs/NaiveBayes.lean)
and [bounded distance updates](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.9.0/proofs/Neighbors.lean).

## 0.8.0 — 2026-12-17

If you work with sparse measurements, try
[switching one reading from zero to missing](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=impute.SimpleImputer&revision=a818efcc6a491fa5d2b91a9366acf6db5fc7bb3c&fixture=15b540154df454a97183f16008db8e8485c672bce306f9868f4322a427330b84&flags=on&reading=zero).
The imputer fills the gap with zero, but the missingness flag changes
the ridge prediction from 99 to 7. Compare the fit without flags:
it predicts 7 in both cases.

### Added

- Fit `SimpleImputer` and `MissingIndicator` on
  [sparse numeric rows](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/fitted-state.md#what-does-a-blank-sparse-reading-mean).
  Implicit zeros count toward means and medians. Only stored NaNs mark
  gaps. A column dropped because every reading was missing can still
  supply a flag. Pass Boolean masks to the fitted `indicator_` and
  numeric rows to the standalone transformer.
- Cluster [sparse rows with signed weights](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/sample-weights.md#can-a-missingness-flag-turn-a-border-point-into-noise)
  using `DBSCAN`. Rust `partition` returns core row indices without
  copying features. Python keeps nonempty sparse core rows in CSR.
  In the five-row example, adding a flag turns a border point into
  noise even though its own neighborhood mass stays at one.
- Run `cargo xtask impute-summary` to check
  [when three Boolean flags take more space in sparse storage](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/research/impute-storage.md).
  Run `cargo xtask dbscan-summary` to compare
  [five engines on the same graph](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/research/dbscan.md).
  Both commands verify the archived outputs before showing timings and memory.
- Check [90% intervals against MAPIE](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/research/intervals.md)
  with `cargo xtask intervals`. Coverage reached 89.57% overall but
  only 49.63% in the noisier group. Run `cargo xtask rotations` to
  [turn 800 points](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/research/rotations.md)
  and see why neither real task justified further work on oblique splits.
- Run `cargo xtask resume` to [restart a model search](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/research/resume.md)
  after 17 of 40 fits. All 40 scores matched. Including process startup,
  the restart finished sooner in two of four comparisons.
- Use `cargo xtask weight-repeat` to [run one executable in both slots](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/sample-weights.md#does-launch-order-change-the-result).
  `cargo xtask profile-summary` now shows the first-to-second launch
  ratio alongside the build comparison for balanced, seeded runs.
  The earlier Linux slowdown with repeating SGD weights did not repeat.

### Changed

- `SimpleImputer` fitted means faster in 130 of 132 paired runs across
  [three CSR layouts](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/research/impute-storage.md#what-happens-when-csr-stores-more-readings).
  All statistics and fills matched the corrected baseline. The dense
  row-major control lost 15 of 22 macOS pairs
  ([#472](https://github.com/dmoliveira/scikit-learn-in-rust/issues/472)).
- `DBSCAN` skips candidates when a gap between magnitudes strictly
  exceeds the radius. On the [boundary example](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/research/dbscan-9808ff5e/README.md)
  this cut the candidate count from 912,050 to 4,800. Single-axis CSR
  fits got slower on both hosts. Replay both with `cargo xtask dbscan-summary --gap`.

### Fixed

- Dense `SimpleImputer` now uses the same compensated mean as CSR.
  For `[1e15, 1, -1e15, NaN]` the fill is `1/3` instead of `0.3125`.
  [Refit to update a saved mean](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/fitted-state.md#can-the-choice-of-storage-change-a-mean).
- Histogram boosting now rounds the sampled feature count up and uses
  [the integer seed's separate feature stream](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/sample-weights.md#which-four-columns-can-the-stump-see).
  Refit models using `max_features < 1.0` to use the corrected draws.
  With `None` or a shared `RandomState`, each fit now consumes
  [two bounded draws](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/sample-weights.md#which-draw-belongs-to-the-next-fit),
  even at full width. This can change a later fit sharing the stream.
  Rust can replay the pair with `HistBoostingSeeds` and `fit_with_seeds`.
- The [forecast replay](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.8.0/docs/streams/replication.md#does-saving-one-bike-of-error-in-twenty-forecasts-count-as-a-win)
  keeps paired errors exact through resampling. A tie at the practical
  threshold could previously count as a win.
- The [evidence viewer](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/)
  now rejects conflicting experiment settings instead of choosing the
  first value. Retry a failed report without losing your filters.
- [Playbook checks](https://github.com/dmoliveira/scikit-learn-in-rust/issues/453)
  retry once with a fresh Chrome profile if the browser stays alive but
  never opens DevTools. An early exit or failed check still stops the run.

### Known limits

Impute NaNs before clustering. Category encoders still require dense
input. Large cancelling values can give different means from scikit-learn:
with `±1e16` in the example above, Rust retains the unit and the
reference loses it. For repeated sparse coordinates, the DBSCAN binding
sums small integers in float64 to avoid overflow in the original dtype.

Thanks to @wevonosky for the sparse input and parameter reports in
[#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162) and
[#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).
This experimental, community-driven release includes AI-assisted work,
independent numerical checks and a Lean proof of the strict gap rule.

## 0.7.0 — 2026-12-17

Which rows shaped a prediction, and which rows judged it? Try changing
[one sensor reading from 5 to 12](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/ridge-cv.html#result-ridge-cv-14).
The fitted prediction moves from 4.92 to 6.94. Leave that row out and
the prediction stays at 4.89. This release lets you trace rows through
pipelines, check a chart against an independent calculation and replay
the measurements behind a performance claim.

**Upgrading:** For a fixed number of bootstrap draws, pass an integer
`max_samples`. A fraction now uses the signed weight total **after**
global class balancing. Reversing all signs preserves the probabilities
but can reduce a fractional draw count to one. If your application
requires nonnegative weights, check them before fitting.

### Added

#### Training and evaluation

- Route training arguments to a Python `Pipeline` step with
  `ridge__sample_weight` and choose evaluation weights separately with
  `score(..., sample_weight=...)`. Compare [three scores on six rows](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/contracts.md#which-rows-count-toward-the-score).
  Rust also exposes `accuracy_score_with_sample_weight`.
- Inspect [fitted column slices](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/lineage.md)
  in Rust and Python. Restore original column order or request a mask of
  unrecoverable values. Rust `Rows::fit_resample` keeps validation rows
  out of training selections.
- Use Rust `model_selection::panel` to [predict for returning or unseen groups](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/panel.md)
  after a label delay. Trace each forecast to its fold and row, check
  group balance and score one-vs-rest `ClassificationStats::specificity`.
- Rust `RandomForest` and `ExtraTrees` classifiers and regressors expose
  `fit_with_sampling` for fractional bootstrap sizes. It returns the fitted
  model and the [number of draws per tree](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/sample-weights.md#can-negative-weights-draw-a-tree).
- Measure binary `expected_calibration_error` in Rust using uniform or
  equal-frequency bins. [Change the bin count](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/calibration-gap.html)
  to see why two bad forecasts can score zero.

#### Experiments you can replay

- Follow **Reproduce this result** from any of the 15 notebook charts to
  a checked table. Run `cargo xtask notebooks`, then `cargo xtask notebook-check`
  to compare [288 settings with Python](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/anchors.md).
  Three examples also show where a Lean proof stops and a Rust test begins.
- Explore [fit and prediction costs](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/performance.md)
  across image and linear workloads. Use `cargo xtask curve-summary` offline
  to see [when prediction repays a slower fit](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/BENCHMARKS.md#how-many-prediction-batches-repay-a-slower-fit).
  Add `--rss` to compare memory by phase.
- Follow a held-out house with `cargo xtask forest-replay 1081`.
  [Two archived forests](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/curves-e3e5f13/README.md#replay-the-trees)
  agree on every training leaf yet differ on 22 test predictions. Rust
  traces the difference to tied cuts.
- [Turn a cloud of points 45°](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/rotations.md)
  and count the false alarms. Compare axis and oblique tree cuts on the
  same data, then trace seven paths that changed near a cutoff.
- [Test histogram boosting on duplicated predictors](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/permutation.md).
  Moving one age column can cost nothing even when moving both raises
  held-out log loss. Run `cargo xtask permutation` on cached Adult data
  and synthetic controls. Use `--check` to refit and verify a report.
- Run `cargo xtask movie-ranking` to [rank future MovieLens likes](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/ranking.md)
  against the full training catalogue. Compare top-ten hits, coverage and
  query time for users with and without a previous like. Use `--check` to
  [compare recorded pairs offline](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/ranking.md#check-the-pairs-offline)
  or `--replay` to recompute the rankings from the cached ratings.
- Compare [missing ratings with observed zeros](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/masked.md)
  with `cargo xtask masked-nmf`. Ignoring gaps helped on 1,501 held-out
  ratings, but a simpler user-and-movie bias model won all five fits.

### Changed

- Weighted power-zero Tweedie deviance skips divisions for zero weights
  on packed vectors. It won [81 of 88 matched timing pairs](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/sample-weights.md#can-a-masked-row-still-overflow)
  across Linux and macOS. Excluded rows still require finite values.
- `SGDRegressor` uses a [faster ordered pass](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/sample-weights.md#when-does-an-ordered-sgd-pass-help)
  for packed dense rows with squared loss, a constant learning rate,
  no averaging and optional L2 decay. Zero-weight rows still advance
  the learning clock ([#421](https://github.com/dmoliveira/scikit-learn-in-rust/issues/421)).

### Fixed

- Python `Pipeline` exposes the final step's supported responses by name.
  Scikit-learn scorers can select the right binary probability or margin.
  Cloning also preserves subclass constructor settings
  ([#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167)).
- Python `RidgeClassifier`, `LogisticRegression` and `accuracy_score`
  preserve distinct integer labels beyond `2**53`, including comparisons
  between signed and unsigned arrays.
- Binary isotonic fits with unit weights pool event counts before taking
  the mean. This keeps an [exact 25% forecast on the bin boundary](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/research/calibration.md#when-does-the-last-digit-change-the-score).
- `Lasso` and `ElasticNet`, including joint fits and cross-validation,
  now accept [weights of either common sign](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/sample-weights.md#what-if-every-weight-changes-sign).
  Reversing every weight leaves predictions unchanged. Python treats a
  finite scalar as unweighted. A vector of zeros or mixed signs still
  raises an error ([#154](https://github.com/dmoliveira/scikit-learn-in-rust/issues/154)).
- Python `HuberRegressor` accepts a [positive scalar weight](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/sample-weights.md#does-a-uniform-weight-change-a-huber-fit)
  like a constant vector. If a convergence warning stops a refit, the
  previous scale, outlier flags and diagnostics stay with the fitted
  model ([#415](https://github.com/dmoliveira/scikit-learn-in-rust/issues/415)).
- `PoissonRegressor`, `GammaRegressor` and `TweedieRegressor` now accept
  [weights of either common sign](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.7.0/docs/sample-weights.md#when-does-a-perfect-fit-maximize-the-loss)
  for training and D². Python `fit` and `score` also accept a finite
  nonzero scalar ([#420](https://github.com/dmoliveira/scikit-learn-in-rust/issues/420)).
- Python regression trees, forests and gradient boosting accept scalar
  sample weights. Bootstrapped forests accept weights of either common
  sign. Fractional `max_samples` uses the signed sum after global class
  balancing and can give just one draw. Use an integer to fix the count
  ([#427](https://github.com/dmoliveira/scikit-learn-in-rust/issues/427),
  [#430](https://github.com/dmoliveira/scikit-learn-in-rust/issues/430)).
- Forest sampling rescales extreme weight totals to avoid overflow and
  preserve small draw intervals when accumulating probabilities
  ([#432](https://github.com/dmoliveira/scikit-learn-in-rust/issues/432)).

### Known limits

Direct trees and boosting require nonnegative effective weights. Rust
and scikit-learn use different random streams for some tree samplers.
The deviance benchmark also found a [slower Linux SGD control](https://github.com/dmoliveira/scikit-learn-in-rust/issues/439)
with repeating weights. Its cause is still under investigation.

Thanks to @wevonosky for the weight and parameter reports in
[#154](https://github.com/dmoliveira/scikit-learn-in-rust/issues/154) and
[#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).
This experimental, community-driven release includes AI-assisted code,
worked examples and independent numerical checks.

## 0.6.0 — 2026-12-17

If you train on sparse or incomplete data, try
`StandardScaler(with_mean=False)`. An absent entry counts as zero,
a stored NaN stays missing, and you can resume with a dense batch.
Nine more fitted transforms can travel to another Python worker.
See [what a worker needs to remember](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/fitted-state.md#where-is-zero-for-a-new-query)
to center a single query correctly.

**Upgrading:** `StandardScaler.n_samples_seen_` can be a vector when
columns have different numbers of observations. Use the count for the
column you're inspecting. To reject negative SGD weights, check them
before calling `fit` or `partial_fit`.

### Added

- Python `StandardScaler` accepts `copy`, `with_mean` and `with_std`.
  Scale dense columns while keeping zero fixed, or center without changing
  units ([#335](https://github.com/dmoliveira/scikit-learn-in-rust/issues/335)).
- Python `StandardScaler` and Rust `ObservedStandardScaler` skip NaNs per
  feature and keep [sparse zeros](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/scaling.md#is-an-empty-sparse-cell-a-missing-reading)
  with centering disabled. Resume mixed dense and sparse batches after reload
  ([#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162)).
- Use Python `LinearRegression(positive=True)` or Rust `solve_positive`
  for dense least squares with nonnegative slopes and a free intercept.
  Each target can use different columns. See the [constant-column comparison](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/tests/test_robust.py)
  for a case where the intercept can differ ([#337](https://github.com/dmoliveira/scikit-learn-in-rust/issues/337)).
- Python `DummyClassifier` supports all five prediction strategies.
  `DummyRegressor` adds quantiles, fixed constants and `return_std`.
  Both accept sample weights, multiple targets and sparse features
  ([#338](https://github.com/dmoliveira/scikit-learn-in-rust/issues/338)).
- Python `GaussianNB` accepts `priors`, `var_smoothing` and sample weights.
  `partial_fit` smooths each incoming batch as in the
  [reference comparison](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/tests/test_gaussian_nb.py).
  Predictions keep a positive variance floor for constant features
  ([#339](https://github.com/dmoliveira/scikit-learn-in-rust/issues/339)).
- Use [signed sample weights](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/sample-weights.md#do-opposite-sgd-steps-cancel)
  in dense and sparse `SGDRegressor`, `SGDClassifier`, `SGDOneClassSVM`
  and Python `Perceptron` updates. Python also accepts a single weight
  for the batch ([#154](https://github.com/dmoliveira/scikit-learn-in-rust/issues/154)).
- With `full`, Python `SVC` and `LinearSVC` accept `class_weight="balanced"`
  or a dictionary keyed by the original labels. As in scikit-learn, `NuSVC`
  exposes `class_weight_` without changing its fixed-mass fit. It also accepts
  `decision_function_shape` and `break_ties`. `LinearSVC` adds `dual` and
  `multi_class` ([#340](https://github.com/dmoliveira/scikit-learn-in-rust/issues/340)).
- Python `FastICA` passes the full projection and `fun_args` to a callable
  `fun` in both parallel and deflation modes
  ([#341](https://github.com/dmoliveira/scikit-learn-in-rust/issues/341)).
- Inspect [paired outputs for ten estimators](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/reliability/README.md)
  in the evidence viewer. Compare direct and pipeline checks, swap forest
  bootstrap counts, or change one row's weight or the Ridge penalty. Share
  the recorded inputs, settings and source revision with a link.
- Follow column names through a fitted [Python pipeline](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/model_selection.md)
  with `get_feature_names_out()`. Names follow the fitted remainder,
  dropped categories, retained imputer values and missing-value flags.
  Use `feature_name_combiner` to name one-hot indicators and
  `feature_names_out` to name the results of a `FunctionTransformer`.
- Fit `NearestNeighbors` on [sparse documents](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/fitted-state.md#what-is-the-nearest-document-to-an-unseen-word)
  and query with sparse or dense rows. Exact Euclidean and Manhattan
  scans keep zero-distance edges, including after a reload.
- Compare four [forecast methods](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/streams/replication.md)
  on the same answered questions in three recordings. Explore both horizons
  and transitions, replay delayed labels with River and verify the paired
  errors offline with `cargo xtask streams verify`.
- Start a [daily recorder](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/streams/README.md#how-do-i-record-a-utc-day)
  before midnight with `cargo xtask streams capture --utc-day YYYY-MM-DD --output DIR`. It keeps
  polls in their UTC slots and reports counts during collection.
- Append missing-value flags in training column order with Python
  `SimpleImputer(add_indicator=True)` or Rust `SimpleImputer::fit_with_options`.
  A column dropped because every training value was missing still gets a flag.

### Changed

- Dense quantile transforms reuse each feature's landmarks across a block
  of rows. The inverse checks the fitted ranks before using a direct lookup.
  In a four-thread run on one million rows at 1,000 uniform landmarks,
  median inverse time fell from 119.48 to 63.64 ms. The selected build
  was slower in five of the 80 paired measurements across that run.
  See the [timings and rounding example](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/BENCHMARKS.md#how-much-does-the-quantile-grid-matter).

### Fixed

- Python `KernelPCA`, `Nystroem` and `SparsePCA` keep their
  [fitted coordinates](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/fitted-state.md#how-many-coordinates-should-a-worker-return)
  and feature names through `deepcopy`, pickle and joblib.
- `RBFSampler`, `SkewedChi2Sampler`, `PolynomialCountSketch` and
  `KernelCenterer` now preserve sampled features and
  [training means](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/fitted-state.md#where-is-zero-for-a-new-query)
  across Python copies and worker restarts ([#400](https://github.com/dmoliveira/scikit-learn-in-rust/issues/400)).
- The fitted `indicator_` on `KNNImputer` and `IterativeImputer` now selects
  flags from `np.isnan(query)` instead of returning all false. A standalone
  `MissingIndicator` still takes the raw `query`.
- Python `RidgeClassifier` and `RidgeClassifierCV` now reject complex
  inputs before casting, warn on single-column targets and accept
  [scalar sample weights](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/tests/test_ridge.py).
- The evidence guide on GitHub now opens the
  [interactive results](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=linear_model.RidgeClassifier)
  with the example's settings selected
  ([#408](https://github.com/dmoliveira/scikit-learn-in-rust/issues/408)).
- Python `QuantileTransformer` and `PowerTransformer` now keep their
  [fitted mappings](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.6.0/docs/fitted-state.md#which-rank-does-a-tie-get)
  through `deepcopy`, pickle and joblib, including inverse transforms.

### Known limits

Use the same package version in every worker. Each fitted step needs its
own save support. The [evidence viewer](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/)
distinguishes a direct comparison from a check of a larger pipeline.
For the remaining constructor options, run `cargo xtask api-gaps`.

Thanks to @wevonosky for the weight, persistence, input and parameter
reports in [#154](https://github.com/dmoliveira/scikit-learn-in-rust/issues/154),
[#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161),
[#162](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162) and
[#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).

## 0.5.0 — 2026-12-16

If you save a pipeline, you can now recover the same vocabulary, tree
leaves and projection axes in another process. Try [swapping two words](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/fitted-state.md#what-if-the-columns-trade-places)
to see why matching the number of columns alone isn't enough.

**Python migration:** `RandomTreesEmbedding` now returns SciPy CSR.
Set `sparse_output=False` before fitting for dense output. Use
`n_features_out_` for the embedding width; `n_outputs_` now counts
responses. `StackingRegressor` uses `RidgeCV` by default. Pass your
previous final estimator explicitly to keep its behavior.

### Added

- Run `cargo xtask api-gaps` for the pinned parameter and naming inventory,
  or `cargo xtask api-gaps neighbors` for one family.
- Use `get_feature_names_out()` on six one-to-one preprocessors, eleven
  selectors and both mini-batch dictionary and sparse PCA models. Names
  follow the fitted columns, including repeated input labels
  ([#331](https://github.com/dmoliveira/scikit-learn-in-rust/issues/331)).
- Name neighbor graph columns, fitted projections, isotonic responses,
  TF-IDF columns and [polynomial terms](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/polynomial.md).
  `PolynomialFeatures(order="F")` produces Fortran-contiguous dense output
  ([#333](https://github.com/dmoliveira/scikit-learn-in-rust/issues/333)).
- Save or copy fitted text, dictionary and polynomial transforms. Keep
  [the original column order and term weights](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/fitted-state.md#what-if-the-columns-trade-places)
  when sending a pipeline to another process.
- Choose `norm`, `use_idf`, `smooth_idf` and `sublinear_tf` in both TF-IDF
  estimators. With `use_idf=False`, a sparse count matrix needs no
  per-column weight table. In Rust use `TfidfOptions` and `fit_with_options`.
- Read [paired benchmark ratios and intervals](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/BENCHMARKS.md#comparing-two-native-builds)
  with `cargo xtask profile-summary`. The Rust summary checks the recorded
  worker order before resampling two-round blocks.
- Check [which forecasts cross midnight](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/streams/README.md#which-day-gets-the-answer)
  with `cargo xtask streams calendar`. Compare daily polling coverage,
  missing answers and repeat-last errors across completed recordings.
- Speed up [exact nearest neighbors on byte-valued batches](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/byte-neighbors.md).
  The digits comparison checks every returned neighbor, distance and vote
  against a full sort on Apple Silicon and Linux x86-64. For
  [pixels divided by 255](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/pixel-neighbors.md),
  a rounded distance can still break an integer tie.
- Choose [Manhattan or Euclidean distance](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/fitted-state.md#can-one-setting-reverse-the-nearest-neighbor)
  for dense `NearestNeighbors`. Saved searches keep their fitted distance.
- Reuse a [scaled Rust classifier](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/model_selection.md#when-is-a-label-not-enough)
  in one-vs-rest and voting with `WithResponses`. Voting and stacking can
  also fit dense regressors through `regressor_trainer`.
- Use [dense Rust regression pipelines](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/model_selection.md#which-neighbor-gets-closer-after-scaling)
  inside multioutput regression, voting and stacking. Nearest neighbors,
  trees and forests work as final steps. Wrap fit closures in `RegressorStep`.
- [Trace two forest predictions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/forest-draws.md)
  after matching the bootstrap draws. On the published split, closer
  agreement with scikit-learn came with a higher test error.
- Fit `MaxAbsScaler`, `MinMaxScaler` and `RobustScaler` on observed
  values when some readings are NaN. See how [an all-missing batch](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/fitted-state.md#can-one-missing-batch-change-the-next-answer)
  affects the next update after a restart.
- Use `MaxAbsScaler` with [sparse inputs](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/fitted-state.md#does-an-absent-pixel-change-the-scale)
  in Rust and Python. Mix dense and CSR batches after a reload and scale
  sparse one-hot columns without filling in the zeros.
- Save or copy fitted `PCA`, `TruncatedSVD`, `NMF`, `FastICA` and
  `FactorAnalysis` in Python. `IncrementalPCA`, `MiniBatchNMF` and
  `LatentDirichletAllocation` can also resume training. Try [two identical
  dictionaries that learn differently](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/fitted-state.md#can-identical-dictionaries-learn-differently).
- Save or copy fitted decision trees, extra trees and their forests for
  classification and regression. `apply` keeps the same leaf IDs, and
  [out-of-bag counts distinguish a zero from a missing vote](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/fitted-state.md#when-does-zero-mean-no-votes).
- Save or copy fitted covariance estimators, discriminant classifiers,
  `KernelRidge` and `IsotonicRegression` in Python. Resume `LedoitWolf`
  and see [why equal covariance matrices can lead to different updates](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/fitted-state.md#what-can-a-covariance-matrix-hide).
- Python stacking accepts `passthrough`, `cv="prefit"`, sparse inputs,
  dropped members and [bounded parallel fits](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/bounded-folds.md#python-job-limits).
  Inspect the fitted columns with `get_feature_names_out()` or select a
  classifier response with `stack_method`
  ([#334](https://github.com/dmoliveira/scikit-learn-in-rust/issues/334)).
- Python `TunedThresholdClassifierCV` can [tune decision margins and report scores for each cutoff](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/model_selection.md#can-reversing-a-threshold-list-change-the-winner).
  Use `cv="prefit", refit=False` to tune an existing classifier on a separate holdout.
- Trace [which tree owns a column](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/examples/anomaly_forest.md#which-tree-owns-column-three)
  in `RandomTreesEmbedding`. Python now exposes `apply` and `get_feature_names_out()`
  in the default build. Rust exposes `columns()` and `apply_nodes()`.
- Fit, copy and reload `IsolationForest` in the default Python build.
  Rust and Python keep [missing readings distinct from sparse zeros](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/examples/anomaly_forest.md#can-a-missing-reading-be-an-outlier).

### Changed

- Python help and `inspect.signature` list the supported tree, forest
  and gradient boosting parameters with their defaults
  ([#330](https://github.com/dmoliveira/scikit-learn-in-rust/issues/330)).
- `StackingRegressor` defaults to `RidgeCV` for its final fit.
- Python `RandomTreesEmbedding` returns SciPy CSR by default, with one
  entry per tree per row. Pass `sparse_output=False` **before fitting** for
  the previous dense NumPy result. Input is still dense. For the number
  of leaf columns use `n_features_out_` instead of `n_outputs_`, which
  counts forest responses and is 1.

### Fixed

- `AdditiveChi2Sampler` keeps feature names and transformed columns
  aligned after `set_params`. It also works in a [frozen pipeline](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/tests/test_kernels.py)
  before fitting.
- Python `RandomTreesEmbedding` accepts a fractional `min_samples_split`,
  rounded up against the training size. Changing `sparse_output` takes
  effect on the next successful fit
  ([#375](https://github.com/dmoliveira/scikit-learn-in-rust/issues/375)).
- Python `ColumnTransformer` now fits an estimator passed as `remainder`
  instead of silently dropping unselected columns. Empty selections are skipped
  ([#321](https://github.com/dmoliveira/scikit-learn-in-rust/issues/321)).
- With unequal sample weights, `RandomForestClassifier` and `ExtraTreesClassifier`
  now balance by class weight totals. `class_weight="balanced_subsample"`
  balances each tree’s own draw. [Reference comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/tests/test_forest.py)
  check the unbagged result; individual bootstrap draws can differ
  ([#322](https://github.com/dmoliveira/scikit-learn-in-rust/issues/322)).
- `StackingClassifier` now uses [one probability column per binary member](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/model_selection.md#can-a-redundant-probability-change-a-prediction)
  in training and prediction. It prefers decision scores over hard
  predictions when probabilities are unavailable
  ([#323](https://github.com/dmoliveira/scikit-learn-in-rust/issues/323)).
- Python stacking now [selects training columns for each member](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/tests/test_stacking.py)
  that uses a precomputed kernel or distance matrix. Other members and
  passthrough features keep all columns.
- Python searches and threshold tuning now [slice precomputed kernels by training columns](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/model_selection.md#which-row-won-the-search).
  `KernelRidge(kernel="precomputed")` also works in scikit-learn
  cross-validation, including after `set_params`.
- Python threshold classifiers can now [use the refitted winner of a grid or randomized search](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/docs/model_selection.md#which-row-won-the-search).
- Python `TunedThresholdClassifierCV` can tune a classifier on [sparse data](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162).
- Python `GridSearchCV` and `RandomizedSearchCV` now [keep sparse features
  sparse](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162) through
  validation and refit. For unsupervised models, you can omit `y` in `fit` and `score`.
- Before generating files, `cargo xtask` checks whether a shared Cargo
  target supplied a command built from different launcher sources
  ([#370](https://github.com/dmoliveira/scikit-learn-in-rust/issues/370)).

### Known limits

Save and restore with the same package version. Every fitted step must
support the operation. The pinned inventory checks names, not all accepted
values. The [TF-IDF comparison](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.5.0/BENCHMARKS.md#what-does-configurable-tf-idf-cost-on-sparse-counts)
found faster fits but mixed transform times.

Thanks to @wevonosky for the fitted-state and parameter reports in
[#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161) and
[#167](https://github.com/dmoliveira/scikit-learn-in-rust/issues/167).

## 0.4.0 — 2026-12-16

You can now save or copy **24 more fitted Python estimators** with
`pickle`, `joblib` or `copy.deepcopy`. Try the [three readings 1, 1, 4](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/docs/fitted-state.md#which-neighbor-is-me):
after a restart, each duplicate still finds the other as its nearest neighbor.

### Added

- Save fitted numeric pipelines with imputation, variance selection and
  robust scaling. `MinMaxScaler` and `MaxAbsScaler` can also resume
  training after a reload. See [what a scale of one can hide](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/docs/fitted-state.md#what-does-a-scale-of-one-mean).
- Save or copy fitted `LabelEncoder`, `LabelBinarizer`, `MultiLabelBinarizer`,
  `OrdinalEncoder` and `OneHotEncoder` in Python pipelines. The fitted
  vocabulary preserves class order, missing codes and the meaning of
  [empty indicator blocks](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/docs/fitted-state.md#what-does-an-empty-indicator-block-mean).
- Return a fitted neighbor index from a joblib worker. Searches, classifiers,
  regressors and graph transformers keep row IDs. Local outlier scores,
  kernel densities, class centroids and learned neighborhood projections
  also survive a restart. Run `cargo xtask reference neighbor_restart_reference`
  to compare restored Rust searches with scikit-learn.
- The [benchmark index](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/BENCHMARKS.md)
  links the seven reference workloads, larger datasets and paired builds.
  `fitted_copy` can trace repeated loads and compare them with deep copies
  or plain buffers. `cargo xtask profile-summary` reports how much memory
  changed since the first reading.

### Changed

- Python reads fitted records directly from a byte slice. After 128 loads
  and drops of a [1,024-feature Ridge](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/BENCHMARKS.md#how-much-does-the-new-ridge-reader-save),
  median peak RSS on the next load fell from 574.69 to 94.51 MiB.
  Later loads took 12.57 → 4.45 ms. Narrow peaks varied.
- Ridge and neighbor searches use the saved matrix length to plan an
  initial allocation of at most 8 MiB. In [matched neighbor reloads](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/BENCHMARKS.md#what-does-one-extra-training-row-cost),
  all 24 pairs at 64 features used less peak memory and loaded faster.
  At 4 features, 8 of 12 pairs loaded more slowly.

### Fixed

- Python encoders preserve [raw bytes and Boolean categories](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/tests/test_reference.py)
  on inverse transform. Mixed label lists and public vocabularies keep
  adjacent large integer IDs distinct when combined with floats.
- `cargo xtask` now checks the active worktree when multiple checkouts
  share a build directory. A reused executable could previously read the
  other checkout's proofs and evidence or write release notes there.

### Known limits

Use the same package version to save and restore. Every fitted step in
a pipeline must [support the operation](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/docs/fitted-state.md#resume-a-fitted-python-model).
Thanks to @wevonosky for reporting the failed saves and worker returns
in [#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161).

## 0.3.0 — 2026-12-16

You can now pause a training stream, save the fitted model and give it
the next batch after a restart. Try the [three-point Ridge example](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/docs/fitted-state.md):
two lines that make the same prediction today learn different things
from the same new observation.

### Added

- Python `pickle` and `joblib` can save fitted `Ridge`, `StandardScaler`,
  `GaussianNB`, `SGDRegressor`, `SGDClassifier`, `SGDOneClassSVM`,
  `Perceptron` and `MiniBatchKMeans`. Incremental fits keep the state
  needed by the next update.
- `BernoulliNB`, `MultinomialNB`, `ComplementNB` and `CategoricalNB`
  resume from counts. Even [unused category codes](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/docs/fitted-state.md#does-an-unused-category-matter)
  can affect the next prediction.
- Restore fitted linear and logistic models for prediction. `KMeans`
  and `BisectingKMeans` preserve their [routes and distances](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/docs/fitted-state.md#why-save-the-intermediate-centers).
  A fitted pipeline or search can be saved when every component supports it.
- Rust's `serde` feature checks dimensions and fitted state when
  loading `MultiLinearModel`, `RidgeDecision`, `LogisticModel`,
  `SgdOutlierFit`, `Clusters`, `BisectingClusters`, `DiscreteModel`
  and `CategoricalModel`.

### Changed

- `copy.deepcopy` copies supported Rust models directly. It beat saving
  and restoring in all [18 Ridge comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/BENCHMARKS.md#does-copying-a-fitted-model-need-a-file-format)
  in each of two runs. At 1,024 features the second run measured
  22.39 → 0.22 ms per copy.

### Fixed

- Extension benchmarks now hash and install libraries in 64 KiB chunks.
  With this change, the [wide pickle control](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/BENCHMARKS.md#can-importing-a-library-change-the-memory-result)
  had three higher and three lower memory peaks. The narrow loads still
  used more extra memory. `cargo xtask profile-summary` shows starting
  RSS, and `fitted_copy --split-pickle` measures saves and loads separately.

### Known limits

Use the same package version to save and restore. For incremental Ridge,
start with `partial_fit` on dense, unweighted, single-target data.
Keep `fit_intercept=True` and use a finite, positive `alpha`.
Other model families are still being added. Thanks to @wevonosky for
the examples in [#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161).

## 0.2.0 — 2026-12-16

If you're comparing models, you can now see which folds decided the
winner. Try the [four-row tie](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.2.0/docs/model_selection.md#which-row-won-the-search)
and look up `cv_results_["params"][best_index_]` on a fitted search.
When repeating an older search, check the selected parameters again:
ties and distribution draws can select a different model.

### Added

- Rust's [`model_selection::k_fold`](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.2.0/docs/model_selection.md#how-many-indices-does-a-fold-need)
  yields one ordered pair at a time. Clone the iterator to replay the
  remaining folds or skip ahead with `nth`.
- Python `GridSearchCV` and `RandomizedSearchCV` now show individual
  fold scores, masked parameter columns, timings and the winning row
  even when `refit=False`. Read `mean_test_score` as a NumPy array;
  use `.tolist()` if you need a list.

### Changed

- Python regression searches with integer `cv` now build indices on
  demand. With the new results table, peak memory fell in all four
  [20-fold comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.2.0/BENCHMARKS.md#what-does-reporting-every-fold-score-cost)
  on 200,003 rows. Two searches ran faster and two ran slower.

### Fixed

- Python grid search sorts parameter names before breaking ties.
  Both searches warn and select the first candidate when every mean
  score is NaN. Empty candidate lists fail before training
  ([#299](https://github.com/dmoliveira/scikit-learn-in-rust/issues/299)).
- Python `RandomizedSearchCV` now advances a shared NumPy stream by
  the actual draws and passes it to distributions in sorted key order.
  Searches using `rvs` may select different candidates with the same
  seed ([#301](https://github.com/dmoliveira/scikit-learn-in-rust/issues/301)).

### Known limits

The Python result table covers a single score per fold. User-supplied
splitters still need a snapshot of their indices so each candidate sees
the same rows, even when the splitter can only run once.

## 0.1.1 — 2026-12-16

This patch speeds up clustering on narrow tables and fixes Python fits
that could change a model you were still using. To try it, follow
[one HDBSCAN edge](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.1/docs/sparse-distances.md#when-can-hdbscan-skip-an-edge)
or see [why a rejected fit used to change target units](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.1/docs/scaling.md#can-a-failed-fit-change-the-units).

### Changed

- HDBSCAN can skip edges on narrow dense Euclidean inputs. In the
  [paired study](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.1/BENCHMARKS.md#can-we-skip-edges-without-changing-the-tree),
  all 24 fits ran faster than v0.1.0 with identical labels and memberships.
  Extra fit memory rose in 23 pairs.

### Fixed

- Python `TransformedTargetRegressor` keeps predictions in their original
  units after a rejected fit and preserves one-column targets
  ([#291](https://github.com/dmoliveira/scikit-learn-in-rust/issues/291)).
  Supply a transformer or both `func` and `inverse_func`. Use an explicit
  identity function for a direction you want to leave unchanged.
- Pipelines, column transformers and feature unions now preserve a frozen
  step's training statistics. Call `transform` or `predict` on the frozen
  step instead of a combined training method
  ([#293](https://github.com/dmoliveira/scikit-learn-in-rust/issues/293)).
- Searches, selectors, multioutput models and one-vs-rest classifiers can
  train from fitted templates without overwriting them. A rejected refit
  preserves the original class labels and output models
  ([#295](https://github.com/dmoliveira/scikit-learn-in-rust/issues/295)).

### Known limits

Equal-weight edges can still give different HDBSCAN noise assignments
from scikit-learn. Reusing a Python model's settings does not save its
fitted state. See [#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161)
for `pickle` and `joblib` support.

## 0.1.0 — 2026-12-16

This first source release gives learners a fixed starting point for
repeating an experiment. Try the [interactive playbook](https://dmoliveira.github.io/scikit-learn-in-rust/),
then run `cargo run --locked --release --example stream` from the `v0.1.0`
checkout. If you used an earlier development snapshot, check the new
checkpoint limit and the `full` import migration below.

### Added

- Explore 106 lessons, 14 animated Rust notebooks and 71 interactive 3D
  models. The [evidence dashboard](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/)
  shows which examples have independent checks.
- Train, score and update models from CSV with `cargo ml`. The traffic
  exercise scores each forecast before using the answer for training.
- Compare rolling and expanding training windows with `walk_forward`.
  Measure the gap between predicted probabilities and observed frequencies
  with `BinaryCalibration::mean_absolute_gap()`.
- Run `cargo xtask profile-hdbscan` to compare clustering time, memory,
  noise and memberships on the same generated points.

### Changed

- Python trees, forests and K-means default to `random_state=None`.
  Pass an integer such as `0` to repeat a fit.
- The CLI limits each model checkpoint to 64 MiB. For larger files, pass
  `--max-checkpoint-bytes 134217728` on each command to allow 128 MiB.
- `PolynomialFeatures` now builds its exponent table when you read
  `powers_`. Fitting wide sparse inputs uses less memory; repeated reads
  can take longer.

### Removed

- The `full` feature no longer brings conflicting FerroLearn names into
  native modules. To keep the older tree implementation, use
  `tree::backend::DecisionTreeClassifier`. See the
  [import migration table](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.0/docs/coverage.md#migrating-a-full-import).

### Fixed

- `LabelEncoder` and `LabelBinarizer` accept one-shot iterators and keep
  distinct unsigned integer IDs above `2**63` separate.
- A rejected chain refit leaves the previous model usable. Cross-validation
  also preserves earlier splits when a generator reuses its index buffers.
- Tied search scores share a rank, and `OneVsRestClassifier` picks the
  first maximum when decision scores tie.
- `r2_score` avoids a false perfect score on large batches with `float16`
  predictions and `float64` targets. Thanks to
  [Kadafimuamar](https://github.com/Kadafimuamar) for the tie fixes and
  mixed-precision regression case.

### Known limits

The project is experimental. All 207 estimator paths in the scikit-learn
1.10.0 inventory compile in Rust, but supported options and numerical
results vary. Equal-weight HDBSCAN edges can change which points count as
noise. See the [matched comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.0/BENCHMARKS.md#when-does-hdbscan-disagree).
