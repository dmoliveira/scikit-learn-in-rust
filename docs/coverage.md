# Reading the estimator inventory

An import is just the first check. `cargo xtask catalog` builds a downstream
crate twice: with the default features for `core` paths, then with `full` for
the entire [pinned inventory](estimators.json). Each build checks both
qualified paths and the estimator names after importing all the estimator
modules together. The optional `python` flag
records inclusion in the binding export list. Neither flag checks model
quality. The [evidence viewer](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/)
links individual checks to the exact fixtures and recorded outcomes.

## Native replacements

Run `cargo xtask reference NAME` with the last column below, or omit `NAME`
to run the full independent comparison suite. These are Rust integration
tests using a pinned scikit-learn interpreter. Inputs are dense `f64` unless
specified. **Persistence:** support for incremental updates alone does
not imply a reloadable model. With `serde`, [SGD regression](streams/README.md#resume-an-online-model),
[SGD classification](streams/online.md#7-what-survives-a-restart)
and [one-class SGD](../benchmarks/tests/continuation_reference.rs)
can resume from a checked fitted state, including the averaging counters.
`MiniBatchClusters` can also resume; `Clusters` and `BisectingClusters`
retain their [prediction routes and distances](fitted-state.md#why-save-the-intermediate-centers).
`DiscreteModel` and `CategoricalModel` resume with the original counts
and [reserved category widths](fitted-state.md#does-an-unused-category-matter).
`MinMaxScaler` and `MaxAbsScaler` resume from [the training extrema](fitted-state.md#what-does-a-scale-of-one-mean).
Both can [clip held-out readings](fitted-state.md#can-the-inverse-recover-a-clipped-reading).
`MinMaxScaler` also accepts a finite, increasing `feature_range`.
`Imputation`, `MissingIndicator`, `NeighborImputation`, `ChainedImputation`,
`VarianceMask` and `RobustScaler` restore their fitted transforms.
The [numeric reference checks](../benchmarks/tests/continuation_reference/numeric.rs)
compare a reloaded three-step pipeline and both incremental scalers on
independent rows with `cargo xtask reference continuation_reference`.
The [encoder checks](../benchmarks/tests/ordinal_reference.rs) rebuild
vocabularies with their original missing and drop rules. A saved
[`neighbors::Index`](fitted-state.md#which-neighbor-is-me) preserves the
training row IDs, rebuilding its search tree when needed.
`Projection`, `NmfModel`, `IndependentSources` and `FactorModel` restore
their fitted coordinates. `StreamingPCA`, `OnlineNmf` and `TopicModel`
can [resume on another batch](fitted-state.md#can-identical-dictionaries-learn-differently).
The [ordered CSV commands](streams/checkpoints/) also save outstanding
questions, their original predictions and the score summaries. The separate
[versioned workflow](native-workflow.md) saves fitted mixed preprocessing
and Ridge together. The other wrappers and solvers below have no such guarantee.

For Python, a fresh estimator template and a saved fitted model serve
different purposes. Searches, selectors, multioutput models, multiclass
reductions, voting, stacking and transformed target regression copy the
constructor settings before training a new model. This also applies to
[pipeline steps supplied in a parameter grid](../tests/test_fitted_templates.py).
To keep an already trained model, use [a frozen step](model_selection.md).
For `deepcopy`, `pickle` and `joblib`, see [which fitted models can
resume](fitted-state.md#resume-a-fitted-python-model). Support depends on
every component in the saved model
([#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161)).

### How can I repeat a randomized fit?

Pass an integer `random_state` between 0 and 2³²−1. In Python the default
for trees, forests, K-means and the spectral estimators is now `None`.
If an example relied on getting the same fit each time, pass `0` explicitly.
The [constructor check](../tests/test_estimator_protocol.py) compares the
scalar defaults shared with scikit-learn 1.10.0, including the public
placeholders for deprecated options.

For most seeded native solvers, the Python helper draws one 32-bit
integer from NumPy's global stream for `None`, or from the supplied
`RandomState`. A shared stream advances between fits. The Rust solver
can use a different sequence of draws from scikit-learn. Histogram
boosting takes [two bounded draws per fit](sample-weights.md#which-draw-belongs-to-the-next-fit)
directly from the stream, including at full feature width. Neighborhood
components analysis draws its random start directly from NumPy; an
identity or warm start checks the seed without drawing anything.

`FixedThresholdClassifier` uses a probability of 0.5 if the wrapped
classifier supplies probabilities and a signed margin of zero otherwise.
Set `response_method="decision_function"` to apply a threshold in margin
units even when both responses exist. For a positive label in the first
column, the margin changes sign. An exact tie selects the positive label.

### Reference cases

For `VotingRegressor`, the [bounded fit experiment](bounded-folds.md#does-fitting-more-members-at-once-help)
checks serial agreement and measures the cost of concurrent fits on a dense
matrix. The reference suites below compare against scikit-learn.

| Paths | Options and limits | Sparse behavior | Reference test |
|---|---|---|---|
| CountVectorizer, TfidfVectorizer | [Keep a fixed order or learn a vocabulary](vocabulary.md) from one document stream. Rust offers `VocabularyBuilder`; Python also accepts files and callbacks. [Default word boundaries can differ](../README.md#check-word-boundaries-before-training). | Python defaults to dense, `sparse_output=True` returns CSR. Ignore unknown terms and keep empty rows. Unseen fixed terms can have infinite unsmoothed IDF. | [Training and held-out rows](reliability/runs/vocabulary-62131dc.txt), [cutoff ties, dtypes and checkpoints](../tests/test_vocabulary.py) |
| DictVectorizer | [Restrict and recover named readings](fitted-state.md#can-two-columns-both-be-called-1). Rust accepts numeric records with string keys. Python also preserves typed keys, expands categories and counts repeated tags. | Forward CSR keeps stored zeros and empty rows. Inverse omits zeros. Choose [integer output for large counters](fitted-state.md#can-a-counter-go-up-without-the-matrix-changing). | `dictionary_reference`, [mixed keys and reloads](../tests/test_dict_vectorizer.py) |
| FeatureHasher | [Signed collisions](hashing.md) with no fitted vocabulary. Raw bytes or UTF-8, repeated pairs, optional sign alternation. Python also accepts token rows and categorical values. | Skip zero inputs but store a zero after cancellation. Python casts each occurrence before reducing duplicates. | `hashing_reference`, [streamed inputs and dtype checks](../tests/test_feature_hasher.py) |
| HashingVectorizer | [Word, character or padded word windows](hashing.md#does-a-cancelled-word-still-count-as-present), optional stop words, signs, binary output and normalization. Python adds file decoding and callbacks. [Default word boundaries can differ](../README.md#check-word-boundaries-before-training). | CSR by default in Python. Binary mode retains a hit even when opposite signs cancel. Empty rows remain empty. | `hashing_reference`, [streams, analyzers and precision](../tests/test_hashing_vectorizer.py) |
| PatchExtractor | [Scan or sample per image](patches.md). A count or fraction draws with replacement. Integer seeds restart; a shared `RandomState` continues between calls. | Dense. Channels last, omit a singleton channel. A bare 2D image returns flat rows. | [Every pixel](reliability/runs/patches-3129430.txt), [streams and strided input](../tests/test_patches.py) |
| LabelBinarizer | A binary score must exceed the threshold. For multiple classes the first maximum wins: in `[-2, 0, 0]` the second column wins even if its zero was omitted. | Dense or CSR inverse. Scan stored entries and consider only the first gap as a zero candidate. | [625 sparse patterns](../tests/encoding.rs), [Python round trips](../tests/test_full_coverage.py) |
| MultiLabelBinarizer | Learn a sorted vocabulary or [declare columns](fitted-state.md#can-a-new-column-recover-a-missing-label) with `from_classes` or `classes=`. One indicator per known label. Python warns once per batch about unknowns. | Dense or canonical CSR output. Python accepts scalar keys and tuples of scalars, including signed and unsigned 64-bit IDs. Rust CSR requires nonempty dimensions. | [Sparse reference after reload](reliability/runs/multilabel-d226b46.txt), [one-shot rows and tuple keys](../tests/test_multilabel.py) |
| Normalizer, Binarizer | [When can we skip the zeros?](scaling.md#when-can-we-skip-the-zeros) L1, L2 or maximum absolute norm; strict threshold. Both accept `copy` at construction or transform time in Python. | Dense or CSR. Normalization preserves stored zeros; thresholding requires a nonnegative cutoff and drops zeros. Python binarization also preserves CSC. | `preprocessing_reference`, [copy and dtype checks](../tests/test_row_transforms.py) |
| RobustScaler | [Median and configurable percentile span](scaling.md#can-one-missing-zero-change-a-score), optional normal adjustment. Rust `RobustOptions` or five Python settings. | Dense, CSR or CSC. Skip NaNs, count implicit zeros. Sparse training requires `with_centering=False`. Normal adjustment requires a positive finite normal span. | `preprocessing_reference`, [restarts and precision](../tests/test_robust_scaling.py) |
| Lasso, ElasticNet | [Change of origin](scaling.md#should-moving-the-zero-change-a-slope), positive penalty, optional intercept, [weights of one sign](sample-weights.md#what-if-every-weight-changes-sign), [warm starts](bounded-folds.md#what-does-a-warm-start-keep) and a dual gap per independent target | Dense and CSR. Fully observed columns are centered in place; implicit observations stay sparse. | `coordinate_reference` (dense), `solver_reference` (both), [matrix targets](../tests/test_multi_coordinates.py) |
| MultiTaskLasso, MultiTaskElasticNet | Shared feature selection across responses, with weight-zero rows excluded from centering. Reuse a matrix of slopes with `fit_from` or `warm_start=True`. | Dense and CSR, including a mix of fully observed sensors and sparse indicators | `coordinate_reference`, [warm starts](../tests/test_coordinate_warm.py) |
| SGDRegressor | Single target, [signed sample weights](sample-weights.md#do-opposite-sgd-steps-cancel) across the SGD family, [arithmetic or reference averaging](streams/online.md#which-sgd-average), opt-in Serde for `SgdRegressorFit`. Restore between changes of penalty, intercept and averaging settings. | Dense and CSR; sparse intercept step is 0.01× the dense step | `solver_reference`, `stream_reference`, `continuation_reference` |
| SGDClassifier | Declare all classes before the first online update. Sorted probability columns for log loss and modified Huber; opt-in Serde for `SgdClassifierFit`. The binary compatibility path uses the reference intercept. Multiclass keeps the arithmetic intercept mean. | Dense and CSR batches; borrowed single rows are dense | `online_classifier_reference`, `online_class_updates_reference`, `online_classifier_restart_reference`, `stream_reference`, `continuation_reference` |
| SGDOneClassSVM | Reload `SgdOutlierFit` before and during an averaging pause, change `nu` and freeze the offset; check signed decision scores | Dense → CSR → dense | `solver_reference`, `continuation_reference` |
| GaussianNB | The Rust row stream accepts new classes and smooths over **all** rows seen. Python uses `GaussianBatch` with declared classes, optional priors, sample weights and per-batch smoothing. Both support Serde. | Dense | `online_gaussian_reference`, `stream_reference`, `moment_reference`, [batch comparisons](../tests/test_gaussian_nb.py) |
| BernoulliNB, MultinomialNB, ComplementNB, CategoricalNB | [Declare distinct classes in any order](../benchmarks/tests/declared_classes_reference.rs). Count rows and probability columns use sorted order. Reload before and after [changing the cutoff and smoothing](streams/online.md#what-survives-a-change-of-settings), including older category codes. | Dense and CSR, except dense-only CategoricalNB | `declared_classes_reference`, `continuation_reference` |
| Birch | Existing nodes keep their merge limits. Compare aligned leaf centers and labels across changes of radius and capacity with global clustering disabled. | Dense check; also accepts CSR | `continuation_reference` |
| KernelDensity | [Six normalized Euclidean kernels](sample-weights.md#what-changes-when-a-kernel-has-more-weight), nonnegative weights, fixed or automatic bandwidth and total log likelihood | Dense exact scan. The cosine normalization follows the radial integral, which differs from scikit-learn 1.10.0 in even dimensions | `density_kernels`, `test_density_kernels.py` |
| KMeans, KernelDensity, KNeighborsClassifier | [Frozen traffic prefixes](streams/README.md#five-frozen-models-on-one-road): explicit Lloyd centers, Gaussian density, uniform and inverse-distance three-neighbor votes without a tie at the cutoff | Dense comparison; KMeans also accepts CSR | `sensor_reference` |
| NearestNeighbors | [Euclidean and Manhattan](fitted-state.md#can-one-setting-reverse-the-nearest-neighbor) IDs, distances, closed radii and CSR graphs after reload; [zero edges and cancellation](fitted-state.md#what-is-the-nearest-document-to-an-unseen-word) | [Dense restart](../benchmarks/tests/neighbor_restart_reference.rs): 4,097 training rows × 3 or 33 features, 257 queries, k = 11; [mixed and sparse inputs](../tests/test_sparse_neighbors.py) against brute force | `neighbor_restart_reference`, `test_neighbors.py`, `test_sparse_neighbors.py` |
| KNeighborsClassifier, KNeighborsRegressor, RadiusNeighborsClassifier, RadiusNeighborsRegressor, LocalOutlierFactor | [Euclidean, Manhattan and squared Euclidean](fitted-state.md#can-one-setting-reverse-the-nearest-neighbor) votes, regression, empty balls, training self-exclusion and novelty scores after reload. Python requires dense rows for squared distance. | [Mixed inputs against brute force](../tests/test_sparse_neighbors.py); [several targets on one index](../tests/multi_neighbors.rs); a compressed fit with more than 2³² feature positions | `neighbor_metrics.rs`, `test_neighbor_metrics.py`, `test_sparse_neighbors.py`, `test_multi_neighbors.py`, `sparse_neighbors.rs`, `neighbor_state.rs` |
| KNeighborsTransformer, RadiusNeighborsTransformer | [Why does one neighbor give two edges?](fitted-state.md#why-does-one-neighbor-give-two-edges) Dense, sparse and mixed Euclidean or Manhattan queries; [dense squared distances and search choices](fitted-state.md#can-a-square-root-change-the-winner); CSR connectivity and distance graphs | [Stored edges](../benchmarks/tests/neighbor_restart_reference.rs) on 65,537 features after reload; [duplicate rows and exact zeros](../tests/test_graph_transformers.py). Ball trees, leaf size and job counts are unsupported. | `neighbor_restart_reference`, `test_graph_transformers.py` |
| KMeans, TheilSenRegressor | [NumPy seed boundaries](../benchmarks/tests/seed_reference.rs): centers, labels and held-out regression predictions at 0, 1 and 2³²−1; reject three oversized seeds | CSR Lloyd clustering and dense permutation sampling. Native direct Theil–Sen sampling uses all 64 bits. | `seed_reference` |
| DBSCAN | [Inclusive radius](sample-weights.md#how-far-is-the-border), self counts. [Signed weights](sample-weights.md) can cancel globally or inhibit a nearby core. Reject all-zero vectors. [A common large coordinate can change the reference partition](sample-weights.md#can-a-constant-feature-move-a-cluster). | Dense and CSR features, dense precomputed distances. Python also accepts CSC and COO features. [Imputation and repeated readings](sample-weights.md#can-a-missingness-flag-turn-a-border-point-into-noise) | `sample_weight_reference` (dense), [metric checks](../tests/test_dbscan_metrics.py), [binding checks](../tests/test_cluster.py), [matched study](research/dbscan.md) |
| LogisticRegression | Binary and multinomial L-BFGS, [orthant-wise for L1 and elastic net](../tests/test_linear_model.py). Reuse coefficients with `fit_from` or Python `warm_start=True`. Python accepts `solver="auto"` or `"lbfgs"`; scikit-learn can choose a different optimizer. [A zero-weight class keeps its probability column](sample-weights.md#is-zero-weight-the-same-as-deleting-a-row). Balancing requires positive mass per class. | Dense and CSR | `solver_reference`, `sample_weight_reference`, `test_linear_model.py` |
| RidgeClassifier, RidgeClassifierCV | [A zero-weight row changes the winner under balancing](sample-weights.md#can-a-zero-weight-row-change-the-winning-class). Check ordered labels, margins and predictions directly; one-vs-rest and pairwise wrappers separately. | Dense or CSR features. Dense multilabel indicators accept `None` or `"balanced"` class weights. | `ridge_classifier_reference`, [binding checks](../tests/test_ridge.py), [multilabel fits and validation](../tests/test_multilabel_ridge.py), `multi_reference` (composition) |
| HuberRegressor | Fitted scale, clipped residuals, [scalar weights and signed loss](sample-weights.md#does-a-uniform-weight-change-a-huber-fit). Requires nonnegative weights with finite positive mass. | Dense and CSR | `solver_reference`, [warm restarts](../tests/test_robust.py) |
| PoissonRegressor, GammaRegressor, TweedieRegressor | [Common-sign weights](sample-weights.md#when-does-a-perfect-fit-maximize-the-loss), held-out response means and D². Mixed signs can make the loss unbounded. | Dense and CSR | `solver_reference`, [binding checks](../tests/test_glm.py) |
| RANSACRegressor | Weighted linear fits on each random draw and the final consensus. [Zero-mass subsets](sample-weights.md#is-one-positive-weight-enough-for-ransac) propagate fit errors. | Dense and CSR | `sample_weight_reference` |
| PLSRegression, PLSCanonical, CCA, PLSSVD | Both fitted projections after reload. The first three also predict multiple targets and score weighted validation rows. | Dense; unweighted training. PLSSVD only projects. | [Native checks](../tests/cross_decomposition.rs), [bindings](../tests/test_cross_decomposition.py) |
| AgglomerativeClustering | Unconstrained single, complete, average and Ward linkage. [Euclidean merge heights](sparse-distances.md) and four [Minkowski powers](sparse-distances.md#what-if-distance-uses-a-different-power) for average linkage, each in three units. | Dense or CSR features; dense precomputed distances for non-Ward linkage | `sparse_distance_reference`, `geometry_reference` |
| TSNE | [Exact and Barnes–Hut affinities](sparse-distances.md#why-compare-a-t-sne-map-before-drawing-it), seeded layout agreement and ten-neighbor trustworthiness on handwritten digits. | Dense and CSR features with PCA, random or explicit starts; dense precomputed distances require random or explicit starts | `geometry_reference` |
| LabelPropagation, LabelSpreading | Directed k-NN with fixed or soft labels. [Compare 11-neighbor graphs](sparse-distances.md) through training distributions and held-out probabilities. The RBF option uses a square training matrix. | Dense, CSR and mixed queries | `sparse_distance_reference` |
| DecisionTreeClassifier, RandomForestRegressor | [Reload](fitted-state.md#how-does-a-leaf-keep-its-number) before comparing depth-two leaf IDs, probabilities and five-tree averages on later readings; one column, no bootstrap | Dense | `sensor_reference` |
| DecisionTree, ExtraTree, RandomForest, ExtraTrees (classification and regression) | Compare leaf IDs, predictions, importances and out-of-bag votes across storage layouts for a fixed seed. | Dense and finite CSR; implicit zeros participate in splits | [Rust tests](../tests/sparse_tree.rs), [binding checks](../tests/test_sparse_tree.py) |
| GradientBoostingClassifier, GradientBoostingRegressor | Check successive residuals, multiclass Newton updates and held-out losses. Staged queries retain their own rows and original fit. | Dense and finite CSR | [Rust tests](../tests/boosting.rs), [binding checks](../tests/test_boosting.py) |
| DecisionTree, ExtraTree, RandomForest, ExtraTrees with matrix targets | Share splits and bootstrap draws across outputs. Average Gini, entropy or squared error over the columns. Return per-output class probabilities or a matrix of means. | Dense and finite CSR features; dense targets | [Rust tests](../tests/multi_trees.rs), [binding checks](../tests/test_multi_trees.py) |
| RandomForest, ExtraTrees (classification and regression) | [Draw counts and probabilities](sample-weights.md#can-negative-weights-draw-a-tree), including fractional `max_samples`, global and per-draw class balance and out-of-bag replay. Bootstrapping accepts weights of either common sign. Direct trees and boosting require nonnegative weights. | Dense; native and NumPy random streams differ | `forest_reference`, `sample_weight_reference`, [binding checks](../tests/test_tree_weights.py) |
| OrdinalEncoder, OneHotEncoder | Learn or [declare](ordinal.md#why-do-s-and-xl-both-decode-as-s) levels. [Group before drops](ordinal.md#which-size-wins-a-tie), route unknowns per field and retain ordinal missing markers. [Exact Python integers and named frames](ordinal.md#which-order-did-the-customer-place). | Dense input; numeric arrays require increasing levels. Dense pandas output or default arrays. Only one-hot indicators support CSR. [Loss-aware recovery](fitted-state.md#what-does-an-empty-indicator-block-mean). | [Independent inverse probes](../benchmarks/tests/ordinal_reference/frequency.rs), [grouping](../tests/test_category_frequency.py), [wheel inputs](../tests/test_encoder_inputs.py) |
| PolynomialFeatures | [Locating a product without an exponent table](polynomial.md). Degree ranges, interactions and bias. Each `powers_` read creates a dense array. | Dense or CSR according to query storage. Sparse rows enumerate products of nonzeros. | [Paired workers](../benchmarks/examples/polynomial_binding.rs), [boundary tests](../tests/test_polynomial.py) |
| StandardScaler | [Corrected population variance](scaling.md#can-a-rounded-mean-double-the-variance), [numerical constant check](scaling.md#when-can-a-positive-variance-give-a-divisor-of-one), [inverse transform](scaling.md#can-a-score-recover-the-original-reading), fitted counts, opt-in Serde. [Rebasing](streams/online.md#5-keep-the-same-prediction-when-units-change) preserves a linear prediction snapshot, not the optimizer’s training path | Python and Rust `ObservedStandardScaler` skip NaNs and count [implicit zeros](scaling.md#is-an-empty-sparse-cell-a-missing-reading); sparse input without centering only. Native `StandardScaler` takes finite dense rows | `preprocessing_reference`, `scaler_precision_reference`, `scaler_inverse_reference`, `moment_reference`, `online_scaler_reference`, `online_rebase_reference`, [mixed batches](../tests/test_standard_observed.py) |
| PCA | [Centered projections](centered-pca.md), unit axes, explained and residual variance, whitening, held-out scores and reconstruction after reload. Dense fits also support variance fractions. | Dense or CSR. Sparse count must be below both dimensions; the default keeps one fewer than the smaller dimension. | `pca_reference` |
| IncrementalPCA | Feature variances for adjacent readings. A separate shifted-batch case checks axes, scores and inverse projections while toggling whitening across restarts. Fixed rank. | Dense | `moment_reference`, `continuation_reference` |
| MiniBatchNMF, LatentDirichletAllocation | [Which parameters take effect?](streams/online.md#what-survives-a-change-of-settings) After reload, compare dictionaries and held-out encodings with changed penalties, topic mixtures and update clocks with changed online schedules. | Dense and CSR; the reference uses sparse counts and blank documents | `continuation_reference` |
| KernelRidge | [Cosine similarity](cosine.md), weighted two-target fit, separate penalties and predictions. [One contributor versus none](sample-weights.md). Extreme rows are compared with the same directions in safe units. | Dense, CSR and mixed cross-kernels | `cosine_reference`, `sample_weight_reference` |
| VarianceThreshold | [Range cap at zero](scaling.md#why-does-a-variance-of-100-show-up-as-20), [layout-sensitive dense sums](scaling.md#can-a-copy-change-which-sensor-survives), [missing readings versus implicit zeros](scaling.md#is-an-absent-reading-zero), strict ties, indices, projection and zero-filled inverse. Fitting fails if no column qualifies. | Dense and CSR including NaNs (`CsrMatrix::with_missing` for stored NaNs). Sparse inverse preserves NaNs; dense inverse requires finite values. | `variance_threshold_reference`, `moment_reference` |
| ColumnTransformer, Pipeline, GridSearchCV | Ordered typed branches, explicit splits, fresh preprocessing per fold and refit; [one classifier pipeline per output](model_selection.md#one-pipeline-per-label-column) | Dense mixed input, optional CSR output. Python column branches can select and weight sparse input with compatible steps. | `selection_reference`, `multi_reference` |
| FeatureUnion, TransformedTargetRegressor | Rust: two branches per union; one target with a supplied inverse. [Python keeps the inverse paired with each successful fit](scaling.md#can-a-failed-fit-change-the-units). | Native union densifies branch outputs. [Python unions use CSR for any sparse branch](model_selection.md). Python target regression accepts sparse features when the regressor does. | `composition_reference`, `test_full_coverage.py`, `test_target_refit.py` |
| LinearRegression, MultiOutputRegressor, TransformedTargetRegressor | [One fitted scaler and line per response](scaling.md#whose-units-does-a-prediction-use). Check target centers and divisors, including numerical constants, and predictions after an upstream variance filter. | Dense multioutput pipeline. A single LinearRegression also accepts the typed output of ColumnTransformer. | `composition_reference`, `multi_reference` |
| RandomizedSearchCV, FixedThresholdClassifier, TunedThresholdClassifierCV, CalibratedClassifierCV | Finite draws without replacement; binary cutoffs; sigmoid or isotonic on pooled or per-fold scores | Search delegates row selection; Python calibration accepts sparse features with a compatible classifier | `calibration_reference` |
| HistGradientBoostingClassifier, HistGradientBoostingRegressor | [Row counts versus weights](sample-weights.md#can-a-row-with-zero-weight-unlock-a-split), log loss, squared error, [absolute and quantile losses](sample-weights.md#which-percentile-does-a-leaf-predict), capped bin sampling, learned NaN routing, early stopping and lazy stages in both bindings | Dense numeric, including infinities | `histogram_reference`, `test_histogram.py` |
| IsolationForest | [Fitted NaN routes](../examples/anomaly_forest.md#can-a-missing-reading-be-an-outlier); optional Python sampling without replacement | Dense and CSR, including stored NaNs; [sparse reference difference](../examples/anomaly_forest.md#does-the-storage-format-matter) | `anomaly_reference`, `test_isolation_forest.py` |
| RandomTreesEmbedding | Seeded random splits; [different sampling and split procedures](../examples/anomaly_forest.md). Reload the partition and rebuild the indicator offsets. | Dense and finite CSR inputs; one stored entry per tree and row | `anomaly_reference`, [Rust](../tests/anomaly_forest.rs), [Python](../tests/test_tree_embedding.py) |
| LinearSVC, LinearSVR, SVC, SVR, NuSVC, NuSVR, OneClassSVM | [Linear and kernel objectives](svm.md), including [bounded sigmoid OneClassSVM](svm.md#what-if-the-curve-bends-down). No built-in probability fitting. | Dense and CSR; caller owns precomputed kernels | `svm_reference` |
| MLPClassifier, MLPRegressor | [Adam and SGD](mlp.md), minibatch weights, seeded validation, shuffling and continuation. Binary labels use one logistic output in Python; Rust defaults to two softmax outputs. Multilabel indicators and multiple regression targets share hidden layers. | Dense and CSR | `rbm_reference` |
| BernoulliRBM | Persistent contrastive divergence, Gibbs sampling, [one-bit pseudo-likelihood](mlp.md#what-does-one-flipped-pixel-tell-us) and hidden activations | Dense and CSR | `rbm_reference` |
| BaggingClassifier, BaggingRegressor | CART, weighted draws with or without replacement, repeated columns, class probabilities, out-of-bag scores with bootstrap. Python uses native CART in both builds. | Dense with NaNs, finite CSR | `ensemble_meta_reference`, [draw checks](../tests/sparse_bagging.rs) |
| AdaBoostClassifier, AdaBoostRegressor | Weighted SAMME, AdaBoost.R2 with linear, square and exponential loss. Legacy SAMME.R remains dense, unweighted and Python `full` only. | Finite dense and CSR | `ensemble_meta_reference`, [weighted fits](../tests/sparse_adaboost.rs) |
| VotingClassifier, VotingRegressor | [Signed hard votes, soft averages and regression](bounded-folds.md#how-many-totals-does-a-vote-need). Unweighted member transforms in declaration order. | Dense in Rust; Python passes sparse inputs through to compatible members | `ensemble_meta_reference` |
| StackingRegressor, StackingClassifier | Integer `cv`: contiguous KFold for regression and order-preserving StratifiedKFold for classification. Rust also accepts [explicit folds with optional group checks](bounded-folds.md#keeping-repeated-readings-together). [Bounded member fits and predictions](bounded-folds.md#sharing-a-fold-across-models). Native classifiers use one-hot hard votes; the reference adds that encoding explicitly. | Dense | `stacking_reference`, `tests/stacking.rs` |
| RFE, RFECV, SelectFromModel, SequentialFeatureSelector | Importance callbacks and absolute thresholds. RFECV and sequential selection maximize scores on [contiguous regression or stratified classification folds](selection.md#which-rows-should-a-selector-hold-out). [Shared column projection](scaling.md#why-did-padding-slow-down-selection) checked on 50,000 held-out rows. | Dense | `selectors_reference` |
| SelectFpr, SelectFwe, SelectFdr | χ² scores and p-values, [strict and inclusive tests](selection.md), support, transforms and zero-filled inverse. Additional step-up cases isolate floating-point cutoffs and undefined tests. | Dense and CSR count data | `univariate_reference` |
| GenericUnivariateSelect, SelectKBest, SelectPercentile | χ² fits, [tie order and interpolation](selection.md#which-sensors-win-a-tie), transforms and zero-filled inverse. Precomputed score cases include signed zeros, NaNs, infinities and a 163,841-feature family. | Dense and CSR count data | `univariate_reference`, `rank_reference` |
| OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier, MultiOutputClassifier, MultiOutputRegressor, ClassifierChain, RegressorChain | Sequential base fits, sorted classes, explicit or seeded chain order; optional held-out chain features | Dense, one column per output | `multi_reference` |
| OneVsRestClassifier with multilabel targets | Fit independent memberships including all-zero and all-one columns. Score complete rows with optional sample weights. | Dense or CSR indicators; dense features in Rust, base-estimator feature formats in Python | [Rust tests](../tests/multiclass.rs), [Python tests](../tests/test_multiclass.py) |
| GaussianMixture, BayesianGaussianMixture | [Full covariance, one start](../src/mixture/guide.md); compare components after alignment | Dense | `mixtures_reference` |
| GaussianProcessRegressor | [Shared training factor](gaussian-process.md), constant, RBF (shared or per-feature scale) and white kernels, sums and products, diagonal noise, optional bounded log-parameter optimization and seeded restarts. [Default Python build](gaussian-process.md#predicting-in-python) supports priors and joint covariance per target. | Dense, quadratic kernel storage | `gp_reference` |
| GaussianProcessClassifier | Fixed kernels, logistic link, Laplace approximation, binary or one-vs-rest; per-class diagnostics in Rust, probabilities and binary latent moments in both bindings | Dense, one quadratic factor per binary task | `gp_reference` |

## Migrating a `full` import

Use `tree` for individual trees and `ensemble` for forests and boosters.
This [downstream example](../tests/catalog.rs) now works with either feature set:

```rust
use sklearn_rust::{ensemble::*, tree::*};
let tree = DecisionTreeClassifier::new();
let forest = RandomForestClassifier::new();
```

Previously `full` pulled both families into both modules. Rust found two
different `RandomForestClassifier` types and reported `E0659`. The combined
import check exposed 40 such names across trees, projections, manifold
learning and wrapper estimators.

**For callers using the old `full` exports:** add `::backend` immediately
after the module for a FerroLearn type, function or submodule formerly
imported by a wildcard. These paths require `full` and OpenBLAS.

| Task | Native path in both builds | Explicit FerroLearn path |
| --- | --- | --- |
| Fit one tree | `tree::DecisionTreeClassifier` | `tree::backend::DecisionTreeClassifier` |
| Fit a forest | `ensemble::RandomForestClassifier` | `ensemble::backend::RandomForestClassifier` |
| Project paired data | `cross_decomposition::PLSRegression` | `decomposition::backend::PLSRegression` |
| Compare with a baseline | `dummy::DummyClassifier` | `model_selection::backend::DummyClassifier` |
| Compose steps | `pipeline::Pipeline` | `pipeline::backend::Pipeline` |
| Compute F1 | `metrics::f1_score` with a positive label | `metrics::backend::f1_score` with `metrics::backend::Average` |

`metrics::native` remains an alias for the native score interface. For
specialized helpers, see `neighbors::backend::kdtree`,
`covariance::backend::ledoit_wolf` and `model_selection::backend::KFold`.
The same convention applies to `svm`, `neural_network`, `feature_selection`,
`gaussian_process`, `calibration`, `mixture`, `multiclass` and `multioutput`.
For composition there are also `pipeline::BackendFeatureUnion`,
`compose::backend::ColumnTransformer` and `compose::BackendTransformedTargetRegressor`.
Use `pipeline::Predict` for native pipeline bounds. The `full` crate-root
`Predict` trait belongs to FerroLearn.

## Why do repeated observations change uncertainty?

With two identical inputs, opposite labels and a unit RBF kernel, the
classifier has no reason to prefer either label. At zero latent mean, each
label contributes `p(1−p) = 1/4` to the precision. Starting at unit precision
gives a latent variance of `1 / (1 + 1/4 + 1/4) = 2/3`. Both probabilities
stay at `1/2`. The [duplicate-row test](../src/gaussian_process/classifier.rs)
checks those values and the change in variance away from the training point.
See [why a larger reference run gave a negative variance](gaussian-process.md#what-can-a-tie-teach-us).

The [Lean checks](../proofs/Kernels.lean) cover one row of the Laplace
linear solve and the completed square behind the regression variance
correction. They assume the respective solves; they do not establish
convergence, calibration or floating-point accuracy. Run `cargo xtask
reference gp_reference` to compare the small five-query fixtures and
a 512-row regression with three targets and 257 independent queries
against scikit-learn.
