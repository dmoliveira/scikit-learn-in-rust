[![Scikit-learn in Rust: start learning on GitHub Pages with 3D models, Rust notebooks and hands-on labs](docs/banner.png)](https://dmoliveira.github.io/scikit-learn-in-rust/)

# Scikit-learn in Rust 🦀

[![Learn on GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Start%20learning-91e8d0?logo=github)](https://dmoliveira.github.io/scikit-learn-in-rust/)
[![Status: Experimental](https://img.shields.io/badge/status-experimental-ff875a)](https://dmoliveira.github.io/scikit-learn-in-rust/#catalog)
[![Test](https://github.com/dmoliveira/scikit-learn-in-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/dmoliveira/scikit-learn-in-rust/actions/workflows/ci.yml)
[![Playbook](https://img.shields.io/github/deployments/dmoliveira/scikit-learn-in-rust/github-pages?label=Playbook)](https://dmoliveira.github.io/scikit-learn-in-rust/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024-ff875a?logo=rust)](Cargo.toml)
[![Lean 4](https://img.shields.io/badge/Lean-4.36-91e8d0)](proofs/Streaming.lean)
[![MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)


**Explore how machine learning works by building scikit-learn algorithms in Rust.**

Change a model in your browser, trace the maths in a notebook, then compare
the Rust implementation with scikit-learn on real data. This community-led
project is experimental. APIs and numerical results may change.

[Quick start](#-quick-start) · [Python bindings](#-optional-python-bindings) · [Benchmarks](BENCHMARKS.md) · [Contribute](CONTRIBUTING.md) · [Release notes](CHANGELOG.md) · [Downloads](https://github.com/dmoliveira/scikit-learn-in-rust/releases)

## 📘 [Start learning on GitHub Pages →](https://dmoliveira.github.io/scikit-learn-in-rust/)

> [!TIP]
> **New to the project?** Try the [K-means notebook](https://dmoliveira.github.io/scikit-learn-in-rust/#book-kmeans).
> Add a fourth shuttle stop and see how the walking distances change.
> No installation or Rust experience required.

| Try it in the browser | What to look for |
|---|---|
| [📓 Where should the shuttle stop?](https://dmoliveira.github.io/scikit-learn-in-rust/#book-kmeans) | Play the K-means notebook. Does adding a fourth stop help as much as adding a third? |
| [🌐 How does a model draw a boundary?](https://dmoliveira.github.io/scikit-learn-in-rust/#models/knn) | Rotate the 3D surface and change the number of neighbors. Which predictions change first? |
| [📉 What does regularization cost?](https://dmoliveira.github.io/scikit-learn-in-rust/#lab) | Increase the ridge penalty and watch the fitted line and residuals. |
| [🧭 Why center the data?](https://dmoliveira.github.io/scikit-learn-in-rust/#projection) | Shift the points and compare PCA with truncated SVD. |
| [⏱ Can a model beat the last reading?](https://dmoliveira.github.io/scikit-learn-in-rust/streams/) | Replay a sensor forecast. See how the model adapts when the rule changes. |
| [🔎 Can four draws miss half the patches?](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook) | In lesson 108, slide a window over nine pixels. [Find the missing column](docs/patches.md) when you switch to sampling. |
| [🦀 How do I implement it?](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook) | Switch between Rust and Python examples, then try changing the input locally. |

[All visual notebooks](https://dmoliveira.github.io/scikit-learn-in-rust/#notebooks) ·
[3D model gallery](https://dmoliveira.github.io/scikit-learn-in-rust/#models) ·
[Estimator finder](https://dmoliveira.github.io/scikit-learn-in-rust/#catalog) ·
[What has been tested?](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/) ·
[Rust API](https://dmoliveira.github.io/scikit-learn-in-rust/api/sklearn_rust/)

## 📓 Three-minute Rust notebooks

Play a chart, pause on a prediction, then change the input in Jupyter.
Each notebook has three steps, two saved figures and a short experiment.

| [One rush hour or two?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/kde.html) | [Where should the shuttle stop?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/kmeans.html) | [Can you trust five stars?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/target-encoding.html) |
|:---:|:---:|:---:|
| [![Two arrival peaks](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/kde.svg)](https://dmoliveira.github.io/scikit-learn-in-rust/#book-kde) | [![Fifteen riders and three stops](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/kmeans.svg)](https://dmoliveira.github.io/scikit-learn-in-rust/#book-kmeans) | [![One review versus sixty](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/target-encoding.svg)](https://dmoliveira.github.io/scikit-learn-in-rust/#book-target-encoding) |
| [Kernel density · .ipynb](notebooks/kde.ipynb) | [K-means · .ipynb](notebooks/kmeans.ipynb) | [Target encoding · .ipynb](notebooks/target-encoding.ipynb) |

[Can a bad reading hide its own error?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/ridge-cv.html)
Move one sensor reading and compare two fitted lines in the
[leave-one-out notebook](notebooks/ridge-cv.ipynb).

[Can a class win without a vote?](https://dmoliveira.github.io/scikit-learn-in-rust/#models/signed-votes)
Try giving two models negative weights in the [parcel sorting notebook](notebooks/signed-votes.ipynb).

[Can a row with zero weight unlock a split?](https://dmoliveira.github.io/scikit-learn-in-rust/#models/fourth-row)
Move a faulty sensor reading in the [histogram boosting notebook](notebooks/fourth-row.ipynb).

[Does a new cutoff rewrite yesterday?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/rain-rule.html)
Compare a running count with a full replay in the [rain sensor notebook](notebooks/rain-rule.ipynb).

[Can two bad forecasts cancel out?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/calibration-gap.html)
Change the number of bins, then [compare three forecasts on unseen digits](docs/research/calibration.md).

[Run in Jupyter →](notebooks/README.md#run-in-jupyter) ·
[Play all fifteen charts →](https://dmoliveira.github.io/scikit-learn-in-rust/#notebooks)

## 🔭 Explore models in 3D

| [Kernel density](https://dmoliveira.github.io/scikit-learn-in-rust/#models/kde) | [Logistic regression](https://dmoliveira.github.io/scikit-learn-in-rust/#models/logistic) | [DBSCAN](https://dmoliveira.github.io/scikit-learn-in-rust/#models/dbscan) |
|:---:|:---:|:---:|
| [![Two density peaks](docs/figures/kde.webp)](https://dmoliveira.github.io/scikit-learn-in-rust/#models/kde) | [![Sigmoid probability surface](docs/figures/logistic.webp)](https://dmoliveira.github.io/scikit-learn-in-rust/#models/logistic) | [![Counts within a radius](docs/figures/dbscan.webp)](https://dmoliveira.github.io/scikit-learn-in-rust/#models/dbscan) |

Press **Play** to sweep a parameter, pause and rotate the surface, then
save your view as a PNG or open the matching Rust and Python lesson.

<details>
<summary>Explore more models in the Three.js lab</summary>

[Ridge](https://dmoliveira.github.io/scikit-learn-in-rust/#models/ridge),
[leave-one-out error](https://dmoliveira.github.io/scikit-learn-in-rust/#models/ridge-cv),
[ridge classifier margins](https://dmoliveira.github.io/scikit-learn-in-rust/#models/ridge-classifier),
[logistic cross-validation](https://dmoliveira.github.io/scikit-learn-in-rust/#models/logistic-cv),
[travel time quantiles](https://dmoliveira.github.io/scikit-learn-in-rust/#models/quantile),
[online wind forecasts](https://dmoliveira.github.io/scikit-learn-in-rust/#models/sgd-regression),
[streaming classification](https://dmoliveira.github.io/scikit-learn-in-rust/#models/sgd-classifier),
[one-class detection](https://dmoliveira.github.io/scikit-learn-in-rust/#models/one-class),
[source separation](https://dmoliveira.github.io/scikit-learn-in-rust/#models/fastica),
[factor analysis](https://dmoliveira.github.io/scikit-learn-in-rust/#models/factor-analysis),
[NMF spectrograms](https://dmoliveira.github.io/scikit-learn-in-rust/#models/nmf),
[mini-batch NMF](https://dmoliveira.github.io/scikit-learn-in-rust/#models/mini-batch-nmf),
[topic mixtures](https://dmoliveira.github.io/scikit-learn-in-rust/#models/topic-mixtures),
[dictionary learning](https://dmoliveira.github.io/scikit-learn-in-rust/#models/dictionary),
[sparse PCA](https://dmoliveira.github.io/scikit-learn-in-rust/#models/sparse-pca),
[delivery ranks](https://dmoliveira.github.io/scikit-learn-in-rust/#models/quantile-map),
[rainfall transforms](https://dmoliveira.github.io/scikit-learn-in-rust/#models/power-map),
[elevation bands](https://dmoliveira.github.io/scikit-learn-in-rust/#models/bins),
[periodic splines](https://dmoliveira.github.io/scikit-learn-in-rust/#models/splines),
[café ratings](https://dmoliveira.github.io/scikit-learn-in-rust/#models/target-encoding),
[K-means](https://dmoliveira.github.io/scikit-learn-in-rust/#models/kmeans),
[mini-batch updates](https://dmoliveira.github.io/scikit-learn-in-rust/#models/mini-batch),
[bisecting K-means](https://dmoliveira.github.io/scikit-learn-in-rust/#models/bisecting),
[mean shift](https://dmoliveira.github.io/scikit-learn-in-rust/#models/mean-shift),
[affinity propagation](https://dmoliveira.github.io/scikit-learn-in-rust/#models/affinity),
[Ward linkage](https://dmoliveira.github.io/scikit-learn-in-rust/#models/ward),
[BIRCH summaries](https://dmoliveira.github.io/scikit-learn-in-rust/#models/birch),
[OPTICS reachability](https://dmoliveira.github.io/scikit-learn-in-rust/#models/optics),
[HDBSCAN membership](https://dmoliveira.github.io/scikit-learn-in-rust/#models/hdbscan),
[spectral clustering](https://dmoliveira.github.io/scikit-learn-in-rust/#models/spectral),
[MDS stress](https://dmoliveira.github.io/scikit-learn-in-rust/#models/mds),
[Isomap shortcuts](https://dmoliveira.github.io/scikit-learn-in-rust/#models/isomap),
[local interpolation](https://dmoliveira.github.io/scikit-learn-in-rust/#models/lle),
[t-SNE neighborhoods](https://dmoliveira.github.io/scikit-learn-in-rust/#models/tsne),
[partial least squares](https://dmoliveira.github.io/scikit-learn-in-rust/#models/pls),
[canonical correlation](https://dmoliveira.github.io/scikit-learn-in-rust/#models/cca),
[k-NN](https://dmoliveira.github.io/scikit-learn-in-rust/#models/knn),
[Lasso](https://dmoliveira.github.io/scikit-learn-in-rust/#models/lasso),
[multi-task selection](https://dmoliveira.github.io/scikit-learn-in-rust/#models/multitask),
[variance threshold](https://dmoliveira.github.io/scikit-learn-in-rust/#models/variance-layout),
[minibatch loss](https://dmoliveira.github.io/scikit-learn-in-rust/#models/batch-loss),
[elastic net cross-validation](https://dmoliveira.github.io/scikit-learn-in-rust/#models/elastic-cv),
[matching pursuit](https://dmoliveira.github.io/scikit-learn-in-rust/#models/pursuit),
[least-angle Lasso](https://dmoliveira.github.io/scikit-learn-in-rust/#models/lasso-lars),
[Huber influence](https://dmoliveira.github.io/scikit-learn-in-rust/#models/huber),
[RANSAC consensus](https://dmoliveira.github.io/scikit-learn-in-rust/#models/ransac),
[decision trees](https://dmoliveira.github.io/scikit-learn-in-rust/#models/tree),
[random forests](https://dmoliveira.github.io/scikit-learn-in-rust/#models/forest),
[gradient boosting](https://dmoliveira.github.io/scikit-learn-in-rust/#models/boosting),
[local outlier detection](https://dmoliveira.github.io/scikit-learn-in-rust/#models/lof),
[covariance shrinkage](https://dmoliveira.github.io/scikit-learn-in-rust/#models/covariance),
[quadratic discriminant analysis](https://dmoliveira.github.io/scikit-learn-in-rust/#models/qda),
[kernel ridge](https://dmoliveira.github.io/scikit-learn-in-rust/#models/kernel-ridge),
[kernel PCA](https://dmoliveira.github.io/scikit-learn-in-rust/#models/kernel-pca),
[label spreading](https://dmoliveira.github.io/scikit-learn-in-rust/#models/label-spreading),
[KNN imputation](https://dmoliveira.github.io/scikit-learn-in-rust/#models/knn-imputer),
[Bayesian ridge uncertainty](https://dmoliveira.github.io/scikit-learn-in-rust/#models/bayesian-ridge),
[Poisson regression](https://dmoliveira.github.io/scikit-learn-in-rust/#models/poisson) and
[sparse random projection](https://dmoliveira.github.io/scikit-learn-in-rust/#models/random-projection).

</details>

## 🚀 Quick start

With stable Rust installed:

```sh
git clone https://github.com/dmoliveira/scikit-learn-in-rust.git
cd scikit-learn-in-rust
cargo run --release --locked --example stream
```

In a Rust project, run `cargo add --git https://github.com/dmoliveira/scikit-learn-in-rust scikit-learn-in-rust`.
The library imports as `sklearn_rust`.

> [!NOTE]
> **Reproducing an experiment?** Pin the [release tag](https://github.com/dmoliveira/scikit-learn-in-rust/releases)
> used in the original run by adding `--tag <version>` to `cargo add`.
> For an unreleased revision, use `--rev <commit>` instead.

```rust
use sklearn_rust::{array, linear_model::RidgeStats};

fn main() -> sklearn_rust::Result<()> {
    let mut state = RidgeStats::from_batch(&array![[0.], [1.]], &array![1., 3.])?;
    state.partial_fit(&array![[2.], [3.]], &array![5., 7.])?;
    let fit = state.solve(1.0)?;
    println!("{:.3}", fit.predict(&array![[4.]])?[0]); // 8.167
    Ok(())
}
```

## 🛠️ Native commands

### Train from CSV

Run these commands from the checkout with stable Rust. The [CLI](cli/src)
uses the same streaming estimators as the library. Try predicting trip
duration from distance and number of stops:

```sh
cargo ml fit ridge cli/examples/trips.csv target/trips.json --target minutes
cargo ml score target/trips.json cli/examples/held-out.csv
cargo ml predict target/trips.json cli/examples/held-out.csv
cargo ml update target/trips.json cli/examples/more-trips.csv
cargo ml inspect target/trips.json
```

Before the update, predictions are **8, 12 and 4 minutes** (held-out
R² = 0.96). The test file reverses the feature order. Headers determine
the order, and prediction ignores the optional target. Use unique headers
and finite numeric features. `fit` creates a new file; `update` replaces it
after validating the new state. Set `--batch-size` to change the default
8,192 rows per batch.

`fit`, `update`, `inspect`, `predict` and `score` allow **64 MiB** of
JSON per checkpoint by default. For a wider model, pass a larger byte
limit on each command, e.g. `--max-checkpoint-bytes 134217728` for
128 MiB. An update must fit both the old and new file individually.
[How feature count affects checkpoint size →](BENCHMARKS.md#cli-checkpoint-sizes)

For classification, use `cargo ml fit gaussian-nb train.csv target/classes.json
--target species`. Targets can be strings. `cargo ml predict target/classes.json
test.csv --proba` writes a CSV with one column per class. `score` reports
accuracy. Run `cargo ml --help` for the full list.

To forecast the next reading in a series, try the [traffic exercise](docs/streams/README.md#try-your-own-csv).
The model scores each answer before learning from it.

```sh
cargo ml forecast cli/examples/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time event_s --max-gap 180
```

Replace `forecast` with `changes` to estimate the probability that the
next reading will differ. [Inspect the first prediction and pause between files →](docs/streams/README.md#will-the-next-reading-change)

For unlabeled numeric data, cluster by visits and orders. The first batch
must have at least as many rows as clusters. Each batch updates the model
once, so its size and the input order affect the result.

```sh
cargo ml fit mini-batch-kmeans cli/examples/sessions.csv target/sessions.json --clusters 2 --seed 17
cargo ml predict target/sessions.json cli/examples/check-sessions.csv
cargo ml score target/sessions.json cli/examples/check-sessions.csv
cargo ml update target/sessions.json cli/examples/new-sessions.csv
cargo ml inspect target/sessions.json
cargo ml score target/sessions.json cli/examples/check-sessions.csv
```

`predict` writes zero-based cluster IDs. `score` reports inertia and mean
squared distance to the closest center. The two new sessions move the
centers from (3, 1) and (13, 7) to (4, 1) and (14, 7). On these four
held-out rows, the mean squared distance rises from **0.75 to 1.25**.

### Build and check the project

Run `cargo xtask --help` from the checkout. The tools live in a separate
[Rust workspace member](tools/src/main.rs). Cargo builds the estimator
library independently of the tooling and Python extension.

```sh
cargo xtask catalog                   # Compile the core and full Rust inventory
cargo xtask reliability               # Check the evidence behind each mapped path
cargo xtask notebooks                 # Run Rust cells and check their saved charts
cargo xtask site                      # Build the playbook and Rust API
cargo xtask lessons                   # Run the displayed Rust programs
cargo xtask serve                     # Preview at http://127.0.0.1:8000
```

The full catalog and site require OpenBLAS. Browser checks and figure
exports use Chrome or Chromium. [Setup and all commands →](CONTRIBUTING.md)

### Save and resume training

Enable `--features serde` to checkpoint `RidgeStats`, `StandardScaler`,
`MinMaxScaler`, `MaxAbsScaler`, `GaussianNB`, `DiscreteModel`,
`CategoricalModel`, `MiniBatchClusters`, `SgdRegressorFit`, `SgdClassifierFit`,
`SgdOutlierFit`, `RegressionStats`, `ClassificationStats` or `BinaryCalibration`.
Each supports `partial_fit` after loading. [Online classification](docs/streams/online.md#7-what-survives-a-restart)
preserves the class order and every binary solver’s learning clock.
[Online regression](docs/streams/README.md#resume-an-online-model)
saves the last iterate separately from the prediction average.
Mini-batch clustering saves the random generator and effective
center weights so reassignment can resume with the same sequence of draws.
See [why the scaler saves its extrema](docs/fitted-state.md#what-does-a-scale-of-one-mean)
and which preprocessing steps can be saved with a model.
For lossless JSON round trips enable
`serde_json`’s `float_roundtrip` feature. [Round-trip checks](tests/checkpoints.rs)
include resumed predictions and rejection of inconsistent shapes and counts.

## 🐍 Optional Python bindings

From the clone, run `uv pip install .` inside a virtual environment.
This builds the Rust extension locally without OpenBLAS. NumPy is the only
required runtime dependency. Install `uv pip install '.[sparse]'` for SciPy
sparse arrays (used by `DictVectorizer`, `FeatureHasher`, `HashingVectorizer`,
and sparse transformers).

The default build includes [native neural networks](docs/mlp.md):
`MLPClassifier`, `MLPRegressor` and `BernoulliRBM`. All three accept
dense and CSR inputs and support `partial_fit`.

`IsolationForest` runs in the default build on dense or sparse data.
Try [a missing reading that becomes an outlier](examples/anomaly_forest.md#can-a-missing-reading-be-an-outlier).
Use `max_features` to [sample columns once per tree](examples/anomaly_forest.md#which-columns-can-each-tree-use).
`RandomTreesEmbedding` also runs in the default build on dense or finite
sparse data. Save the learned partitions with Serde or Python pickle. Trace
[which tree and leaf produced a column](examples/anomaly_forest.md#which-tree-owns-column-three)
with `get_feature_names_out()`. Choose `sparse_output=False` for dense NumPy output.

`LinearSVR`, `SVR`, `NuSVR`, `SVC`, [NuSVC](docs/svm.md#how-much-weight-must-each-class-supply),
L2 one-vs-rest `LinearSVC` and `OneClassSVM` accept
dense or sparse rows and sample weights in the default build. [Try both linear
regression losses](docs/svm.md#can-a-zero-weight-row-overflow), [widen the
epsilon tube](docs/svm.md#can-a-regressor-have-no-support-vectors),
[learn its width](docs/svm.md#how-wide-is-a-learned-tube), [trace a deciding
kernel column](docs/svm.md#which-column-casts-the-deciding-vote), [predict which class
wins a tie](docs/svm.md#which-class-wins-a-tie) or [move a zero-weight
row](docs/svm.md#can-moving-an-unused-row-change-a-prediction).

To enable the two optional FerroLearn-backed Gaussian mixture estimators,
`SVC` and `NuSVC` probability calibration, dense `SAMME.R` and L1 or Crammer–Singer `LinearSVC`
training, install OpenBLAS (`brew install openblas` on macOS or
`sudo apt install libopenblas-dev` on Debian/Ubuntu) and build with
`maturin develop --release --features full`.

```python
from sklearn_rust import Ridge

model = Ridge(alpha=1.0)
model.partial_fit([[0], [1]], [1, 3])
model.partial_fit([[2], [3]], [5, 7])
print(model.predict([[4]]))  # [8.16666667]
```

You can save this fitted `Ridge` with `pickle` and continue with the next
batch. [Why does a restart need more than the line?](docs/fitted-state.md)

Browse the [Python bindings](https://dmoliveira.github.io/scikit-learn-in-rust/#python-api).
Dense arrays are copied before releasing the GIL. Use `partial_fit` on `Ridge`, `MiniBatchKMeans`,
`StandardScaler`, `MaxAbsScaler`, `MinMaxScaler` or any of the five naive Bayes
classifiers to bound batch size.

`Lasso` and `ElasticNet` fit dense and CSR data with cyclic coordinate descent.
Try [moving a sensor's zero](docs/scaling.md#should-moving-the-zero-change-a-slope)
to see why centering matters.
Both require `alpha > 0` and report `n_iter_`, `dual_gap_` and `converged_`.
For multiple targets, call `fit_multiple(&x, &y, weights)` in Rust or
pass a matrix to Python `fit`. Each target has its own coefficients and
stopping test. The solver prepares the features once and reuses one
residual vector. Compare [independent and joint penalties](tests/multi_coordinates.rs).
With two or more targets, Python reports a list of iteration counts
and a vector of dual gaps. `converged_` is true if every fit converged.

For `ElasticNet(l1_ratio=0)`, the equivalent ridge penalty is `alpha * n_samples`
because the two estimators scale the squared error differently.

`LogisticRegression` fits binary and multiclass models on dense or CSR data.
Set `alpha` (equivalently `1 / C`) for the penalty strength. In Python, use
`l1_ratio=0` for L2, `l1_ratio=1` for L1 or a fraction for elastic net.
Rust callers can pass the ratio to `fit_elastic`. The intercept stays free.
With `solver="auto"`, a positive L1 penalty selects orthant-wise L-BFGS
(`solver_="owl-qn"`); all other fits use L-BFGS. Explicit `solver="lbfgs"`
requires zero L1 strength. See the [weighted fits and held-out Iris comparison](tests/test_linear_model.py).

When refitting on the same features, set `warm_start=True` to start from
the previous `coef_` and, if enabled, `intercept_`. For example:

```python
from sklearn_rust import LogisticRegression

X, y = [[-2.], [-1.], [1.], [2.]], [0, 0, 1, 1]
model = LogisticRegression(warm_start=True).fit(X, y)
model.set_params(alpha=1.1).fit(X, y)
```

Rust callers can pass `Some((model.weight_matrix(), model.intercept_vec()))`
to `fit_from`. Both APIs recompute the weights, objective and gradient
and start with empty optimizer history. Keep the feature order and number
of classes fixed. Coefficient rows follow sorted class positions, even
when the labels change. Set `warm_start=False` to start over.
[Compare cold and warm fits on Breast Cancer and Digits](docs/research/logistic-refit.md).

For a binary CSR fit with many rare indicator columns, Rust callers can
try `fit_with_preconditioner` with `LogisticPreconditioner::CenteredDiagonal`.
This experimental option requires a free intercept and a positive L2-only
penalty. It uses two extra scans of the stored entries. Inspect
`fit.preconditioner` for a fallback to `Identity`, `fit.evaluations` for
the number of objective calls and `fit.model.gradient_norm` for convergence
in the original units. The ordinary `fit` and `fit_from` defaults are unchanged.
[Compare the two methods on synthetic data](examples/sparse_logistic_profile.rs).

`LogisticRegressionCV` tunes penalties and L1 ratios on stratified folds by default.
Each path warm-starts the next fit and shares the dense or CSR matrix
across workers. Choose accuracy or negative log loss. Set `parallel_folds`
to bound simultaneous optimizers, and `store_paths` to retain every
coefficient. `refit: false` averages the individual fold winners.
[Independent fold fits and optimality checks →](tests/logistic_cv.rs)

In Python, `LogisticRegressionCV` and the coordinate CV estimators accept
`n_jobs` to bound simultaneous fold workspaces independently of the Rayon
thread pool: `None` keeps the default of two, `-1` permits all folds, and
positive integers set an explicit limit. Other negative values are unsupported.
`LogisticRegressionCV(parallel_folds=...)` remains supported; pass only one
of `n_jobs` and `parallel_folds`. Rust CV estimators use `parallel_folds`.

For grouped observations or time windows, pass a [split plan](docs/model_selection.md#when-a-fold-leaves-rows-out).
Rust borrows `&[Split]`; Python accepts splitters and iterables of index
pairs. Pass `groups=` to `fit` when the splitter needs group labels.

`SGDRegressor`, `SGDClassifier` and `SGDOneClassSVM` learn one row at a
time. Call `partial_fit` on the configuration to start, then on the fitted
model for later batches. For classification, declare every possible class
in the first call. A rejected batch leaves the weights and learning clock
intact. [Sparse and streaming checks →](tests/stochastic.rs)

```rust
use sklearn_rust::{array, linear_model::{SGDClassifier, SgdLoss, SgdOptions}};

fn main() -> sklearn_rust::Result<()> {
    let cfg = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions { average: Some(1), shuffle: false, ..Default::default() },
        ..Default::default()
    };
    let mut fit = cfg.partial_fit(&array![[-2.],[-1.]], &array![4,4], &[4,9], None)?;
    fit.partial_fit(&array![[1.],[2.]], &array![9,9], None)?;
    println!("{}", fit.predict_proba(&array![[-1.],[1.]])?);
    Ok(())
}
```

Sparse updates apply L2 decay and averaging through scale factors instead
of visiting every column. CSR intercept updates use 1% of the dense step,
matching scikit-learn. The one-class model returns +1 for a nonnegative
`score_samples − offset` and −1 for an outlier.

Use `partial_fit_with_config` to change the learning rate, freeze the
intercept or move the averaging start between batches. The sample clock
keeps advancing. [What survives a change of settings?](docs/streams/online.md#what-survives-a-change-of-settings)

By default Rust averages the updated slopes and carries the last intercept
forward. The Python bindings match scikit-learn 1.10's lazy L1 and
ElasticNet averages and binary intercept handling. Rust can request these
conventions with `SgdPenalty::ReferenceElasticNet` and
`SGDClassifier::fit_with_reference_intercept`. For multiclass intercepts,
both Rust and the bindings keep the [arithmetic average](tests/test_stochastic.py);
the reference can overwrite it on a later batch.

`DBSCAN` clusters dense and sparse rows without choosing a
cluster count. Rust `fit_predict` returns labels; `partition(&x, Some(&w))`
also gives core row indices and a cluster count. Both use Euclidean
distance. For [other distances](docs/sample-weights.md#how-far-is-the-border),
use `partition_with_metric(&x, DistanceMetric::Manhattan, Some(&w))`
or `DBSCAN(metric="manhattan")` in Python. Python `fit` copies
the core rows into `components_`. [Add a missingness flag](docs/sample-weights.md#can-a-missingness-flag-turn-a-border-point-into-noise)
to see a border point become noise (`-1`) under signed weights.
Neighborhoods are queried on demand. Workspace grows with the row count
and, for CSR, the number of distinct stored columns. Worst-case distance
work remains quadratic.

## 📐 Least squares on dense and sparse inputs

`LinearRegression.fit(&x, &y)` accepts a dense matrix or CSR rows. Use
`fit_multiple` for several responses, or `solve` for weights and explicit
intercept and tolerance settings. Dense fits share a thin SVD across
responses. Sparse fits use LSQR: each iteration applies the centered
matrix and its transpose without materializing either one. The
[wide-input test](tests/least_squares.rs) fits a 20,000 × 100,000
design with 20,000 stored entries.

For nonnegative slopes on dense data, use `LinearRegression.solve_positive`
in Rust or `LinearRegression(positive=True)` in Python. The solver refits
the remaining columns whenever a slope reaches zero. In the
[correlated example](tests/test_robust.py), this takes the slopes from
`[3, −1]` to `[2, 0]` and the intercept from `0` to `−0.5`. Both training
weights and multiple responses are supported. The `tol` setting applies
only to the unconstrained solvers. When fitting an intercept, a constant
feature gets slope zero. A rounded weighted mean in scikit-learn 1.10.0
can instead give it a nonzero slope that offsets part of the intercept.
Predictions can then differ if that feature changes at inference.

`Ridge::new(alpha).solve` uses the same weighted design for one or many
targets. A sparse fit applies the extra diagonal penalty rows implicitly.
For streaming data, `RidgeStats` keeps just the centered cross-products.
Use `solve_standardized` to penalize slopes in training-standardized units,
with a returned predictor that still takes raw rows. The ordinary `solve`
puts the penalty on slopes in the original units.
[Compare both penalty definitions](tests/standardized_ridge_stats.rs).
`RidgeClassifier` fits signed targets (−1 or +1), with one margin in
binary problems and one per class otherwise. [Weighted examples →](tests/ridge.rs)

For overlapping labels, pass a dense matrix of zeros and ones to Python
`fit` or Rust `fit_multilabel`. Each label gets its own margin. A row can
receive several labels or none: only strictly positive margins count.
With `balanced`, a row's weight includes the inverse-frequency factor
for every label column. Constant columns contribute a factor of one.
See [multilabel ridge tests](tests/multilabel_ridge.rs).

`RidgeCV` and `RidgeClassifierCV` default to leave-one-out validation.
One eigendecomposition of the smaller of the feature and sample Gram
matrices gives all deleted residuals, across all penalties and targets.
Set `store_cv_results` to retain the individual squared errors, or
`alpha_per_target` to tune each regression target independently.
For large sparse problems where both dimensions exceed 8,192, use
`cv: Some(5)` to fit with matrix-free LSQR on each fold. Fold scores use
R² for regression and accuracy for classification. Multilabel problems
use ordinary K-fold splits and count a row only if every label matches.

## 🎯 Shared feature selection for related targets

`MultiTaskLasso` and `MultiTaskElasticNet` update all coefficients for one
feature together. The penalty uses their Euclidean length. A feature with
moderate evidence across several targets can survive even if separate Lasso
fits would drop it. Rust accepts dense and CSR matrices and normalizes sample
weights to sum to the number of observations.

```rust
use sklearn_rust::{array, linear_model::MultiTaskLasso};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[-1.], [1.]];
    let y = array![[-3., -4.], [3., 4.]];
    let fit = MultiTaskLasso::new().with_alpha(4.).fit(&x, &y)?;
    // The slope vector (3,4) has length 5. Shrink its length by 4.
    println!("{}", fit.coef); // One slope per target: 0.6 and 0.8
    Ok(())
}
```

See the [stationarity and replication checks](tests/multitask.rs) and
[Lean block optimality proof](proofs/Coordinate.lean).

Use `LassoCV`, `ElasticNetCV`, `MultiTaskLassoCV` or `MultiTaskElasticNetCV`
to choose the penalty. `PathOptions` defaults to five contiguous folds and
100 descending penalties. Set `AlphaGrid::Fixed` for an explicit list.
Each fold fits its own intercept and reuses the previous solution at the
next penalty. `parallel_folds` bounds simultaneous fold workspaces (default
two). Inspect `fit.paths` for the held-out error at every setting.

### Choose a fixed feature budget

`OrthogonalMatchingPursuit` adds the feature most correlated with the
current residual, then refits the selected slopes by thin QR. Scale the
features first if their units are arbitrary. Set `with_n_nonzero_coefs(k)`
for a budget or `with_tol(t)` for a residual sum-of-squares threshold.
For dense and CSR inputs, fitting uses O(nk + k² + p) extra memory for
n rows, p features and k selected columns. `path()` stores slopes only
for the selected columns at each step.

`OrthogonalMatchingPursuitCV::default().select(&x, &y, Some(8), true)?`
compares up to eight features. It applies each training projection to
held-out rows and reports one validation error per fold and budget.
[Independent refit and wide CSR checks →](tests/pursuit.rs)

### Trace the least-angle path

`Lars` moves the active slopes together until a new feature ties their
residual correlations. `LassoLars` also drops a feature when its slope
crosses zero, updating the thin QR basis with plane rotations. Both accept
dense and CSR input. Inspect the sparse `knots`, interpolate with
`model_at(alpha)`, or request the full path using `coefficients()`.

`LarsCV` and `LassoLarsCV` compare folds at common penalties. Between
knots the residuals are linear, so each fold stores a quadratic error
curve instead of every held-out prediction. `LassoLarsIC` chooses a knot
by AIC or BIC. [Sign changes, interpolation and selection checks →](tests/lars.rs)

### Fit a robust trend

`QuantileRegressor` estimates a conditional percentile. For example,
`.with_quantile(0.9)` charges nine times as much for underprediction as
for overprediction. Set `alpha` to penalize the absolute slopes. The solver
works directly on weighted dense or CSR rows. If `fit_intercept` is
false and each row selects at most one group with a unit indicator,
each slope has its own weighted quantile problem. Rust solves these
independently. Other designs use a dense matrix for the active coefficients.
Compare `objective` with `y.dot(&fit.dual)` to check the fit.
[Dual certificates and sparse examples →](tests/quantile.rs)

`HuberRegressor` fits slopes and a noise scale together. A residual beyond
`epsilon * scale` has bounded influence on the gradient. At each trial
Rust finds the scale by partitioning the residuals around successive
medians, then updates the slopes with L-BFGS. The solver accepts dense
or CSR input, sample weights and warm starts. Inspect `outliers` to see
which rows reached the linear part of the loss.
[Scale and gradient checks →](tests/huber.rs)

`RANSACRegressor` repeatedly fits a random subset, counts rows within a
residual threshold and refits on the best consensus. Set the threshold
in target units for absolute loss or squared units for squared loss. By
default it uses the median absolute deviation of the targets. Multiple
responses share an inlier mask. [Weighted consensus checks →](tests/ransac.rs)

`TheilSenRegressor` takes the spatial median of many small least-squares
fits. `TheilSenOptions` controls subset size, intercept and stopping
tolerance. The native sampler draws small subsets directly; the optional
`permutation` mode reproduces NumPy's seeded shuffles. Direct sampling
uses a 64-bit seed, shuffling requires a 32-bit seed, and exhaustive
enumeration ignores the seed. Only a bounded batch of row indices is
held at once.

## 📉 Regression with uncertainty

`GaussianProcessRegressor` predicts a mean and a standard deviation at
each query. The [repeated sensor notebook](notebooks/repeat-sensor.ipynb)
shows why taking a second reading narrows the uncertainty band most at the
sensor. [Explore the same predictions in 3D →](https://dmoliveira.github.io/scikit-learn-in-rust/#models/repeat-sensor)

The default Python package uses the same Rust regression and classification
solvers. [Compare prior and posterior uncertainty](docs/gaussian-process.md#predicting-in-python)
for one or several targets.

`BayesianRidge` learns the noise precision α and one coefficient precision
λ. The fitted mean matches ridge with penalty λ/α. `ARDRegression` learns
a different precision per feature, dropping weights with high precision.
Use `predict_with_std` for the mean and standard deviation of a new response.

```rust
use sklearn_rust::{array, linear_model::BayesianRidge};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let fit = BayesianRidge::default().fit(&x, &array![1., 3.2, 4.9, 7.])?;
    let (mean, std) = fit.predict_with_std(&array![[1.5], [6.]])?;
    assert!(std[1] > std[0]); // extrapolation is less certain
    println!("means: {mean}, predictive standard deviations: {std}");
    Ok(())
}
```

Both models store a factored covariance. For wide data this avoids a
square matrix over features unless you explicitly call `covariance()`.
[Tests](tests/bayesian.rs) cover a 20,000-feature fit, integer weights,
uncertainty in unseen directions and pruning every coefficient.

## 📈 Counts, costs and rates

Use `PoissonRegressor` for counts or rates, `GammaRegressor` for strictly
positive measurements and `TweedieRegressor` with power between 1 and 2 for
outcomes such as insurance costs that include zeros. The log link keeps
predicted means positive. For rates, pass exposure as `sample_weight`:

```rust
use sklearn_rust::{array, linear_model::PoissonRegressor};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[0.], [0.], [1.], [1.]];
    let claims = array![1., 3., 4., 6.];
    let years = array![10., 30., 10., 15.];
    let rates = &claims / &years;
    let fit = PoissonRegressor::new(0.).fit_with_sample_weight(&x, &rates, &years)?;
    println!("annual rates: {:.3}", fit.predict(&array![[0.], [1.]])?);
    Ok(())
}
```

Training accepts dense or CSR inputs. `GlmOptions` controls regularization:
set `l1_ratio` to mix L1 and L2 penalties on the slopes. `score` reports
the fraction of deviance explained (D²) relative to predicting the mean.
Power zero with the identity link reduces to ordinary squared loss.
[Change exposure in 3D](https://dmoliveira.github.io/scikit-learn-in-rust/#models/poisson)
or inspect the [weighted fits and optimality checks](tests/glm.rs).

## 🔎 Neighbors and outliers

`NearestNeighbors`, the k and radius estimators and `LocalOutlierFactor`
default to Euclidean distance. Try [changing the closest
row](docs/fitted-state.md#can-one-setting-reverse-the-nearest-neighbor)
with `metric="manhattan"`. In Rust, pass the fitted index to `fit_index`
or `fit_multiple_index`. Low-dimensional dense rows can use a KD-tree.
If either input is sparse, the search scans rows without expanding them.
Try [an unseen word and an empty document](docs/fitted-state.md#what-is-the-nearest-document-to-an-unseen-word).
Omit `X` in `kneighbors` or `radius_neighbors`
to exclude each training row from its own neighborhood. The graph methods
and both neighbor transformers return SciPy CSR matrices, including explicit
zero distances for duplicates. [Reference checks](tests/test_neighbors.py)
cover search, radius classification and regression, and local density ratios.

For several targets, the k and radius classifiers and regressors reuse
one fitted index and one search per query row. Use `fit_multiple` or
`fit_multiple_sparse` in Rust, or pass a target matrix to Python `fit`.
Each classification output has its own sorted classes. For example,
[two targets with two and three classes](tests/multi_neighbors.rs) give
two probability matrices with different widths.

```python
from sklearn_rust import LocalOutlierFactor

model = LocalOutlierFactor(n_neighbors=2, novelty=True)
model.fit([[0], [.1], [.2], [.4], [6]])
print(model.predict([[.15], [4]]))  # [ 1 -1]
```

For training-set outliers use `fit_predict` with `novelty=False`. The
[local density example](examples/local_outliers.rs) checks two new points
against the same fitted neighborhood.
Equal-distance neighbors are ordered by training row, which can affect scores
when several neighbors tie for the last spot.

For a supervised projection before k-NN, `NeighborhoodComponentsAnalysis` learns
a linear distance metric with L-BFGS. In Python `init="auto"` starts with
LDA when the target fits the available class directions; otherwise it
chooses PCA or the identity. You can also supply a matrix or use `"random"`.
Pairwise work is quadratic, but training avoids a square distance matrix.

## 🏷️ Learning from partial labels

Use `semi_supervised::UNLABELED` for unknown Rust class IDs. `LabelPropagation`
keeps the seed labels fixed; `LabelSpreading` blends them with neighbor
scores. Both work with dense and CSR features. The default RBF graph takes
quadratic space during fitting. Choose `Affinity::Knn(k)` to keep only
`k` neighbor IDs per row. `SelfTrainingClassifier` instead refits a classifier
on confident predictions. [See the Rust examples and checks](tests/semi_supervised.rs).
The optional NumPy interface uses `-1` for unknown labels. Its
[reference comparisons](tests/test_semi_supervised.py) check both kernels,
mixed dense/CSR queries and the round each pseudo-label was assigned.

```rust
use sklearn_rust::{array, semi_supervised::{LabelPropagation, UNLABELED}};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[0.], [0.15], [0.4], [0.6], [0.7], [1.]];
    let y = array![2, UNLABELED, UNLABELED, UNLABELED, UNLABELED, 9];
    let fit = LabelPropagation::default().fit(&x, &y)?;
    assert_eq!(fit.transduction(), array![2, 2, 2, 9, 9, 9]);
    Ok(())
}
```

## 📐 Covariance and sparse precision

`EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf` and `OAS` support
`partial_fit` with **O(p²)** state for `p` features. Rust’s `CovarianceStats`
can also merge independent shards and choose shrinkage after the last batch.
See the [million-row stream](examples/covariance_stream.rs).

```python
from sklearn_rust import LedoitWolf

model = LedoitWolf().partial_fit([[0, 1], [2, 4]])
model.partial_fit([[3, 6], [5, 8]])
print(round(model.shrinkage_, 3))              # 0.394
print(model.mahalanobis([[2, 3]]).round(3))  # [0.548] (squared distance)
```

`GraphicalLasso` uses block coordinate descent and checks the dual gap
and inverse residual. `GraphicalLassoCV` compares fixed or refined penalty
grids on parallel folds. `MinCovDet` and `EllipticEnvelope` estimate a robust
center and covariance using seeded FastMCD. For large inputs, the search
uses up to 500 starts on shuffled subsets before full-data refinement.
See the [scikit-learn comparisons](tests/test_covariance.py).

`LinearDiscriminantAnalysis` shares one covariance across classes. Its
default SVD solver can project wide data without forming a dense feature
covariance. `QuadraticDiscriminantAnalysis` fits a separate shape per class.
Both support class priors, probabilities and regularized eigen solvers.
[Compare the two decision rules](https://dmoliveira.github.io/scikit-learn-in-rust/#models/qda)
on classes with the same center and opposite correlations.

In Python, `LinearDiscriminantAnalysis.get_feature_names_out()` labels the
fitted projection. If SVD finds only one discriminant direction for three
classes, it returns one name, matching `transform`. Scikit-learn 1.10 can
return two names in that case. [Projection checks →](tests/test_discriminant.py)

## 🌀 Kernel methods

`KernelRidge` supports sample weights and a separate penalty per output.
`KernelPCA` learns principal coordinates from a centered kernel, with an
optional ridge map back to the original features. Both accept dense, CSR
or precomputed kernels. Fitting needs a square training matrix; predictions
and transforms evaluate new rows in blocks.

```python
from sklearn_rust import KernelRidge

fit = KernelRidge(alpha=.2, kernel="rbf", gamma=.4)
fit.fit([[0], [1], [3], [4]], [1, 2, -1, 1], sample_weight=[1, 0, 2, 3])
print(fit.predict([[1], [2]]).round(3))  # [ 0.17  -0.955]
```

For larger datasets, use `Nystroem` to sample landmarks or fit an
`RBFSampler` once and reuse its frequencies in every batch. The
[streaming example](examples/kernel_stream.rs) compares ridge on the
original coordinates with ridge on random Fourier features.
`PolynomialCountSketch`
uses FFT convolution, and `AdditiveChi2Sampler` preserves CSR output for
nonnegative histograms. `SkewedChi2Sampler` maps log-shifted features.
[Reference tests](tests/test_kernels.py) compare seeded maps, eight pairwise
kernels, `KernelCenterer` and held-out predictions against scikit-learn.

## 🌳 Decision trees

`DecisionTreeClassifier` and `DecisionTreeRegressor` fit weighted examples.
Inspect leaf IDs with `apply`, or
compare `feature_importances_` in Python. The classifier supports Gini and
entropy; the regressor uses squared error. `ExtraTreeClassifier` and
`ExtraTreeRegressor` draw randomized thresholds. Matching random seeds across
libraries can yield different splits. See the [reference tests](tests/test_tree.py).

`RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`
and `ExtraTreesRegressor` train trees in parallel, then combine predictions
in a fixed order. With `bootstrap=True, oob_score=True`, each training row
gets a prediction using only trees that skipped it. Check `oob_counts_` for
rows without votes. The [forest lab](https://dmoliveira.github.io/scikit-learn-in-rust/#models/forest)
uses [32 trees trained in Rust](examples/forest_surface.rs) when the site is built.

For a matrix of targets, use `fit_multiple(&x, &y, weights)` in Rust or
`fit(X, y)` in Python. Each tree chooses a single partition by averaging
impurity across the outputs. For example, given input columns `a` and `b`
and targets `[a, b, 4 + b]` on the four equally weighted binary input pairs,
a depth-one tree chooses `b`. Its prediction for `a` is the mean `0.5` in
regression and the smaller tied class `0` in classification.
[`predict_proba` returns one matrix per output](tests/multi_trees.rs).
Forest members share the draw across outputs. Python supports out-of-bag
scores for multiple regression targets and for multilabel indicators with
equal class counts. Check [the shapes and scoring examples](tests/test_multi_trees.py).

These eight estimators accept dense or CSR inputs in Rust, and dense or
SciPy sparse inputs in Python. You can train on one layout and query with
the other. Dense NaNs follow learned branches. Sparse values must be
finite, and an absent entry is an observed zero. The splitter indexes the
stored entries by column once per fit. Each active tree reuses one column
of scratch space. Prediction reads the CSR rows directly. The feature
shuffle and the importance vector still scale with the number of columns.
See the [wide sparse example and dense comparisons](tests/sparse_tree.rs).

`BaggingClassifier` and `BaggingRegressor` fit CART trees in the default
build. Each tree can draw a different set of columns. With
`bootstrap_features=True`, two positions can refer to the same column.
Inspect the draws with `estimators_features_` in Python or
`feature_subsets()` in Rust. The splitter reads the original dense or
finite CSR matrix through this mapping, avoiding a separate matrix per
tree. Dense NaNs follow each tree's learned route.

Sample weights set draw probabilities. Each tree trains on the number of
times each row was drawn. For weights `[2, 0, 5, 1]`, `max_samples=None`
draws four rows and `max_samples=1.0` draws eight. An integer gives the
exact count. The Rust method `fit_with_sampling` returns the fit and
count. [Reproduce the seeded draws](tests/sparse_bagging.rs) or
[compare with scikit-learn](tests/test_bagging.py). Tree split ties can
differ across libraries.

`GradientBoostingRegressor` fits successive residuals under squared loss.
`GradientBoostingClassifier` supports binary and multiclass log loss. Both
accept dense or finite CSR inputs, sample weights and row subsampling.
The split search builds one column index per sparse fit and shares it
across stages and classes. Use `staged_predict` to evaluate each stage on
validation rows after a single fit. The iterator keeps the query in its
original dense or CSR form and shares the fitted trees. [Compare every stage to
scikit-learn](tests/test_boosting.py) or [explore the same grid as the forest](https://dmoliveira.github.io/scikit-learn-in-rust/#models/boosting).

`AdaBoostClassifier` uses discrete SAMME with weighted stumps.
`AdaBoostRegressor` draws rows with replacement and returns a weighted
median of the tree predictions. In Rust and both Python builds, fit
either estimator on finite dense or CSR rows. The splitter shares one
column index across rounds. Repeated row IDs count separately toward
the minimum leaf size, even when they refer to the same reading.
[Follow an R2 draw](tests/sparse_adaboost.rs) or [compare the fitted
rounds with scikit-learn](tests/test_adaboost.py). Tree split ties can
differ between libraries. The older `algorithm="SAMME.R"` still uses
FerroLearn in the full Python build and requires unweighted dense input.

## 🗃️ Cluster a stream

`KMeans` runs Lloyd iterations over the entire dataset. `MiniBatchKMeans`
updates each center with the weighted mean of the rows assigned to it,
including the weight accumulated in earlier batches. Both accept dense
and CSR matrices, explicit starting centers, random rows or greedy
k-means++ initialization. `transform` returns distances to all centers;
`score` returns negative inertia. `KMeans` accepts seeds from 0 through
4,294,967,295, the same range as NumPy's `RandomState`.

```rust
use sklearn_rust::{array, cluster::MiniBatchKMeans};

fn main() -> sklearn_rust::Result<()> {
    let mut fit = MiniBatchKMeans::new(2).partial_fit(&array![[0.], [2.], [8.], [10.]])?;
    fit.partial_fit(&array![[1.], [12.]])?;
    println!("centers: {}", fit.centers());
    println!("groups: {}", fit.predict(&array![[1.], [9.]])?);
    Ok(())
}
```

Use `partial_fit` to process each supplied batch once. `fit` instead draws
weighted batches with replacement and monitors smoothed inertia. Set
`compute_labels: false` to skip the final labeling pass. The
[stream example](examples/cluster_stream.rs) clusters sparse documents
without retaining earlier batches.

`BisectingKMeans` grows a tree by repeatedly splitting the group with the
greatest inertia or the most rows. `predict` follows the two-way decision
at each branch. The nearest final center can be in another branch;
[compare the two decisions](tests/cluster.rs) with `fit.leaves.predict`.

`MeanShift` finds peaks without specifying a cluster count. It moves each
seed to the mean of its neighbors, then keeps the densest candidate within
each bandwidth. Use `bin_seeding` to start fewer searches, or supply seeds
directly. `estimate_bandwidth` can sample rows before making exact neighbor
queries. Both routines reuse per-worker buffers instead of storing a graph.

`AffinityPropagation` chooses representative training rows. Supply dense
or CSR features, or use `fit_precomputed` with a square similarity matrix.
Higher preferences make a row more likely to become an exemplar. Unlike
mean shift, the message updates need quadratic memory in the row count.

### Hierarchical clusters and feature groups

`AgglomerativeClustering` builds a dendrogram you can cut repeatedly.
Single linkage scans a minimum spanning tree using linear working memory.
Ward, average and complete linkage use a nearest-neighbor chain and store
one distance per pair. Ward requires Euclidean features. The other linkages
also accept Manhattan, cosine or precomputed distances.

```rust
use sklearn_rust::{array, cluster::{AgglomerativeClustering, TreeCut}};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[0.], [2.], [7.], [10.]];
    let fit = AgglomerativeClustering::new(2).fit(&x)?;
    println!("Two groups: {}", fit.labels);
    println!("Below 3: {}", fit.tree.cut(TreeCut::Distance(3.))?);
    Ok(())
}
```

The distance threshold is strict: the pair separated by 3 stays apart.
`FeatureAgglomeration` applies the same procedure to columns. Its transform
averages each group, including implicit zeros in CSR rows. Its inverse
repeats those means in the original feature order.

`Birch` can compress a stream before clustering it. Set `n_clusters: None`
and `compute_labels: false` while calling `partial_fit`, then call
`finalize(Some(4))` to run Ward once on the leaf summaries. `threshold`
limits each leaf entry's root-mean-square radius. Try changing it in the
[sensor example](examples/birch_stream.rs) and counting how many leaf
summaries BIRCH keeps.

### Density at several scales

`OPTICS` orders rows by reachability. One fitted graph can yield several
partitions: cut it at a fixed radius, or find nested valleys with Xi.
The graph stores one key and predecessor per row. A finite `max_eps` lets
the KD-tree prune distant neighborhoods on narrow dense Euclidean inputs.

```rust
use sklearn_rust::{array, cluster::OPTICS};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[0.], [10.], [1.], [11.], [2.], [12.], [50.]];
    let graph = OPTICS { max_eps: 2., ..OPTICS::new(2) }.graph(&x)?;
    assert_eq!(graph.dbscan(1.)?, array![0, 1, 0, 1, 0, 1, -1]);
    assert_eq!(graph.xi(0.05, None, true)?.hierarchy, [[0, 2], [3, 5]]);
    Ok(())
}
```

`-1` means noise. Xi spans include both endpoints and index the fitted
ordering, while labels and reachability values index the original rows.

`HDBSCAN::new(5).fit(&x)?` builds a minimum spanning tree using the
greater of each pair's distance and its two core radii. Choose stable
branches with `ClusterSelection::Eom` or fine-grained groups with
`ClusterSelection::Leaf`. The result includes membership strengths and
offers `dbscan_clustering(distance, min_size)` to cut the tree without
border points. Optional centroids and medoids use those strengths as
weights. The exact spanning-tree pass uses linear working space and takes
quadratic time in the worst case. For narrow Euclidean inputs it can
[skip a whole block of points](docs/sparse-distances.md#when-can-hdbscan-skip-an-edge).
Equal-weight edges keep their insertion order. A different tie order in
NumPy's default sort can change branch membership or strength at a split.

### Group curved shapes

`SpectralClustering` builds a similarity graph and groups rows in its
Laplacian coordinates. Try a nearest-neighbor graph for two nested rings:
each ring can be connected even when both have the same geometric center.
Choose K-means for repeated starts, discretization for alternating rotations
and assignments, or pivoted QR for a single deterministic rotation.

```rust
use sklearn_rust::{array, cluster::{AssignLabels, SpectralAffinity, SpectralClustering}};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[0.], [0.2], [0.5], [3.], [3.1], [3.4]];
    let cfg = SpectralClustering {
        affinity: SpectralAffinity::NearestNeighbors(3),
        assign_labels: AssignLabels::ClusterQr,
        ..SpectralClustering::new(2)
    };
    println!("Groups: {}", cfg.fit_predict(&x)?);
    Ok(())
}
```

For rectangular tables, `SpectralCoclustering` pairs rows and columns in
one shared label space. `SpectralBiclustering` learns a checkerboard with
separate row and column labels. Use `BiclusterOptions` to choose scaling,
bistochastic balancing or dense log interactions. The CSR path works
with a truncated sparse SVD and projects only the selected directions.

## 🗂️ Sparse text classification

Fit the vocabulary on the training documents and reuse it for predictions:

```python
from sklearn_rust import MultinomialNB, TfidfVectorizer

words = TfidfVectorizer(sparse_output=True)  # requires the sparse extra
x = words.fit_transform(["rose soil", "garden rose", "score goal", "goal ball"])
model = MultinomialNB().fit(x, ["plant", "plant", "sport", "sport"])
print(model.predict(words.transform(["rose bloom", "goal kick"])))
# ['plant' 'sport']
```

`CountVectorizer`, `TfidfTransformer` and `TfidfVectorizer` return dense arrays
by default. With `sparse_output=True` they return SciPy CSR matrices.
New count vectorizers return `int64`. Use `dtype="float64"` for floating-point
counts. In [lesson 107](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook),
give the vocabulary just one column. [Which word wins?](docs/vocabulary.md)
Pass the fitted count vectorizer's `get_feature_names_out()` to
`TfidfTransformer.get_feature_names_out()` to keep the terms as labels.
[Check the vocabulary order →](tests/test_text.py)

For repeated searches, **index the document counts once**. This Rust
extension to `TfidfTransformer` returns only the requested scores and
document rows, in descending score order. Earlier rows win ties.

```python
from sklearn_rust import CountVectorizer, TfidfTransformer

counts = CountVectorizer(sparse_output=True)
docs = counts.fit_transform(["rose soil", "rose garden", "goal ball"])
index = TfidfTransformer(sublinear_tf=True).fit_index(docs)
scores, rows = index.top_k(counts.transform(["rose", "unseen"]), k=2)
print(rows.tolist())  # [[0, 1], [0, 1]]
```

The second query has no matches, so both scores are zero. Keep the
fitted vectorizer with the index. See [the SciFact comparison](docs/research/scifact-postings.md)
for build time, memory and a partial-sort baseline.

`TfidfTransformer`, `BernoulliNB`, `MultinomialNB` and `ComplementNB` accept
sparse inputs directly. Discrete Bayes models use nonnegative scalar
smoothing. [See how a tiny floor can change the winner](docs/fitted-state.md#can-a-tiny-pseudocount-change-the-winner).
`CategoricalNB` accepts dense nonnegative integer codes. A new smoothing
value applies to accumulated counts. A new `BernoulliNB` cutoff changes
which **incoming** signals count as hits. [Try the two rules in 3D →](https://dmoliveira.github.io/scikit-learn-in-rust/#models/rain-rule)

The [Rust example](examples/sparse_text.rs) turns documents into sparse
TF-IDF rows and classifies new text with multinomial naive Bayes.
Both TF-IDF estimators accept `norm`, `use_idf`, `smooth_idf` and
`sublinear_tf`. In Rust, pass `TfidfOptions` to `fit_with_options`.
See [why the saved vocabulary matters](docs/fitted-state.md#what-if-the-columns-trade-places)
and how to keep a sparse count matrix small with `use_idf=False`.

For named measurements, Python's `DictVectorizer` returns CSR by default.
Use `sparse=False` for a NumPy array. Rust's `DictVectorizer::transform_sparse`
keeps explicit zeros and skips unseen names. Try [lesson 105](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook)
to tell a zero reading from an absent gauge.
[Select two columns with the same display name](docs/fitted-state.md#can-two-columns-both-be-called-1)
and recover their separate readings after reloading the model.

### Check word boundaries before training

Inspect the terms on a sample of your training text:

```python
from sklearn_rust import CountVectorizer

docs = ["किताब है", "किताब red", "blue"]
print(CountVectorizer().fit(docs).get_feature_names_out().tolist())
# ['blue', 'red', 'किताब', 'है']
```

The default `CountVectorizer` in scikit-learn 1.10.0 keeps only `blue` and
`red` here (see [scikit-learn/scikit-learn#30935](https://github.com/scikit-learn/scikit-learn/issues/30935)).
Our `CountVectorizer`, `TfidfVectorizer` and `HashingVectorizer` share a
[tokenizer](src/feature_extraction.rs) that lowercases text and keeps runs
of at least two Unicode scalar values matching Rust's `is_alphanumeric()`
or `_`. Rust counts the vowel signs in `किताब` and `है` as alphabetic,
while Python's default `\w` excludes them. The virama (`U+094D`) breaks
the Rust run too: `हिन्दी english` yields `हिन`, `दी` and `english`.

This character rule can split Indic words. Different boundaries change
feature columns and TF-IDF weights, so reuse the training vectorizer for
prediction. Even with the same hash width, different terms can populate
different buckets.

To work without a vocabulary, use `HashingVectorizer`. Try
`HashingVectorizer(ngram_range=(1, 2)).build_analyzer()("red fox")`
in Python to see `["red", "fox", "red fox"]` before hashing. In Rust,
`HashingOptions::analyze` shows the same windows. [Does a cancelled
word still count as present?](docs/hashing.md#does-a-cancelled-word-still-count-as-present)

### Discover topics without labels

Fit `CountVectorizer` on the training documents and pass its CSR counts to
`LatentDirichletAllocation::new(3).fit(&counts)` to discover three topics.
`transform` returns the topic proportions for each document; empty rows
receive the symmetric prior. `score` reports a variational lower bound,
and `perplexity` converts it to a per-token measure (lower is better).
Compare on the same held-out documents with a fixed vocabulary.

Batch training infers document weights in parallel blocks and merges them
in input order. `partial_fit` makes online updates, using `total_samples`
to scale each batch to the estimated corpus size. The model keeps
topic-by-term arrays and the random stream between calls.
[Sparse and streaming checks →](tests/topics.rs)

## 🧩 Choosing a projection

| Estimator | Training method | When to use it |
|---|---|---|
| `PCA` | Full centered SVD on dense data, implicit centering on CSR; optional whitening | Keep directions of variation around the training mean |
| `IncrementalPCA` | Update a truncated basis with `partial_fit` | Dense batches; batch boundaries can affect the result |
| `TruncatedSVD` | Full uncentered SVD on dense data, seeded randomized SVD on CSR | Measure from zero, for example in a document-term matrix |
| `FastICA` | Whiten, then rotate to separate statistically independent signals | Recover sources mixed across several sensors |
| `FactorAnalysis` | Estimate common factors and a separate noise variance for each feature | Compare latent dimensions by held-out log likelihood |
| `NMF` | Alternate nonnegative updates of sample weights and dictionary rows | Explain counts as sums of parts |
| `MiniBatchNMF` | Discount earlier dictionary updates as new batches arrive | Learn topics from a stream of document counts |
| `DictionaryLearning` | Alternate L1 coding with unit-ball atom updates | Explain each observation with a few reusable patterns |
| `SparsePCA` | Learn sparse loadings, then fit a ridge encoder | Identify a small set of features behind each axis |
| `GaussianRandomProjection` | Seeded Gaussian axes with variance `1/k` | Reuse a fixed map across batches without a decomposition |
| `SparseRandomProjection` | Signed weights with default density `1/√p` | Wide CSR inputs where a dense map would be expensive |

These models support `transform` and `inverse_transform`. Python `IncrementalPCA.fit`
also accepts sparse input and densifies one batch at a time. The
[projection lab](https://dmoliveira.github.io/scikit-learn-in-rust/#projection)
shows how centering changes the axis that gets retained.
In the [blank note notebook](notebooks/blank-note.ipynb), see why a
sparse row without a single stored entry can have a nonzero PCA score.

`FastICA::new(2)` looks for two independent signals. The parallel algorithm
updates both directions together; deflation extracts one at a time. Both
accept dense training data and transform new dense or CSR rows. Component
order and signs can change across fits, so [check source correlations and
held-out reconstruction](tests/ica.rs) rather than comparing labels.

To supply a custom contrast, use Rust `fit_with_contrast` or Python
`FastICA(fun=contrast, fun_args=options)`. The Python function receives
all projected samples at once: a row per direction in parallel mode,
or a vector in deflation mode. Return the values and the derivative
averaged over the last axis. The [whole-projection comparison](tests/test_latent.py)
uses the fourth moment of each direction to set its cubic coefficient.

`FactorAnalysis::new(2)` returns the posterior mean of two latent variables
for each row. `inverse_transform` reconstructs the shared signal. Varimax
and quartimax rotate the loadings without changing the fitted covariance.
`score_samples` works in factor space, so [20,000 features](tests/factor_analysis.rs)
can be scored without building a 3.2 GB covariance. Only `get_covariance`
and `get_precision` explicitly return feature-by-feature matrices.

`NMF::new(3).fit_transform(&counts)` returns the fitted dictionary and
three nonnegative weights per row. `transform` encodes new observations
with the dictionary fixed. Coordinate descent minimizes squared error;
`NmfSolver::Multiplicative` also supports KL (`beta_loss = 1.`) and
Itakura–Saito (`0.`, positive data only). For CSR counts the squared-error
and KL solvers [fit and score without forming the dense product](tests/nmf.rs).
`MiniBatchNMF::new(3).partial_fit(&counts)` starts an online model.
Each subsequent `partial_fit` estimates weights just for the new rows.
The model keeps the dictionary and two running sums, three values per
topic and feature. Set `forget_factor` closer to zero to adapt faster.

For KL loss, `NMF.transform` charges the L1 penalty once per weight.
This differs from scikit-learn 1.10, which adds it to a cached sum again
on each iteration. The [reference checks](tests/test_nmf.py) compare the
one-component result with its exact solution.

`DictionaryLearning::new(8).fit_transform(&x)` returns a dictionary and
the training codes used to update it. For new rows `transform` defaults
to orthogonal matching pursuit. `SparseCoding` also offers least-angle
regression, two Lasso solvers and soft thresholding. Enable `split_sign`
to keep positive and negative activations in separate columns.
[Coding and reconstruction checks →](tests/dictionary.rs)

`SparsePCA` instead learns a dictionary on the **transposed**, centered
training matrix. Increase `alpha` to zero out more loadings. Since the
axes can overlap, `transform` solves a regularized least-squares problem
using a cached encoder. `ridge_alpha` controls that regularization without
changing the loadings. [Projection checks →](tests/sparse_pca.rs)

`SpectralEmbedding` places nearby rows together using the low-frequency
modes of a graph Laplacian. It embeds the training set as a whole. Use
`SpectralAffinity::NearestNeighbors(k)` for a sparse graph, or supply
nonnegative similarities with `SpectralAffinity::Kernel(Kernel::Precomputed)`.
Large sparse graphs with few requested modes use a restarted Krylov basis
and check the eigenpair residuals. Small graphs and dense kernels use a
full symmetric eigendecomposition.

`ClassicalMDS(k).fit(&distances)` double-centers squared distances and
returns principal coordinates and their eigenvalues. Start from dense or
CSR features with `fit_with_metric`. `MDS::new(k)` refines a classical
map by minimizing stress. For ordinal data set `metric_mds: false`:
the Rust solver sorts the nonzero dissimilarities once, pools ties, and
fits a monotone curve each iteration. Choose `MdsInit::Random` for seeded
restarts. Both scaling methods store a full sample-by-sample distance matrix.

`Isomap` replaces direct distances with shortest paths on a neighbor graph.
Choose `IsomapNeighbors::Count(k)` or `IsomapNeighbors::Radius(r)`. Check
`n_connected_components` before interpreting the map: disconnected parts
are bridged at their closest rows. `transform` attaches each new row
independently, using one path buffer per worker. [Bent-path example](tests/manifold.rs)

`LocallyLinearEmbedding` represents a row by a weighted combination of its
neighbors. Choose standard or modified LLE, Hessian eigenmaps or local
tangent space alignment (`LleMethod::Ltsa`). Each uses a dense global
eigensolve. New rows reuse the training coordinates through local interpolation.

In Python, `get_feature_names_out()` labels the fitted coordinates of `Isomap`,
`LocallyLinearEmbedding` and `NeighborhoodComponentsAnalysis`. A neighbor
graph has a different shape: `KNeighborsTransformer` and
`RadiusNeighborsTransformer` return one name per **training row**, even
when transforming a single query.

`TSNE` fits a visualization rather than a reusable projection. Select
`TsneMethod::Exact` for all pairs or `TsneMethod::BarnesHut { angle: 0.5 }`
for sparse attractions and approximate repulsion in up to three dimensions.
Dense and CSR features support the default centered PCA start. For
precomputed distances use `TsneInit::Random` or supply starting coordinates.
Use `manifold::trustworthiness` to check how well
neighbors survived the embedding. Compare neighborhoods across runs:
t-SNE coordinates can rotate, reflect and settle at different local minima.
The [sparse t-SNE example](examples/sparse_tsne.rs) maps points on separate
rings and measures how well their neighborhoods survive.

Use `SparseRandomProjection::new(k)` to choose the width, or `Default::default()`
to use the Johnson–Lindenstrauss bound. A fitted sparse map's `transform_sparse`
keeps inputs and outputs in CSR. Its column index stores only sampled weights;
the [billion-column test](tests/random_projection.rs) exercises this path.
Calling `inverse_transform` explicitly builds and caches a dense pseudoinverse.
It finds a minimum-norm reconstruction, so the original row may differ.
In the [3D distortion lab](https://dmoliveira.github.io/scikit-learn-in-rust/#models/random-projection),
watch pairs of equally distant rows stretch or compress as the output
width changes. [Rust surface generator →](examples/projection_surface.rs)

### Learn from two measurements of the same samples

Use `cross_decomposition` when each row of `X` has a matching row in `Y`.
For example, predict two measurements of a liquid from a sensor array:

```rust
use sklearn_rust::{array, cross_decomposition::PLSRegression};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[0.,0.], [1.,0.], [0.,1.], [1.,1.]];
    let y = array![[1.,2.], [3.,3.], [2.,5.], [4.,6.]];
    let model = PLSRegression::new(2).fit(&x, &y)?;
    println!("{}", model.predict(&array![[0.5,0.5]])?); // 2.5, 4
    Ok(())
}
```

`PLSRegression` removes the part of both blocks explained by each predictor
score. `PLSCanonical` uses a separate score for each block. `CCA` looks for
correlated scores, while `PLSSVD` takes a single SVD of the cross-product.
All four center the training columns and scale by sample deviation by default.

Compare [covariance](https://dmoliveira.github.io/scikit-learn-in-rust/#models/pls)
with [correlation](https://dmoliveira.github.io/scikit-learn-in-rust/#models/cca)
on the same paired signals. In the [Rust simulation](examples/paired_surfaces.rs),
amplifying the noisier signal changes the leading PLS direction while the
strongest canonical correlation stays at 0.96.

When both blocks are wider than the sample count, the SVD solver reduces
the problem to a sample-sized matrix with two thin QR factorizations.
Prediction works through the scores; call `coefficients()` only when you
need the full targets-by-features matrix. [Wide-input checks](tests/cross_decomposition.rs)

With `serde`, save `PlsModel` or `CrossSvd` to reuse both projections.
`PlsModel::score_with_sample_weight` computes R² per target with the
supplied validation weights, then averages over targets. Python accepts
`score(X, y, sample_weight=w)` on the three regressors.
[Reload examples](tests/test_cross_decomposition.py)

## 🧩 Fill missing values

All three imputers accept `missing_values=-99` in Python if a sensor uses
`-99` for missing readings. In Rust, call `rule.fit_with_marker(&rows, -99.)`
for `KNNImputer` and `IterativeImputer`. `SimpleImputer` takes a third
argument to request indicators: `rule.fit_with_marker(&rows, -99., true)`.
The default marker is NaN. With a finite marker all readings must be finite.

`SimpleImputer` learns means, medians or the most frequent number in
each column. With `Strategy::MostFrequent` (`strategy="most_frequent"`),
the smallest value wins a tie. For example, `[-2, 0, 0, -2]` gives `-2`,
even if CSR omits both zeros. To use a fixed value, choose
`Strategy::Constant(-3.)` in Rust or `strategy="constant", fill_value=-3`
in Python. The constant must be finite. Python defaults to zero.
For `most_frequent`, Python `SimpleImputer` rejects observed integers
that would round on conversion to `f64`. This keeps distinct readings
from being counted as a single value.

`KNNImputer` uses a different donor set for each missing column. It compares the
coordinates both rows observed, falling back to the training mean if none
overlap. Each worker keeps at most twice `k` candidates per missing column.
Use `add_indicator=True` on any of the three imputers to append flags for
columns that had missing values during training. A missing value in a new
column at prediction time doesn't change the number of flags. In Python,
inspect `indicator_.features_` for the corresponding input positions.
To get just the flags, use `model.indicator_.transform(np.isnan(query))`
for NaNs or `model.indicator_.transform(query == -99)` for that sentinel.
An independently fitted `MissingIndicator` takes the raw `query`.
To flag a finite sentinel such as `-99`, use
`MissingIndicator::fit_with_marker(&rows, -99., false, true)` in Rust or
`MissingIndicator(missing_values=-99)` in Python. Python object arrays
also support strings and `None`.
[Missing-data checks →](tests/imputation.rs)

For numeric CSR or CSC input, `SimpleImputer` and `MissingIndicator` return
CSC by default in Python. Standalone indicators accept `sparse=True` for
CSC or `False` for dense output on every query. A blank position counts as
an observed zero, so a sparse marker must be nonzero or NaN.
[Try a sparse sensor table](docs/fitted-state.md#what-does-a-blank-sparse-reading-mean)
and see why the flags alone can cost more space in sparse form.

In Python, call `get_feature_names_out()` on a fitted imputer or
`MissingIndicator`. Pass the original column names to label the output.
For example, if only `age` was missing and its entire training column was
empty, `KNNImputer(add_indicator=True)` maps `["age", "height"]` to
`["height", "missingindicator_age"]`. With `keep_empty_features=True`,
`age` stays first. Unlike scikit-learn 1.10, the wrapper names that retained
zero column too. [Column order checks →](tests/test_imputation.py)

`IterativeImputer` accepts the same four choices for `initial_strategy`.
`fill_value` sets the constant in Python. Each round estimates one
column at a time from the current values of the others, using Bayesian ridge
on rows with an observed target. A fitted chain stores the linear predictors
in order and replays them on new rows. Use `fit_with_linear` to supply a
different linear estimator, or `n_nearest_features` to sample predictors
by absolute correlation. The latter builds a square correlation matrix.

## 📊 Transform skewed features

`QuantileTransformer::new(101)` estimates 101 landmarks per feature.
It maps values to training ranks or, with `QuantileOutput::Normal`, to
normal scores. Repeated interior landmarks share a midpoint rank. Values
past the training range are clipped, so `inverse_transform` cannot recover
how far beyond the range they were.

Dense fits accept sample weights and skip NaNs. On CSR data,
`transform_sparse` changes stored entries only. By default a fit counts
implicit zeros without expanding them; use `ignore_implicit_zeros` to
estimate ranks just from stored values. [Sparse and weighted checks →](tests/quantile_map.rs)

`PowerTransformer` estimates a smooth transformation by maximum likelihood
for each column. Its default Yeo–Johnson method accepts negative numbers
and zero. For strictly positive features, use `PowerMethod::BoxCox`.
Both methods skip missing observations, preserve NaNs and standardize the
result by default. [Likelihood and inverse checks →](tests/power.rs)

`KBinsDiscretizer` divides each column into equal widths, quantiles or
one-dimensional k-means regions. Use `transform` for ordinal codes and
`transform_sparse` for one-hot columns. Each input field contributes one
stored entry, even with 100,000 bins. Inverse transforms return interval
midpoints. [Weighted and wide-output checks →](tests/discretization.rs)

`SplineTransformer` creates smooth features for a linear model. Use periodic
splines for a clock or calendar. Each reading activates at most `degree + 1`
basis functions. `transform_sparse` evaluates just those functions, without
a square coefficient table. The [wide preprocessing example](examples/wide_preprocessing.rs)
checks that each row of spline weights sums to one.
Degree-one linear extrapolation uses each
column's own boundary intervals. This matches independent one-column
scikit-learn 1.10 fits; its multi-column loop changes the degree after
the first feature. [Periodic and sparse checks →](tests/splines.rs)

## 🧩 Encode categories

`LabelEncoder` learns a sorted target vocabulary. `LabelBinarizer` uses
one column for binary targets, while `MultiLabelBinarizer` treats each
row as a set. [Choose the column order](docs/fitted-state.md#can-a-new-column-recover-a-missing-label)
with `from_classes` in Rust or `classes=` in Python, even before the
first row arrives.

Pass the CSR output of `MultiLabelBinarizer::transform_sparse` directly
to [`OneVsRestClassifier::fit_sparse_indicators`](src/multiclass/indicators.rs).
Use `predict_sparse_indicators` to get the positive labels in the same
column order and `score_sparse_indicators` to count exact row matches.
For weighted evaluation, call `score_sparse_indicators_with_sample_weight`
or `score_with_sample_weight` for dense targets.
The Rust reduction takes dense features. Python `OneVsRestClassifier.fit`
accepts dense or sparse indicators and uses the feature formats supported
by its base estimator. Two indicators mean two independent memberships:
both can be present or both absent.

For input features, use `OrdinalEncoder` for integer codes or `OneHotEncoder`
for one indicator block per column. Learn the order on training rows or
declare it with `from_declared_categories` in Rust or `categories=` in
Python. [Why do S and XL both decode as S?](docs/ordinal.md#why-do-s-and-xl-both-decode-as-s)

In Python, `OneHotEncoder(drop="if_binary").fit([["tea"], ["coffee"]])`
keeps just the tea indicator. Call `get_feature_names_out(["drink"])` for
`["drink_tea"]` and inspect `drop_idx_` for the omitted category index.
For custom names, pass `feature_name_combiner=lambda field, value: f"{field}={value}"`.
[Check names against encoded columns →](tests/test_one_hot.py)

Python's `LabelEncoder` and `LabelBinarizer` also accept one-shot
iterators. `fit_transform` reads each target once and reuses the labels
in Rust to learn the vocabulary and encode the rows. For example,
`LabelEncoder().fit_transform(iter(["b", "a", "b"]))` gives `[1, 0, 1]`.
Keep IDs as integers: converting `2**63 + 1` and `2**63 + 2` to floats
before fitting makes them indistinguishable.
[Try the exact integer and sparse examples →](tests/test_label_sequences.py)

For category counts without a target, Rust `CountEncoder` fits one table
per feature. `fit_transform_with_folds` counts matching rows outside each
row's fold. Use `fit_transform_with_folds_weighted` to sum units instead.
The returned map uses every training fold for future queries.
[Count parts used on other visits →](docs/sample-weights.md#how-often-was-a-part-used-on-other-visits)

`TargetEncoder::fit_transform` returns a fitted map and cross-fitted
training features. Each training row uses only targets from other folds.
New categories use the training mean or class proportions. To keep related
observations together, supply fold IDs with `fit_transform_with_folds`.
The implementation combines moments on either side of each held-out fold.
[Leakage and leave-one-out checks →](tests/target_encoding.rs)

For continuous targets with fixed smoothing, the Rust methods `fit_weighted`
and `fit_transform_with_folds_weighted` also accept finite nonnegative sample
weights. Smoothing is in weight-mass units: multiply it by the same factor as
the weights to preserve predictions. Every fold complement must have positive
mass; unseen or zero-mass categories use its weighted mean. The weighted
methods use exact integer accumulators before rounding, which can cost more
time and memory than the unweighted path. Classification and adaptive
smoothing are not supported by these methods.
[Weighted and fold-complement checks →](tests/weighted_target_encoding.rs)
· [Exact-fraction reference →](benchmarks/check_weighted_target.py)

To distinguish an estimate backed by many observations from a fallback,
`fit_transform_with_folds_and_support` returns a `TargetEncoding` with
`values` and `support` matrices. Each support is the matching category's
weight outside the row's fold, before smoothing. For new rows use the
returned `WeightedTargetMap::transform_with_support`, which counts all
training folds. `fit_weighted_with_stats` builds the same map without
cross-fitting. These opt-in methods retain sums and weights per category.
A requested support above `f64::MAX` returns an error; ordinary mean-only
queries via `map().transform` still work.

For inference, `transform_with_priors` accepts one finite estimate per
query and feature. A category with weighted target sum `S` and weight `W`
uses `(S + smooth * prior) / (W + smooth)`. With no matching weight it
returns the supplied prior, even for zero smoothing. Only use information
available at prediction time. For training features, exclude the held
fold from the prior calculation and the map fit.
[Support examples →](tests/target_support.rs)

```rust
use sklearn_rust::{array, preprocessing::{DropCategory, OneHotEncoder}};

fn main() -> sklearn_rust::Result<()> {
    let x = array![["tea", "M"], ["coffee", "S"], ["tea", "L"]];
    let encoder = OneHotEncoder::fit_with_options(&x, DropCategory::IfBinary, true)?;
    let test = encoder.transform_sparse(&array![["tea", "XL"]])?;
    assert_eq!(test.to_dense(), array![[1., 0., 0., 0.]]); // unknown size
    Ok(())
}
```

`PolynomialFeatures` expands dense or CSR input into powers and interactions.
Sparse expansion computes column positions from the active feature IDs. In
the [wide test](tests/polynomial.rs), two nonzero features out of 100,000
produce just six stored values in a space of 5,000,150,001 quadratic terms
including the bias. `FunctionTransformer` accepts a Rust closure and can
check a supplied inverse against training rows.

## 📈 Monotone regression

`isotonic::IsotonicRegression` pools adjacent violations of a rising or
falling trend. It combines tied inputs by weight, skips zero-weight rows
and retains the endpoints of flat stretches for interpolation. Set
`increasing: None` to infer direction from rank correlation. For ordered
data, `isotonic_regression` skips sorting and runs in linear time.
[Optimality checks →](tests/isotonic.rs)

## 🔍 Select features

Fit the selector on training rows. For cross-validation, refit it inside
each fold. `SelectKBest` and `SelectPercentile` rank columns; `SelectFpr`,
`SelectFwe` and `SelectFdr` threshold p-values per feature, with Bonferroni
correction or with the Benjamini–Hochberg step-up rule, respectively.
The Rust scoring functions accept dense and CSR inputs. Use `f_classif`
for one-way ANOVA, `chi2` for nonnegative counts and `f_regression` for a
continuous target. The fitted object exposes the original column indices.

```rust
use sklearn_rust::{array, feature_selection::{SelectKBest, f_classif}};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[0.,1.], [2.,3.], [4.,1.], [6.,3.]];
    let keep = SelectKBest(1).fit(&x, &array![5,5,11,11], f_classif)?;
    assert_eq!(keep.transform(&array![[9.,4.]])?, array![[9.]]);
    Ok(())
}
```

## 📏 Evaluate a model

Fit `SimpleImputer` and `VarianceThreshold` on training rows, then reuse both
on the test set. Compare your model to a `DummyClassifier` or `DummyRegressor`
using the same held-out rows. [Run the example](examples/baseline.rs):

```sh
cargo run --locked --example baseline
# Held-out MAE: training median 7.00, ridge 0.64
```

`sklearn_rust::metrics::native` in Rust and `sklearn_rust.metrics` in Python
provide accuracy, balanced accuracy, one-vs-rest F1, MAE, MSE, RMSE, R²,
Poisson, Gamma and Tweedie deviances, and the Tweedie D² score.

`RegressionStats` computes MAE, MSE, RMSE, MAPE, pinball loss, R² and
explained variance with one summary per target. Use `Pinball(0.9)` to
score a 90th percentile forecast, even after merging the batches.
Merge weighted batches before scoring: averaging
batch R² values would lose the variation between batches. RMSE takes the
square root for each target before averaging. The CSV scoring command uses
the same Rust summaries.

## 🧭 Algorithm coverage

The default Rust build compiles imports for **all 207 paths** in scikit-learn
1.10.0's [`all_estimators()` snapshot](docs/estimators.json). This includes
transformers, selectors and meta-estimators. Python bindings export all
**207 paths** (205 core and pure-Python estimators out of the box, plus
2 optional FerroLearn-backed estimators when built with `--features full`
and OpenBLAS).

> [!IMPORTANT]
> **What does 207 mean?** It counts import paths. Supported parameters,
> input formats and numerical results can differ from scikit-learn. Check the
> [coverage guide](docs/coverage.md) before relying on a particular feature.

Start with [mixed columns and cross-validation](docs/model_selection.md),
[saving and reloading a fitted workflow](docs/native-workflow.md), or
[a two-coordinate SVM step](docs/svm.md).

For optional [FerroLearn](https://github.com/dollspace-gay/ferrolearn)
backends install OpenBLAS (`brew install openblas` on macOS or
`sudo apt install libopenblas-dev` on Debian/Ubuntu) and enable `full`:

```sh
cargo run --locked --features full --example workflow
```

For a FerroLearn model, import `Fit`, `Predict` or `Transform` from the crate
root. Use the [explicit `::backend` paths](docs/coverage.md#migrating-a-full-import)
for older `full` imports. See the
[Iris workflow](examples/workflow.rs) for a training-only scaler and held-out test set.
The core k-nearest neighbors estimators use exact Euclidean search, keeping at
most `2k` candidates per active query. With `full`, the original generic and tree-based
estimators remain available via `sklearn_rust::neighbors::backend`.

## 🔬 Validation and next steps

- [Reference tests](tests/test_reference.py) compare Python estimators against scikit-learn,
  including [sparse text and held-out handwritten digits](tests/test_text.py).
- [Lean 4](proofs/) checks identities behind [shard merging, fourth moments and covariance shrinkage](proofs/Streaming.lean), clustering,
  [KD-tree pruning, voting and local density](proofs/Neighbors.lean),
  [tree split gains, histogram Newton steps, shared leaves and forest averaging](proofs/Baselines.lean),
  [naive Bayes likelihoods and Gaussian discriminants](proofs/NaiveBayes.lean),
  [kernel centering, SVM updates and Gaussian process solves](proofs/Kernels.lean) and
  [coordinate minimization and block inversion](proofs/Coordinate.lean).
  The proofs cover mathematical properties. Separate tests check floating-point
  behaviour in Rust.
- Next steps include more reference datasets, sparse classifiers and additional bindings.

## 🤝 Get involved

Everyone is welcome, whether you're learning Rust or working on a new algorithm.
A small example that surprises you, a clearer explanation or a test that
reproduces a bug can all help the next person.

[Browse open issues](https://github.com/dmoliveira/scikit-learn-in-rust/issues) · [Read the contributing guide](CONTRIBUTING.md)

We use AI tools to help with development and documentation.

[MIT](LICENSE) · Independent project, unaffiliated with scikit-learn.
