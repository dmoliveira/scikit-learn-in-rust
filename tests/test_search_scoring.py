"""The validation metric, not estimator.score, selects the refitted model."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix
from sklearn import model_selection as ref
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import make_scorer, mean_absolute_error

import sklearn_rust as rust


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("shift,copy", [(10., False), (0., False), (10., True)])
def test_training_scores_start_from_unscaled_rows(kind, jobs, shift, copy):
    y = np.array([-1., 1., -1., 1.])
    x = y[:, None] + shift
    pipe = rust.Pipeline([("scale", rust.StandardScaler(copy=copy)), ("reg", rust.Ridge())])
    opts = {} if kind == "GridSearchCV" else dict(n_iter=1, random_state=0)
    model = getattr(rust, kind)(
        pipe, {"reg__alpha": [0.]}, cv=2, refit=False, n_jobs=jobs,
        return_train_score=True, scoring="neg_mean_squared_error", error_score="raise", **opts,
    ).fit(x, y)
    for part in ("train", "test"):
        for field in ("split0", "split1", "mean", "std"):
            assert_array_equal(model.cv_results_[f"{field}_{part}_score"], [0.])
    assert_array_equal(x[:, 0], y + shift)


@pytest.mark.parametrize("jobs", [1, 2])
def test_training_score_restores_pairwise_columns_targets_and_weights(jobs):
    gram = np.arange(25.).reshape(5, 5)
    targets = np.arange(5)
    weights = targets + 10
    train, test = np.array([3, 0, 2]), np.array([4, 1])

    class InPlace(rust.KernelRidge):
        def fit(self, X, y, sample_weight):
            X.fill(-1)
            y.fill(-1)
            sample_weight.fill(-1)
            return self

        def score(self, X, y, sample_weight):
            rows = train if len(X) == len(train) else test
            assert_array_equal(X, gram[np.ix_(rows, train)])
            assert_array_equal(y, targets[rows])
            assert_array_equal(sample_weight, weights[rows])
            return sample_weight.sum()

    model = rust.GridSearchCV(InPlace(kernel="precomputed"), {}, cv=[(train, test)],
                              n_jobs=jobs, refit=False, return_train_score=True, error_score="raise")
    model.fit(gram, targets, sample_weight=weights)
    assert_array_equal(model.cv_results_["mean_train_score"], [35])
    assert_array_equal(model.cv_results_["mean_test_score"], [25])


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("scoring", ["neg_log_loss", "neg_brier_score"])
def test_probability_search_compares_fold_local_training_and_validation_weights(kind, scoring):
    x = np.arange(30).reshape(-1, 1)
    y = np.array(["wire", "card", "cash", "card", "card"] * 6)
    w = np.arange(30) % 7 + 1
    opts = dict(scoring=scoring, cv=list(ref.KFold(3).split(x)), return_train_score=True)
    if kind == "RandomizedSearchCV":
        opts.update(random_state=7, n_iter=2)
    grid = {"strategy": ["uniform", "prior"]}
    actual, expected = [getattr(lib, kind)(DummyClassifier(), grid, **opts).fit(x, y, sample_weight=w)
                        for lib in (rust, ref)]
    assert actual.best_params_ == expected.best_params_
    for key, values in expected.cv_results_.items():
        if key.endswith("_score"):
            assert_allclose(actual.cv_results_[key], values, atol=1e-14)
    assert pickle.loads(pickle.dumps(actual)).score(x, y) == pytest.approx(expected.score(x, y))


def test_loss_uses_fitted_class_order_even_when_a_fold_has_one_label():
    class Reversed(DummyClassifier):
        def fit(self, X, y, sample_weight=None):
            super().fit(X, y, sample_weight)
            self.classes_ = self.classes_[::-1]
            return self

        def predict_proba(self, X):
            return np.tile([.125, .25, .625], (len(X), 1))

    x = np.arange(6).reshape(-1, 1)
    folds = [(np.arange(4), np.array([4, 5]))]
    search = rust.GridSearchCV(Reversed(), {}, scoring="neg_log_loss", cv=folds)
    search.fit(x, [0, 2, 1, 2, 0, 0])
    assert search.best_score_ == pytest.approx(np.log(.625))
    with pytest.raises(ValueError, match="predict_proba"):
        rust.GridSearchCV(rust.RidgeClassifier(), {}, scoring="neg_brier_score", cv=folds,
                          error_score="raise").fit(x, [0, 2, 1, 2, 0, 0])


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("scoring", ["balanced_accuracy", "f1_macro", "recall_weighted", "precision_micro"])
def test_weighted_class_scores_follow_both_sides_of_each_fold(kind, scoring):
    x = np.arange(24).reshape(-1, 1)
    y = np.array(["rare", "common", "middle", "common"] * 6)
    weights = np.array([8., 1., 2., 1., 5., 2.] * 4)
    grid = {"constant": ["rare", "common", "middle"]}
    opts = {} if kind == "GridSearchCV" else dict(n_iter=3, random_state=12)
    opts.update(scoring=scoring, return_train_score=True, cv=list(ref.KFold(3).split(x)))
    searches = [getattr(lib, kind)(DummyClassifier(strategy="constant"), grid, **opts)
                for lib in (rust, ref)]
    actual, control = [s.fit(x, y, sample_weight=weights) for s in searches]
    for key in control.cv_results_:
        if key.endswith("_score"):
            assert_allclose(actual.cv_results_[key], control.cv_results_[key], atol=1e-15)
    assert actual.best_params_ == control.best_params_
    assert pickle.loads(pickle.dumps(actual)).score(x, y) == pytest.approx(control.score(x, y))


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_selection_and_refitted_score_follow_the_fitted_metric(kind):
    x = np.arange(12).reshape(-1, 1)
    y = [0., 0., 10.] * 4
    space = {"strategy": ["mean", "median"]}
    opts = {} if kind == "GridSearchCV" else dict(n_iter=2, random_state=19)
    search = getattr(rust, kind)(rust.DummyRegressor(), space, cv=4, **opts)
    assert search.fit(x, y).best_params_ == {"strategy": "mean"}
    key = "neg_mean_absolute_error"
    search.set_params(scoring=key).fit(x, y)
    expected = getattr(ref, kind)(DummyRegressor(), space, cv=4, scoring=key, **opts).fit(x, y)
    assert search.best_params_ == expected.best_params_ == {"strategy": "median"}
    assert search.multimetric_ is False
    assert search.best_score_ == pytest.approx(-10. / 3.)
    assert_allclose(search.cv_results_["mean_test_score"], expected.cv_results_["mean_test_score"])
    restored = pickle.loads(pickle.dumps(search))
    restored.set_params(scoring=None)
    assert restored.score(x, y) == pytest.approx(expected.score(x, y))
    assert restored.scorer_(restored.best_estimator_, x, y) == restored.score(x, y)
    assert restored.fit(x, y).best_params_ == {"strategy": "mean"}


@pytest.mark.parametrize("scoring", [
    "neg_root_mean_squared_error", "neg_mean_squared_error", "explained_variance", "r2",
    "neg_mean_absolute_percentage_error", "neg_mean_poisson_deviance", "neg_mean_gamma_deviance",
    make_scorer(mean_absolute_error, greater_is_better=False),
])
def test_signed_weighted_validation_scores_on_sparse_rows(scoring):
    x = csr_matrix(np.random.default_rng(653).normal(size=(43, 4)))
    y = np.linspace(3., 6., 43)
    w = (np.arange(43) % 7).astype(float)
    opts = dict(param_grid={"alpha": [1., 80.]}, scoring=scoring, cv=4)
    expected = ref.GridSearchCV(Ridge(solver="lsqr", tol=1e-13), **opts).fit(x, y, sample_weight=w)
    actual = rust.GridSearchCV(rust.Ridge(), **opts).fit(x, y, sample_weight=w)
    for i in range(4):
        key = f"split{i}_test_score"
        assert_allclose(actual.cv_results_[key], expected.cv_results_[key], atol=1e-10, rtol=0)
    assert actual.best_params_ == expected.best_params_
    assert actual.score(x, y) == pytest.approx(expected.score(x, y), abs=1e-10)


def test_callable_takes_weights_independently_of_estimator_score():
    class Guess(DummyClassifier):
        def score(self, x, y):
            raise AssertionError("selection must use the supplied scorer")

    x = np.ones((12, 1))
    y = ["a", "a", "b"] * 4
    w = [1., 1., 6.] * 4
    grid = {"constant": ["a", "b"]}
    opts = dict(cv=2, scoring="accuracy")
    expected = ref.GridSearchCV(Guess(strategy="constant"), grid, **opts).fit(x, y, sample_weight=w)
    search = rust.GridSearchCV(Guess(strategy="constant"), grid, **opts).fit(x, y, sample_weight=w)
    assert_array_equal(search.cv_results_["mean_test_score"], expected.cv_results_["mean_test_score"])
    assert search.best_params_ == {"constant": "b"}

    def unweighted(est, X, y):
        return np.mean(est.predict(X) == np.asarray(y))

    with pytest.warns(UserWarning, match="does not support sample_weight") as caught:
        search.set_params(scoring=unweighted).fit(x, y, sample_weight=w)
    assert len(caught) == 1
    assert search.scorer_ is unweighted
    assert search.best_params_ == {"constant": "a"}


def test_targetless_scorer_and_failed_reselection_keep_the_last_refit():
    x = np.arange(10.).reshape(-1, 1)
    search = rust.GridSearchCV(rust.KMeans(n_init=1, random_state=9), {"n_clusters": [1, 2]},
                               cv=2, scoring=lambda est, rows: -len(est.cluster_centers_))
    search.fit(x)
    assert search.best_params_ == {"n_clusters": 1}
    for invalid in ("unknown", ["r2"], lambda est, rows: {"bad": 0.}):
        with pytest.raises(ValueError, match="scor"):
            search.set_params(scoring=invalid).fit(x)
        assert search.score(x) == -1.


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_train_diagnostics_keep_pairwise_columns_and_never_choose_the_winner(kind):
    rng = np.random.default_rng(654)
    x = rng.normal(size=(18, 7))
    gram = x @ x.T
    y = rng.normal(size=len(x))
    w = np.linspace(.25, 2., len(x))
    splits = [(train[::-1], test) for train, test in ref.KFold(3).split(x)]
    opts = {} if kind == "GridSearchCV" else dict(n_iter=2, random_state=7)
    opts.update(return_train_score=True, refit=False, scoring="neg_mean_absolute_error")
    space = {"alpha": [.01, 100.]}
    expected = getattr(ref, kind)(KernelRidge(kernel="precomputed"), space, cv=splits, **opts)
    search = getattr(rust, kind)(rust.KernelRidge(kernel="precomputed"), space, cv=iter(splits), **opts)
    actual = search.fit(gram, y, sample_weight=w).cv_results_
    control = expected.fit(gram, y, sample_weight=w).cv_results_
    assert actual.keys() == control.keys()
    for key in control:
        if key.endswith("_score"):
            assert_allclose(actual[key], control[key], atol=1e-10, rtol=0)
    assert search.best_params_ == expected.best_params_ == {"alpha": 100.}
    assert actual["params"][actual["mean_train_score"].argmax()] == {"alpha": .01}
    search.set_params(return_train_score=False, cv=splits).fit(gram, y)
    assert not any("train_score" in key for key in search.cv_results_)


def test_optional_training_calls_follow_validation_and_use_the_same_fit():
    seen = []

    def observe(model, x, y, sample_weight):
        seen.append((model, x[:, 0].tolist(), list(sample_weight)))
        return 0.

    x = np.arange(6).reshape(-1, 1)
    folds = [(np.array([5, 0, 2, 2]), np.array([1, 4]))]
    search = rust.GridSearchCV(rust.DummyRegressor(), {}, cv=folds, scoring=observe, refit=False)
    for training in (False, True):
        seen.clear()
        search.set_params(return_train_score=training).fit(x, x[:, 0], sample_weight=x[:, 0] + 1)
        assert len(seen) == 1 + training
        assert seen[0][1:] == ([1, 4], [2, 5])
        if training:
            assert seen[0][0] is seen[1][0]
            assert seen[1][1:] == ([5, 0, 2, 2], [6, 1, 3, 3])
    with pytest.raises(ValueError, match="return_train_score"):
        search.set_params(return_train_score="False").fit(x, x[:, 0])


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("scoring, winner", [
    ("average_precision", .01), ("roc_auc", 100.), ("matthews_corrcoef", .01),
])
def test_binary_metrics_choose_different_weighted_ridge_models(kind, scoring, winner):
    # Label 1 is the minority class and the *first* fitted class. AP uses
    # the negated margin, ROC AUC the margin of label 2, and MCC the labels.
    rng = np.random.default_rng(665)
    x = rng.normal(size=(72, 7))
    y = np.where(x[:, 0] + rng.normal(size=72) > 1, 1, 2)
    w = rng.integers(1, 6, len(y))
    space = {"alpha": [.01, 100.]}
    opts = {} if kind == "GridSearchCV" else dict(n_iter=2, random_state=9)
    opts.update(scoring=scoring, cv=4, return_train_score=True)
    expected = getattr(ref, kind)(RidgeClassifier(), space, error_score="raise", **opts)
    expected.fit(x, y, sample_weight=w)
    search = getattr(rust, kind)(rust.RidgeClassifier(), space, **opts)
    search.fit(csr_matrix(x), y, sample_weight=w)
    for key, values in expected.cv_results_.items():
        if key.endswith("_score"):
            assert_allclose(search.cv_results_[key], values, rtol=0., atol=1e-13)
    assert search.best_params_ == expected.best_params_ == {"alpha": winner}
    restored = pickle.loads(pickle.dumps(search))
    assert restored.score(x, y) == pytest.approx(expected.score(x, y))


@pytest.mark.parametrize("scoring", ["average_precision", "roc_auc"])
def test_ranking_prefers_margins_then_falls_back_to_positive_probabilities(scoring):
    class Margins(rust.RidgeClassifier):
        def predict_proba(self, X):
            raise AssertionError("decision_function is available")

        def predict(self, X):
            raise AssertionError("hard classes lose the ordering")

    x = np.arange(12.).reshape(-1, 1)
    y = np.repeat([1, 2], 6)
    opts = dict(scoring=scoring, cv=3)
    assert rust.GridSearchCV(Margins(), {}, **opts).fit(x, y).best_score_ == 1.
    neighbors = rust.Pipeline([("knn", rust.KNeighborsClassifier(n_neighbors=1))])
    search = rust.GridSearchCV(neighbors, {}, **opts).fit(x, y)
    control = ref.GridSearchCV(neighbors, {}, error_score="raise", **opts).fit(x, y)
    assert_allclose(search.cv_results_["mean_test_score"], control.cv_results_["mean_test_score"])
    assert search.score(x, y) == 1.


def test_ranking_requires_a_binary_response_and_an_available_positive_label():
    x = np.arange(12.).reshape(-1, 1)
    y = ["day", "night"] * 6
    search = rust.GridSearchCV(rust.RidgeClassifier(), {}, scoring="roc_auc", cv=2,
                               error_score="raise").fit(x, y)
    assert search.score(x, y) == pytest.approx(7 / 12)
    with pytest.raises(ValueError, match="pos_label"):
        search.set_params(scoring="average_precision").fit(x, y)
    with pytest.raises(ValueError, match="binary classifier"):
        search.set_params(scoring="roc_auc").fit(x, [0, 1, 2] * 4)
    with pytest.raises(ValueError, match="binary classifier"):
        rust.GridSearchCV(rust.Ridge(), {}, scoring="roc_auc", cv=2,
                          error_score="raise").fit(x, [0, 1] * 6)
    assert search.score(x, y) == pytest.approx(7 / 12)
