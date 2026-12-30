"""Independent optimization and held-out prediction checks."""
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import linear_model
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import sklearn_rust as rust


@pytest.mark.parametrize("rows", [sparse.csr_matrix, sparse.csr_array])
@pytest.mark.parametrize("name", [
    "LogisticRegression", "LogisticRegressionCV", "PoissonRegressor", "GammaRegressor",
    "TweedieRegressor", "HuberRegressor", "QuantileRegressor", "SGDClassifier",
    "SGDRegressor", "SGDOneClassSVM", "Perceptron", "Lars", "LassoLars", "LarsCV",
    "LassoLarsCV", "LassoLarsIC", "OrthogonalMatchingPursuit", "OrthogonalMatchingPursuitCV",
])
def test_oversized_linear_refit_keeps_predictions(name, rows):
    rng = np.random.default_rng(419)
    x = rng.normal(size=(24, 3))
    target = np.exp(.3 * x[:, 0] + .1 * rng.normal(size=len(x)))
    args = (target,)
    if name in ("LogisticRegression", "LogisticRegressionCV", "SGDClassifier", "Perceptron"):
        args = (np.arange(len(x)) % 2,)
    elif name == "SGDOneClassSVM":
        args = ()
    options = {"scoring": "accuracy"} if name == "LogisticRegressionCV" else {}
    model = getattr(rust, name)(**options).fit(x, *args)
    before = model.predict(x)
    with pytest.raises(ValueError, match="too many features"):
        model.fit(rows((len(x), sys.maxsize // 8 + 1)), *args)
    assert model.n_features_in_ == x.shape[1]
    np.testing.assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("cls", [rust.LarsCV, rust.LassoLarsCV, rust.OrthogonalMatchingPursuitCV,
                                 rust.LogisticRegressionCV])
def test_oversized_linear_cv_leaves_one_shot_folds_available(cls):
    x = np.random.default_rng(84).normal(size=(24, 3))
    y = np.arange(len(x)) % 3
    ready = False

    def folds():
        assert ready
        yield np.arange(16), np.arange(16, 24)

    options = {"scoring": "accuracy"} if cls is rust.LogisticRegressionCV else {}
    model = cls(cv=folds(), **options)
    with pytest.raises(ValueError, match="too many features"):
        model.fit(sparse.csr_array((len(x), sys.maxsize)), y)
    ready = True
    model.fit(x, y)
    assert model.n_features_in_ == 3


@pytest.mark.parametrize("estimator, slope", [(rust.Lasso, -.75), (rust.ElasticNet, -7/9)])
def test_implicit_zero_with_small_weight_contributes_to_the_coordinate_norm(estimator, slope):
    b = 2.**27
    x = sparse.csr_array([[b], [0.]])
    fit = estimator(alpha=.25, tol=1e-10).fit(x, [0., b], sample_weight=[1., b**-2])
    assert_allclose(fit.coef_, [slope], rtol=1e-12)
    assert_allclose(fit.predict(x) / b, [0., -slope], atol=1e-12)
    assert fit.n_iter_ <= 3 and abs(fit.dual_gap_) < 1e-12


@pytest.fixture
def regression():
    rng = np.random.default_rng(331)
    x = rng.normal(size=(500, 28))
    x[x < 0.75] = 0
    x[:, 0] = 4
    x[:, 2] = x[:, 1] + 0.2*x[:, 2]
    y = 0.8 + x[:, 1]*2 - x[:, 4]*3 + 0.02*rng.normal(size=len(x))
    return x[:-50], y[:-50], x[-50:]


@pytest.mark.parametrize("name,kw", [
    ("Lasso", {}),
    ("ElasticNet", {"l1_ratio": 0.25}),
    ("ElasticNet", {"fit_intercept": False, "l1_ratio": 0.9}),
    ("ElasticNet", {"positive": True}),
])
@pytest.mark.parametrize("compressed", [False, True])
def test_coordinate_fit_and_duality_gap(regression, name, kw, compressed):
    x, y, query = regression
    opts = dict(alpha=0.04, max_iter=5000, tol=1e-10, **kw)
    model = getattr(rust, name)(**opts).fit(sparse.csr_array(x) if compressed else x, y)
    ref = getattr(linear_model, name)(**opts).fit(x, y)
    assert model.converged_ and 0 <= model.dual_gap_ <= opts["tol"] * np.mean(y**2)
    assert clone(model).get_params() == model.get_params()
    assert_allclose(model.coef_, ref.coef_, atol=1e-8)
    assert_allclose(model.intercept_, ref.intercept_, atol=1e-9)
    assert_allclose(model.predict(sparse.csc_matrix(query)), ref.predict(query), atol=1e-8)


def test_matching_ridge_objective_and_failed_refit(regression):
    x, y, test = regression
    fit = rust.ElasticNet(0.2, l1_ratio=0, tol=1e-12).fit(x, y)
    # The elastic-net loss divides by n; the ridge loss does not.
    ref = linear_model.Ridge(alpha=0.2 * len(x)).fit(x, y)
    assert_allclose(fit.predict(test), ref.predict(test), atol=1e-9)
    with pytest.raises(ValueError):
        fit.set_params(alpha=-1).fit(x, y)
    assert_allclose(fit.predict(test), ref.predict(test), atol=1e-9)
    with pytest.warns(RuntimeWarning, match="dual gap"):
        stopped = rust.Lasso(0.02, max_iter=1).fit(x, y)
    assert stopped.n_iter_ == 1 and not stopped.converged_


def test_sparse_linear_prediction_after_dense_fit(regression):
    x, y, test = regression
    for estimator in (rust.Ridge(), rust.LinearRegression()):
        estimator.fit(x, y)
        assert_allclose(estimator.predict(sparse.csr_matrix(test)), estimator.predict(test), atol=1e-11)


@pytest.mark.parametrize("classifier", [rust.LogisticRegression, rust.RidgeClassifier])
def test_linear_class_columns_survive_mixed_integer_ranges(classifier):
    # A float64 conversion of this Python sequence would collapse the last two classes.
    x = [[-2., 0.], [-1., 0.], [0., 1.], [0., 2.], [1., 0.], [2., 0.]]
    y = [0, 0, 2**63, 2**63, 2**63 + 1, 2**63 + 1]
    model = classifier().fit(x, y)
    assert model.classes_.tolist() == y[::2]
    assert model.predict(x).tolist() == y
    assert model.score(x, y) == 1.
    # Joining signed predictions to unsigned answers must not round either.
    labels = np.array([2**53, 2**53, 2**53 + 1, 2**53 + 1])
    model.fit(x[:4], labels)
    assert model.score(x[:4], labels[::-1].astype(np.uint64)) == 0.


@pytest.mark.parametrize("balanced,intercept", [(True, True), (False, True), (False, False)])
def test_logistic_weighted_binary(balanced, intercept):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(510, 8))
    x[x < 0.25] = 0.
    y = np.where(x[:, 2] - x[:, 3] + rng.normal(size=len(x)) > 0.8, "high", "low")
    w = rng.uniform(0.2, 2., size=len(x))
    params = dict(alpha=0.7, tol=1e-9, fit_intercept=intercept, max_iter=500,
                  class_weight="balanced" if balanced else None)
    model = rust.LogisticRegression(**params).fit(sparse.csr_matrix(x), y, sample_weight=w)
    ref = linear_model.LogisticRegression(**params, solver="lbfgs").fit(x, y, sample_weight=w)
    query = rng.normal(size=(40, 8))
    assert model.converged_ and model.gradient_norm_ <= params["tol"]
    assert clone(model).get_params() == params | {
        "C": ref.C, "l1_ratio": 0., "solver": "auto", "warm_start": False}
    assert model.solver_ == "lbfgs"
    assert_allclose(model.coef_, ref.coef_, atol=2e-6)
    assert_allclose(model.intercept_, ref.intercept_, atol=2e-6)
    assert_allclose(model.decision_function(query), ref.decision_function(query), atol=1e-5)
    assert_allclose(model.predict_log_proba(query), ref.predict_log_proba(query), atol=1e-5)
    assert np.isfinite(model.predict_log_proba(query * 1e5)).all()


def test_multinomial_logistic_on_held_out_iris():
    x, y = load_iris(return_X_y=True)
    train, test, labels, truth = train_test_split(x, y * 17 - 30, random_state=7, stratify=y)
    scale = StandardScaler().fit(train)
    train, test = scale.transform(train), scale.transform(test)
    model = rust.LogisticRegression(C=2., max_iter=500, tol=1e-8).fit(train, labels)
    ref = linear_model.LogisticRegression(alpha=0.5, solver="lbfgs", max_iter=500, tol=1e-10).fit(train, labels)
    assert model.converged_ and model.coef_.shape == (3, 4)
    assert_allclose(model.predict_proba(sparse.csr_array(test)), ref.predict_proba(test), atol=1e-5)
    assert_allclose(model.predict_log_proba(test), ref.predict_log_proba(test), atol=2e-5)
    assert model.score(test, truth) == ref.score(test, truth) > 0.9
    np.testing.assert_array_equal(model.predict(test), ref.predict(test))


@pytest.mark.parametrize("ratio,intercept", [(.4, True), (1., False)])
@pytest.mark.parametrize("multiclass", [False, True])
def test_logistic_sparse_penalties_match_weighted_optimum(ratio, intercept, multiclass):
    rng = np.random.default_rng(624)
    x = rng.normal(size=(180, 24))[:, ::2]
    x[abs(x) < .6] = 0.
    w = rng.uniform(.3, 2., len(x))
    y = np.where(x[:, 0] + rng.normal(size=len(x)) > .5, "olive", "blue")
    if multiclass:
        y[x[:, 1] < -1.] = "red"
    query = rng.normal(size=(32, x.shape[1]))
    opts = dict(alpha=12., l1_ratio=ratio, fit_intercept=intercept, class_weight="balanced",
                max_iter=500, tol=1e-8)
    ref = linear_model.LogisticRegression(**opts).fit(x, y, sample_weight=w)
    for design in (x, sparse.csr_array(x)):
        model = rust.LogisticRegression(**opts).fit(design, y, sample_weight=w)
        assert model.converged_ and model.gradient_norm_ <= opts["tol"]
        assert model.solver_ == "owl-qn"
        assert 0 < np.count_nonzero(model.coef_) < model.coef_.size
        np.testing.assert_array_equal(model.classes_, ref.classes_)
        assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=2e-5)

        # Check stationarity independently of the reference optimizer. Binary
        # fits store only the positive-class slope, multinomial fits store all.
        classes, ids = np.unique(y, return_inverse=True)
        mass = np.bincount(ids, weights=w)
        weights = w * w.sum() / (len(classes) * mass[ids])
        error = model.predict_proba(x) - (y[:, None] == classes)
        coef = model.coef_
        residual = weights[:, None] * error[:, -len(coef):]
        grad = residual.T @ x + opts["alpha"] * (1 - ratio) * coef
        limit = opts["alpha"] * ratio
        active = coef != 0
        nll = -weights @ model.predict_log_proba(x)[np.arange(len(x)), ids]
        penalty = limit * abs(coef).sum() + .5 * opts["alpha"] * (1 - ratio) * (coef**2).sum()
        assert_allclose(model.loss_, (nll + penalty) / weights.sum(), rtol=1e-12)
        assert_allclose(grad[active], -limit * np.sign(coef[active]), atol=3e-6)
        assert np.all(abs(grad[~active]) <= limit + 3e-6)
        if intercept:
            assert_allclose(residual.sum(axis=0), 0., atol=3e-6)
        else:
            assert not model.intercept_.any()


@pytest.mark.parametrize("classes,cv", [(2, False), (4, True)])
def test_logistic_large_strided_queries_keep_labels_and_tail_rows(classes, cv):
    rng = np.random.default_rng(640)
    x = rng.normal(size=(156, 32))
    y = np.array(["elm", "ash", "oak", "fir"])[np.arange(len(x)) % classes]
    model = (rust.LogisticRegressionCV(alphas=[3.], cv=2, scoring="neg_log_loss") if cv
             else rust.LogisticRegression(alpha=3.))
    model.fit(x, y)
    small = rng.normal(size=(137, 32)).astype(np.float32)
    order = rng.permutation(20483) % len(small)
    query = np.ascontiguousarray(small[order, ::-1])[:, ::-1]
    query.flags.writeable = False
    for method in (model.predict, model.decision_function, model.predict_proba, model.predict_log_proba):
        expected = method(small)[order]
        actual = method(query)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(query, small[order])


def test_logistic_query_validation_reaches_the_last_block():
    x = np.zeros((100, 32))
    x[:, 0] = np.tile([-1., 1.], 50)
    model = rust.LogisticRegression().fit(x, x[:, 0] > 0)
    assert model.coef_[0, 0] > 1
    query = np.zeros((20483, 32))
    for value in (np.inf, np.nan, np.finfo(float).max):
        query[-1, 0] = value
        for method in (model.predict, model.decision_function, model.predict_proba, model.predict_log_proba):
            with pytest.raises(ValueError):
                method(query)


@pytest.mark.parametrize("classes", [2, 4])
def test_logistic_warm_start_reuses_rows_but_recomputes_the_problem(classes):
    rng = np.random.default_rng(638)
    x = rng.normal(size=(211, 15))[:, ::2]
    x[abs(x) < .5] = 0.
    y = rng.integers(classes, size=len(x)) * 11 - 3
    w = rng.uniform(.25, 2., len(x))
    w[::11] = 0.
    csr = sparse.csr_array(x)
    model = rust.LogisticRegression(warm_start=np.bool_(True), max_iter=500, tol=1e-8,
                                    class_weight="balanced", alpha=4.).fit(x, y, sample_weight=w)
    assert model.n_iter_[0] > 0
    original = model.predict_proba(x)
    initial = model.loss_, model.gradient_norm_
    # The sorted label names may change; each coefficient row keeps its position.
    model.fit(csr, y + 100, sample_weight=w)
    assert model.converged_ and model.n_iter_[0] == 0
    assert initial == (model.loss_, model.gradient_norm_)
    np.testing.assert_array_equal(model.classes_, np.unique(y) + 100)
    np.testing.assert_array_equal(model.predict_proba(x), original)
    cold = clone(model)
    assert cold.warm_start and not hasattr(cold, "coef_")
    assert cold.fit(x, y, sample_weight=w).n_iter_[0] > 0

    # Recompute class masses, the penalty and convergence after dropping the bias.
    model.set_params(fit_intercept=False, l1_ratio=.35, alpha=6.).fit(csr, y, sample_weight=w[::-1])
    assert model.solver_ == "owl-qn" and model.converged_ and model.n_iter_[0] > 0
    assert not model.intercept_.any()
    reference = linear_model.LogisticRegression(**model.get_params()).fit(x, y, sample_weight=w[::-1])
    assert_allclose(model.predict_proba(x), reference.predict_proba(x), atol=2e-5)
    model.set_params(fit_intercept=True, l1_ratio=0.).fit(x, y)
    assert model.solver_ == "lbfgs" and model.n_iter_[0] > 0
    assert_allclose(model.predict_proba(csr), clone(model).fit(x, y).predict_proba(x), atol=2e-6)


def test_logistic_warm_start_checks_public_parameters_and_preserves_last_fit():
    x = np.arange(36.).reshape(12, 3) / 13
    y = np.arange(len(x)) % 2
    model = rust.LogisticRegression(warm_start=True, tol=1e-8).fit(x, y)
    expected = model.predict_proba(x)
    steps = model.n_iter_[0]
    for design, labels in [(x[:, :-1], y), (x, np.arange(len(x)) % 3)]:
        with pytest.raises(ValueError, match="coefficient shape"):
            model.fit(design, labels)
        np.testing.assert_array_equal(model.predict_proba(x), expected)
    coef, bias = model.coef_, model.intercept_
    for bad, offset in [(coef.ravel(), bias), (coef, bias[:0]), (coef, [np.inf]), (coef * np.nan, bias)]:
        model.coef_, model.intercept_ = bad, offset
        with pytest.raises(ValueError, match="coefficient|intercept"):
            model.fit(x, y)
        np.testing.assert_array_equal(model.predict_proba(x), expected)
    # An explicit zero initialization must repeat the cold trajectory.
    model.coef_, model.intercept_ = np.zeros_like(coef), np.zeros_like(bias)
    model.fit(x, y)
    assert model.n_iter_[0] == steps > 0
    np.testing.assert_array_equal(model.predict_proba(x), expected)
    with pytest.raises(ValueError, match="warm_start"):
        model.set_params(warm_start=1).fit(x, y)
    model.set_params(warm_start=False).fit(x, y)
    assert model.n_iter_[0] == steps
    np.testing.assert_array_equal(model.predict_proba(x), expected)


def test_logistic_solver_selection_and_invalid_refit():
    x = [[-2.], [-1.], [1.], [2.]]
    y = [0, 1, 0, 1]
    model = rust.LogisticRegression(C=.5, l1_ratio=.25).fit(x, y)
    assert clone(model).get_params() == model.get_params()
    expected = rust.LogisticRegression(alpha=2., l1_ratio=.25).fit(x, y).predict_proba(x)
    for ratio, solver in [(-.1, "auto"), (1.1, "auto"), (np.nan, "auto"), (None, "auto"),
                          (.5, "lbfgs"), (0., "unknown")]:
        with pytest.raises(ValueError, match="solver|l1_ratio"):
            model.set_params(l1_ratio=ratio, solver=solver).fit(x, y)
        np.testing.assert_array_equal(model.predict_proba(x), expected)
        assert model.solver_ == "owl-qn"
    model.set_params(C=np.inf, l1_ratio=1., solver="lbfgs").fit(x, y)
    assert model.solver_ == "lbfgs"
    unpenalized = rust.LogisticRegression(alpha=0.).fit(x, y)
    np.testing.assert_array_equal(model.coef_, unpenalized.coef_)
    with pytest.warns(RuntimeWarning, match="OWL-QN"):
        model.set_params(C=2., solver="auto", max_iter=1, tol=1e-10).fit(x, y)
    assert not model.converged_ and model.n_iter_[0] == 1


def test_logistic_invalid_refit_and_iteration_limit():
    x = [[-2.], [-1.], [1.], [2.]]
    y = [0, 0, 1, 1]
    with pytest.warns(RuntimeWarning, match="L-BFGS"):
        model = rust.LogisticRegression(max_iter=1, tol=1e-10).fit(x, y)
    assert not model.converged_ and model.n_iter_[0] == 1
    before = model.predict_proba(x)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=[0., 0., 0., 0.])
    with pytest.raises(ValueError):
        model.fit(x, ["same"] * 4)
    assert_allclose(model.predict_proba(x), before)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("intercept", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_logistic_retains_zero_weight_class(n_classes, intercept, compressed):
    rng = np.random.default_rng(154)
    codes = np.repeat(np.arange(n_classes), 10)
    labels = np.array([7, 29, 103])[codes]
    x = rng.normal(size=(len(labels), 4))
    x[:, 0] += 2 * codes
    w = rng.uniform(.2, 2., len(labels))
    w[labels == 29] = 0
    query = rng.normal(size=(9, 4))
    query[:, 0] += np.linspace(-1, 5, len(query))
    params = dict(alpha=.7, fit_intercept=intercept, tol=1e-10, max_iter=1000)
    expected = linear_model.LogisticRegression(**params).fit(x, labels, sample_weight=w)
    data = sparse.csr_matrix(x) if compressed else x
    model = rust.LogisticRegression(**params).fit(data, labels, sample_weight=w)
    np.testing.assert_array_equal(model.classes_, expected.classes_)
    np.testing.assert_array_equal(model.predict(query), expected.predict(query))
    for held_out in [query, sparse.csr_array(query)]:
        assert_allclose(model.predict_proba(held_out), expected.predict_proba(query), atol=2e-6)
    if not intercept:
        assert_allclose(model.coef_, expected.coef_, atol=2e-6)
    assert np.isfinite(model.coef_).all()
    assert np.isfinite(model.intercept_).all()


def test_logistic_zero_class_weight_dictionary_matches_sample_weights():
    x = np.array([[-2.], [-1.], [1.], [2.]])
    y = np.array([7, 7, 29, 29])
    params = dict(class_weight={7: 1., 29: 0.}, fit_intercept=False, tol=1e-10)
    expected = linear_model.LogisticRegression(**params).fit(x, y)
    model = rust.LogisticRegression(**params).fit(x, y)
    assert_allclose(model.predict_proba([[0.], [3.]]), expected.predict_proba([[0.], [3.]]), atol=1e-7)
