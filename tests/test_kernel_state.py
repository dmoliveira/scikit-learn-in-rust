"""Distances, discriminants and interpolation after a same-version restart."""
import os

import joblib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix

import sklearn_rust as rust


X = np.random.default_rng(329).normal(size=(63, 4)) * [1., 3., .5, 2.]
QUERY = np.random.default_rng(330).normal(size=(17, 4))


@pytest.mark.parametrize("family,options", [
    ("EmpiricalCovariance", {}),
    ("ShrunkCovariance", {"store_precision": False}),
    ("LedoitWolf", {"block_size": 3, "store_precision": False}),
    ("OAS", {"assume_centered": True}),
    ("MinCovDet", {"random_state": 13, "store_precision": False}),
    ("EllipticEnvelope", {"random_state": 13}),
    ("GraphicalLasso", {"alpha": .1}),
    ("GraphicalLassoCV", {"alphas": [.1, .2], "cv": 3}),
])
def test_covariance_keeps_fitted_precision_and_next_update(restore, family, options):
    model = getattr(rust, family)(**options).fit(X[:47])
    before = model.mahalanobis(QUERY)
    saved = restore(model)
    assert saved._model is not model._model
    assert (saved.precision_ is None) == (not model.store_precision)
    assert_array_equal(saved.get_precision(), model.get_precision())
    assert_array_equal(saved.mahalanobis(QUERY), before)
    if family == "EllipticEnvelope":
        assert_array_equal(saved.decision_function(QUERY), model.decision_function(QUERY))
        assert_array_equal(saved.predict(QUERY), model.predict(QUERY))
    else:
        assert saved.score(QUERY) == model.score(QUERY)
    if hasattr(model, "partial_fit"):
        assert saved._stats is not model._stats
        with pytest.raises(ValueError):
            saved.partial_fit(X[47:, :-1])
        saved.partial_fit(X[47:])
        assert_array_equal(model.mahalanobis(QUERY), before)
        model.partial_fit(X[47:])
        assert saved.n_samples_seen_ == model.n_samples_seen_ == len(X)
        assert_array_equal(saved.covariance_, model.covariance_)
        assert_array_equal(saved.mahalanobis(QUERY), model.mahalanobis(QUERY))
        assert saved.score(QUERY) == model.score(QUERY)


@pytest.mark.parametrize("store", [True, False])
def test_singular_covariance_keeps_distances_but_has_no_density(restore, store):
    x = [[1., 10.], [2., 20.], [3., 30.]]
    model = rust.EmpiricalCovariance(store_precision=store).fit(x)
    saved = restore(model)
    assert saved.score(x) == model.score(x) == -np.inf
    assert_allclose(saved.mahalanobis([[4., 40.], [2., 20.]]), [6., 0.], atol=1e-14)


def test_equal_current_shrinkage_can_hide_opposite_third_moments(restore):
    from sklearn.covariance import LedoitWolf

    x = np.array([[-1., 0.], [-1., 0.], [2., 0.]])
    new = [[2., 0.]]
    left, right = (rust.LedoitWolf().fit(batch) for batch in (x, -x))
    assert_array_equal(left.covariance_, right.covariance_)
    for model, batch, expected in [(left, x, 0.), (right, -x, 16 / 27)]:
        saved = restore(model).partial_fit(new)
        assert model.shrinkage_ == pytest.approx(1 / 3)
        assert saved.shrinkage_ == pytest.approx(expected)
        ref = LedoitWolf().fit(np.vstack([batch, new]))
        assert_allclose(saved.covariance_, ref.covariance_, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("solver", ["svd", "eigen", "lsqr", "quadratic"])
def test_discriminants_keep_label_order_priors_and_axes(restore, solver):
    labels = np.tile(["river", "bay", "estuary"], 21)
    x = X.copy()
    if solver == "svd":
        # The residuals span just one direction despite three classes.
        x[:, 1:] = x[:, :1] * [2., 3., -1.]
    if solver == "quadratic":
        model = rust.QuadraticDiscriminantAnalysis(reg_param=.15, store_covariance=True)
    else:
        priors = [0., .6, .4] if solver == "lsqr" else [.1, .6, .3]
        model = rust.LinearDiscriminantAnalysis(solver=solver, priors=priors, store_covariance=True)
    model.fit(x, labels)
    saved = restore(model)
    assert_array_equal(saved.classes_, ["bay", "estuary", "river"])
    assert_array_equal(saved.priors_, model.priors_)
    assert_array_equal(saved.predict(QUERY), model.predict(QUERY))
    assert_array_equal(saved.predict_proba(QUERY), model.predict_proba(QUERY))
    assert_array_equal(saved.decision_function(QUERY), model.decision_function(QUERY))
    if solver in ("eigen", "svd"):
        assert_array_equal(saved.transform(QUERY), model.transform(QUERY))
        assert saved.transform(QUERY).shape[1] == (1 if solver == "svd" else 2)
    elif solver == "lsqr":
        assert_array_equal(saved.decision_function(QUERY)[:, 0], -np.inf)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "polynomial", "precomputed"])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("targets", [1, 2])
def test_kernel_keeps_the_training_basis_and_response_shape(restore, kernel, sparse, targets):
    train, query = (X @ X.T, QUERY @ X.T) if kernel == "precomputed" else (X, QUERY)
    y = X[:, 0] if targets == 1 else X[:, :2]
    model = rust.KernelRidge(kernel=kernel, alpha=[.1, .5][:targets])
    model.fit(csr_matrix(train) if sparse else np.array(train, order="F", copy=True), y)
    expected = model.predict(query)
    assert expected.shape == ((17,) if targets == 1 else (17, 2))
    model.set_params(kernel="cosine")
    # Public training data may have changed independently of the native basis.
    model.X_fit_[0, 0] = -123.
    saved = restore(model)
    assert_array_equal(saved.predict(query), expected)
    assert_array_equal(saved.predict(csr_matrix(query)), model.predict(csr_matrix(query)))
    with pytest.raises(ValueError):
        saved.predict(query[:, :-1])


@pytest.mark.parametrize("policy", ["nan", "clip", "raise"])
@pytest.mark.parametrize("increasing", [True, False])
def test_isotonic_keeps_plateaux_and_fitted_extrapolation(restore, increasing, policy):
    model = rust.IsotonicRegression(increasing=increasing, out_of_bounds=policy)
    model.fit([0., 1., 2., 3.], [1., 4., 0., 3.])
    query = [.25, 1., 1.5, 2.25]
    expected = model.predict(query)
    model.set_params(out_of_bounds="clip" if policy == "raise" else "raise")
    saved = restore(model)
    assert_array_equal(saved.transform(query), expected)
    if policy == "raise":
        with pytest.raises(ValueError):
            saved.predict([-1., 4.])
    else:
        outside = [np.nan, np.nan] if policy == "nan" else model.predict([0., 3.])
        assert_array_equal(saved.predict([-1., 4.]), outside)


def test_a_worker_can_return_a_fitted_basis_and_continue_a_stream():
    def train(stats, rows):
        stats.partial_fit(rows)
        model = rust.KernelRidge(kernel="rbf").fit(csr_matrix(rows), rows[:, :1])
        return os.getpid(), stats, model

    live = rust.LedoitWolf().partial_fit(X[:27])
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        (pid, updated, model), = joblib.Parallel(n_jobs=2)([joblib.delayed(train)(live, X[27:])])
    assert pid != os.getpid()
    assert live.n_samples_seen_ == 27
    assert updated.n_samples_seen_ == len(X)
    assert_array_equal(updated.covariance_, live.partial_fit(X[27:]).covariance_)
    expected = rust.KernelRidge(kernel="rbf").fit(csr_matrix(X[27:]), X[27:, :1])
    assert model.predict(QUERY).shape == (17, 1)
    assert_array_equal(model.predict(QUERY), expected.predict(QUERY))
