"""Check both fixed class masses, including at an explicit update limit."""
import pickle
import warnings
from copy import deepcopy

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone, get_tags
from sklearn.exceptions import NotFittedError
from sklearn.svm import NuSVC as Reference

from sklearn_rust import GridSearchCV, NuSVC, Pipeline, _native


X = np.array([[0.], [6.], [1.], [5.]])
Y = np.array([4, 9, 4, 9])
W = np.array([.5, 1., .25, .25])


@pytest.mark.parametrize("minority", [0, 41])
def test_saturating_sample_weights_are_feasible_in_both_orders(minority):
    # Rust's balanced multipliers, supplied as explicit sample weights.
    x = np.ones((42, 1))
    x[minority] = -1.
    y = np.where(x[:, 0] < 0, 4, 9)
    w = np.where(y == 4, 21., 21. / 41.)
    for rows in (x, sparse.csr_matrix(x)):
        fit = NuSVC(nu=1., kernel="linear").fit(rows, y, sample_weight=w)
        assert_array_equal(fit.n_support_, [1, 41])
        assert_array_equal(fit.predict([[-1.], [1.]]), [4, 9])
        assert_allclose(fit.decision_function(x), x[:, 0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csc_matrix, sparse.coo_array])
@pytest.mark.parametrize("weights, slope, bias", [(None, .5, -1.5), (W, .4, -1.2)])
def test_row_weights_change_the_bias_interval(storage, weights, slope, bias):
    rows = storage(X)
    model = NuSVC(nu=.25, kernel="linear", cache_size=1.e-7)
    with pytest.raises(NotFittedError):
        model.predict(X)
    assert get_tags(model).input_tags.sparse
    model.fit(rows, Y, sample_weight=weights)
    ref = Reference(nu=.25, kernel="linear").fit(rows, Y, sample_weight=weights)
    assert_array_equal(model.support_, [2, 3])
    assert_array_equal(model.n_support_, [1, 1])
    assert_array_equal(model.n_iter_, [2])
    assert_array_equal(model.violation_, [0.])
    assert model.fit_status_ == 0
    assert not hasattr(model, "predict_proba")
    assert_allclose(model.intercept_, [bias])
    assert_allclose(model.decision_function(X), slope * X[:, 0] + bias)
    assert_allclose(model.decision_function(sparse.csr_matrix(X)), ref.decision_function(X))
    assert_array_equal(model.predict(X), Y)
    assert model.score(rows, Y, weights) == 1.
    if sparse.issparse(rows):
        assert sparse.isspmatrix_csr(model.support_vectors_)
        assert_array_equal(model.support_vectors_.toarray(), X[2:])
        assert_allclose(model.coef_.toarray(), [[slope]])
        assert_allclose(model.dual_coef_.toarray(), [[-slope / 4, slope / 4]])
    else:
        assert_allclose(model.coef_, [[slope]])
    for restored in [deepcopy(model), pickle.loads(pickle.dumps(model))]:
        assert_array_equal(restored.decision_function(rows), model.decision_function(rows))
        assert_array_equal(restored.predict(X), Y)


@pytest.mark.parametrize("limit, ids, gap", [(0, [0, 1], 3.), (1, [0, 3], 2.5)])
def test_limited_fit_respects_mass_and_failed_refit_preserves_state(limit, ids, gap):
    model = NuSVC(kernel="linear", nu=.25, max_iter=limit)
    with pytest.warns(RuntimeWarning, match="terminated early"):
        model.fit(X, Y)
    assert_array_equal(model.support_, ids)
    assert_array_equal(model.n_iter_, [limit])
    assert_array_equal(model.violation_, [gap])
    assert model.fit_status_ == 1
    before = model.decision_function(X)
    with warnings.catch_warnings(), pytest.raises(RuntimeWarning, match="terminated early"):
        warnings.simplefilter("error")
        model.fit(-X, Y)
    assert_array_equal(model.decision_function(X), before)
    for bad in [dict(nu=0.), dict(nu=1.1), dict(cache_size=0.), dict(shrinking=1),
                dict(gamma=np.inf), dict(max_iter=-2), dict(tol=np.nan)]:
        with pytest.raises(ValueError):
            clone(model).set_params(**bad).fit(X, Y)
    for w in [[1., 1., 0., -1.], [1., 0., 1., 0.], [1., .01, 1., .01], [np.nan] * 4, [1.]]:
        with pytest.raises(ValueError):
            model.fit(X, Y, w)
    with pytest.raises(ValueError, match="positive margin"):
        model.fit(np.zeros_like(X), Y)
    assert_array_equal(model.decision_function(X), before)


def test_distinct_overlapping_rows_have_no_positive_normalizer():
    model = NuSVC(kernel="linear", nu=.5).fit(X, Y)
    before = model.decision_function(X)
    with pytest.raises(ValueError, match="positive margin"):
        model.fit([[0.], [2.], [1.]], [4, 4, 9])
    assert_array_equal(model.decision_function(X), before)


@pytest.mark.parametrize("kernel", ["linear", "poly", "rbf", "sigmoid"])
@pytest.mark.parametrize("shape", ["ovo", "ovr"])
def test_multiclass_reference_decisions_and_streamed_kernel_rows(kernel, shape):
    rng = np.random.default_rng(162)
    y = rng.permutation(np.repeat([0, 1, 2], 7))
    x = 2 * np.eye(3)[y] + rng.integers(-2, 3, (len(y), 3)) / 16
    query = rng.normal(size=(15, 3))
    labels = np.array(["third", "first", "second"])[y]
    opts = dict(kernel=kernel, nu=.375, degree=2, gamma=.125, tol=1.e-7,
                decision_function_shape=shape, break_ties=shape == "ovr")
    ref = Reference(**opts).fit(x, labels)
    model = NuSVC(**opts).fit(x, labels)
    sparse_fit = clone(model).set_params(cache_size=1.e-8, shrinking=False).fit(
        sparse.coo_matrix(x), labels)
    for candidate in [model, sparse_fit]:
        assert_array_equal(labels[candidate.support_], np.repeat(candidate.classes_, candidate.n_support_))
        assert_allclose(candidate.decision_function(query), ref.decision_function(query), atol=2.e-5)
        assert_array_equal(candidate.predict(sparse.csc_array(query)), ref.predict(query))
        if kernel == "linear" and shape == "ovo":
            assert_allclose(query @ candidate.coef_.T + candidate.intercept_,
                            candidate.decision_function(query), atol=1.e-13)


@pytest.mark.parametrize("precomputed", [False, True])
def test_zero_weight_keeps_original_support_indices_in_search(precomputed):
    x = np.vstack(([[10.]], X, [[-1.], [7.]]))
    w = np.r_[0., W, .5, .5]
    y = np.r_[4, Y, 4, 9]
    rows = x @ x.T if precomputed else sparse.coo_array(x)
    labels = 2**53 + (y == 9).astype(np.int64)
    pipe = Pipeline([("boundary", NuSVC(kernel="precomputed" if precomputed else "linear"))])
    assert get_tags(pipe).input_tags.pairwise == precomputed
    assert get_tags(pipe).input_tags.sparse != precomputed
    cv = [(np.arange(5), np.array([5, 6]))]
    search = GridSearchCV(pipe, {"boundary__nu": [.25, .5]}, cv=cv)
    search.fit(rows, labels, boundary__sample_weight=w)
    assert_array_equal(search.cv_results_["mean_test_score"], [1., 1.])
    assert search.best_params_ == {"boundary__nu": .25}
    fit = search.best_estimator_.named_steps["boundary"]
    assert 0 not in fit.support_
    assert_array_equal(labels[fit.support_], np.repeat(fit.classes_, fit.n_support_))
    assert_array_equal(pickle.loads(pickle.dumps(search)).predict(rows)[1:], labels[1:])
    if precomputed:
        assert fit.support_vectors_.shape == (0, 0)
        with pytest.raises(ValueError):
            fit.decision_function(rows[:, 1:])
        with pytest.raises(ValueError, match="Sparse precomputed"):
            clone(fit).fit(sparse.csr_matrix(rows), y, w)


def test_duplicate_sparse_entries_and_wide_features_keep_their_values():
    width = 10_000_000
    x = sparse.coo_array((np.array([150, 150, 1, 250], np.uint8),
                          ([1, 1, 2, 3], [width - 1] * 4)), shape=(4, width))
    model = NuSVC(nu=.25, kernel="linear").fit(x, Y)
    assert_array_equal(model.support_, [2, 3])
    assert model.coef_.shape == (1, width)
    assert model.coef_.nnz == 1
    assert_allclose(model.coef_.data, [2 / 249])
    assert_array_equal(model.predict(x), Y)
    assert_array_equal(x.data, [150, 150, 1, 250])


def test_calibration_stays_optional_and_dense_only():
    model = NuSVC(nu=.25, probability=True, max_iter=1000)
    assert not get_tags(model).input_tags.sparse
    if not hasattr(_native, "FerroNuSvc"):
        with pytest.raises(RuntimeError, match="full"):
            model.fit(X, Y)
        return
    for rows, weights in [(sparse.csr_matrix(X), None), (X, W)]:
        with pytest.raises(ValueError, match="calibration"):
            model.fit(rows, Y, weights)
    rows = np.vstack([X + i / 16 for i in range(5)])
    model.fit(rows, np.tile(Y, 5))
    assert_allclose(model.predict_proba(X).sum(axis=1), 1.)
    assert_array_equal(model.predict(X), Y)
