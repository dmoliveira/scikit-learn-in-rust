"""Signed support weights, both sides of the epsilon tube and pairwise search."""
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone, get_tags
from sklearn.exceptions import DataConversionWarning, NotFittedError
from sklearn.svm import SVR as Reference

from sklearn_rust import GridSearchCV, Pipeline, SVR


X = np.array([[2.], [-1.], [0.], [1.]])
Y = 2. * X[:, 0]
W = np.array([0., .25, .5, 1.])


def test_unregularized_bias_and_opposite_sides_of_the_tube():
    x = np.arange(-1., 3.)[:, None]
    y = 2. * x[:, 0]
    # Only the endpoints touch the tube. The signed coefficients sum
    # to zero; their difference in x is three, so 3 * slope = 6 - 2ε.
    model = SVR(kernel="linear", max_iter=128).fit(x, y)
    assert_array_equal(model.support_, [0, 3])
    assert_allclose(model.dual_coef_, [[-29/45, 29/45]], atol=1e-15, rtol=0.)
    assert_allclose(model.coef_, [[29/15]], atol=1e-15, rtol=0.)
    assert_allclose(model.predict(x), [-1.9, 1/30, 59/30, 3.9], atol=1e-15, rtol=0.)
    weights = [1., .5, 1.5, 0.]
    with pytest.warns(DataConversionWarning, match="column-vector"):
        model.fit(sparse.csc_array(x), y[:, None], weights)
    assert_array_equal(model.support_, [0, 2])
    assert_array_equal(model.dual_coef_.toarray(), [[-.95, .95]])
    assert_array_equal(model.coef_.toarray(), [[1.9]])
    assert_array_equal(model.predict(x), [-1.9, 0., 1.9, 3.8])
    assert model.fit_status_ == 0 and model.n_iter_ == 1
    assert model.violation_ == 0.


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "sigmoid"])
@pytest.mark.parametrize("shrinking", [False, True])
def test_weighted_rows_match_the_reference_with_and_without_a_cache(kernel, shrinking):
    rng = np.random.default_rng(162)
    x = rng.integers(-3, 4, (31, 7)) / 4.
    x[rng.random(x.shape) < .55] = 0.
    w = rng.integers(1, 8, len(x)) / 4.
    w[1::6] = 0.
    y = 1.5 * x[:, 0] - x[:, 4] + rng.integers(-6, 7, len(x)) / 8.
    q = rng.integers(-3, 4, (11, 7)) / 4.
    opts = dict(kernel=kernel, gamma=.5, degree=3, coef0=.25, epsilon=.125,
                tol=1e-6, C=.75, shrinking=shrinking, max_iter=5000)
    ref = Reference(**opts).fit(x, y, sample_weight=w)
    model = SVR(**opts).fit(np.asfortranarray(x), y, w)
    streamed = clone(model).set_params(cache_size=1e-6).fit(sparse.coo_array(x), y, w)
    assert get_tags(streamed).input_tags.sparse and not get_tags(streamed).input_tags.pairwise
    assert sparse.isspmatrix_csr(streamed.support_vectors_)
    assert sparse.isspmatrix_csr(streamed.dual_coef_)
    assert_array_equal(streamed.support_, model.support_)
    assert_array_equal(streamed.support_vectors_.toarray(), model.support_vectors_)
    assert_array_equal(streamed.dual_coef_.toarray(), model.dual_coef_)
    assert_array_equal(streamed.intercept_, model.intercept_)
    assert streamed.n_iter_ == model.n_iter_
    assert streamed.fit_status_ == model.fit_status_ == ref.fit_status_ == 0
    assert model.violation_ < opts["tol"]
    assert abs(model.dual_coef_.sum()) < 1e-12
    assert np.all(abs(model.dual_coef_[0]) <= opts["C"] * w[model.support_] + 1e-14)
    assert hasattr(model, "coef_") == (kernel == "linear")
    assert_array_equal(model.support_, np.flatnonzero(w)[ref.support_])
    assert_array_equal(model.support_vectors_, ref.support_vectors_)
    assert_array_equal(model.n_support_, ref.n_support_)
    assert_allclose(model.dual_coef_, ref.dual_coef_, atol=1e-8, rtol=0.)
    assert_allclose(model.intercept_, ref.intercept_, atol=1e-8, rtol=0.)
    assert_allclose(model.predict(q), ref.predict(q), atol=1e-8, rtol=0.)
    assert_array_equal(streamed.predict(q), model.predict(sparse.csr_array(q)))


@pytest.mark.parametrize("limit,bias,gap", [(0, 0., 3.5), (1, 1.25, 1.), (2, .75, 0.), (-1, .75, 0.)])
def test_iteration_limit_and_retry(limit, bias, gap):
    model = SVR(kernel="linear", epsilon=.25, max_iter=limit)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, Y, W)
    assert [w.category for w in caught] == ([RuntimeWarning] if limit >= 0 else [])
    assert model.fit_status_ == int(limit >= 0)
    assert model.n_iter_ == (2 if limit < 0 else limit)
    assert model.intercept_[0] == bias and model.violation_ == gap
    previous = model.predict(X)
    with warnings.catch_warnings(), pytest.raises(RuntimeWarning, match="terminated early"):
        warnings.simplefilter("error")
        model.set_params(max_iter=0, kernel="poly").fit(-X, -Y)
    assert_array_equal(model.predict(X), previous)
    assert model.coef_.shape == (1, 1)


def test_precomputed_uses_original_ids_after_reload(restore):
    gram = X @ X.T
    model = SVR(kernel="precomputed", epsilon=.25).fit(gram, Y, W)
    assert get_tags(model).input_tags.pairwise and not get_tags(model).input_tags.sparse
    assert model.support_vectors_.shape == (0, 0)
    assert_array_equal(model.support_, [1, 2, 3])
    assert_array_equal(model.dual_coef_, [[-.25, -.5, .75]])
    assert_array_equal(model.intercept_, [.75])
    loaded = restore(model)
    model.set_params(kernel="rbf").fit(X, -Y)
    assert_array_equal(loaded.predict(gram), [2.75, -.25, .75, 1.75])
    with pytest.raises(ValueError, match="features"):
        loaded.predict(gram[:, loaded.support_])
    with pytest.raises(ValueError, match="Sparse precomputed"):
        loaded.predict(sparse.csr_matrix(gram))
    # 1.10.0 instead reads columns 0,1,2: -.25*2 - .5*(-1) + .75*0 = 0.
    ref = Reference(kernel="precomputed", epsilon=.25).fit(gram, Y, sample_weight=W)
    assert_array_equal(ref.predict(gram), [.75] * 4)
    order = [1, 2, 3, 0]
    for cls in (SVR, Reference):
        moved = cls(kernel="precomputed", epsilon=.25)
        moved.fit(gram[np.ix_(order, order)], Y[order], sample_weight=W[order])
        assert_array_equal(moved.predict(gram[:, order]), loaded.predict(gram))


@pytest.mark.parametrize("kernel", ["linear", "precomputed"])
def test_pairwise_search_keeps_the_test_rows_out_of_the_training_columns(kernel, restore):
    x = np.vstack([X, [[-2.], [2.]]])
    y = np.r_[Y, -2., 2.]
    weights = np.r_[W, 1., 2.]
    rows = x @ x.T if kernel == "precomputed" else sparse.csr_array(x)
    pipe = Pipeline([("reg", SVR(kernel=kernel))])
    search = GridSearchCV(pipe, {"reg__epsilon": [2., 1., .25, 0.]},
                          cv=[([0, 1, 2, 3], [4, 5])]).fit(rows, y, reg__sample_weight=weights)
    # Validation targets are -2,2. At epsilon=.25 both residuals are
    # -.75. Their weights only enter the six-row refit.
    assert_array_equal(search.cv_results_["mean_test_score"], [0., 11/16, 55/64, 3/4])
    assert search.best_params_ == {"reg__epsilon": .25}
    loaded = restore(search)
    fit = loaded.best_estimator_.named_steps["reg"]
    assert fit.shape_fit_ == rows.shape
    assert_array_equal(fit.intercept_, [.25])
    assert_array_equal(loaded.predict(rows[4:]), [-1.75, 2.25])


@pytest.mark.parametrize("epsilon", [.25, 2.])
def test_sparse_checkpoint_can_have_no_supports_even_on_a_wide_design(epsilon, restore):
    width = 2**32 + 7
    rows = sparse.csr_matrix((X[:, 0], (np.arange(4), [width - 1] * 4)), shape=(4, width))
    model = SVR(kernel="linear", epsilon=epsilon).fit(rows, Y, W)
    assert len(pickle.dumps(model)) < 32_768
    saved = restore(model)
    model.support_vectors_.data[:] = 0.
    model.fit(X, -Y)
    assert saved.coef_.shape == (1, width)
    assert saved.coef_.nnz == int(epsilon < 2.)
    assert saved.support_vectors_.shape == (3 if epsilon < 2. else 0, width)
    assert_array_equal(saved.predict(rows), X[:, 0] + .75 if epsilon < 2. else np.zeros(4))


def test_scale_and_duplicates_are_resolved_before_selecting_supports():
    rows = sparse.coo_array((np.array([1, 150, 150, 0, 80], "u1"),
                             ([0, 1, 1, 2, 3], [0, 0, 0, 1, 1])), shape=(4, 3))
    x = np.array([[1., 0., 0.], [300., 0., 0.], [0., 0., 0.], [0., 80., 0.]])
    model = SVR().fit(rows, Y, W)
    assert_allclose(model._gamma, 1. / (3 * x.var()), rtol=1e-15)
    assert_array_equal(model.support_vectors_.toarray(), x[model.support_])
    assert_array_equal(model.predict(rows), SVR().fit(x, Y, W).predict(x))
    assert rows.nnz == 5 and rows.dtype == np.uint8
    assert_array_equal(SVR().fit(rows, Y, .5).predict(x), SVR().fit(x, Y, [.5]*4).predict(x))


@pytest.mark.parametrize("terms", [[2**55 + 1, -(2**55)], [2.**54, 1., -(2.**54)]])
def test_repeated_support_coordinate_preserves_the_weighted_tube(terms):
    # Row 3 is one. Its free coefficient fixes the intercept at 3/4.
    data = np.array([2, -1, *terms])
    ids = np.array([0, 1] + [3] * len(terms))
    rows = sparse.coo_array((data.copy(), (ids, np.zeros_like(ids))), shape=X.shape)
    model = SVR(kernel="linear", epsilon=.25)
    assert_array_equal(model.fit(X, Y, W).predict(rows), [2.75, -.25, .75, 1.75])
    model.fit(rows, Y, W)
    assert_array_equal(model.support_vectors_.toarray(), [[-1.], [0.], [1.]])
    assert_array_equal(model.intercept_, [.75])
    assert_array_equal(pickle.loads(pickle.dumps(model)).predict(X), [2.75, -.25, .75, 1.75])
    assert SVR().fit(rows, Y, W)._gamma == .8
    assert_array_equal(rows.data, data, strict=True)


def test_sparse_search_keeps_the_unit_that_selects_epsilon():
    # Same split as the pairwise search above. Losing the one in training
    # row 3 would select epsilon=1 and refit the wrong line.
    data = [2., -1., 2.**54, 1., -2.**54, -2., 2.]
    rows = sparse.csr_array((data, [0] * 7, [0, 1, 2, 2, 5, 6, 7]), shape=(6, 1))
    pipe = Pipeline([("reg", SVR(kernel="linear"))])
    search = GridSearchCV(pipe, {"reg__epsilon": [1., .25]}, cv=[([0, 1, 2, 3], [4, 5])])
    search.fit(rows, np.r_[Y, -2., 2.], reg__sample_weight=np.r_[W, 1., 2.])
    assert_array_equal(search.cv_results_["mean_test_score"], [11/16, 55/64])
    assert search.best_params_ == {"reg__epsilon": .25}
    assert_array_equal(search.predict(rows[4:]), [-1.75, 2.25])
    assert_array_equal(rows.data, data)


def test_invalid_fit_or_checkpoint_cannot_replace_the_previous_predictor():
    model = SVR(kernel="linear", epsilon=.25)
    with pytest.raises(NotFittedError):
        model.predict(X)
    model.fit(X, Y, W)
    load, (version, cls, record) = model._model.__reduce__()
    assert version == 1
    with pytest.raises(ValueError, match="version"):
        load(2, cls, record)
    key = b"support\x83\x01\x02\x03"
    assert record.count(key) == 1
    with pytest.raises(ValueError, match="invalid fitted model"):
        load(version, cls, record.replace(key, key[:-1] + b"\x04"))
    for w in ([1.] * 3, [[1.]] * 4, [0.] * 4, [-1., 0., 1., 1.], np.inf, 1j):
        with pytest.raises(ValueError):
            model.fit(X, Y, w)
    for y in (None, Y[:-1], 1j * Y, [0., 1., 2., np.nan], np.ones((4, 2))):
        with pytest.raises(ValueError):
            model.fit(X, y)
    for bad in (X.ravel(), 1j * X, sparse.csr_matrix(1j * X), [[np.inf]] * 4, sparse.csr_array([[np.nan]] * 4)):
        with pytest.raises(ValueError):
            model.fit(bad, Y)
        with pytest.raises(ValueError):
            model.predict(bad)
    for args in (dict(C=0.), dict(epsilon=-.1), dict(gamma=-1.), dict(cache_size=0.),
                 dict(coef0=1j), dict(max_iter=-2), dict(tol=0.), dict(shrinking=1)):
        with pytest.raises(ValueError):
            model.set_params(**SVR().get_params()).set_params(**args).fit(X, Y)
    for gram in (X, np.triu(X @ X.T), sparse.csr_array(X @ X.T)):
        with pytest.raises(ValueError):
            model.set_params(**SVR(kernel="precomputed").get_params()).fit(gram, Y)
    assert model._model.__reduce__()[1][-1] == record
    assert_array_equal(model.predict(X), X[:, 0] + .75)
