"""A fitted class prior affects predictions, including after a restart."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.neighbors import NearestCentroid as Reference

from sklearn_rust import NearestCentroid


X = np.array([[0., 0.], [2., 50.], [1., 0.], [4., 41.],
              [4., 61.], [6., 81.], [5., 71.], [4., 0.]])
Y = ["red"] * 3 + ["blue"] * 5
QUERY = np.array([[0., 55.], [4., 0.], [5., 50.], [0., 0.], [2., 47.]])


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("threshold", [None, .3, 4.])
@pytest.mark.parametrize("prior", ["empirical", "uniform", [.2, .8], [.500000001, .499999999]])
def test_class_by_feature_shrinkage_and_query_units(metric, threshold, prior):
    opts = dict(metric=metric, shrink_threshold=threshold, priors=prior)
    ref = Reference(**opts).fit(X, Y)
    for rows in (np.asfortranarray(X), sparse.csr_array(X), sparse.coo_matrix(X)):
        model = NearestCentroid(**opts).fit(rows, Y)
        assert clone(model).get_params() == opts
        assert_array_equal(model.classes_, ["blue", "red"])
        assert_allclose(model.class_prior_, ref.class_prior_, atol=2e-16, rtol=0.)
        assert_allclose(model.centroids_, ref.centroids_, atol=3e-14, rtol=0.)
        for q in (QUERY, sparse.csc_matrix(QUERY)):
            assert_array_equal(model.predict(q), ref.predict(QUERY))


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_prior_is_fitted_in_class_order_and_saved_independently(metric, restore):
    raw = np.array([0., 1.])[::-1]
    model = NearestCentroid(metric, priors=raw, shrink_threshold=.125).fit(X, Y)
    saved = restore(model)
    raw[:] = [0., 1.]
    saved.set_params(priors="uniform", shrink_threshold=None)
    for copy in (model, saved):
        assert_array_equal(copy.class_prior_, [1., 0.])
        assert_array_equal(copy.predict(sparse.csr_array(QUERY)), ["blue"] * len(QUERY))
    model.fit(X, Y)
    assert_array_equal(model.predict(QUERY), ["red"] * len(QUERY))
    assert_array_equal(saved.predict(QUERY), ["blue"] * len(QUERY))
    assert_array_equal(saved.fit(X, Y).class_prior_, [.5, .5])
    del saved.priors, saved.shrink_threshold
    older = restore(saved)
    assert clone(older).get_params() == dict(metric=metric, priors="uniform", shrink_threshold=None)
    assert_array_equal(older.predict(QUERY), saved.predict(QUERY))


def test_sparse_shrinkage_keeps_the_training_and_query_rows_compressed(monkeypatch):
    x = sparse.csr_matrix([[0.], [2.], [6.], [8.], [7.], [7.]])
    q = sparse.csr_matrix([[3.9], [4.], [4.1]])
    monkeypatch.setattr(sparse.csr_matrix, "toarray", lambda *_: pytest.fail("densified CSR"))
    model = NearestCentroid(priors="empirical", shrink_threshold=.5)
    model.fit(x, [2, 2, 7, 7, 7, 7])
    assert_allclose(model.centroids_[:, 0], [1 + np.sqrt(1/3), 7 - np.sqrt(1/12)])
    assert_array_equal(model.predict(q), [2, 2, 7])


def test_invalid_refits_keep_the_last_centers_and_class_probabilities():
    model = NearestCentroid(priors="empirical", shrink_threshold=.25).fit(X, Y)
    old = model.centroids_.copy()
    pred = model.predict(QUERY)
    bad_priors = ["invalid", -1., [], [0.], [0., 0.], [1., -1.], [1., 1., 1.],
                  [1., np.nan], [np.inf, 0.], [1., 1.j], [[1.], [0.]]]
    for priors in bad_priors:
        with pytest.raises(ValueError):
            model.set_params(priors=priors).fit(np.ones((2, 3)), ["a", "b"])
        assert_array_equal(model.class_prior_, [.625, .375])
        assert_array_equal(model.centroids_, old)
        assert_array_equal(model.predict(QUERY), pred)
    for threshold in [0., -1., np.nan, np.inf, True, "auto"]:
        with pytest.raises(ValueError, match="shrink_threshold"):
            model.set_params(priors="uniform", shrink_threshold=threshold).fit(X, Y)
        assert_array_equal(model.predict(QUERY), pred)


def test_priors_normalize_without_overflow_and_singletons_keep_their_centers():
    maximum = np.finfo(float).max
    with np.errstate(over="raise"), pytest.warns(UserWarning, match="Normalizing"):
        model = NearestCentroid(priors=[maximum, maximum/2], shrink_threshold=.5)
        model.fit([[-1.], [1.]], [7, 2])
    assert_array_equal(model.class_prior_, [2/3, 1/3])
    assert_array_equal(model.centroids_, [[1.], [-1.]])
    assert_array_equal(model.predict([[0.]]), [2])
