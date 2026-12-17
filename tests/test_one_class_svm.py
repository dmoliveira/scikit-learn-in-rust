"""One-class support, weights, working-set limits and fitted state."""
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone, get_tags
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.svm import OneClassSVM as Reference

from sklearn_rust import OneClassSVM, Pipeline


X = np.array([[3.], [1.], [2.], [0.]])
WEIGHTS = [1., .5, 1.5, 0.]


def test_capped_rows_bound_the_offset_but_a_free_row_fixes_it():
    model = OneClassSVM(kernel="linear").fit(X)
    assert_array_equal(model.support_, [1, 3])
    assert_array_equal(model.score_samples(X), [3., 1., 2., 0.])
    assert_array_equal(model.offset_, [1.5])
    assert_array_equal(model.predict(X), [1, -1, 1, -1])

    # The two support rows carry 0.5 and 1. The second is free: it sets
    # the boundary to 2 * (0.5 * 1 + 1 * 2) = 5 and lies exactly on it.
    assert_array_equal(model.fit_predict(sparse.csc_array(X), sample_weight=WEIGHTS), [1, -1, -1, -1])
    assert_array_equal(model.support_, [1, 2])
    assert_array_equal(model.dual_coef_.toarray(), [[.5, 1.]])
    assert_array_equal(model.coef_.toarray(), [[2.5]])
    assert_array_equal(model.intercept_, [-5.])
    assert_array_equal(model.decision_function(X), [2.5, -2.5, 0., -5.])
    assert model.violation_ == 0.
    assert model.shape_fit_ == (4, 1)
    # Preserve a real lead on either side of the boundary.
    q = [[np.nextafter(2., 0.)], [2.], [np.nextafter(2., 3.)]]
    assert_array_equal(model.predict(q), [-1, -1, 1])


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "sigmoid"])
@pytest.mark.parametrize("shrinking", [False, True])
def test_weighted_kernel_rows_without_a_cache_match_the_reference(kernel, shrinking):
    rng = np.random.default_rng(162)
    x = rng.integers(-3, 4, (26, 9)) / 4.
    x[rng.random(x.shape) < .65] = 0.
    weights = rng.integers(1, 8, len(x)) / 4.
    weights[1::6] = 0.
    q = rng.integers(-3, 4, (9, 9)) / 4.
    opts = dict(kernel=kernel, gamma=.5, degree=3, coef0=.25, nu=.375,
                tol=1e-6, shrinking=shrinking, max_iter=2000)
    ref = Reference(**opts).fit(x, sample_weight=weights)
    dense = OneClassSVM(**opts).fit(np.asfortranarray(x), sample_weight=weights)
    csr = clone(dense).set_params(cache_size=1e-6).fit(sparse.coo_matrix(x), sample_weight=weights)
    assert get_tags(csr).input_tags.sparse
    assert sparse.isspmatrix_csr(csr.support_vectors_) and sparse.isspmatrix_csr(csr.dual_coef_)
    assert_array_equal(csr.support_, dense.support_)
    assert_array_equal(csr.support_vectors_.toarray(), x[csr.support_])
    assert_array_equal(csr.dual_coef_.toarray(), dense.dual_coef_)
    assert_array_equal(csr.offset_, dense.offset_)
    # The reference numbers support vectors after discarding zero weights.
    # The Rust API indexes the original input, including those rows.
    assert_array_equal(dense.support_, np.flatnonzero(weights)[ref.support_])
    assert_array_equal(dense.support_vectors_, ref.support_vectors_)
    assert_allclose(dense.dual_coef_, ref.dual_coef_, atol=1e-8)
    assert_allclose(dense.offset_, ref.offset_, atol=1e-8)
    assert_allclose(dense.dual_coef_.sum(), opts["nu"] * weights.sum(), rtol=1e-13)
    assert np.all(dense.dual_coef_ <= weights[dense.support_] + 1e-14)
    for model in (dense, csr):
        assert model.fit_status_ == ref.fit_status_ == 0
        assert model.violation_ < opts["tol"]
        assert hasattr(model, "coef_") == (kernel == "linear")
        for method in ("score_samples", "decision_function"):
            expected = getattr(dense, method)(q)
            assert_allclose(expected, getattr(ref, method)(q), rtol=0., atol=1e-8)
            assert_array_equal(getattr(model, method)(sparse.csc_array(q)), expected)
        assert_array_equal(model.predict(q), ref.predict(q))


@pytest.mark.parametrize("limit,offset", [(0, 6.), (1, 6.), (2, 1.5), (3, 1.5)])
def test_limit_even_at_the_last_improving_pair(limit, offset):
    model = OneClassSVM(kernel="linear", max_iter=limit)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(sparse.csr_matrix(X))
    assert [c.category for c in caught] == ([RuntimeWarning] if limit <= 2 else [])
    assert model.fit_status_ == int(limit <= 2)
    assert model.n_iter_ == min(2, limit)
    assert_array_equal(model.offset_, [offset])


def test_precomputed_uses_training_ids_not_the_number_of_supports(restore):
    x = np.array([[0.], [4.], [1.], [2.]])
    weights = [0., 1., .5, 1.5]
    gram = x @ x.T
    model = OneClassSVM(kernel="precomputed").fit(gram, sample_weight=weights)
    assert get_tags(model).input_tags.pairwise and not get_tags(model).input_tags.sparse
    assert model.support_vectors_.shape == (0, 0)
    assert_array_equal(model.support_, [2, 3])
    loaded = restore(model)
    q = np.array([[2.], [3.]])
    linear = Reference(kernel="linear").fit(x, sample_weight=weights)
    assert_array_equal(loaded.decision_function(q @ x.T), linear.decision_function(q))
    assert_array_equal(loaded.predict(q @ x.T), [-1, 1])
    # At +2, 1.10.0 instead applies [.5, 1] to columns 1 and 2 of
    # the original kernel. This moves the decision from zero to +1.
    other = Reference(kernel="precomputed").fit(gram, sample_weight=weights)
    assert_array_equal(other.support_, [1, 2])
    assert_array_equal(other.decision_function(q @ x.T), [1., 4.])
    # Moving just the unused row to the end realigns the columns.
    order = [1, 2, 3, 0]
    for cls in (OneClassSVM, Reference):
        control = cls(kernel="precomputed").fit(gram[np.ix_(order, order)],
                                                sample_weight=np.array(weights)[order])
        assert_array_equal(control.decision_function(q @ x[order].T), [0., 2.5])
    with pytest.raises(ValueError, match="features"):
        loaded.predict(gram[:, loaded.support_])
    for bad in (gram[:, :2], gram + np.triu(np.ones_like(gram), 1), sparse.csr_matrix(gram)):
        with pytest.raises(ValueError):
            loaded.fit(bad)
    assert_array_equal(loaded.decision_function(gram), [-5., 5., -2.5, 0.])


def test_weighted_search_keeps_the_boundary_when_using_precomputed_columns():
    # The last two rows are held out. At nu=.5 their decisions are 0 and
    # 2.5, so only the second reading is an inlier. Use an explicit scorer:
    # the detector itself does not prescribe a score for labelled data.
    x = np.array([[0.], [4.], [1.], [2.], [2.], [3.]])
    labels = [1, 1, 1, 1, -1, 1]
    weights = [0., 1., .5, 1.5, 1., 2.]
    for kernel, rows in (("linear", sparse.csr_array(x)), ("precomputed", x @ x.T)):
        line = Pipeline([("detector", OneClassSVM(kernel=kernel))])
        search = GridSearchCV(line, {"detector__nu": [.75, .5, .125]}, scoring="accuracy",
                              cv=[([0, 1, 2, 3], [4, 5])], error_score="raise")
        search.fit(rows, labels, detector__sample_weight=weights)
        assert_array_equal(search.cv_results_["mean_test_score"], [.5, 1., .5])
        assert search.best_params_ == {"detector__nu": .5}
        fitted = search.best_estimator_.named_steps["detector"]
        assert fitted.shape_fit_ == rows.shape
        assert_array_equal(fitted.support_, [2, 3, 4])
        assert_array_equal(fitted.offset_, [13.75])
        assert_array_equal(search.predict(rows), [-1, 1, -1, -1, -1, 1])


def test_full_mass_uses_the_finite_end_of_the_bound_interval():
    model = OneClassSVM(kernel="linear", nu=1.).fit(X, sample_weight=WEIGHTS)
    assert_array_equal(model.support_, [0, 1, 2])
    assert_array_equal(model.dual_coef_, [[1., .5, 1.5]])
    assert_array_equal(model.offset_, [19.5])
    assert_array_equal(model.predict(X), [-1] * 4)


@pytest.mark.parametrize("container", [np.asarray, sparse.csr_matrix])
def test_scaled_gamma_keeps_a_small_spread_and_handles_constant_data(container):
    x = np.array([[2.**32 + i] for i in range(4)])
    model = OneClassSVM().fit(container(x))
    assert model._gamma == .8
    assert_array_equal(model.score_samples(x), OneClassSVM(gamma=.8).fit(x).score_samples(x))
    model.fit(container(np.full((4, 1), 2.**520)))
    assert model._gamma == 1.
    assert_array_equal(model.predict([[2.**520]]), [-1])


def test_scaled_gamma_counts_all_rows_and_implicit_and_stored_zeros(restore):
    # The second row contains two unsigned readings. The third has a
    # stored zero. Row four is ignored by the dual but still sets scale.
    raw = sparse.coo_array((np.array([1, 150, 150, 0, 80], "u1"),
                            ([0, 1, 1, 2, 3], [0, 0, 0, 1, 1])), shape=(4, 3))
    x = np.array([[1., 0., 0.], [300., 0., 0.], [0., 0., 0.], [0., 80., 0.]])
    dense = OneClassSVM().fit(x, sample_weight=WEIGHTS)
    model = OneClassSVM().fit(raw, sample_weight=WEIGHTS)
    assert_allclose(dense._gamma, 1. / (3 * x.var()), rtol=1e-15)
    assert model._gamma == dense._gamma
    assert raw.nnz == 5 and raw.dtype == np.uint8
    assert_array_equal(model.support_vectors_.toarray(), x[model.support_])
    saved = restore(model)
    model.support_vectors_.data[:] = 0.
    model.set_params(kernel="linear").fit(X)
    assert_array_equal(saved.support_vectors_.toarray(), x[saved.support_])
    for query in (raw, x, sparse.csr_array(x)):
        assert_array_equal(saved.score_samples(query), dense.score_samples(x))
        assert_array_equal(saved.predict(query), dense.predict(x))


@pytest.mark.parametrize("dtype,terms", [
    (np.int64, [2**55 + 2, -(2**55)]),
    (np.float64, [2.**54, 2., -(2.**54)]),
])
def test_repeated_readings_set_the_same_support_boundary_and_query_score(dtype, terms):
    # Both encodings of the third row sum to 2. Dropping that residual
    # changes the kernel width, the support expansion and the sign at 2.
    data = np.array([3, 1, *terms], dtype=dtype)
    ids = np.array([0, 1] + [2] * len(terms))
    x = sparse.coo_array((data.copy(), (ids, np.zeros_like(ids))), shape=X.shape)
    model = OneClassSVM(kernel="linear")
    assert_array_equal(model.fit(X).predict(x), [1, -1, 1, -1])
    model.fit(x, sample_weight=WEIGHTS)
    assert_array_equal(model.support_vectors_.toarray(), [[1.], [2.]])
    assert_array_equal(model.offset_, [5.])
    saved = pickle.loads(pickle.dumps(model))
    assert_array_equal(saved.decision_function(x), [2.5, -2.5, 0., -5.])
    assert_array_equal(saved.predict(X), [1, -1, -1, -1])
    assert OneClassSVM().fit(x)._gamma == .8
    assert_array_equal(x.data, data, strict=True)


def test_wide_sparse_support_stays_sparse_on_both_sides_of_reload():
    width = 2**25 + 3
    x = sparse.csr_matrix((X[:3, 0], (np.arange(3), [width - 1] * 3)), shape=(4, width))
    fitted = OneClassSVM().fit(x, sample_weight=.5)
    saved = pickle.dumps(fitted)
    assert len(saved) < 32_768
    loaded = pickle.loads(saved)
    assert loaded.support_vectors_.shape[1] == width
    assert loaded.support_vectors_.nnz <= 3
    narrow = OneClassSVM(gamma=fitted._gamma).fit(X, sample_weight=[.5] * 4)
    assert_array_equal(loaded.predict(x), narrow.predict(X))


def test_sparse_linear_coef_uses_only_active_columns_and_keeps_support_order(monkeypatch):
    # A product with this original width would need tens of GiB of scratch
    # space in SciPy despite there being only three occupied columns.
    width = 2**32 + 7
    multiply = sparse.csr_matrix.__matmul__

    def bounded(left, right):
        if sparse.issparse(right) and right.shape[1] == width:
            raise AssertionError("unbounded sparse product")
        return multiply(left, right)

    monkeypatch.setattr(sparse.csr_matrix, "__matmul__", bounded)
    data = [2.**54, 3., -2.**54, 1., -3., 4.]
    x = sparse.csr_matrix((data, ([0, 0, 1, 2, 2, 2], [1, 8, 1, 1, 8, width - 1])),
                          shape=(3, width))
    fit = OneClassSVM(kernel="linear", nu=1.).fit(x)
    coef = pickle.loads(pickle.dumps(fit)).coef_
    assert sparse.isspmatrix_csr(coef) and coef.shape == (1, width)
    assert coef.nnz == 2
    assert coef[0, 1] == 1. and coef[0, width - 1] == 4.
    empty = fit.fit(sparse.csr_matrix((3, width))).coef_
    assert empty.shape == (1, width) and empty.nnz == 0


def test_rbf_query_storage_does_not_regroup_small_squared_differences():
    tiny = 2.**-27
    x = np.array([[0., tiny, tiny, tiny]])
    q = np.array([[1., 0., 0., 0.]])
    model = OneClassSVM(gamma=1.).fit(sparse.csr_matrix(x))
    assert_array_equal(model.score_samples(sparse.csr_array(q)), model.score_samples(q))


def test_invalid_inputs_and_warning_as_error_preserve_the_previous_fit():
    model = OneClassSVM(kernel="linear")
    with pytest.raises(NotFittedError):
        model.score_samples(X)
    model.fit(X)
    previous = model._model.__reduce__()[1]
    for w in ([1.] * 3, [[1.]] * 4, [0.] * 4, [1., 0., -1., 2.],
              [1., 1., 1., np.inf], [1., 1., 1., np.nan], 1. + 1j):
        with pytest.raises(ValueError):
            model.fit(X, sample_weight=w)
    for bad in ([[1j]], sparse.csc_array([[1j]]), [[np.inf]], sparse.csr_matrix([[np.nan]]), X.ravel()):
        for op in (model.fit, model.predict, model.decision_function, model.score_samples):
            with pytest.raises(ValueError):
                op(bad)
    for args in (dict(nu=0.), dict(gamma=-1.), dict(degree=-1), dict(max_iter=-2),
                 dict(coef0=2j), dict(cache_size=0.), dict(shrinking=1), dict(tol=np.nan)):
        with pytest.raises(ValueError):
            model.set_params(**OneClassSVM().get_params()).set_params(**args).fit(X)
    with warnings.catch_warnings(), pytest.raises(RuntimeWarning, match="terminated early"):
        warnings.simplefilter("error")
        model.set_params(tol=1e-3, max_iter=0).fit(X)
    assert model._model.__reduce__()[1] == previous
    assert_array_equal(model.coef_, [[1.]])
    assert_array_equal(model.predict(X), [1, -1, 1, -1])


def test_reload_rejects_invalid_support_positions_and_version():
    fitted = OneClassSVM(kernel="linear").fit(X)
    load, (version, cls, record) = fitted._model.__reduce__()
    assert version == 1
    with pytest.raises(ValueError, match="version"):
        load(2, cls, record)
    key = b"support\x82\x01\x03"
    assert record.count(key) == 1
    for bad in (1, 4):
        with pytest.raises(ValueError, match="invalid fitted model"):
            load(version, cls, record.replace(key, key[:-1] + bytes([bad])))
