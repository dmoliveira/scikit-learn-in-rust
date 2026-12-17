"""Pairwise C-SVC: the training row, its class, and its kernel column."""
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone, get_tags
from sklearn.exceptions import DataConversionWarning, NotFittedError
from sklearn.svm import SVC as Reference

from sklearn_rust import GridSearchCV, Pipeline, SVC, _native


X = np.array([[2.], [-1.], [0.], [1.]])
Y = np.array([9, 3, 3, 9])
W = np.array([0., .25, .5, 1.])


def test_weighted_boundary_includes_a_zero_margin_and_an_unused_row():
    model = SVC(kernel="linear", C=.5)
    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.warns(DataConversionWarning, match="column-vector"):
        model.fit(sparse.csc_array(X), Y[:, None], W)
    assert_array_equal(model.classes_, [3, 9])
    assert_array_equal(model.support_, [1, 2, 3])
    assert_array_equal(model.n_support_, [2, 1])
    assert_array_equal(model.support_vectors_.toarray(), X[1:])
    assert_array_equal(model.dual_coef_.toarray(), [[-1/8, -1/4, 3/8]])
    assert_array_equal(model.coef_.toarray(), [[.5]])
    assert_array_equal(model.intercept_, [.5])
    assert_array_equal(model.decision_function([[-2], [-1], [0]]), [-.5, 0., .5])
    assert_array_equal(model.predict([[-2], [-1], [0]]), [3, 9, 9])
    assert model.score(X, Y, sample_weight=W) == 4/7
    assert not hasattr(model, "predict_proba")
    assert model.shape_fit_ == X.shape
    assert model.fit_status_ == 0
    assert_array_equal(model.violation_, [0.])


def test_class_penalty_is_rounded_before_applying_the_row_weight():
    x = [[0.], [0.]]
    for cls in (Reference, SVC):
        model = cls(kernel="linear", C=.1, class_weight={3: .3, 9: 1.5})
        model.fit(x, [3, 9], sample_weight=[1.5, .3])
        # A one-ulp gap fixes which class has a free support.
        assert_array_equal(model.intercept_, [1.])
        assert_array_equal(model.predict(x), [9, 9])


@pytest.mark.parametrize("kernel", ["linear", "poly"])
def test_zero_weight_skips_a_diagonal_that_would_overflow(kernel):
    x = X.copy()
    x[0] = 2.**550
    q = [[-2.], [-1.], [0.], [1.]]
    model = SVC(kernel=kernel, C=.5, gamma=.5)
    expected = model.fit(X[1:], Y[1:], W[1:]).decision_function(q)
    for rows in (x, sparse.csr_matrix(x)):
        model.fit(rows, Y, W)
        assert_array_equal(model.decision_function(q), expected)
        assert 0 not in model.support_
        with pytest.raises(ValueError):
            model.fit(rows, Y)
        assert_array_equal(model.decision_function(q), expected)
    x[0] = np.inf
    with pytest.raises(ValueError):
        model.fit(x, Y, W)


def test_exact_kernel_boundary_and_the_two_sides_of_a_vote():
    # Orthogonal rows with squared norms 27/16 and 21/16 give free
    # supports of magnitude 2/3 and intercept 1/8. For the middle query
    # the two kernel entries differ by -3/16: its margin is exactly zero.
    gram = np.diag([27/16, 21/16])
    q = np.array([[-25/16, v/16] for v in (-29, -28, -27)])
    for order in ([0, 1], [1, 0]):
        model = SVC(kernel="precomputed").fit(gram[order][:, order], np.array([3, 701])[order])
        assert_array_equal(model.dual_coef_, [[-2/3, 2/3]])
        assert_array_equal(model.intercept_, [1/8])
        scores = model.decision_function(q[:, order])
        assert scores[0] < scores[1] == 0. < scores[2]
        assert_array_equal(model.predict(q[:, order]), [3, 701, 701])


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "sigmoid"])
@pytest.mark.parametrize("shape,ties", [("ovo", False), ("ovr", False), ("ovr", True)])
@pytest.mark.parametrize("shrinking", [True, False])
def test_original_column_order_and_pair_signs_match_the_pinned_solver(kernel, shape, ties, shrinking):
    rng = np.random.default_rng(162)
    x = rng.integers(-4, 5, (43, 6)) / 4.
    x[rng.random(x.shape) < .4] = 0.
    q = rng.integers(-3, 4, (19, 6)) / 4.
    y = rng.permutation(np.repeat(["rare", "sun", "rain", "snow"], [5, 8, 12, 18]))
    weights = rng.integers(1, 7, len(x)) / 4.
    weights[::9] = 0.
    opts = dict(kernel=kernel, gamma=.25, coef0=.25, degree=3, decision_function_shape=shape,
                C=.75, max_iter=5000, class_weight="balanced", shrinking=shrinking,
                break_ties=ties, tol=1e-6)
    ref = Reference(**opts).fit(x, y, sample_weight=weights)
    model = SVC(**opts).fit(np.asfortranarray(x), y, weights)
    streamed = clone(model).set_params(cache_size=1e-6).fit(sparse.coo_array(x), y, weights)
    assert get_tags(streamed).input_tags.sparse
    assert not get_tags(streamed).input_tags.pairwise
    assert_array_equal(model.classes_, ref.classes_)
    # Global counts include rows of weight zero. Pair training omits them.
    assert_array_equal(model.class_weight_, 43 / (4 * np.array([12, 5, 18, 8])))
    assert_array_equal(model.class_weight_, ref.class_weight_)
    assert_array_equal(model.support_, np.flatnonzero(weights)[ref.support_])
    assert_array_equal(model.n_support_, ref.n_support_)
    assert_array_equal(model.support_vectors_, ref.support_vectors_)
    assert_array_equal(y[model.support_], np.repeat(model.classes_, model.n_support_))
    assert_allclose(model.dual_coef_, ref.dual_coef_, atol=1e-5, rtol=0.)
    assert_allclose(model.intercept_, ref.intercept_, atol=1e-5, rtol=0.)
    assert model.fit_status_ == ref.fit_status_ == 0
    assert model.n_iter_.shape == model.violation_.shape == (6,)
    assert (model.violation_ < opts["tol"]).all()
    assert sparse.isspmatrix_csr(streamed.support_vectors_)
    assert sparse.isspmatrix_csr(streamed.dual_coef_)
    assert_array_equal(streamed.support_, model.support_)
    assert_array_equal(streamed.support_vectors_.toarray(), model.support_vectors_)
    assert_array_equal(streamed.dual_coef_.toarray(), model.dual_coef_)
    assert_array_equal(streamed.n_iter_, model.n_iter_)
    assert_array_equal(streamed.violation_, model.violation_)
    assert_array_equal(streamed.intercept_, model.intercept_)
    scores = streamed.decision_function(sparse.csr_matrix(q))
    assert_array_equal(scores, model.decision_function(q))
    assert_allclose(scores, ref.decision_function(q), atol=1e-5, rtol=0.)
    assert_array_equal(model.predict(sparse.csc_array(q)), ref.predict(q))
    assert_array_equal(streamed.predict(q), ref.predict(q))
    assert hasattr(streamed, "coef_") == (kernel == "linear")
    if kernel == "linear":
        assert_allclose(streamed.coef_.toarray(), model.coef_, atol=1e-14, rtol=0.)
        if shape == "ovo":
            assert_allclose(scores, q @ model.coef_.T + model.intercept_, atol=1e-14, rtol=0.)


@pytest.mark.parametrize("limit", [0, 1, 2, -1])
def test_empty_supports_and_pair_budgets_survive_reload(limit, restore):
    rows = sparse.csr_matrix(X)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = SVC(kernel="linear", max_iter=limit, C=.5).fit(rows, Y, W)
    assert [item.category for item in caught] == ([RuntimeWarning] if limit >= 0 else [])
    assert m.fit_status_ == int(limit >= 0)
    assert_array_equal(m.n_iter_, [2 if limit < 0 else limit])
    other = restore(m)
    expected = m.decision_function(rows)
    m.set_params(max_iter=-1).fit(-X, Y)
    assert_array_equal(other.decision_function(rows), expected)
    if limit == 0:
        assert other.dual_coef_.shape == (1, 0)
        assert other.support_vectors_.shape == (0, 1)
        assert_array_equal(other.coef_.toarray(), [[0.]])
        assert_array_equal(other.n_support_, [0, 0])
        assert_array_equal(other.predict(rows), [9] * 4)
    with warnings.catch_warnings(), pytest.raises(RuntimeWarning, match="terminated early"):
        warnings.simplefilter("error")
        other.set_params(kernel="rbf", max_iter=0).fit(X, Y)
    assert_array_equal(other.decision_function(X), expected)
    assert other.coef_.shape == (1, 1)


@pytest.mark.parametrize("kernel", ["linear", "precomputed"])
@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4, 5], [1, 2, 3, 0, 4, 5], [1, 2, 3, 4, 5, 0]])
def test_weighted_search_first_maximum_and_refit_use_original_rows(order, kernel, restore):
    x = np.vstack((X, [[-2.], [2.]]))[order]
    y = np.r_[Y, 3, 9][order]
    weights = np.r_[W, 1/16, 2.][order]
    q = np.array([[-.75], [-.5]])
    train, test = (np.flatnonzero(np.asarray(order) < 4), np.flatnonzero(np.asarray(order) >= 4))
    pairwise = kernel == "precomputed"
    rows, query = (x @ x.T, q @ x.T) if pairwise else (sparse.csr_array(x), sparse.csc_matrix(q))
    pipe = Pipeline([("svc", SVC(kernel=kernel))])
    assert get_tags(pipe).input_tags.pairwise == pairwise
    assert get_tags(pipe).input_tags.sparse != pairwise
    grid = GridSearchCV(pipe, {"svc__C": [.25, .5, 1., 2.]}, cv=[(train, test)])
    grid.fit(rows, y, svc__sample_weight=weights)
    assert_array_equal(grid.cv_results_["mean_test_score"], [.5, 1., 1., 1.])
    assert grid.best_params_ == {"svc__C": .5}
    # One negative row joins the expansion at its cap of 1/32.
    # The final line is (19x + 13)/32; its two signs must differ.
    assert_array_equal(grid.decision_function(query), [-5/128, 7/64])
    assert_array_equal(restore(grid).predict(query), [3, 9])
    assert_array_equal(grid.predict(query), [3, 9])


def test_original_gram_columns_and_invalid_checkpoint():
    gram = X @ X.T
    q = np.array([[-2.], [2.]]) @ X.T
    model = SVC(C=.5, kernel="precomputed").fit(gram, Y, W)
    assert model.support_vectors_.shape == (0, 0)
    assert_array_equal(model.predict(q), [3, 9])
    assert_array_equal(model.decision_function(q), [-.5, 1.5])
    with pytest.raises(ValueError, match="features"):
        model.predict(q[:, model.support_])
    with pytest.raises(ValueError, match="Sparse precomputed"):
        model.decision_function(sparse.csr_matrix(q))
    # 1.10.0 uses columns 0, 1, 2: -2/8 + 1/4 + 0 = 0.
    ref = Reference(C=.5, kernel="precomputed").fit(gram, Y, sample_weight=W)
    assert_array_equal(ref.decision_function(q), [.5, .5])
    restore, (version, cls, data) = model._model.__reduce__()
    with pytest.raises(ValueError, match="version"):
        restore(version + 1, cls, data)
    with pytest.raises(ValueError, match="invalid"):
        restore(version, cls, data[:-1])
    with pytest.raises(ValueError, match="trailing"):
        restore(version, cls, data + b"\0")


def test_wide_exact_labels_and_sparse_shared_pairs():
    width = 2**32 + 7
    col = width - 2
    x = sparse.csr_matrix(([-2., 2.], [col, col], [0, 1, 1, 2]), shape=(3, width))
    ids = [-1, 2**63, 2**63 + 1]
    m = SVC(kernel="linear", decision_function_shape="ovo", class_weight={ids[2]: 2.}).fit(x, ids)
    assert m.classes_.tolist() == ids
    assert_array_equal(m.class_weight_, [1., 1., 2.])
    assert m.predict(x).tolist() == ids
    saved = pickle.loads(pickle.dumps(m))
    coef = saved.coef_
    assert coef.shape == (3, width) and coef.nnz == 3
    assert_array_equal(coef.indices, [col] * 3)
    assert_array_equal(coef.data, [-1., -.5, -1.])
    assert_array_equal(saved.decision_function(x), np.outer([-2., 0., 2.], coef.data) + saved.intercept_)


def test_widen_duplicates_and_validate_empty_rows_before_solver_entry():
    row, col = [0, 0, 1, 2, 3], [0] * 5
    x = sparse.coo_array((np.array([200, 100, 0, 30, 60], dtype=np.uint8), (row, col)))
    model = SVC().fit(x, Y)
    expected = np.array([[300.], [0.], [30.], [60.]])
    assert model._gamma == 1/expected.var()
    assert x.nnz == 5
    assert_array_equal(model.decision_function(expected), model.decision_function(x))
    for rows in [np.empty((4, 0)), np.empty((0, 1)), X.ravel(), X + 1j, X + np.nan]:
        with pytest.raises(ValueError):
            model.fit(rows, Y)
        with pytest.raises(ValueError):
            model.predict(rows)


@pytest.mark.parametrize("params", [
    {"class_weight": {3: 0.}}, {"class_weight": {9: -1}}, {"class_weight": {3: np.nan}},
    {"class_weight": {"3": 1.}}, {"class_weight": {3: np.complex128(1. + 2j)}},
    {"decision_function_shape": "auto"}, {"break_ties": 1},
    {"probability": "yes"}, {"shrinking": 1}, {"C": 0}, {"tol": 0}, {"gamma": -1.},
    {"degree": -1}, {"max_iter": -2}, {"cache_size": 0}, {"kernel": lambda x: x},
])
def test_failed_refit_does_not_replace_the_predictor(params):
    model = SVC(kernel="linear", C=.5).fit(X, Y, W)
    with pytest.raises(ValueError):
        model.set_params(**params).fit(X, Y)
    model.set_params(decision_function_shape="ovr", break_ties=False)
    assert_array_equal(model.decision_function(X), [1.5, 0., .5, 1.])


@pytest.mark.parametrize("weights", [[0.] * 4, [0., 1., 1., 0.], [0., -1., 1., 1.],
                                     [1., 1., 1., np.inf], [1., 2.], [[1.]] * 4])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        SVC().fit(X, Y, weights)


def test_reject_malformed_gram_matrices_and_unsupported_calibration():
    for rows in [X, sparse.csr_matrix(X @ X.T), np.triu(X @ X.T)]:
        with pytest.raises(ValueError):
            SVC(kernel="precomputed").fit(rows, Y)
    model = SVC(probability=True)
    assert not get_tags(model).input_tags.sparse
    if not hasattr(_native, "FerroSvc"):
        with pytest.raises(RuntimeError, match="requires the 'full' feature"):
            model.fit(X, Y)
        return
    for rows, weights in [(sparse.coo_array(X), None), (X, W)]:
        with pytest.raises(ValueError, match="calibration"):
            model.fit(rows, Y, weights)
    with pytest.raises(ValueError, match="calibration"):
        model.set_params(kernel="precomputed").fit(X @ X.T, Y)
