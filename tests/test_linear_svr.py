"""Linear support vector regression on dense and sparse rows."""
import sys
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone, get_tags
from sklearn.exceptions import DataConversionWarning
from sklearn.svm import LinearSVR as Reference

from sklearn_rust import LinearSVR


@pytest.mark.parametrize("rows", [sparse.csr_matrix, sparse.csr_array])
def test_oversized_sparse_refit_keeps_the_previous_predictions(rows):
    x = rows([[-1.], [0.], [1.]])
    y = [-1., 0., 1.]
    model = LinearSVR().fit(x, y)
    before = model.predict(x)
    with pytest.raises(ValueError, match="linear SVM workspace"):
        model.fit(rows((3, sys.maxsize // 8 + 1)), y)
    assert model.n_features_in_ == 1
    assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("loss,penalty,slope", [
    ("epsilon_insensitive", 1., 1.),
    ("squared_epsilon_insensitive", 2., 1.2),
])
def test_tube_and_weight_limit(loss, penalty, slope):
    x = [[1., 0.], [0., 1.], [0., 0.], [2.**550, 1.]]
    y = [2., -.25, -1., 99.]
    # The second target is already inside the tube. The third row has no
    # features. The last row has zero cost even though squaring it overflows.
    w = [1., 1., .5, 0.]
    opts = dict(C=penalty, epsilon=.5, fit_intercept=False, loss=loss, tol=1e-10)
    for model in (LinearSVR(**opts), Reference(dual=True, random_state=42, **opts)):
        model.fit(sparse.csr_matrix(x), y, sample_weight=w)
        assert_allclose(model.coef_, [slope, 0.], atol=1e-12)
        assert_allclose(model.predict(x), [slope, 0., 0., slope * 2.**550], atol=1e-12)


@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_same_fit_across_layouts_and_reload(bias, squared, restore):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(60, 18))[:, ::2]
    x[abs(x) < .9] = 0.
    y = x[:, 1] - .5 * x[:, 4] + rng.normal(size=len(x))
    w = rng.uniform(.25, 2., 96)[::-2]
    w[::7] = 0.
    opts = dict(C=.2, epsilon=.125, tol=1e-9, max_iter=20_000, fit_intercept=bias,
                intercept_scaling=1.5,
                loss="squared_epsilon_insensitive" if squared else "epsilon_insensitive")
    ref = Reference(dual=True, random_state=42, **opts).fit(x[:48], y[:48], sample_weight=w)
    dense = LinearSVR(**opts).fit(x[:48], y[:48], sample_weight=w)
    assert get_tags(dense).input_tags.sparse
    assert dense.converged_ and dense.violation_ <= opts["tol"]
    assert dense.coef_.shape == (9,) and dense.intercept_.shape == (1,)
    assert_allclose(dense.coef_, ref.coef_, atol=1e-7)
    assert_allclose(dense.intercept_, ref.intercept_, atol=1e-7)
    assert_allclose(dense.predict(sparse.csc_array(x[48:])), ref.predict(x[48:]), atol=1e-7)

    compact = clone(dense).fit(sparse.csr_array(x[:48]), y[:48], sample_weight=w)
    assert_array_equal(compact.coef_, dense.coef_)
    assert_array_equal(compact.intercept_, dense.intercept_)
    assert compact.n_iter_ == dense.n_iter_
    saved = restore(compact)
    compact.set_params(C=.01).fit(x[:48], -y[:48])
    for query in [x[48:], sparse.csr_matrix(x[48:])]:
        assert_array_equal(saved.predict(query), dense.predict(x[48:]))
        assert_allclose(saved.score(query, y[48:]), ref.score(x[48:], y[48:]), atol=1e-7)


def test_query_uses_the_solver_column_order_even_when_large_terms_cancel():
    model = LinearSVR(fit_intercept=False).fit(np.eye(8), np.ones(8))
    # The last feature adds one *after* the two large terms cancel.
    row = np.zeros((1, 8))
    row[0, [3, 5, 7]] = [2.**54, -2.**54, 1.]
    for layout in (np.asarray, sparse.csr_array):
        assert_array_equal(model.predict(layout(row)), [1.])
        with pytest.raises(ValueError, match="nonfinite prediction"):
            model.predict(layout(np.full_like(row, np.finfo(float).max)))
        with pytest.raises(ValueError):
            model.predict(layout(np.full_like(row, np.nan)))


@pytest.mark.parametrize("loss", ["epsilon_insensitive", "squared_epsilon_insensitive"])
def test_integer_costs_and_repeated_rows_reach_the_same_solution(loss):
    x = np.array([[1., 0.], [2., -1.], [3., 2.], [-1., 0.], [1., 1.]])
    y = np.array([1., -1., 99., 2., .5])
    counts = np.array([1, 3, 0, 1, 2])
    opts = dict(loss=loss, tol=1e-10, epsilon=.125, max_iter=5_000)
    weighted = LinearSVR(**opts).fit(sparse.csr_array(x), y, counts)
    repeated = LinearSVR(**opts).fit(x.repeat(counts, axis=0), y.repeat(counts))
    assert weighted.converged_ and repeated.converged_
    assert_allclose(weighted.predict(x), repeated.predict(x), rtol=0., atol=1e-8)


def test_budget_reports_a_nonstationary_fit_without_replacing_the_previous_one_on_error():
    x = sparse.csc_matrix([[1.], [2.]])
    y = np.array([1., 1.])
    model = LinearSVR(fit_intercept=False, loss="squared_epsilon_insensitive", max_iter=1)
    with pytest.warns(RuntimeWarning, match="max_iter"):
        model.fit(x, y)
    assert model.n_iter_ == 1 and not model.converged_ and model.violation_ > model.tol
    before = model.predict(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning):
            model.fit(x, -y)
    for bad in ([-1., 2.], [0., 0.], [1., np.inf], [1.+2j, 3.], [1.], [[1.], [2.]]):
        with pytest.raises(ValueError):
            model.fit(x, y, sample_weight=bad)
    for bad_x, bad_y in [(x, None), (x, [1., np.nan]), (x, [1j, 2j]), (x, [1.]),
                         (x, np.ones((2, 2))), (x * 1j, y), (x * np.inf, y)]:
        with pytest.raises(ValueError):
            model.fit(bad_x, bad_y)
    with pytest.raises(ValueError, match="features"):
        model.predict([[1., 2.]])
    assert_array_equal(model.predict(x), before)


def test_one_column_and_scalar_weight_match_a_vector():
    x = sparse.csr_matrix([[1.], [-1.]])
    with pytest.warns(DataConversionWarning, match="column-vector"):
        model = LinearSVR().fit(x, [[3.], [-3.]], sample_weight=.25)
    assert_array_equal(model.predict(x), [.5, -.5])
    assert_array_equal(model.predict(x), LinearSVR().fit(x, [3., -3.], [.25, .25]).predict(x))


def test_tube_width_and_solver_settings_must_be_real():
    for name in ("epsilon", "C", "tol", "intercept_scaling"):
        with pytest.raises(ValueError, match=name):
            LinearSVR(**{name: np.complex128(.25 + 1j)}).fit([[1.]], [1.])


def test_duplicate_columns_and_implicit_zeros_stay_sparse():
    class SparseOnly(sparse.csr_matrix):
        def toarray(self, *args, **kwargs):
            raise AssertionError("expanded the design")

    # Two entries in the last column describe one feature with value 2.
    width = 65_537
    x = SparseOnly(([1., 1., -2., 0.], [width - 1, width - 1, width - 1, 3], [0, 2, 3, 4, 4]),
                   shape=(4, width))
    assert not x.has_canonical_format
    model = LinearSVR(fit_intercept=False).fit(x, [2., -2., 7., 0.])
    assert model.n_features_in_ == width
    assert_array_equal(np.flatnonzero(model.coef_), [width - 1])
    assert_array_equal(model.predict(x), [2., -2., 0., 0.])
    assert x.nnz == 4 and not x.has_canonical_format
