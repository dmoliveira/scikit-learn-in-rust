"""A warm coordinate fit uses the public slopes and the current training rows."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse
from sklearn import linear_model
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

import sklearn_rust as rust


MODELS = ["Lasso", "ElasticNet", "MultiTaskLasso", "MultiTaskElasticNet"]


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("vector", [False, True])
def test_one_more_sweep_from_public_coefficients(name, vector):
    x = np.array([[1., 1.], [1., 0.], [0., 1.], [0., 0.]])
    y = np.array([4., 2., 1., 0.])
    joint = name.startswith("MultiTask")
    if not vector:
        y = np.column_stack((y, -y))
    elif joint:
        y = y[:, None]
    opts = dict(alpha=.125, max_iter=1, fit_intercept=False, tol=1e-12, warm_start=True)
    model = getattr(rust, name)(**opts)
    ref = getattr(linear_model, name)(**opts)
    with pytest.warns(RuntimeWarning, match="max_iter"):
        model.fit(x, y)
    with pytest.warns(ConvergenceWarning):
        ref.fit(x, y)
    first = model.coef_.copy()
    assert_allclose(first, ref.coef_, atol=1e-14, rtol=0.)
    with pytest.warns(RuntimeWarning, match="max_iter"):
        model.fit(sparse.csr_array(x), y)
    with pytest.warns(ConvergenceWarning):
        ref.fit(x, y)
    assert not np.array_equal(first, model.coef_)
    assert_allclose(model.coef_, ref.coef_, atol=1e-14, rtol=0.)
    assert_allclose(model.predict(x), ref.predict(x), atol=1e-14, rtol=0.)
    assert_array_equal(model.n_iter_, [1, 1] if not vector and not joint else 1)
    fresh = clone(model)
    assert fresh.warm_start and not hasattr(fresh, "coef_")
    with pytest.warns(RuntimeWarning):
        fresh.fit(x, y)
        model.set_params(warm_start=False).fit(x, y)
    assert_array_equal(fresh.coef_, first)
    assert_array_equal(model.coef_, first)


@pytest.mark.parametrize("name", MODELS)
def test_random_warm_fit_keeps_unvisited_column_and_restarts_integer_seed(name):
    x = np.eye(4)
    y = np.arange(1., 5.)
    y = np.column_stack((3 * y, 4 * y))
    model = getattr(rust, name)(alpha=.0625, warm_start=np.bool_(True), fit_intercept=False,
                               max_iter=1, selection="random", random_state=0)
    model.coef_ = np.array([[2., -1.], [3., 3.], [0., 0.], [1., 1.]]).T
    start = model.coef_.copy()
    with pytest.warns(RuntimeWarning):
        model.fit(x, y)
    # Seed 0 draws 1, 2, 2, 3. Column 0 stays at its starting value.
    assert_array_equal(model.coef_[:, 0], start[:, 0])
    first = model.coef_.copy()
    model.coef_[:, 0] = [4., 9.]
    with pytest.warns(RuntimeWarning):
        model.fit(sparse.csr_matrix(x), y)
    assert_array_equal(model.coef_[:, 0], [4., 9.])
    assert_allclose(model.coef_[:, 1:], first[:, 1:], atol=1e-14)
    assert not model.converged_


@pytest.mark.parametrize("name", MODELS)
def test_changed_data_weights_and_intercept_match_a_cold_solution(name):
    rng = np.random.default_rng(673)
    x = rng.normal(size=(88, 9))
    x[np.abs(x) < .8] = 0.
    y = x @ rng.normal(size=(9, 3)) + rng.normal(size=(len(x), 3)) + 5.
    w = rng.integers(0, 5, len(x)).astype(float)
    model = getattr(rust, name)(alpha=.08, warm_start=True, fit_intercept=False, tol=1e-12)
    model.fit(x[:50], y[:50])
    model.set_params(alpha=.015, fit_intercept=True)
    model.intercept_ = np.full(3, np.nan)
    model.fit(sparse.csr_array(x), y, sample_weight=-w)
    cold = clone(model).set_params(warm_start=False).fit(x, y, sample_weight=w)
    assert model.converged_ and cold.converged_
    assert_allclose(model.coef_, cold.coef_, atol=2e-9, rtol=0.)
    assert_allclose(model.intercept_, cold.intercept_, atol=2e-9, rtol=0.)
    assert_allclose(model.predict(x), cold.predict(x), atol=2e-9, rtol=0.)


@pytest.mark.parametrize("name", MODELS)
def test_bad_starts_do_not_replace_the_fitted_predictor(name):
    x = np.eye(6)
    y = np.column_stack((np.arange(6.), -np.arange(6.)))
    model = getattr(rust, name)(alpha=.05, warm_start=True).fit(x, y)
    pred, steps, gap = model.predict(x), model.n_iter_, model.dual_gap_
    coef = model.coef_.copy()
    for bad in (coef[0], coef[:1], coef[:, :-1], coef + np.nan, coef + 1j):
        model.coef_ = bad
        with pytest.raises(ValueError, match="coefficient|Complex"):
            model.fit(x, y)
        assert_array_equal(model.predict(x), pred)
        assert_array_equal(model.n_iter_, steps)
        assert_array_equal(model.dual_gap_, gap)
    model.coef_ = coef
    for rows, targets in ((x[:, 1:], y), (x, y[:, :1])):
        with pytest.raises(ValueError, match="coefficient"):
            model.fit(rows, targets)
        assert_array_equal(model.predict(x), pred)
    with pytest.raises(ValueError, match="warm_start"):
        model.set_params(warm_start=1).fit(x, y)
    assert_array_equal(model.predict(x), pred)


@pytest.mark.parametrize("name", ["ElasticNet", "Lasso"])
def test_reloaded_slope_vector_accepts_a_target_column(name, restore):
    x = np.array([[1., 1.], [1., 0.], [0., 1.], [0., 0.]])
    y = np.array([4., 2., 1., 0.])
    cfg = getattr(rust, name)(alpha=.125, max_iter=1, fit_intercept=False, warm_start=True)
    with pytest.warns(RuntimeWarning):
        cfg.fit(x, y)
        again = restore(cfg).fit(x, y[:, None])
        expected = clone(cfg).set_params(max_iter=2).fit(x, y)
    assert_allclose(again.coef_, expected.coef_, atol=1e-14)
    assert again.predict(x).shape == (len(y),)
    # Older wrappers predate the constructor keyword.
    del cfg.warm_start
    assert not cfg.get_params()["warm_start"]
    with pytest.warns(RuntimeWarning):
        cold = restore(cfg).fit(x, y)
    assert_array_equal(cold.coef_, cfg.coef_)
