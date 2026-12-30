"""Lasso and ElasticNet fit a separate objective for each response column."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse
from sklearn import linear_model
from sklearn.base import clone, get_tags

import sklearn_rust as rust


@pytest.mark.parametrize("name", ["ElasticNet", "Lasso"])
@pytest.mark.parametrize("intercept", [False, True])
@pytest.mark.parametrize("positive", [False, True])
def test_independent_solutions_match_reference_and_scalar_certificates(
        name, intercept, positive, restore):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(96, 13))
    x[rng.random(x.shape) < .65] = 0.
    x[:, -1] = 1.
    y = (rng.normal(size=(5, 13)) @ x.T + rng.normal(size=(5, len(x))) * .18).T
    w = rng.integers(0, 6, size=len(x)).astype(float)
    args = dict(alpha=.021, fit_intercept=intercept, positive=positive, tol=1e-11)
    if name == "ElasticNet":
        args["l1_ratio"] = .31
    ref = getattr(linear_model, name)(**args).fit(x, y, sample_weight=w)
    model = getattr(rust, name)(**args)
    assert get_tags(model).target_tags.multi_output
    for rows, weight in [(x, w), (sparse.csc_array(x), -w)]:
        model.fit(rows, y, weight)
        assert model.converged_ and len(model.n_iter_) == y.shape[1]
        assert model.dual_gap_.shape == (y.shape[1],)
        for t in range(y.shape[1]):
            single = clone(model).fit(rows, y[:, t], weight)
            assert_array_equal(model.coef_[t], single.coef_)
            assert model.n_iter_[t] == single.n_iter_
            assert model.dual_gap_[t] == single.dual_gap_
        for m in (model, restore(model)):
            assert m.n_iter_ == model.n_iter_
            assert_array_equal(m.dual_gap_, model.dual_gap_)
            assert_allclose(m.coef_, ref.coef_, atol=1e-9, rtol=1e-9)
            assert np.shape(m.intercept_) == np.shape(ref.intercept_)
            assert_allclose(m.intercept_, ref.intercept_, atol=1e-9, rtol=1e-9)
            assert_allclose(m.predict(sparse.csr_array(x)), ref.predict(x), atol=1e-9, rtol=1e-9)
            assert_allclose(m.score(rows, y, sample_weight=w), ref.score(x, y, sample_weight=w),
                            atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("name", ["ElasticNet", "Lasso"])
@pytest.mark.parametrize("intercept", [False, True])
def test_refit_switches_between_matrix_column_and_vector(name, intercept):
    x = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
    y = np.column_stack((x[:, 0], 2 * x[:, 0] + x[:, 1])) + 2.
    args = dict(alpha=.125, fit_intercept=intercept)
    model = getattr(rust, name)(**args)
    ref = getattr(linear_model, name)(**args)
    for target in [y, y[:, :1], y[:, 0], y[:, ::-1]]:
        model.fit(x, target)
        ref.fit(x, target)
        assert model.n_iter_ == ref.n_iter_
        assert np.shape(model.intercept_) == np.shape(ref.intercept_)
        assert_allclose(model.coef_, ref.coef_, atol=1e-14)
        assert_allclose(model.intercept_, ref.intercept_, atol=1e-14)
        assert_allclose(model.dual_gap_, ref.dual_gap_, atol=1e-14)
        assert_allclose(model.predict(x), ref.predict(x), atol=1e-14)


def test_failed_refits_and_independent_convergence_warnings():
    x = np.array([[1., 3.], [2., 4.], [2., 5.], [4., 8.]])
    y = np.column_stack((np.ones(len(x)), x[:, 1]))
    m = rust.Lasso(alpha=.001, max_iter=1, tol=1e-12)
    with pytest.warns(RuntimeWarning, match="output 1") as warnings:
        m.fit(x, y)
    assert len(warnings) == 1
    assert not m.converged_ and m.dual_gap_[0] == 0. < m.dual_gap_[1]
    before, gap = m.predict(x), m.dual_gap_.copy()
    for bad in [y[:-1], y[:, :0], y[None], y + [0., 1j], y + [0., np.nan], y * [1., 1e220]]:
        with pytest.raises(ValueError):
            m.fit(x, bad)
        assert_array_equal(m.predict(x), before)
        assert_array_equal(m.dual_gap_, gap)
    for w in [[1, -1, 1, 1], [0] * 4, [1j] * 4, [1] * 3]:
        with pytest.raises(ValueError):
            m.fit(x, y, sample_weight=w)
        assert_array_equal(m.predict(x), before)


@pytest.mark.parametrize("name", ["ElasticNet", "Lasso"])
def test_independent_cv_stays_single_output_and_joint_fit_keeps_one_certificate(name):
    x = np.arange(30.).reshape(15, 2)
    y = np.column_stack((x[:, 0], 7 - x[:, 1]))
    cv = getattr(rust, name + "CV")(alphas=[.1], cv=3)
    assert not get_tags(cv).target_tags.multi_output
    with pytest.raises(ValueError, match="target vector"):
        cv.fit(x, y)
    joint = getattr(rust, "MultiTask" + name)().fit(x, y)
    assert isinstance(joint.n_iter_, int) and isinstance(joint.dual_gap_, float)
    assert joint.predict(x).shape == y.shape
