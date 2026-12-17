"""Compare weighted coefficients, held-out errors and penalty choices to scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import linear_model
from sklearn.base import clone

import sklearn_rust as rust


@pytest.fixture
def blocks():
    rng = np.random.default_rng(9125)
    x = rng.normal(size=(173, 32))[:, ::2]
    x[x < .5] = 0.
    x[:, 5] += .45*x[:, 2]
    x[:, 0] = 3.
    weights = rng.integers(0, 5, size=len(x))
    y = x[:, [2, 3, 8]] @ np.array([[.8, 1., 0.], [-2., 0., -.7], [0., 1., 4.]])
    y += [.6, 5., 7.] + rng.normal(size=y.shape)*.5
    return x, y, weights


@pytest.mark.parametrize("power", [30, 525, 900, 1022])
def test_weighted_joint_update_with_implicit_zeros_and_a_complete_sensor(power):
    # The three columns use the gap, fully stored and ordinary sparse
    # centering paths. Only the light rows distinguish the first sensor
    # from a constant; they contribute unit variance to working precision.
    z = 2.**power
    x = np.column_stack([np.repeat([z, 0.], 4), [1., 1., -1., -1.] * 2, [2., 0.] * 4])
    w = np.repeat([z, 1. / z], 4)
    y = np.column_stack([x[:, 1], x[:, 2] - 1.])
    y[4:] = [z, 0.]
    rotation = np.array([[.6, .8], [-.8, .6]])
    # Orthogonal unit-variance features with unit block correlations
    # shrink by (1 - 1/8) / (1 + 1/8) = 7/9.
    expected = (np.array([[-1., 0.], [1., 0.], [0., 1.]]) @ rotation).T * (7. / 9.)
    for design in (x, sparse.csr_array(x)):
        fit = rust.MultiTaskElasticNet(alpha=.25, l1_ratio=.5, tol=1e-10, max_iter=10)
        fit.fit(design, y @ rotation, sample_weight=w)
        assert fit.converged_
        assert_allclose(fit.coef_, expected, rtol=1e-12)


@pytest.mark.parametrize("name,kw", [
    ("Lasso", dict(positive=True)), ("ElasticNet", dict(l1_ratio=.27)),
    ("MultiTaskLasso", {}), ("MultiTaskElasticNet", dict(l1_ratio=.62)),
])
@pytest.mark.parametrize("intercept", [True, False])
def test_weighted_coefficients_and_prediction(blocks, name, kw, intercept):
    x, y, w = blocks
    if not name.startswith("Multi"):
        y = y[:, 0]
    train, test = slice(None, -28), slice(-28, None)
    args = dict(alpha=.045, tol=1e-11, fit_intercept=intercept, **kw)
    ref = getattr(linear_model, name)(**args).fit(x[train], y[train], sample_weight=w[train])
    for a in (x[train], sparse.csr_array(x[train])):
        m = getattr(rust, name)(**args).fit(a, y[train], sample_weight=w[train])
        assert clone(m).get_params() == m.get_params()
        assert m.converged_ and 0 <= m.dual_gap_ <= args["tol"]*np.mean(y[train]**2)*4
        assert_allclose(m.coef_, ref.coef_, atol=2e-9)
        assert_allclose(m.intercept_, ref.intercept_, atol=2e-9)
        assert_allclose(m.predict(sparse.csc_matrix(x[test])), ref.predict(x[test]), atol=2e-9)
        assert_allclose(m.score(x[test], y[test], sample_weight=w[test]),
                        ref.score(x[test], y[test], sample_weight=w[test]), atol=2e-10)


@pytest.mark.parametrize("name,kw", [
    ("LassoCV", dict(positive=True)),
    ("ElasticNetCV", dict(l1_ratio=[.3, .7, 1.])),
    ("MultiTaskLassoCV", {}),
    ("MultiTaskElasticNetCV", dict(l1_ratio=[.5, .85])),
])
@pytest.mark.parametrize("alphas", [12, [.01, .001, .2, .025]])
def test_validation_paths_and_final_refit(blocks, name, kw, alphas):
    x, y, w = blocks
    if not name.startswith("Multi"):
        y = y[:, 1]
    args = dict(alphas=alphas, cv=4, tol=1e-10, max_iter=3000, **kw)
    ref = getattr(linear_model, name)(**args).fit(x, y, sample_weight=w)
    for a in (x, sparse.csr_matrix(x)):
        model = getattr(rust, name)(**args).fit(a, y, sample_weight=w)
        assert clone(model).get_params() == model.get_params()
        assert_allclose(model.alphas_, ref.alphas_, rtol=2e-13)
        assert_allclose(model.mse_path_, ref.mse_path_, rtol=3e-8, atol=1e-9)
        assert_allclose(model.alpha_, ref.alpha_, rtol=2e-13)
        if "l1_ratio" in kw:
            assert model.l1_ratio_ == ref.l1_ratio_
        else:
            assert not hasattr(model, "l1_ratio_")
        assert_allclose(model.coef_, ref.coef_, atol=2e-8)
        assert_allclose(model.predict(x), ref.predict(x), atol=2e-8)


@pytest.mark.parametrize("name", [
    "Lasso", "ElasticNet", "MultiTaskLasso", "MultiTaskElasticNet",
    "LassoCV", "ElasticNetCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV",
])
def test_common_weight_sign_and_scalar_shortcut(blocks, name):
    x, y, w = blocks
    if not name.startswith("Multi"):
        y = y[:, 1]
    cv = name.endswith("CV")
    opts = dict(cv=3, alphas=[.08, .025, .01]) if cv else dict(alpha=.025)
    opts["tol"] = 1e-10
    x, q, y, w = x[:-28], x[-28:], y[:-28], w[:-28]
    for weight in (-w, -.5, 0.):
        ref = getattr(linear_model, name)(**opts).fit(x, y, sample_weight=weight)
        for a in (x, sparse.csr_array(x)):
            model = getattr(rust, name)(**opts).fit(a, y, sample_weight=weight)
            assert model.converged_
            assert_allclose(model.predict(q), ref.predict(q), atol=2e-8)
            if cv:
                assert model.alpha_ == ref.alpha_
                assert_allclose(model.mse_path_, ref.mse_path_, rtol=3e-8, atol=1e-9)
    previous = model.predict(q)
    mixed = -w.copy()
    mixed[0] = 1
    for invalid in (mixed, np.zeros_like(w), np.nan, -np.inf):
        with pytest.raises(ValueError):
            model.fit(x, y, sample_weight=invalid)
        np.testing.assert_array_equal(model.predict(q), previous)


def test_joint_target_shape_and_failed_refit(blocks):
    x, y, w = blocks
    model = rust.MultiTaskLassoCV(cv=3, alphas=[.1]).fit(x, y[:, :1])
    assert model.coef_.shape == (1, x.shape[1])
    assert model.mse_path_.shape == (3,)
    pred = model.predict(x)
    assert pred.shape == (len(x), 1)
    for bad_y, bad_w in [(y[:, 0], w), (y, w - 1), (y, w[:-1])]:
        with pytest.raises(ValueError):
            model.fit(x, bad_y, sample_weight=bad_w)
        assert_allclose(model.predict(x), pred)
    with pytest.raises(ValueError):
        rust.ElasticNetCV(l1_ratio=0.).fit(x, y[:, 0])
    with pytest.raises(ValueError):
        rust.LassoCV().fit(x, y)
