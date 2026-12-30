"""Compare weighted coefficients, held-out errors and penalty choices to scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import linear_model
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("name", ["Lasso", "ElasticNet", "MultiTaskLasso", "MultiTaskElasticNet"])
@pytest.mark.parametrize("seed", [0, 1, np.uint32(42)])
def test_random_selection_uses_seeded_draws_with_replacement(name, seed):
    x = np.eye(4)
    y = np.arange(1., 5.)
    targets = np.column_stack((3 * y, 4 * y))
    opts = dict(alpha=.0625, max_iter=1, tol=1e-12, selection="random",
                random_state=seed, fit_intercept=False)
    # All four columns are active at the start. One sweep distinguishes
    # sampling with replacement from visiting each column once.
    with pytest.warns(Warning, match="converge"):
        ref = getattr(linear_model, name)(**opts).fit(x, targets)
    assert np.any(ref.coef_ == 0.)
    for rows in (x, sparse.csr_array(x)):
        model = clone(getattr(rust, name)(**opts))
        with pytest.warns(RuntimeWarning, match="max_iter"):
            model.fit(rows, targets)
        assert not model.converged_
        assert_allclose(model.coef_, ref.coef_, rtol=0., atol=1e-14)
        assert_allclose(model.predict(x), ref.predict(x), rtol=0., atol=1e-14)


@pytest.mark.parametrize("name", ["Lasso", "ElasticNet", "MultiTaskLasso", "MultiTaskElasticNet",
                                  "LassoCV", "ElasticNetCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV"])
def test_selection_validation_and_random_streams(blocks, name):
    x, y, w = blocks
    if not name.startswith("Multi"):
        y = y[:, 0]
    opts = dict(cv=3, alphas=[.1, .02]) if name.endswith("CV") else dict(alpha=.1)
    stream = np.random.RandomState(13)
    control = np.random.RandomState(13)
    model = getattr(rust, name)(random_state=stream, **opts)
    assert model.selection == "cyclic"
    model.fit(x, y, w)
    model.set_params(selection="random")
    # Cyclic fits leave the generator untouched. Random fits take one
    # seed per fit, independent of the number of workers and responses.
    seed = control.randint(2**32, dtype=np.int64)
    expected = clone(model).set_params(random_state=int(seed)).fit(x, y, w)
    model.fit(x, y, w)
    np.testing.assert_array_equal(model.coef_, expected.coef_)
    assert stream.randint(2**32) == control.randint(2**32)
    before = model.predict(x)
    for order, seed in [("shuffle", 0), (None, 0), ("cyclic", -1), ("random", 2**32),
                        ("random", np.random.default_rng(1))]:
        with pytest.raises(ValueError, match="selection|random_state|32-bit seed"):
            model.set_params(selection=order, random_state=seed).fit(x, y, w)
        np.testing.assert_array_equal(model.predict(x), before)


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
@pytest.mark.parametrize("selection", ["cyclic", "random"])
def test_validation_paths_and_final_refit(blocks, name, kw, alphas, selection):
    x, y, w = blocks
    if not name.startswith("Multi"):
        y = y[:, 1]
    args = dict(alphas=alphas, cv=4, tol=1e-12, max_iter=3000,
                selection=selection, random_state=4, **kw)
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
        if selection == "random":
            serial = clone(model).set_params(n_jobs=1).fit(a, y, sample_weight=w)
            np.testing.assert_array_equal(model.mse_path_, serial.mse_path_)
            np.testing.assert_array_equal(model.coef_, serial.coef_)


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


@pytest.mark.parametrize("name", ["LassoCV", "ElasticNetCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV"])
def test_oversized_penalty_path_keeps_previous_fit(name):
    x = np.eye(6)
    y = np.arange(6.)
    if name.startswith("MultiTask"):
        y = np.column_stack((y, -y))
    for rows in (x, sparse.csr_matrix(x)):
        model = getattr(rust, name)(alphas=5, cv=3).fit(rows, y)
        pred = model.predict(rows)
        path = model.mse_path_.copy()
        with pytest.raises(ValueError, match="penalty path"):
            model.set_params(alphas=np.iinfo(np.intp).max).fit(rows, y)
        np.testing.assert_array_equal(model.predict(rows), pred)
        np.testing.assert_array_equal(model.mse_path_, path)
