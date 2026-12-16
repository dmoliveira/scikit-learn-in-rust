"""Independent weighted least-squares and robust regression comparisons."""
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import linear_model as ref
from sklearn.base import clone
from sklearn.metrics import mean_pinball_loss
from sklearn.utils import get_tags

import sklearn_rust as rust


@pytest.fixture
def noisy():
    rng = np.random.default_rng(768)
    x = rng.normal(size=(211, 10))[:, ::2]
    x[np.abs(x) < .45] = 0.
    y = x[:, [0, 2, 4]] @ np.array([[.2, .1], [1.6, -1.2], [-1.1, 3.]])
    y += [1.6, -.3] + .14 * rng.normal(size=y.shape)
    y[::6, 0] += 6.
    y[::17, 1] -= 3.
    return x, y, rng.uniform(.2, 3., len(x))


@pytest.mark.parametrize("shape", ["vector", "column", "matrix"])
@pytest.mark.parametrize("intercept", [False, True])
def test_weighted_least_squares(noisy, shape, intercept):
    x, y, w = noisy
    x[:, 1] = x[:, 2] * 2.
    w[::11] = 0.
    y = dict(vector=y[:, 0], column=y[:, :1], matrix=y)[shape]
    args = dict(fit_intercept=intercept, tol=1e-11)
    expected = ref.LinearRegression(**args).fit(x, y, sample_weight=w)
    for data in [x, sparse.csc_matrix(x)]:
        m = rust.LinearRegression(**args).fit(data, y, sample_weight=w)
        assert clone(m).get_params() == dict(**args, positive=False)
        assert m.predict(x).shape == y.shape
        assert_allclose(m.coef_, expected.coef_, atol=1e-9)
        assert_allclose(m.intercept_, expected.intercept_, atol=1e-9)
        assert_allclose(m.predict(sparse.csr_array(x)), expected.predict(x), atol=1e-9)


def test_positive_least_squares_refits_correlated_columns_and_keeps_the_intercept_free():
    x = np.array([[0., 0.], [0., 1.], [1., 1.], [1., 2.]])
    y = 3 * x[:, 0] - x[:, 1]
    model = rust.LinearRegression()
    assert get_tags(model).input_tags.sparse
    assert_allclose(model.fit(x, y).predict([[2., 0.]]), [6.])
    model.set_params(positive=True).fit(x, y)
    assert not get_tags(model).input_tags.sparse
    assert clone(model).positive is True
    assert_allclose(model.coef_, [2., 0.])
    assert_allclose(model.intercept_, -.5)
    assert_allclose(model.predict([[2., 0.]]), [3.5])
    for invalid in (sparse.csr_matrix(x), sparse.csc_array(x)):
        with pytest.raises((TypeError, ValueError), match="dense"):
            model.fit(invalid, y)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=np.zeros(len(y)))
    assert_allclose(model.predict([[2., 0.]]), [3.5])


@pytest.mark.parametrize("intercept", [False, True])
@pytest.mark.parametrize("shape", ["vector", "column", "matrix"])
def test_positive_multiresponse_optimum_and_round_trip(noisy, intercept, shape):
    x, y, w = noisy
    x[:, 3] += .85 * x[:, 2]
    w[::7] = 0.
    y = dict(vector=y[:, 0], column=y[:, :1], matrix=y)[shape]
    params = dict(positive=True, fit_intercept=intercept, tol=.1)
    expected = ref.LinearRegression(**params).fit(x, y, sample_weight=w)
    model = rust.LinearRegression(**params).fit(x, y, sample_weight=w)
    assert_allclose(model.coef_, expected.coef_, atol=2e-12)
    assert_allclose(model.intercept_, expected.intercept_, atol=2e-12)
    assert np.all(model.coef_ >= 0.)
    residual = (model.predict(x) - y).reshape(len(x), -1) * w[:, None]
    dual = residual.T @ x
    assert np.all(dual >= -1e-10)
    assert_allclose(dual * model.coef_, 0., atol=1e-10)
    if intercept:
        assert_allclose(residual.sum(axis=0), 0., atol=1e-10)
    query = x[:11] + .2
    saved = pickle.loads(pickle.dumps(model))
    assert_array_equal(saved.coef_, model.coef_)
    assert saved.predict(query).shape == y[:len(query)].shape
    assert_allclose(saved.predict(query), expected.predict(query), atol=2e-12)


def test_positive_constant_column_does_not_compete_with_intercept(noisy):
    x, y, w = noisy
    x[:, 1] = 2.5
    x[:, 3] += .85 * x[:, 2]
    w[::7] = 0.
    joint = rust.LinearRegression(positive=True).fit(x, y, sample_weight=w)
    assert_array_equal(joint.coef_[:, 1], [0., 0.])
    query = x[:11] + .2
    query[:, 1] = 2.5
    for i in range(y.shape[1]):
        single = rust.LinearRegression(positive=True).fit(x, y[:, i], sample_weight=w)
        expected = ref.LinearRegression(positive=True).fit(x, y[:, i], sample_weight=w)
        assert_allclose(single.coef_, joint.coef_[i], atol=2e-12)
        assert_allclose(single.intercept_, joint.intercept_[i], atol=2e-12)
        # The reference can split the offset between these two terms when
        # the weighted average of a constant rounds away from its value.
        assert_allclose(single.intercept_, expected.intercept_ + 2.5 * expected.coef_[1], atol=2e-12)
        assert_allclose(single.predict(query), expected.predict(query), atol=2e-12)


@pytest.mark.parametrize("eps", [1.2, 1.35, 2.])
@pytest.mark.parametrize("intercept", [False, True])
def test_huber_scale_influence_and_restart(noisy, eps, intercept):
    x, y, w = noisy
    y = y[:, 0]
    options = dict(epsilon=eps, fit_intercept=intercept, alpha=.075, tol=1e-8, max_iter=500)
    expected = ref.HuberRegressor(**options).fit(x, y, sample_weight=w)
    for data in [x, sparse.csr_matrix(x)]:
        model = rust.HuberRegressor(**options, warm_start=True).fit(data, y, sample_weight=w)
        assert clone(model).get_params() == model.get_params()
        assert_allclose(model.coef_, expected.coef_, atol=4e-5)
        assert_allclose(model.intercept_, expected.intercept_, atol=4e-5)
        assert_allclose(model.scale_, expected.scale_, atol=4e-5)
        assert_array_equal(model.outliers_, expected.outliers_)
        assert_allclose(model.predict(data), expected.predict(x), atol=1e-4)
        before = model.loss_
        model.fit(data, y, sample_weight=w)
        assert model.loss_ <= before + 1e-10


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("weight", [1, np.float64(2.)])
def test_huber_scalar_changes_penalty_relative_to_the_data(layout, weight):
    x = layout([[0.], [0.], [1.]])
    y = [1., -1., 8.]
    options = dict(fit_intercept=False, epsilon=1.5, alpha=1., tol=1e-9)
    expected = ref.HuberRegressor(**options).fit(x, y, sample_weight=weight)
    constant = rust.HuberRegressor(**options).fit(x, y, sample_weight=np.full(3, weight))
    model = rust.HuberRegressor(**options).fit(x, y, sample_weight=weight)
    query = [[2.]]
    assert_allclose(model.predict(query), [3. * weight], atol=1e-9)
    assert_allclose(model.predict(query), expected.predict(query), atol=1e-7)
    assert_allclose(model.scale_, expected.scale_, atol=1e-7)
    assert_array_equal(model.outliers_, [False, False, True])
    assert_array_equal(model.coef_, constant.coef_)
    assert model.scale_ == constant.scale_ and model.loss_ == constant.loss_


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
def test_huber_rejected_refit_keeps_diagnostics_with_the_model(noisy, layout):
    x, y, w = noisy
    x = layout(x)
    model = rust.HuberRegressor(warm_start=True).fit(x, y[:, 0], sample_weight=w)
    query = x[:7]
    prediction = model.predict(query)
    mask = model.outliers_.copy()
    diagnostics = model.scale_, model.loss_, model.n_iter_, model.converged_, model.gradient_norm_
    for bad in [0., -1., np.nan, np.inf, np.zeros(len(w)), np.r_[-1., w[1:]]]:
        with pytest.raises(ValueError):
            model.fit(x, y[:, 1], sample_weight=bad)
    model.set_params(max_iter=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="max_iter"):
            model.fit(x, y[:, 1], sample_weight=w)
    assert_array_equal(model.predict(query), prediction)
    assert_array_equal(model.outliers_, mask)
    assert diagnostics == (model.scale_, model.loss_, model.n_iter_, model.converged_, model.gradient_norm_)
    with pytest.warns(RuntimeWarning, match="max_iter"):
        model.fit(x, y[:, 1], sample_weight=w)
    assert not model.converged_ and model.n_iter_ == 1
    assert_array_equal(model.outliers_, np.abs(y[:, 1] - model.predict(x)) > model.epsilon * model.scale_)


@pytest.mark.parametrize("q", [.08, .5, .93])
@pytest.mark.parametrize("alpha", [0., .045, 1.])
@pytest.mark.parametrize("intercept", [True, False])
def test_weighted_quantiles_against_highs(noisy, q, alpha, intercept):
    x, y, w = noisy
    y = y[:, 0]
    w[::11] = 0.
    args = dict(quantile=q, alpha=alpha, fit_intercept=intercept)
    expected = ref.QuantileRegressor(**args).fit(x, y, sample_weight=w)
    for data in [x, sparse.csc_array(x)]:
        fit = rust.QuantileRegressor(**args).fit(data, y, sample_weight=w)
        assert clone(fit).get_params() == fit.get_params()
        assert fit.converged_ and fit.max_violation_ <= fit.tol
        assert_allclose(fit.coef_, expected.coef_, atol=1e-8)
        assert_allclose(fit.intercept_, expected.intercept_, atol=1e-8)
        pred = fit.predict(data)
        assert_allclose(pred, expected.predict(x), atol=1e-8)
        loss = mean_pinball_loss(y, pred, alpha=q, sample_weight=w)
        assert_allclose(rust.metrics.mean_pinball_loss(y, pred, alpha=q, sample_weight=w), loss)
        assert_allclose(fit.objective_, loss + alpha * np.abs(expected.coef_).sum(), atol=1e-9)
        assert_allclose(fit.objective_, fit.dual_ @ y, atol=1e-9)


def test_nonunique_quantile_fit_and_failed_refit(noisy):
    x, y, w = noisy
    x = np.column_stack((x, x))
    y = np.round(y[:, 0])
    model = rust.QuantileRegressor(quantile=.7, alpha=.02).fit(x, y)
    ref_fit = ref.QuantileRegressor(quantile=.7, alpha=.02).fit(x, y)
    expected = mean_pinball_loss(y, ref_fit.predict(x), alpha=.7) + .02 * abs(ref_fit.coef_).sum()
    assert_allclose(model.objective_, expected, atol=1e-9)
    before = model.predict(x)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=-w)
    assert_array_equal(before, model.predict(x))
    with pytest.warns(RuntimeWarning, match="max_iter"):
        model.set_params(max_iter=1).fit(x, y)
    assert model.n_iter_ == 1 and not model.converged_


@pytest.mark.parametrize("options", [
    dict(min_samples=9, residual_threshold=.53),
    dict(min_samples=.04, residual_threshold=.65, loss="squared_error"),
    dict(stop_probability=.95),
])
@pytest.mark.parametrize("multi", [False, True])
def test_consensus_membership_and_refitted_predictions(noisy, options, multi):
    x, y, w = noisy
    if not multi:
        y = y[:, 0]
    args = dict(random_state=247, max_trials=200, **options)
    expected = ref.RANSACRegressor(**args).fit(x, y, sample_weight=w)
    for data in [x, sparse.csr_array(x)]:
        model = rust.RANSACRegressor(**args).fit(data, y, sample_weight=w)
        assert clone(model).get_params() == model.get_params()
        assert model.n_trials_ == expected.n_trials_
        assert model.n_skips_no_inliers_ == expected.n_skips_no_inliers_
        assert_array_equal(model.inlier_mask_, expected.inlier_mask_)
        assert_allclose(model.estimator_.coef_, expected.estimator_.coef_, atol=2e-8)
        assert_allclose(model.predict(data), expected.predict(x), atol=2e-8)


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("multi", [False, True])
def test_ransac_propagates_zero_mass_draw_and_preserves_previous_fit(compressed, multi):
    x = np.arange(12.).reshape(-1, 1)
    y = 2 * x[:, 0] + 1
    if multi:
        y = np.column_stack((y, 3 - x[:, 0]))
    data = sparse.csr_array(x) if compressed else x
    w = np.zeros(len(x)); w[0] = 1
    params = dict(random_state=0, min_samples=2)
    for cls in [ref.RANSACRegressor, rust.RANSACRegressor]:
        model = cls(**params).fit(data, y)
        before = model.predict(data)
        with pytest.raises(ValueError):
            model.fit(data, y, sample_weight=w)
        assert_allclose(model.predict(data), before)


@pytest.mark.parametrize("compressed", [False, True])
def test_ransac_single_positive_weight_is_valid_when_every_draw_contains_it(compressed):
    x = np.arange(12.).reshape(-1, 1)
    y = 2 * x[:, 0] + 1
    w = np.zeros(len(x)); w[0] = 1
    params = dict(random_state=0, min_samples=len(x), max_trials=3)
    expected = ref.RANSACRegressor(**params).fit(x, y, sample_weight=w)
    data = sparse.csr_array(x) if compressed else x
    model = rust.RANSACRegressor(**params).fit(data, y, sample_weight=w)
    assert_allclose(model.predict(data), expected.predict(x), atol=1e-12)
    assert_array_equal(model.inlier_mask_, expected.inlier_mask_)
    assert model.n_skips_invalid_data_ == expected.n_skips_invalid_data_ == 0
    assert model.n_trials_ == expected.n_trials_


@pytest.mark.parametrize("n,k,limit,intercept", [
    (10, None, 1000, True), (75, 8, 529, True), (65, 4, 207, False), (10, 10, 15, True),
])
def test_theil_sen_exhaustive_and_sampled(n, k, limit, intercept):
    rng = np.random.default_rng(481)
    x = rng.normal(size=(n, 3))
    y = 1.7 * x[:, 1] - x[:, 2] + .13 * rng.normal(size=n)
    y[::8] += 6.
    args = dict(random_state=63, n_subsamples=k, max_subpopulation=limit, fit_intercept=intercept)
    expected = ref.TheilSenRegressor(**args).fit(x, y)
    model = rust.TheilSenRegressor(**args).fit(x, y)
    assert clone(model).get_params() == model.get_params()
    assert model.n_subpopulation_ == expected.n_subpopulation_
    assert_allclose(model.breakdown_, expected.breakdown_, atol=1e-14)
    assert_allclose(model.coef_, expected.coef_, atol=1e-9)
    assert_allclose(model.intercept_, expected.intercept_, atol=1e-9)


def test_failure_preserves_previous_fit(noisy):
    x, y, w = noisy
    for model in [rust.LinearRegression(), rust.HuberRegressor(), rust.RANSACRegressor(random_state=9)]:
        model.fit(x, y[:, 0], sample_weight=w)
        pred = model.predict(x)
        with pytest.raises(ValueError):
            model.fit(x, y[:, 0], sample_weight=-w)
        assert_allclose(model.predict(x), pred)
