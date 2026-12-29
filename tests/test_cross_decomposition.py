"""Compare the paired solvers with scikit-learn on separate train and test blocks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import cross_decomposition as reference
from sklearn.base import clone, get_tags
from sklearn.datasets import load_diabetes

import sklearn_rust as rust


@pytest.mark.parametrize("signal", [0, 1])
def test_orthogonal_response_does_not_mask_a_predictable_target(signal):
    x = np.array([[-1.], [0.], [1.]])
    y = np.array([[1., 1.], [-2., -2.], [1., 1.]])
    y[:, signal] = x[:, 0]
    fit = rust.PLSRegression(1).fit(x, y)
    assert_allclose(fit.predict([[2.]])[0, signal], 2., rtol=0, atol=1e-10)
    assert_allclose(fit.score(x, y), .5, rtol=0, atol=1e-10)
    canonical = rust.PLSCanonical(1).fit(x, y)
    assert_allclose(np.square(canonical.transform(x)).sum(), 2., rtol=0, atol=1e-10)


@pytest.mark.parametrize("name,params", [
    ("PLSSVD", {}), ("PLSRegression", {}), ("CCA", {}),
    ("PLSCanonical", {}), ("PLSCanonical", {"algorithm": "svd"}),
])
@pytest.mark.parametrize("scale", [False, True])
def test_paired_scores_reconstructions_and_predictions(name, params, scale):
    rng = np.random.default_rng(113)
    x = rng.normal(size=(115, 14))[:, ::2] * np.arange(1, 8) + 15
    y = x @ rng.normal(size=(7, 4)) + rng.normal(size=(115, 4)) * [1, 4, 6, 9]
    x, test, y, truth = x[:87], x[87:], y[:87], y[87:]
    args = dict(n_components=3, scale=scale, **params)
    ours, ref = getattr(rust, name)(**args), getattr(reference, name)(**args)
    a, b = ours.fit_transform(x, y)
    c, d = ref.fit_transform(x, y)
    if name != "PLSSVD":
        assert ours.n_iter_ == ref.n_iter_
    assert_allclose(ours.x_weights_, ref.x_weights_, atol=2e-10)
    assert_allclose(ours.y_weights_, ref.y_weights_, atol=2e-10)
    assert_allclose(a, c, atol=2e-9)
    assert_allclose(b, d, atol=2e-9)
    assert_allclose(ours.transform(test), ref.transform(test), atol=2e-9)
    assert_array_equal(ours.get_feature_names_out(), ref.get_feature_names_out())
    assert clone(ours).get_params() == ref.get_params()
    if name == "PLSSVD":
        return
    assert "coef_" not in vars(ours)
    assert_allclose(ours.predict(test), ref.predict(test), atol=2e-9)
    assert_allclose(ours.score(test, truth), ref.score(test, truth), atol=1e-10)
    for field in ("x_loadings_", "y_loadings_", "x_rotations_", "y_rotations_",
                  "coef_", "intercept_"):
        assert_allclose(getattr(ours, field), getattr(ref, field), atol=2e-10)
    for u, v in zip(ours.inverse_transform(a, b), ref.inverse_transform(c, d)):
        assert_allclose(u, v, atol=2e-9)
    if name == "PLSRegression":
        assert_allclose(ours.x_scores_, ref.x_scores_, atol=2e-9)
        assert_allclose(ours.y_scores_, ref.y_scores_, atol=2e-9)


@pytest.mark.parametrize("name", ["PLSSVD", "PLSCanonical"])
def test_thin_qr_and_full_cross_product_agree(name):
    rng = np.random.default_rng(91)
    x, y = rng.normal(size=(17, 91)), rng.normal(size=(17, 113))
    kw = {"algorithm": "svd"} if name == "PLSCanonical" else {}
    ours = getattr(rust, name)(5, **kw).fit(x, y)
    ref = getattr(reference, name)(5, **kw).fit(x, y)
    assert_allclose(ours.x_weights_, ref.x_weights_, atol=1e-10)
    assert_allclose(ours.y_weights_, ref.y_weights_, atol=1e-10)


def test_diabetes_vector_targets_and_refit_with_a_column():
    x, y = load_diabetes(return_X_y=True)
    a, b = rust.PLSRegression(6), reference.PLSRegression(6)
    for target, width in [(y, 10), (y[:, None], 8)]:
        data, test = x[:-86, :width], x[-86:, :width]
        for model in (a, b):
            model.fit(data, target[:-86])
        assert_allclose(a.predict(test), b.predict(test), atol=1e-9)
        assert_allclose(a.coef_, b.coef_, atol=1e-8)
        assert_allclose(a.y_scores_, b.y_scores_, atol=1e-9)
        assert_allclose(a.score(test, target[-86:]), b.score(test, target[-86:]), atol=1e-12)


def test_stopping_and_validation():
    x = np.arange(21).reshape(7, 3)
    model = rust.PLSRegression(2).fit(x, np.full(7, 1.3))
    assert model.n_iter_ == []
    assert_array_equal(model.predict(x), np.full(7, 1.3))
    with pytest.raises(ValueError):
        model.fit(x, x[:-1])
    assert_array_equal(model.predict(x), np.full(7, 1.3))
    with pytest.raises(ValueError):
        rust.PLSCanonical(algorithm="random").fit(x, x)
    with pytest.raises(ValueError):
        rust.CCA(2).fit(x, x[:, 0])
    with pytest.raises(ValueError):
        rust.PLSSVD(1).fit(x, np.full(7, np.nan))


@pytest.mark.parametrize("name,params", [
    ("PLSSVD", {}), ("PLSRegression", {}), ("CCA", {}),
    ("PLSCanonical", {}), ("PLSCanonical", {"algorithm": "svd"}),
])
def test_saved_projections_keep_two_blocks_and_deferred_attributes(restore, name, params):
    rng = np.random.default_rng(161)
    x = rng.normal(size=(87, 5))
    y = x @ rng.normal(size=(5, 3)) + rng.normal(size=(87, 3))
    w = np.arange(17.) % 5
    model = getattr(rust, name)(2, **params).fit(x[:70], y[:70])
    expected = getattr(reference, name)(2, **params).fit(x[:70], y[:70])
    tags = get_tags(model)
    assert tags.target_tags.multi_output == get_tags(expected).target_tags.multi_output
    assert tags.regressor_tags == get_tags(expected).regressor_tags
    query, target = x[70:], y[70:]
    a, b = model.transform(query, target)
    saved = restore(model.set_params(n_components=1, scale=False))
    assert "coef_" not in vars(saved)
    assert "x_scores_" not in vars(saved)
    assert not np.shares_memory(model.x_weights_, saved.x_weights_)
    assert_array_equal(saved.get_feature_names_out(), expected.get_feature_names_out())
    assert_array_equal(saved.transform(query), a)
    assert_array_equal(saved.transform(query, target)[1], b)
    with pytest.raises(ValueError):
        saved.get_feature_names_out(["wrong"])
    with pytest.raises(ValueError):
        saved.transform(query[:, :-1])
    with pytest.raises(ValueError):
        saved.transform(query, target[:, 1:])
    if name != "PLSSVD":
        assert_array_equal(saved.predict(query), model.predict(query))
        assert saved.n_iter_ == expected.n_iter_
        assert_allclose(saved.score(query, target, sample_weight=w),
                        expected.score(query, target, sample_weight=w), atol=1e-10, rtol=1e-10)
        assert "coef_" not in vars(saved)
        assert_array_equal(saved.coef_, model.coef_)
        for u, v in zip(saved.inverse_transform(a, b), model.inverse_transform(a, b)):
            assert_array_equal(u, v)
        if name == "PLSRegression":
            assert_array_equal(saved.x_scores_, model.x_scores_)
            assert_array_equal(saved.y_scores_, model.y_scores_)
            # PLSRegression deflates both blocks along X. Projecting Y
            # through its rotations cannot in general recover these scores.
            assert not np.allclose(saved.y_scores_, saved.transform(x[:70], y[:70])[1])
    saved.fit(x, y)
    assert saved.transform(query).shape == (17, 1)
    assert "coef_" not in vars(saved)
    assert_array_equal(model.transform(query), a)


def test_cached_vector_responses_keep_their_shape_after_reload_and_refit(restore):
    x = np.arange(4.)[:, None]
    y = 2. * x[:, 0] + 1.
    model = rust.PLSRegression(1).fit(x, y)
    coef, scores = model.coef_, model.x_scores_
    saved = restore(model)
    assert_array_equal(saved.coef_, coef)
    assert_array_equal(saved.x_scores_, scores)
    assert saved.predict(x).shape == (4,)
    saved.fit(x, y[:, None])
    assert saved.predict(x).shape == (4, 1)
    assert model.predict(x).shape == (4,)
    assert_allclose(model.predict([[4.]]), [9.])


def test_weighted_r2_and_invalid_inputs_leave_the_fitted_projections_intact():
    x = np.arange(4.)[:, None]
    y = np.column_stack([2. * x + 1., -x])
    model = rust.PLSRegression(1).fit(x, y)
    truth = [[1., 0.], [3., -1.], [5., 0.], [100., 11.]]
    assert_allclose(model.score(x, truth, [1., 2., 1., 0.]), -1., atol=1e-12)
    for bad in ([0.] * 4, [1.] * 3, [1., 0., -1., 1.], [np.inf] * 4,
                [np.nan] * 4, [1j] * 4, np.ones((4, 1))):
        with pytest.raises(ValueError):
            model.score(x, y, sample_weight=bad)
    for design, response in [(x + 1j, y), (x, y + 1j)]:
        with pytest.raises(ValueError, match="Complex"):
            model.fit(design, response)
        with pytest.raises(ValueError, match="Complex"):
            model.transform(design, response)
    assert_allclose(model.predict([[4.]]), [[9., -4.]])
