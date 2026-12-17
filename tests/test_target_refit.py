import numpy as np
import pytest
from sklearn import compose, linear_model, preprocessing
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator
from sklearn.utils.validation import check_is_fitted

import sklearn_rust as rust


def test_rejected_regression_keeps_original_target_units():
    x = np.arange(6.0)[:, None]
    y = 2 * x[:, 0] + 1
    model = rust.TransformedTargetRegressor(rust.Ridge(), transformer=rust.StandardScaler())
    model.fit(x, y)
    query = np.array([[1.5], [4.5]])
    before = model.predict(query)
    original = model.regressor_, model.transformer_
    # The new target scaler can fit, but the regressor needs one more row.
    with pytest.raises(ValueError):
        model.fit(x, 100 + y[:-1])
    np.testing.assert_array_equal(model.predict(query), before)
    assert model.regressor_ is original[0] and model.transformer_ is original[1]
    model.fit(x, 100 + y)
    np.testing.assert_allclose(model.predict(query), 100 + before)


def test_first_rejection_cannot_publish_a_scaler_without_a_regressor():
    x = np.arange(6.)[:, None]
    model = rust.TransformedTargetRegressor(rust.Ridge(), transformer=rust.StandardScaler())
    with pytest.raises(ValueError):
        model.fit(x, np.arange(5.))
    for name in ("transformer_", "regressor_", "n_features_in_"):
        assert not hasattr(model, name)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    with pytest.raises(NotFittedError):
        model.predict(x)


def test_rejected_function_change_cannot_reinterpret_old_predictions():
    x = np.arange(6.)[:, None]
    y = np.exp(x[:, 0])
    model = rust.TransformedTargetRegressor(rust.Ridge(), func=np.log, inverse_func=np.exp)
    model.fit(x, y)
    before = model.predict(x)
    model.set_params(func=np.sqrt, inverse_func=np.square)
    with pytest.raises(ValueError):
        model.fit(x, y[:-1, None])
    np.testing.assert_array_equal(model.predict(x), before)
    model.fit(x, y)
    control = rust.Ridge().fit(x, np.sqrt(y))
    np.testing.assert_allclose(model.predict(x), np.square(control.predict(x)))


@pytest.mark.parametrize("functions", [
    dict(func=np.log), dict(inverse_func=np.exp),
    dict(transformer=preprocessing.StandardScaler(), func=np.log, inverse_func=np.exp),
])
def test_ambiguous_or_missing_inverse_rejected_before_changing_units(functions):
    x = np.arange(6.)[:, None]
    y = 1. + x[:, 0]
    with pytest.raises(ValueError):
        compose.TransformedTargetRegressor(**functions).fit(x, y)
    model = rust.TransformedTargetRegressor().fit(x, y)
    before = model.predict(x)
    with pytest.raises(ValueError, match="func"):
        model.set_params(**functions).fit(x, y)
    np.testing.assert_array_equal(model.predict(x), before)


def test_frozen_scaler_keeps_its_original_units_during_training():
    x = np.arange(6.)[:, None]
    y = x[:, 0] + 100.
    scaler = rust.StandardScaler().fit(x)
    expected = scaler.transform(y[:, None])[:, 0]
    model = rust.TransformedTargetRegressor(
        rust.Ridge(), transformer=rust.FrozenEstimator(scaler)
    ).fit(x, y)
    np.testing.assert_array_equal(scaler.mean_, [2.5])
    np.testing.assert_array_equal(model.regressor_.predict(x), rust.Ridge().fit(x, expected).predict(x))


@pytest.mark.parametrize("freeze", [rust.FrozenEstimator, FrozenEstimator])
def test_frozen_regression_and_inverse_stay_paired_until_refit(freeze):
    x = np.arange(6.)[:, None]
    y = x[:, 0]
    first, second = (rust.StandardScaler().fit(x + shift) for shift in (0., 100.))
    a, b = (rust.DummyRegressor(strategy="constant", constant=c).fit(x, y) for c in (0., 1.))
    model = rust.TransformedTargetRegressor(freeze(a), transformer=freeze(first)).fit(x, y)
    model.set_params(transformer__estimator=second, regressor__estimator=b)
    np.testing.assert_array_equal(model.predict(x), np.full(len(x), y.mean()))
    model.fit(x, y)
    model.set_params(regressor__estimator=rust.Ridge())
    with pytest.raises(NotFittedError):
        model.fit(x, y)
    np.testing.assert_array_equal(model.predict(x), second.inverse_transform(np.ones_like(x))[:, 0])


def test_in_place_target_scaling_cannot_rewrite_a_feature_view():
    x = np.arange(7.)[:, None]
    original = x.copy()
    query = np.array([[1.], [3.]])
    model = rust.TransformedTargetRegressor(
        linear_model.Ridge(copy_X=False), transformer=rust.StandardScaler(copy=False)
    ).fit(x, x[:, 0])
    np.testing.assert_allclose(model.predict(query), [1. + 2. / 29., 3.])
    np.testing.assert_array_equal(x, original)


def test_in_place_target_function_cannot_hide_a_failed_inverse_probe():
    def shift(y):
        y += 1.
        return y

    x = np.arange(402., dtype=float).reshape(201, 2)
    before = x.copy()
    model = rust.TransformedTargetRegressor(rust.Ridge(), func=shift, inverse_func=lambda z: z)
    with pytest.warns(UserWarning, match="inverse"):
        model.fit(x, x[:, 0])
    np.testing.assert_array_equal(x, before)
    np.testing.assert_allclose(model.predict(x), rust.Ridge().fit(x, x[:, 0] + 1.).predict(x))


def test_in_place_inverse_cannot_rescale_a_cached_prediction_twice():
    class Cached:
        def fit(self, X, y):
            self.values_ = y.copy()
            return self

        def predict(self, X):
            return self.values_

    x = np.arange(6.)[:, None]
    y = x[:, 0] + 42.
    model = rust.TransformedTargetRegressor(Cached(), transformer=rust.StandardScaler(copy=False)).fit(x, y)
    for _ in range(2):
        np.testing.assert_allclose(model.predict(x), x[:, 0] + 42.)


@pytest.mark.parametrize("columns", [0, 1, 2], ids=["vector", "column", "matrix"])
def test_fitted_templates_supply_configuration_without_sharing_state(columns):
    x = np.arange(8.)[:, None]
    y = np.c_[2 * x + 1, x ** 2]
    target = y[:, :columns] if columns else y[:, 0]
    query = np.array([[0.5], [6.5]])
    scaler = rust.StandardScaler().fit(-y)
    ridge = rust.Ridge(alpha=2.).fit(x, -y[:, 0])
    before = ridge.predict(query)
    fitted = rust.TransformedTargetRegressor(ridge, transformer=scaler).fit(x, target)
    reference = compose.TransformedTargetRegressor(
        linear_model.Ridge(alpha=2.), transformer=preprocessing.StandardScaler()
    ).fit(x, target)
    assert fitted.transformer_ is not scaler and fitted.regressor_ is not ridge
    np.testing.assert_array_equal(ridge.predict(query), before)
    np.testing.assert_array_equal(scaler.mean_, -y.mean(axis=0))
    expected = reference.predict(query)
    actual = fitted.predict(query)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("kind", ["csr_matrix", "csc_array"])
@pytest.mark.parametrize("regressor", [None, rust.Ridge()], ids=["default", "ridge"])
def test_sparse_regressor_does_not_require_a_dense_shape_probe(kind, regressor):
    sparse = pytest.importorskip("scipy.sparse")
    x = np.arange(8.)[:, None]
    y = 2 * x + 1
    data = getattr(sparse, kind)(x)
    model = rust.TransformedTargetRegressor(regressor, transformer=rust.StandardScaler())
    assert model.__sklearn_tags__().input_tags.sparse
    model.fit(data, y)
    assert model.n_features_in_ == 1
    assert model.predict(data).shape == y.shape
    control = rust.LinearRegression() if regressor is None else rust.Ridge()
    np.testing.assert_allclose(model.predict(data), control.fit(x, y).predict(x))
    model.set_params(regressor=rust.DecisionTreeRegressor())
    assert not model.__sklearn_tags__().input_tags.sparse
