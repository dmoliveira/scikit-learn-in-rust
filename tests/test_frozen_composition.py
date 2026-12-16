import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator

import sklearn_rust as rust


@pytest.mark.parametrize("freeze", [rust.FrozenEstimator, FrozenEstimator])
@pytest.mark.parametrize("wrap", [
    lambda t: rust.Pipeline([("s", t), ("skip", "passthrough")]),
    lambda t: rust.Pipeline([("s", t)]),
    lambda t: rust.ColumnTransformer([("s", t, [0])]),
    lambda t: rust.FeatureUnion([("s", t)]),
], ids=["prefix", "final", "column", "union"])
def test_frozen_fit_transform_uses_original_mapping(wrap, freeze):
    x = np.arange(6.)[:, None]
    scaler = rust.StandardScaler().fit(x)
    z = x + 100.
    expected = scaler.transform(z)
    model = wrap(freeze(scaler))
    actual = model.fit_transform(z)
    np.testing.assert_array_equal(scaler.mean_, [2.5])
    np.testing.assert_array_equal(actual, expected)
    query = np.array([[0.25], [102.5]])
    np.testing.assert_array_equal(model.transform(query), scaler.transform(query))


def test_freeze_hides_combined_training_methods_and_inner_parameters():
    x = np.arange(6.)[:, None]
    centers = rust.KMeans(2, random_state=0).fit(x)
    frozen = rust.FrozenEstimator(centers)
    reference = FrozenEstimator(centers)
    assert clone(frozen) is frozen
    for name in ("fit_predict", "fit_transform"):
        assert hasattr(centers, name)
        assert not hasattr(frozen, name) and not hasattr(reference, name)
    for deep in (False, True):
        assert frozen.get_params(deep=deep) == reference.get_params(deep=deep)
    with pytest.raises(ValueError):
        frozen.set_params(estimator__n_clusters=3)
    assert centers.n_clusters == 2
    replacement = rust.KMeans(3, random_state=0).fit(x)
    assert frozen.set_params(estimator=replacement).fit(x) is frozen
    np.testing.assert_array_equal(frozen.predict(x), replacement.predict(x))


def test_freezing_an_untrained_step_does_not_train_it():
    scaler = rust.StandardScaler()
    frozen = rust.FrozenEstimator(scaler)
    with pytest.raises(NotFittedError):
        frozen.fit([[1.], [2.]])
    with pytest.raises(NotFittedError):
        rust.Pipeline([("scale", frozen)]).fit_transform([[1.], [2.]])
    assert not hasattr(scaler, "mean_")


@pytest.mark.parametrize("step, data", [
    (rust.Binarizer(), [[-2., 3.]]),
    (rust.Normalizer(), [[3., -4.]]),
    (rust.FunctionTransformer(np.abs, validate=True), [[-2., 3.]]),
    (rust.SparseCoder(np.eye(2), transform_n_nonzero_coefs=1), [[3., -4.]]),
    (rust.FeatureHasher(16, sparse_output=False), [{"rose": 2.}]),
    (rust.HashingVectorizer(n_features=16, sparse_output=False), ["summer rain"]),
    (rust.PatchExtractor(patch_size=(2, 2)), np.arange(9.).reshape(1, 3, 3)),
], ids=lambda item: type(item).__name__)
def test_stateless_step_can_be_frozen_before_fit(step, data):
    frozen = rust.FrozenEstimator(step)
    pipeline = rust.Pipeline([("step", frozen)])
    actual = pipeline.fit_transform(data)
    assert not hasattr(step, "n_features_in_")
    np.testing.assert_array_equal(actual, step.transform(data))
    np.testing.assert_array_equal(FrozenEstimator(step).fit(data, None).transform(data), actual)


def test_native_freeze_needs_no_sklearn_at_fit_time(monkeypatch):
    import sys

    for name in ("sklearn", "sklearn.utils.validation", "sklearn.exceptions"):
        monkeypatch.setitem(sys.modules, name, None)
    x = np.arange(6.)[:, None]
    pipe = rust.Pipeline([("scale", rust.StandardScaler())])
    frozen = rust.FrozenEstimator(pipe)
    with pytest.raises(ValueError):
        frozen.fit(x)
    pipe.fit(x)
    expected = pipe.transform(x)
    np.testing.assert_array_equal(frozen.fit(10 * x).transform(x), expected)
    # A GP can return its prior without training.
    prior = rust.FrozenEstimator(rust.GaussianProcessRegressor())
    np.testing.assert_array_equal(prior.fit(x).predict(x), np.zeros(len(x)))
