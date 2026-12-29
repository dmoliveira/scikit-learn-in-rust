"""Fitted moments and posterior odds, including an initially absent class."""
import copy
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.naive_bayes import GaussianNB as Reference

from sklearn_rust import GaussianNB
from sklearn_rust import _native


X = np.array([[1., -2.], [-1., 2.], [0., 3.], [1., 0.], [2., 3.],
              [9., 12.], [-4., 7.], [-2., -3.], [1., 4.], [0., 6.]])
Y = np.array(["red", "blue", "red", "red", "blue",
              "green", "red", "blue", "green", "green"])
QUERY = np.array([[0., 0.], [1., 2.], [-3., 1.], [9., -12.]])
WEIGHTS = np.array([.25, 3., 0., 1.5, 1., 2., 4., .75, 1., .25])


def _compare(model, ref):
    assert_array_equal(model.classes_, ref.classes_)
    for attr in ("theta_", "var_", "class_count_", "class_prior_", "epsilon_"):
        assert_allclose(getattr(model, attr), getattr(ref, attr), atol=1e-13, rtol=1e-12)
    with np.errstate(divide="ignore"):
        for method in ("predict_joint_log_proba", "predict_log_proba", "predict_proba"):
            assert_allclose(getattr(model, method)(QUERY), getattr(ref, method)(QUERY),
                            atol=1e-12, rtol=1e-12)
        assert_array_equal(model.predict(QUERY), ref.predict(QUERY))


@pytest.mark.parametrize("priors", [None, [.25, .5, .25], [0., .2, .8]])
@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_gaussian_priors_weighted_moments_and_batch_smoothing(priors, weights, restore):
    opts = dict(priors=priors, var_smoothing=.03)
    full = clone(GaussianNB(**opts)).fit(X, Y, sample_weight=weights)
    _compare(full, Reference(**opts).fit(X, Y, sample_weight=weights))

    labels = ["red", "green", "blue"]
    model, control, ref = GaussianNB(**opts), GaussianNB(**opts), Reference(**opts)
    for section, smoothing in [(slice(0, 5), .03), (slice(5, None), .005)]:
        for clf in (model, control, ref):
            clf.set_params(var_smoothing=smoothing).partial_fit(
                X[section], Y[section], classes=labels,
                sample_weight=None if weights is None else weights[section])
        _compare(model, ref)
        model = restore(model)
        assert_array_equal(model.var_, control.var_)
        assert_array_equal(model.predict_proba(QUERY), control.predict_proba(QUERY))
    _compare(model, ref)


def test_zero_smoothing_keeps_finite_log_probabilities_when_probabilities_underflow():
    x = np.array([[0.], [1.], [20.], [21.]])
    y = [10, 10, 30, 30]
    saved = copy.deepcopy(GaussianNB(var_smoothing=0.).fit(x, y))
    assert saved.epsilon_ == 0.
    assert saved.predict_proba(x)[0, 1] == 0.
    expected = Reference(var_smoothing=0.).fit(x, y).predict_log_proba(x)
    assert np.isfinite(expected).all()
    assert_allclose(saved.predict_log_proba(x), expected)


def test_stream_and_imported_model_agree_on_a_shared_varying_feature():
    pair = np.array([[-1e-9], [1e-9]])
    stream = _native.Bayes(pair, np.zeros(2, dtype=np.uintp))
    for _ in range(2):
        stream.update(pair, np.ones(2, dtype=np.uintp))
    queries = np.array([[0.], [1.]])
    for model in (stream, pickle.loads(pickle.dumps(stream))):
        p = model.probabilities(queries)
        assert_allclose(p, [[1/3, 2/3]] * 2, rtol=0, atol=1e-12)
        assert_allclose(p, model.as_batch(2).probabilities(queries, False), rtol=0, atol=1e-12)


def test_previous_gaussian_record_restores_missing_and_trailing_class_slots():
    old = GaussianNB.__new__(GaussianNB)
    old.classes_ = np.array(["blue", "green", "red", "yellow"])
    old.n_features_in_ = X.shape[1]
    codes = np.searchsorted(old.classes_, Y[:5]).astype(np.uintp)
    old._model = _native.Bayes(X[:5], codes)
    saved = pickle.loads(pickle.dumps(old))
    assert saved.get_params() == Reference().get_params()
    assert_array_equal(saved.class_count_, [2., 0., 3., 0.])
    assert_allclose(saved.predict_proba(QUERY)[:, [0, 2]], old._model.probabilities(QUERY))
    saved.partial_fit(X[5:], Y[5:])
    assert_array_equal(saved.class_count_, [3., 3., 4., 0.])
    assert_array_equal(pickle.loads(pickle.dumps(saved)).predict(QUERY), saved.predict(QUERY))


def test_failed_gaussian_updates_preserve_the_fitted_prior_and_statistics():
    model = GaussianNB(priors=[.4, .1, .5]).fit(X, Y)
    before = model.predict_proba(QUERY)
    counts = model.class_count_.copy()
    for priors in ([.1, .9], [.4, .4, .4], [-1., 1., 1.], [np.nan, .5, .5]):
        with pytest.raises(ValueError):
            model.set_params(priors=priors).fit(X, Y)
    for weights in ([-1., 1.], [1., np.nan], [1.]):
        with pytest.raises(ValueError):
            model.partial_fit(X[:2], Y[:2], sample_weight=weights)
    for scale in (-1., np.inf, np.nan):
        with pytest.raises(ValueError):
            model.set_params(var_smoothing=scale).partial_fit(X, Y)
    with pytest.raises(ValueError):
        model.set_params(var_smoothing=.2).partial_fit(X[:, :1], Y)
    assert_array_equal(model.class_count_, counts)
    assert_array_equal(model.predict_proba(QUERY), before)
