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


def test_label_uses_relative_scores_before_log_probabilities_round_to_a_tie(restore):
    # Means ±1/32 and equal variances put the decision boundary at zero.
    x = np.array([[-7.], [5.], [-5.], [7.]]) / 32
    y = ["left", "left", "right", "right"]
    q = np.array([[-1.], [0.], [1.]]) * 2.**-56
    expected = ["left", "left", "right"]
    assert_array_equal(Reference().fit(x, y).predict(q), expected)
    model = restore(GaussianNB().fit(x, y))
    joint = model.predict_joint_log_proba(q)
    assert joint[2, 1] > joint[2, 0]
    logs = model.predict_log_proba(q)
    assert_array_equal(logs[:, 0], logs[:, 1])
    assert_array_equal(model.predict(q), expected)

    # A shared second sensor can hide the difference even in the joint
    # scores. It cancels from the decision, as do unobserved class slots.
    rows = np.column_stack([x, [-1., 1., -1., 1.]])
    probes = np.column_stack([q, np.full(3, 1e12)])
    batch = GaussianNB(var_smoothing=0.).partial_fit(rows, y, classes=["absent", "right", "left"])
    saved = restore(batch)
    joint = saved.predict_joint_log_proba(probes)
    assert_array_equal(joint[:, 1], joint[:, 2])
    assert_array_equal(saved.predict(probes), expected)
    assert saved.score(probes, expected) == 1.
    with pytest.raises(ValueError, match="overflow"):
        saved.predict([[0., np.finfo(float).max]])


def test_zero_smoothing_keeps_finite_log_probabilities_when_probabilities_underflow():
    x = np.array([[0.], [1.], [20.], [21.]])
    y = [10, 10, 30, 30]
    saved = copy.deepcopy(GaussianNB(var_smoothing=0.).fit(x, y))
    assert saved.epsilon_ == 0.
    assert saved.predict_proba(x)[0, 1] == 0.
    expected = Reference(var_smoothing=0.).fit(x, y).predict_log_proba(x)
    assert np.isfinite(expected).all()
    assert_allclose(saved.predict_log_proba(x), expected)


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
