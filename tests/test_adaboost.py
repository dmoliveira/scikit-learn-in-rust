"""Sparse and dense SAMME and R2 comparisons with known row draws."""
from copy import deepcopy
import pickle

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse
from sklearn import ensemble
from sklearn.base import clone, get_tags
from sklearn.exceptions import NotFittedError

import sklearn_rust as sr


@pytest.mark.parametrize("name", ["AdaBoostClassifier", "AdaBoostRegressor"])
@pytest.mark.parametrize("w", [None, [1., 0., 2., 1.]])
def test_four_rows_distinguish_a_perfect_stump_from_an_r2_draw(name, w):
    x = sparse.csr_matrix([[0.], [0.], [1.], [1.]])
    y = [4, 4, 9, 9]
    opts = dict(n_estimators=3, random_state=0)
    fit = getattr(sr, name)(**opts).fit(x, y, sample_weight=w)
    ref = getattr(ensemble, name)(**opts).fit(x, y, sample_weight=w)
    assert_allclose(fit.estimator_weights_, ref.estimator_weights_, atol=1e-14)
    assert_allclose(fit.estimator_errors_, ref.estimator_errors_, atol=1e-14)
    assert_array_equal(fit.predict(x), ref.predict(x))
    if name.endswith("Classifier"):
        assert_array_equal(fit.predict(x), y)
        assert_array_equal(fit.decision_function(x), [-2., -2., 2., 2.])
        assert_allclose(fit.predict_proba(x), ref.predict_proba(x), atol=1e-14)
    else:
        assert_array_equal(fit.predict(x), [9.] * 4)
        assert_array_equal(pickle.loads(pickle.dumps(fit)).predict(x), fit.predict(x))


@pytest.mark.parametrize("loss", ["linear", "square", "exponential", None])
def test_reference_rounds_on_a_single_feature(loss):
    if loss is None:
        name = "AdaBoostClassifier"
        y = [8, 8, 8, 8, 2, 2, 2, 14, 14]
        opts = dict(n_estimators=4, random_state=11, learning_rate=.6)
    else:
        name = "AdaBoostRegressor"
        y = [0., 1., 3., 4., 9., 11., 16., 25., 26., 27., 34., 45.]
        opts = dict(n_estimators=4, random_state=17, loss=loss)
    x = sparse.csr_matrix(np.arange(len(y))[:, None])
    query = sparse.csc_array([[.1], [3.8], [6.2], [9.3], [11.]])
    fit = getattr(sr, name)(**opts).fit(x, y)
    ref = getattr(ensemble, name)(**opts).fit(x, y)
    assert_allclose(fit.estimator_weights_, ref.estimator_weights_, atol=1e-11)
    assert_allclose(fit.estimator_errors_, ref.estimator_errors_, atol=1e-11)
    assert_allclose(fit.predict(query), ref.predict(query), atol=1e-11)
    if loss is None:
        assert_allclose(fit.decision_function(query), ref.decision_function(query), atol=1e-11)
        assert_allclose(fit.predict_proba(query), ref.predict_proba(query), atol=1e-11)
        assert_allclose(fit.predict_log_proba(query), ref.predict_log_proba(query), atol=1e-11)


@pytest.mark.parametrize("layout", [sparse.csr_array, sparse.coo_matrix, sparse.csc_array])
@pytest.mark.parametrize("name", ["AdaBoostClassifier", "AdaBoostRegressor"])
def test_layout_independent_weighted_training_and_reload(name, layout):
    rng = np.random.default_rng(162)
    x = rng.integers(-4, 5, (133, 17)).astype(float)
    x[rng.random(x.shape) < .8] = 0.
    x[:, 4] = 0.
    query = x[::4] * 1.1
    w = np.arange(len(x)) % 7
    is_clf = name.endswith("Classifier")
    y = 2**53 + (x[:, 0] > 0).astype(np.int64) if is_clf else x[:, 0] - x[:, 3] / 2
    fit = getattr(sr, name)(n_estimators=7, learning_rate=.8, random_state=2)
    assert get_tags(fit).input_tags.sparse
    with pytest.raises(NotFittedError):
        fit.predict(layout(query))
    dense = clone(fit).fit(x, y, w)
    rows = layout(x)
    fit.fit(rows, y, w)
    rows.data[:] = 0.
    for m in (fit, deepcopy(fit), pickle.loads(pickle.dumps(fit))):
        assert_array_equal(m.estimator_weights_, dense.estimator_weights_)
        assert_array_equal(m.estimator_errors_, dense.estimator_errors_)
        assert_array_equal(m.predict(query), dense.predict(layout(query)), strict=True)
        assert_array_equal(m.predict(layout(query)), dense.predict(query), strict=True)
        assert m.score(layout(x), y, w) == dense.score(x, y, w)
        if is_clf:
            assert_array_equal(m.classes_, [2**53, 2**53 + 1])
            assert_array_equal(m.predict_proba(layout(query)), dense.predict_proba(query))
    before = fit.predict(query)
    for bad in [np.nan, np.inf, np.finfo(float).max, 1j]:
        broken = layout(([bad], ([0], [2])), shape=x.shape)
        with pytest.raises(ValueError):
            fit.fit(broken, y)
        with pytest.raises(ValueError):
            fit.predict(broken)
    for weights in [-1., 0., [1.], np.full(len(x), np.inf), w * 1j]:
        with pytest.raises(ValueError):
            fit.fit(rows, y, weights)
    with pytest.raises(ValueError):
        fit.predict(layout(query[:, :-1]))
    assert_array_equal(fit.predict(query), before)


def test_widen_duplicate_readings_before_adding_and_never_expand_input(monkeypatch):
    rows = sparse.coo_matrix((np.array([150, 150, 100], dtype=np.uint8),
                              ([1, 1, 0], [0, 0, 0])), shape=(4, 1))

    def fail(*args, **kwargs):
        raise AssertionError("expanded sparse input")

    monkeypatch.setattr(sparse.coo_matrix, "toarray", fail)
    monkeypatch.setattr(sparse.csr_matrix, "toarray", fail)
    model = sr.AdaBoostClassifier(n_estimators=2, random_state=0).fit(rows, list("abaa"))
    assert_array_equal(model.predict([[100.], [300.], [0.]]), list("aba"))
    assert_array_equal(model.predict(rows), list("abaa"))
    assert_array_equal(rows.data, [150, 150, 100])


def test_samme_r_remains_a_dense_optional_fit():
    x, y = [[0.], [0.], [1.], [1.]], [1, 1, 3, 3]
    cfg = sr.AdaBoostClassifier(n_estimators=3, algorithm="SAMME.R", random_state=0)
    assert not get_tags(cfg).input_tags.sparse
    assert not hasattr(cfg, "decision_function")
    if not hasattr(sr._native, "FerroAdaBoostClassifier"):
        with pytest.raises(RuntimeError, match="full"):
            cfg.fit(x, y)
        return
    cfg.fit(x, y)
    assert_array_equal(cfg.predict(x), y)
    assert cfg.predict_proba(x).shape == (4, 2)
    with pytest.raises(ValueError, match="dense"):
        cfg.fit(sparse.csr_array(x), y)
    with pytest.raises(ValueError, match="sample weights"):
        cfg.fit(x, y, sample_weight=1.)
    cfg.set_params(algorithm="SAMME")
    assert not hasattr(cfg, "decision_function")
    cfg.fit(sparse.csr_array(x), y)
    assert_array_equal(cfg.decision_function(x), [-2., -2., 2., 2.])
    cfg.set_params(algorithm="samme.r").fit(x, y)
    assert not hasattr(cfg, "estimator_errors_")
    assert not hasattr(cfg, "decision_function")
