"""Check the column map and row draws independently of tree split ties."""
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


@pytest.mark.parametrize("name", ["BaggingClassifier", "BaggingRegressor"])
@pytest.mark.parametrize("layout", [sparse.csr_matrix, sparse.csc_array, sparse.coo_matrix])
@pytest.mark.parametrize("bootstrap,repeat", [(False, False), (False, True), (True, True)])
def test_sampled_columns_keep_their_draw_order_and_own_their_storage(name, layout, bootstrap, repeat):
    rng = np.random.default_rng(162)
    data = rng.integers(-4, 5, (119, 12)).astype(float)
    data[rng.random(data.shape) < .86] = 0.
    data[:, 5] = 0.
    x, query = data[:97], data[97:]
    w = np.arange(97) % 4
    classifier = name.endswith("Classifier")
    y = np.arange(97) % 4 + 2**53 if classifier else x[:, 1] - x[:, 3] / 3.
    opts = dict(n_estimators=7, max_features=.75, max_samples=41, bootstrap=bootstrap,
                bootstrap_features=repeat, random_state=42)
    fit = getattr(sr, name)(**opts)
    assert get_tags(fit).input_tags.sparse
    with pytest.raises(NotFittedError):
        fit.predict(layout(query))
    dense = clone(fit).fit(x, y, sample_weight=w)
    rows = layout(x)
    fit.fit(rows, y, sample_weight=w)
    expected = getattr(ensemble, name)(**opts).fit(x, y, sample_weight=w)
    rows.data.fill(0)
    before = fit.estimators_features_
    assert_array_equal(before, expected.estimators_features_)
    assert any(len(set(ids)) < len(ids) for ids in before) is repeat
    before[0][:] = 1000
    for model in (fit, deepcopy(fit), pickle.loads(pickle.dumps(fit))):
        assert_array_equal(model.estimators_features_, expected.estimators_features_)
        assert_array_equal(model.predict(layout(query)), dense.predict(query), strict=True)
        assert_array_equal(model.predict(query), dense.predict(layout(query)), strict=True)
        assert model.score(layout(x), y, sample_weight=w) == dense.score(x, y, sample_weight=w)
        if classifier:
            assert_array_equal(model.classes_, np.arange(4) + 2**53)
            assert_array_equal(model.predict_proba(layout(query)), dense.predict_proba(query))
            assert_array_equal(model.predict_log_proba(query), dense.predict_log_proba(layout(query)))


@pytest.mark.parametrize("bootstrap,limit", [(True, None), (True, 1.), (True, 14), (False, 5)])
@pytest.mark.parametrize("source", ["absent", "unit", "weighted", "negative"])
def test_constant_features_reveal_row_draws(bootstrap, limit, source):
    # With one class per row, averaging probabilities reveals all counts,
    # even those of rows absent from a particular bag.
    x = sparse.csr_array((20, 3))
    y = np.arange(20)
    w = {"absent": None, "unit": np.ones(20), "weighted": y % 5, "negative": -(y % 5)}[source]
    opts = dict(n_estimators=5, max_features=2, max_samples=limit, bootstrap=bootstrap,
                bootstrap_features=True, random_state=0)
    ref = ensemble.BaggingClassifier(**opts).fit(x, y, sample_weight=w)
    clf = sr.BaggingClassifier(**opts).fit(x, y, sample_weight=w)
    reg = sr.BaggingRegressor(**opts).fit(x, y, sample_weight=w)
    draws = ref.estimators_samples_
    probs = np.mean([np.bincount(ids, minlength=20) / len(ids) for ids in draws], axis=0)
    assert_allclose(clf.predict_proba(x)[0], probs, rtol=0., atol=1e-15)
    assert_allclose(reg.predict(x), np.mean([np.mean(y[ids]) for ids in draws]), rtol=1e-14)
    assert_array_equal(reg.estimators_features_, ref.estimators_features_)


@pytest.mark.parametrize("name", ["BaggingClassifier", "BaggingRegressor"])
def test_default_paths_and_dense_missing_values(name):
    for values in ([[0.], [0.], [1.], [1.]], [[0.], [0.], [1.], [np.nan]]):
        nan = np.isnan(values).any()
        x = values if nan else sparse.csr_array(values)
        y = [4, 4, 9, 12 if nan else 9]
        opts = dict(random_state=0, n_estimators=3, bootstrap=not nan)
        fit = getattr(sr, name)(**opts).fit(x, y)
        ref = getattr(ensemble, name)(**opts).fit(x, y)
        assert get_tags(fit).input_tags.allow_nan
        assert_array_equal(fit.predict(x), ref.predict(x))
        assert_array_equal(fit.estimators_features_, [[0], [0], [0]])
        assert_array_equal(pickle.loads(pickle.dumps(fit)).predict(x), ref.predict(x))
        if name.endswith("Classifier"):
            assert_array_equal(fit.predict_proba(x), ref.predict_proba(x))


def test_draw_count_and_unit_weight_are_distinct_from_defaults():
    x = sparse.csr_array((4, 2))
    y = list("abcd")
    cfg = sr.BaggingClassifier(n_estimators=1, random_state=0)
    assert_array_equal(cfg.fit(x, y).predict_proba(x)[0], [.5, 0., .25, .25])
    assert_array_equal(cfg.fit(x, y, sample_weight=1.).predict_proba(x)[0], [.25] * 4)
    with pytest.warns(UserWarning, match=r"\(8\)"):
        cfg.set_params(max_samples=1.).fit(x, y, sample_weight=[2, 0, 5, 1])
    assert_array_equal(cfg.predict_proba(x)[0], [.25, 0., .5, .25])


@pytest.mark.parametrize("name,attr", [
    ("BaggingClassifier", "oob_decision_function_"), ("BaggingRegressor", "oob_prediction_"),
])
@pytest.mark.parametrize("repeat", [False, True])
def test_out_of_bag_votes_match_weighted_draws_and_survive_reload(name, attr, repeat):
    x = np.zeros((30, 4))
    y = np.arange(len(x)) + 1
    if name.endswith("Classifier"):
        y = y % 7 + 2**53
    w = np.arange(len(x)) % 3
    opts = dict(random_state=4, n_estimators=50, max_features=.75, max_samples=10,
                bootstrap_features=repeat, oob_score=True)
    ref = getattr(ensemble, name)(**opts).fit(x, y, sample_weight=w)
    counts = np.sum([np.bincount(ids, minlength=len(y)) == 0 for ids in ref.estimators_samples_], axis=0)
    cfg = getattr(sr, name)(**opts)
    plain = clone(cfg).set_params(oob_score=False).fit(x, y, sample_weight=w)
    assert not hasattr(plain, attr)
    for rows in (x, sparse.csr_array(x)):
        fit = clone(cfg).fit(rows, y, sample_weight=w)
        for model in (fit, deepcopy(fit), pickle.loads(pickle.dumps(fit))):
            assert_array_equal(model.oob_counts_, counts)
            assert_array_equal(model.oob_counts_[w == 0], 50)
            assert_array_equal(model.estimators_features_, ref.estimators_features_)
            assert_allclose(getattr(model, attr), getattr(ref, attr), atol=2e-14, rtol=0.)
            assert model.oob_score_ == pytest.approx(ref.oob_score_, abs=2e-14)
            assert_array_equal(model.predict(x), plain.predict(rows))


@pytest.mark.parametrize("cls,attr,expected,score", [
    (sr.BaggingClassifier, "oob_decision_function_",
     [[np.nan] * 4, [.5, 0., .25, .25], [np.nan] * 4, [np.nan] * 4], .25),
    (sr.BaggingRegressor, "oob_prediction_", [0., 2.25, 0., 0.], -4.2125),
])
def test_missing_votes_are_distinct_from_zero_predictions_on_refit(cls, attr, expected, score):
    x = np.zeros((4, 1))
    y = [1, 2, 3, 4]
    fit = cls(n_estimators=1, random_state=0, oob_score=np.bool_(True))
    with pytest.warns(UserWarning, match="OOB"):
        fit.fit(x, y)
    assert_array_equal(fit.oob_counts_, [0, 1, 0, 0])
    assert fit.oob_score_ == pytest.approx(score)
    assert_array_equal(getattr(fit, attr), expected)
    before = fit.predict(x)
    with pytest.raises(ValueError, match="bootstrap"):
        fit.set_params(bootstrap=False).fit(x, [5, 6, 7, 8])
    with pytest.raises(ValueError, match="oob_score"):
        fit.set_params(oob_score=1).fit(x, y)
    assert_array_equal(fit.predict(x), before)
    assert_array_equal(getattr(fit, attr), expected)
    fit.set_params(oob_score=False).fit(x, y)
    assert not any(hasattr(fit, key) for key in (attr, "oob_score_", "oob_counts_"))
    del fit.oob_score  # Older wrappers did not store this constructor setting.
    assert not clone(pickle.loads(pickle.dumps(fit))).oob_score


def test_bagging_single_training_row_has_no_held_out_prediction():
    with pytest.warns(UserWarning, match="OOB"):
        fit = sr.BaggingRegressor(n_estimators=2, oob_score=True, random_state=0).fit([[np.nan]], [7.])
    model = pickle.loads(pickle.dumps(fit))
    assert np.isnan(model.oob_score_)
    assert_array_equal(model.oob_counts_, [0])
    assert_array_equal(model.oob_prediction_, [0.])
    assert_array_equal(model.predict([[np.nan]]), [7.])


@pytest.mark.parametrize("name", ["BaggingClassifier", "BaggingRegressor"])
def test_bad_rows_weights_or_counts_leave_old_fit_usable(name):
    x = sparse.csr_matrix([[0.], [0.], [2.]])
    y = [1, 1, 9]
    fit = getattr(sr, name)(n_estimators=3, random_state=0).fit(x, y)
    before = fit.predict(x)
    for w in [[0., 0., 0.], [1., -1., 2.], [1.], [0., 1., np.inf], [1j, 2, 3]]:
        with pytest.raises(ValueError):
            fit.fit(x, [4, 5, 6], sample_weight=w)
    for bad in [np.inf, np.nan, np.finfo(float).max, 1j]:
        broken = sparse.csr_matrix([[bad], [2.], [0.]])
        with pytest.raises(ValueError):
            fit.fit(broken, [4, 5, 6])
        with pytest.raises(ValueError):
            fit.predict(broken)
    with pytest.raises(ValueError):
        fit.predict(sparse.csr_array((2, 2)))
    for opts in [dict(n_estimators=0), dict(max_samples=0), dict(max_samples=1.1),
                 dict(bootstrap=False, max_samples=4), dict(max_features=2),
                 dict(max_features=True), dict(max_features=.0), dict(bootstrap=1)]:
        with pytest.raises(ValueError):
            clone(fit).set_params(**opts).fit(x, y)
    assert_array_equal(fit.predict(x), before)


def test_combine_duplicate_values_before_selecting_features(monkeypatch):
    x = sparse.coo_matrix((np.array([150, 150, 100], dtype=np.uint8),
                           ([1, 1, 0], [0, 0, 0])), shape=(4, 1))

    def fail(*args, **kwargs):
        raise AssertionError("expanded sparse rows")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", fail)
    monkeypatch.setattr(sparse.coo_matrix, "toarray", fail)
    fit = sr.BaggingRegressor(n_estimators=2, bootstrap=False).fit(x, [1., 3., 0., 0.])
    assert_array_equal(fit.predict([[100.], [300.], [0.]]), [1., 3., 0.])
    assert_array_equal(fit.predict(x), [1., 3., 0., 0.])
    assert_array_equal(x.data, [150, 150, 100])
