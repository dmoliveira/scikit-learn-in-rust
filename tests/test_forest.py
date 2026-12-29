"""Exact unbagged limits and independent held-out checks for seeded tree ensembles."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import ensemble
from sklearn.base import clone
from sklearn.datasets import load_digits, make_friedman1
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

import sklearn_rust as rust


@pytest.mark.parametrize("name", ["RandomForestRegressor", "ExtraTreesRegressor", "BaggingRegressor"])
def test_extreme_leaf_averages_survive_reload(restore, name):
    from scipy.sparse import csr_matrix

    x = np.zeros((8, 2))
    for value in (np.finfo(float).max, -1e308, np.nextafter(0., 1.)):
        y = np.full(len(x), value)
        fit = getattr(rust, name)(n_estimators=11, random_state=0).fit(csr_matrix(x), y)
        assert_array_equal(fit.predict(x), y)
        assert_array_equal(restore(fit).predict(csr_matrix(x)), y)


@pytest.mark.parametrize("name", ["RandomForestRegressor", "ExtraTreesRegressor"])
def test_extreme_out_of_bag_means_match_the_constant_target(restore, name):
    x = np.zeros((8, 2))
    y = np.full(len(x), 1e308)
    cfg = getattr(rust, name)(n_estimators=64, random_state=0, bootstrap=True, oob_score=True)
    counts = clone(cfg).fit(x, np.ones(len(x))).oob_counts_
    assert np.all(counts > 1)
    for model in (cfg.fit(x, y), restore(cfg)):
        assert_array_equal(model.oob_counts_, counts)
        assert_array_equal(model.oob_prediction_, y)
        assert model.oob_score_ == 1.


@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesClassifier"])
def test_balanced_forest_changes_the_winner_in_a_single_leaf(name):
    x = np.ones((4, 1))
    y = [0, 0, 1, 1]
    opts = dict(n_estimators=3, random_state=12, bootstrap=False)
    model = getattr(rust, name)(**opts)
    reference = getattr(ensemble, name)(**opts)
    for weights in ([1., 1., 9., 9.], None, 2.):
        for mode in (None, "balanced", "balanced_subsample"):
            for estimator in (model, reference):
                estimator.set_params(class_weight=mode).fit(x, y, sample_weight=weights)
            assert_allclose(model.predict_proba(x), reference.predict_proba(x))
            assert_array_equal(model.predict(x), reference.predict(x))


@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesClassifier"])
@pytest.mark.parametrize("weight", ["balanced", "balanced_subsample"])
def test_unbagged_class_balance_uses_sample_weight_mass(name, weight):
    x = np.ones((6, 1))
    y = ["a", "b", "a", "b", "b", "c"]
    weights = [2., 20., 3., 4., 7., .5]
    opts = dict(n_estimators=3, random_state=12, class_weight=weight, bootstrap=False)
    model = getattr(rust, name)(**opts).fit(x, y, sample_weight=weights)
    reference = getattr(ensemble, name)(**opts).fit(x, y, sample_weight=weights)
    assert_allclose(model.predict_proba(x), reference.predict_proba(x))
    assert_array_equal(model.predict(x), reference.predict(x))
    with pytest.raises(ValueError, match="class_weight"):
        model.fit(x, y, sample_weight=weights[:-1] + [0.])
    assert_allclose(model.predict_proba(x), reference.predict_proba(x))
    assert_array_equal(model.predict(x), reference.predict(x))


@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesClassifier"])
def test_balanced_subsample_includes_only_classes_in_each_draw(name):
    x = np.ones((120, 1))
    y = np.tile(["rare", "common", "absent"], 40)
    weights = np.tile([1., 3., 0.], 40)
    opts = dict(bootstrap=True, class_weight="balanced_subsample", n_estimators=11, random_state=10)
    model = getattr(rust, name)(**opts).fit(x, y, sample_weight=weights)
    ref = getattr(ensemble, name)(**opts).fit(x, y, sample_weight=weights)
    assert_allclose(model.predict_proba(x), ref.predict_proba(x))
    assert_allclose(model.predict_proba(x[:1]), [[0., .5, .5]])
    with pytest.raises(ValueError, match="class_weight"):
        model.set_params(class_weight="unrecognized").fit(x, y)
    with pytest.raises(ValueError, match="class_weight"):
        rust.DecisionTreeClassifier(class_weight="balanced_subsample").fit(x, y)


@pytest.mark.parametrize("mode", ["balanced", "balanced_subsample"])
def test_balanced_forest_reload_keeps_the_draws_after_a_failed_refit(restore, mode):
    rng = np.random.default_rng(322)
    x = rng.normal(size=(101, 3))
    y = np.where(x[:, 0] > 1., "rare", "common")
    weights = np.where(y == "rare", 3., 1.)
    # Every rare row is quite likely to be drawn. Limit the sample size
    # so each row is also left out of multiple trees.
    model = rust.RandomForestClassifier(48, class_weight=mode, random_state=7,
                                        max_samples=25, oob_score=True)
    model.fit(x, y, sample_weight=weights)
    saved = restore(model)
    with pytest.raises(ValueError):
        saved.fit(x, y, sample_weight=np.zeros(len(x)))
    query = rng.normal(size=(37, 3))
    assert_array_equal(saved.apply(query), model.apply(query))
    assert_array_equal(saved.predict_proba(query), model.predict_proba(query))
    score, counts, votes = saved._model.oob()
    assert_array_equal(counts, model.oob_counts_)
    assert_array_equal(votes, model.oob_decision_function_)
    assert score == model.oob_score_


@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesClassifier"])
def test_forests_on_digits(name):
    x, y = load_digits(return_X_y=True)
    train, test, labels, truth = train_test_split(
        x, y.astype(str), test_size=.25, random_state=125, stratify=y)
    model = getattr(rust, name)(40, random_state=125).fit(train, labels)
    ref = getattr(ensemble, name)(40, random_state=125).fit(train, labels)
    assert model.apply(test).shape == (len(test), 40)
    assert_array_equal(model.classes_, ref.classes_)
    assert_allclose(model.predict_proba(test).sum(axis=1), 1.)
    assert_allclose(np.exp(model.predict_log_proba(test)), model.predict_proba(test))
    assert_allclose(model.feature_importances_.sum(), 1.)
    # The Rust and NumPy generators differ. Compare task quality on the same split.
    assert model.score(test, truth) > .93
    assert abs(model.score(test, truth) - ref.score(test, truth)) < .04
    repeated = clone(model).fit(train, labels)
    assert_array_equal(model.apply(test), repeated.apply(test))


@pytest.mark.parametrize("name", ["RandomForestRegressor", "ExtraTreesRegressor"])
def test_nonlinear_regression(name):
    x, y = make_friedman1(n_samples=1300, noise=.2, random_state=234)
    model = getattr(rust, name)(40, random_state=123).fit(x[:1000], y[:1000])
    ref = getattr(ensemble, name)(40, random_state=123).fit(x[:1000], y[:1000])
    score = model.score(x[1000:], y[1000:])
    assert score > .85 and abs(score-ref.score(x[1000:], y[1000:])) < .05
    assert model.feature_importances_[:5].sum() > .9


def test_without_bootstrap_or_feature_sampling_forests_match_cart():
    x = np.arange(51.)[:, None]
    y = np.sin(x[:, 0]/6)
    w = np.linspace(.2, 2., len(x))
    params = dict(n_estimators=5, max_depth=3, bootstrap=False, random_state=17)
    model = rust.RandomForestRegressor(**params).fit(x, y, sample_weight=w)
    ref = ensemble.RandomForestRegressor(**params).fit(x, y, sample_weight=w)
    assert_allclose(model.predict(x + .13), ref.predict(x + .13))
    assert_array_equal(model.apply(x), ref.apply(x))


def test_out_of_bag_predictions_and_refit():
    x = np.arange(150.)[:, None]
    labels = np.where(x[:, 0] > 70, "a", "b")
    y = np.sin(x[:, 0]/6)
    params = dict(n_estimators=60, max_samples=.8, oob_score=True, random_state=71)
    model = rust.RandomForestClassifier(**params).fit(x, labels)
    assert np.all(model.oob_counts_ > 0)
    p = model.oob_decision_function_
    assert_allclose(p.sum(axis=1), 1.)
    assert model.oob_score_ == accuracy_score(labels, model.classes_[p.argmax(1)])
    fit = rust.ExtraTreesRegressor(bootstrap=True, **params).fit(x, y)
    assert_allclose(fit.oob_score_, r2_score(y, fit.oob_prediction_))
    assert fit.oob_score_ > .95
    fit.set_params(oob_score=False).fit(x, y)
    assert not hasattr(fit, "oob_prediction_")
    with pytest.raises(ValueError):
        fit.set_params(bootstrap=False).fit(x, y)
    assert fit.predict(x).shape == y.shape


def test_weighted_draws_and_missing_oob_rows():
    x = [[0], [1], [2]]
    params = dict(n_estimators=8, max_samples=1., random_state=0)
    with pytest.warns(RuntimeWarning, match="no out-of-bag"):
        model = rust.RandomForestClassifier(oob_score=True, **params).fit(
            x, ["a", "b", "c"], sample_weight=[0, 8, 0])
    assert_array_equal(model.oob_counts_, [8, 0, 8])
    assert_array_equal(model.predict_proba(x), [[0, 1, 0]]*3)
