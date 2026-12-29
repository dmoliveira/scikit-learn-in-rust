"""Reference comparisons on weighted splits, missing rows and held-out data."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import tree
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("criterion", ["entropy", "log_loss", "gini"])
@pytest.mark.parametrize("weight", [5., 11., .1])
def test_weighted_xor_needs_a_zero_gain_split(criterion, weight, restore):
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = [40, 10, 10, 40]
    model = rust.DecisionTreeClassifier(criterion=criterion, random_state=0)
    fit = restore(model.fit(x, y, sample_weight=weight))
    assert_array_equal(fit.predict(x), y)
    assert fit.get_n_leaves() == 4
    assert_allclose(fit.feature_importances_.sum(), 1.)
    stump = model.set_params(max_depth=1).fit(x, y, sample_weight=weight)
    assert stump.get_n_leaves() == 2
    assert_array_equal(stump.feature_importances_, [0., 0.])
    blocked = model.set_params(min_impurity_decrease=.01).fit(x, y, sample_weight=weight)
    assert blocked.get_n_leaves() == 1


@pytest.mark.parametrize("criterion", ["gini", "entropy", "log_loss"])
def test_weighted_classification_and_nan_routing(criterion):
    rng = np.random.default_rng(180)
    x = rng.normal(size=(500, 7))
    y = np.where(x[:, 0] - .7*x[:, 1] > .25, "green",
                 np.where(x[:, 2] + 1.3*x[:, 3] > 0, "purple", "blue"))
    x[::13, 0] = np.nan
    weights = rng.uniform(.1, 2, size=len(x))
    test = rng.normal(size=(211, 7))
    test[::5, 0] = np.nan
    opts = dict(criterion=criterion, max_depth=4, min_samples_leaf=7, random_state=0)
    model = rust.DecisionTreeClassifier(**opts).fit(x, y, sample_weight=weights)
    ref = tree.DecisionTreeClassifier(**opts).fit(x, y, sample_weight=weights)
    assert clone(model).get_params() == model.get_params()
    assert model.get_depth() == ref.get_depth()
    assert_array_equal(model.classes_, ref.classes_)
    # A pure, 114-row leaf has entropy 4.8e-16 on some builds of sklearn
    # and gets an extra split. Collapse only such pure branches before
    # comparing partitions; native trees stop as soon as a bin is pure.
    t = ref.tree_
    ids = ref.apply(test)
    pure = np.flatnonzero((t.feature >= 0) & (t.impurity < 1e-12))
    for node in pure[::-1]:
        assert np.count_nonzero(t.value[node] > 1e-12) == 1
        ids[np.isin(ids, [t.children_left[node], t.children_right[node]])] = node
    assert model.get_n_leaves() == ref.get_n_leaves() - len(pure)
    assert_array_equal(np.unique(model.apply(test), return_inverse=True)[1],
                       np.unique(ids, return_inverse=True)[1])
    assert_array_equal(model.predict(test), ref.predict(test))
    assert_allclose(model.predict_proba(test), ref.predict_proba(test), atol=1e-12)
    assert_allclose(np.exp(model.predict_log_proba(test)), ref.predict_proba(test), atol=1e-12)
    assert_allclose(model.feature_importances_, ref.feature_importances_, atol=1e-12)


def test_regression_fractional_limits_and_zero_weights():
    rng = np.random.default_rng(141)
    x = rng.normal(size=(600, 9))[:, ::-1]
    y = 3*x[:, 1] - x[:, 4]**2 + rng.normal(size=len(x))
    w = rng.uniform(.1, 1., size=len(x))
    w[::7] = 0.
    x[::9, 1] = np.nan
    opts = dict(min_samples_leaf=.04, min_samples_split=.1, min_impurity_decrease=.01,
                max_depth=5, random_state=0)
    model = rust.DecisionTreeRegressor(**opts).fit(x, y, sample_weight=w)
    ref = tree.DecisionTreeRegressor(**opts).fit(x, y, sample_weight=w)
    query = rng.normal(size=(105, 9))
    query[:10, 1] = np.nan
    assert_allclose(model.predict(query), ref.predict(query), atol=1e-11)
    assert_allclose(model.feature_importances_, ref.feature_importances_, atol=1e-11)
    assert model.get_n_leaves() == ref.get_n_leaves()


@pytest.mark.parametrize("weights", [None, np.arange(1., 17.)])
def test_constant_regression_target_stays_in_one_leaf(weights):
    # Constant targets have zero variance even when roundoff suggests a split
    # in the reference implementation (scikit-learn/scikit-learn#35434).
    x = np.arange(16.)[:, None]
    y = np.full(16, 10.1)
    model = rust.DecisionTreeRegressor(random_state=101).fit(x, y, sample_weight=weights)
    assert model.get_n_leaves() == 1
    assert model.get_depth() == 0
    assert_array_equal(model.feature_importances_, [0.])
    assert_array_equal(model.predict(x), y)


def test_regression_splits_two_constant_groups():
    x = np.arange(16.)[:, None]
    y = np.repeat([10.1, 11.1], 8)
    model = rust.DecisionTreeRegressor(random_state=101).fit(x, y)
    assert model.get_n_leaves() == 2
    assert model.get_depth() == 1
    assert_array_equal(model.feature_importances_, [1.])
    assert_array_equal(model.predict(x), y)


@pytest.mark.parametrize("class_weight", ["balanced", {9: 3, 7: 0.5}])
def test_prior_in_a_constant_leaf_and_failed_refit(class_weight):
    x = np.ones((6, 3))
    y = [7, 7, 7, 7, 9, 9]
    model = rust.DecisionTreeClassifier(class_weight=class_weight).fit(x, y)
    control = tree.DecisionTreeClassifier(class_weight=class_weight).fit(x, y)
    assert_allclose(model.predict_proba(x), control.predict_proba(x))
    assert_array_equal(model.feature_importances_, np.zeros(3))
    assert model.get_depth() == 0
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=[1, 1, -1, 1, 0, 0])
    assert_allclose(model.predict_proba(x), control.predict_proba(x))


@pytest.mark.parametrize("estimator", [rust.ExtraTreeRegressor, rust.ExtraTreeClassifier])
def test_seeded_random_splits_preserve_leaf_means(estimator):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(200, 12))
    y = (x[:, 1] > x[:, 4]).astype(int)
    model = estimator(random_state=102, max_depth=4, min_samples_leaf=3).fit(x, y)
    leaf = model.apply(x)
    assert_array_equal(leaf, clone(model).fit(x, y).apply(x))
    assert model.get_depth() == 4
    pred = model.predict_proba(x)[:, 1] if estimator is rust.ExtraTreeClassifier else model.predict(x)
    for i in np.unique(leaf):
        assert_allclose(pred[leaf == i], y[leaf == i].mean())
    assert not np.array_equal(leaf, clone(model).set_params(random_state=45).fit(x, y).apply(x))


@pytest.mark.parametrize("estimator", [
    rust.DecisionTreeClassifier,
    rust.RandomForestClassifier,
    rust.GradientBoostingClassifier,
])
def test_tree_estimators_accept_none_random_state(estimator):
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = np.array([0, 0, 1, 1])
    model = estimator(random_state=None).fit(x, y)
    assert model.predict(x).shape == (4,)
    with pytest.raises(ValueError):
        estimator(random_state=-1).fit(x, y)
