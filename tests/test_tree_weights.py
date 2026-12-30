"""Tree weights can influence a loss, a draw distribution or the number of draws."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from sklearn import ensemble, tree
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("family", [
    "DecisionTree", "ExtraTree", "RandomForest", "ExtraTrees", "GradientBoosting",
])
@pytest.mark.parametrize("task", ["Classifier", "Regressor"])
def test_leaf_weight_threshold_and_rejected_refits(family, task):
    # A single possible cut makes the result independent of the RNG.
    x = np.array([[0.], [0.], [0.], [1.]])
    y = np.array([0, 0, 0, 1])
    w = np.array([1., 3., 2., 2.])
    reference = tree if family in ("DecisionTree", "ExtraTree") else ensemble
    opts = dict(random_state=4)
    if reference is ensemble:
        opts.update(n_estimators=1)
        if family != "GradientBoosting":
            opts.update(bootstrap=False)
    name = family + task
    for fraction, leaves in [(.25, 2), (np.nextafter(.25, 1.), 1)]:
        ref = getattr(reference, name)(min_weight_fraction_leaf=fraction, **opts).fit(x, y, sample_weight=w)
        model = getattr(rust, name)(min_weight_fraction_leaf=fraction, **opts)
        assert clone(model).get_params()["min_weight_fraction_leaf"] == fraction
        model.fit(sparse.csr_array(x), y, sample_weight=w)
        assert np.unique(model.apply(x)).size == leaves
        assert_array_equal(model.apply(x), ref.apply(x))
        assert_array_equal(model.predict(x), ref.predict(x))
    before = model.predict(x)
    for invalid in (-.1, .51, np.nan, np.inf, "0.2", None):
        with pytest.raises(ValueError, match="min_weight_fraction_leaf"):
            model.set_params(min_weight_fraction_leaf=invalid).fit(x, y)
        assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("family", [
    "DecisionTree", "ExtraTree", "RandomForest", "ExtraTrees", "GradientBoosting",
])
@pytest.mark.parametrize("task", ["Classifier", "Regressor"])
def test_saved_leaf_weight_and_legacy_defaults(family, task, restore):
    opts = dict(n_estimators=1, bootstrap=False) if family in ("RandomForest", "ExtraTrees") else {}
    if family == "GradientBoosting":
        opts = dict(n_estimators=1)
    x = np.array([[0.], [0.], [0.], [1.]])
    y = np.array([0, 0, 0, 1])
    model = getattr(rust, family + task)(min_weight_fraction_leaf=.5, **opts)
    saved = restore(model.fit(x, y))
    assert clone(saved).min_weight_fraction_leaf == .5
    assert np.unique(saved.apply(x)).size == 1
    # Older pickles have fitted trees but no instance attribute for the fraction.
    del saved.min_weight_fraction_leaf
    legacy = restore(saved)
    assert clone(legacy).min_weight_fraction_leaf == 0.
    assert_array_equal(legacy.apply(x), saved.apply(x))
    assert np.unique(legacy.fit(x, y).apply(x)).size == 2


def test_leaf_weight_uses_class_adjusted_masses_for_multiple_targets():
    x = np.array([[0.], [0.], [0.], [1.]])
    y = np.array([[1, 2], [1, 2], [1, 2], [3, 4]])
    for module in (tree, rust):
        model = module.DecisionTreeClassifier(min_weight_fraction_leaf=.5)
        assert_array_equal(model.fit(x, y).apply(x), [0, 0, 0, 0])
        model.set_params(class_weight=[{3: 1.5}, {4: 2.}])
        assert_array_equal(model.fit(x, y).apply(x), [1, 1, 1, 2])
        assert_array_equal(model.predict(x), y)


@pytest.mark.parametrize("name", [
    "DecisionTreeRegressor", "ExtraTreeRegressor",
    "RandomForestRegressor", "ExtraTreesRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
])
@pytest.mark.parametrize("weight", [1, np.float32(2.)])
def test_scalar_matches_vector_and_rejected_refits_preserve_predictions(name, weight):
    x = np.arange(48.)[:, None]
    y = np.sin(x[:, 0] / 3)
    if name.endswith("Classifier"):
        y = np.where(y < .3, "low", "high")
    opts = dict(random_state=12, max_depth=3)
    reference = tree if name in ("DecisionTreeRegressor", "ExtraTreeRegressor") else ensemble
    if reference is ensemble:
        opts.update(n_estimators=11)
    if name in ("RandomForestRegressor", "ExtraTreesRegressor"):
        opts.update(bootstrap=True, max_samples=.375)
    q = x[::2] + .2
    # The random number generators differ. Compare each implementation to
    # its own full vector, including the effect on fractional draw counts.
    for module in (reference, rust):
        model = getattr(module, name)(**opts)
        model.fit(x, y, sample_weight=np.full(len(y), weight))
        expected = model.predict(q)
        leaves = model.apply(q)
        model.fit(x, y, sample_weight=weight)
        assert_array_equal(model.predict(q), expected)
        assert_array_equal(model.apply(q), leaves)
    for bad in (0., np.inf, np.nan, [1.] * 47, np.ones((48, 1))):
        with pytest.raises(ValueError):
            model.fit(x, y, sample_weight=bad)
        assert_array_equal(model.predict(q), expected)
        assert_array_equal(model.apply(q), leaves)


@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesClassifier"])
@pytest.mark.parametrize("mode", [None, "balanced", "balanced_subsample", {"red": 2., "blue": 1.}])
def test_bootstrap_sign_reversal_preserves_votes_and_out_of_bag_membership(name, mode):
    x = np.arange(60.)[:, None]
    w = np.arange(len(x)) % 5
    y = np.where(x[:, 0] % 3 == 0, "red", "blue")
    q = x[::3] + .4
    opts = dict(n_estimators=32, max_samples=17, bootstrap=True, oob_score=True,
                random_state=42, class_weight=mode)
    for module in (ensemble, rust):
        pos = getattr(module, name)(**opts).fit(x, y, sample_weight=w)
        neg = getattr(module, name)(**opts).fit(x, y, sample_weight=-w)
        assert_array_equal(neg.apply(q), pos.apply(q))
        assert_array_equal(neg.predict_proba(q), pos.predict_proba(q))
        assert_array_equal(neg.oob_decision_function_, pos.oob_decision_function_)
        if module is ensemble:
            assert_array_equal(neg.estimators_samples_, pos.estimators_samples_)
        else:
            assert_array_equal(neg.oob_counts_, pos.oob_counts_)
        # One class now has both positive and negative entries.
        bad = w.copy()
        bad[1] = -1
        with pytest.raises(ValueError):
            neg.fit(x, y, sample_weight=bad)
        # The reference clears estimators_ on this failed fit. Our prior
        # fitted state must still be usable, including the out-of-bag votes.
        if module is rust:
            assert_array_equal(neg.predict_proba(q), pos.predict_proba(q))
            assert_array_equal(neg.oob_decision_function_, pos.oob_decision_function_)


@pytest.mark.parametrize("name", ["RandomForestRegressor", "ExtraTreesRegressor"])
def test_fractional_bootstrap_uses_the_signed_total_before_normalizing(name):
    x = np.arange(20.)[:, None]
    y = x[:, 0] ** 2
    opts = dict(n_estimators=13, bootstrap=True, random_state=42)
    for module in (ensemble, rust):
        model = getattr(module, name)(**opts)
        # Same draw probabilities. The fractional count is floored at one
        # when the total is negative, not computed from its magnitude.
        for sign, count in [(1, 20), (-1, 1)]:
            w = sign * (np.arange(len(x)) % 5)
            full = model.set_params(max_samples=count).fit(x, y, sample_weight=w)
            predicted = full.predict(x)
            leaves = full.apply(x)
            model.set_params(max_samples=.5)
            if sign < 0:
                with pytest.warns(UserWarning, match="low number"):
                    model.fit(x, y, sample_weight=w)
            else:
                model.fit(x, y, sample_weight=w)
            assert model._n_samples_bootstrap == count
            assert_array_equal(model.apply(x), leaves)
            assert_array_equal(model.predict(x), predicted)
            assert (np.ptp(predicted) == 0) == (count == 1)


def test_low_draw_warning_cannot_publish_an_incomplete_refit():
    x = np.arange(32.)[:, None]
    labels = np.where(x[:, 0] > 12, "warm", "cold")
    model = rust.RandomForestClassifier(n_estimators=24, max_samples=.5, random_state=13,
                                        class_weight="balanced", oob_score=True)
    model.fit(x, labels)
    p, counts = model.predict_proba(x), model.oob_counts_.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="low number"):
            model.fit(x, np.arange(32) % 3, sample_weight=-2.)
    assert_array_equal(model.classes_, ["cold", "warm"])
    assert_array_equal(model.predict_proba(x), p)
    assert_array_equal(model.oob_counts_, counts)
    assert model._n_samples_bootstrap == 16


@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesClassifier"])
@pytest.mark.parametrize("mode, count", [("balanced", 11), ("balanced_subsample", 12)])
def test_fractional_count_uses_the_weights_actually_sampled(name, mode, count):
    # The global class factors are 6 and 6/11. The adjusted sum rounds
    # down to 11.999999999999996. Per-draw balancing happens later.
    x = np.arange(12.)[:, None]
    y = np.r_[0, np.ones(11)]
    opts = dict(n_estimators=32, bootstrap=True, class_weight=mode, random_state=19)
    for module in (ensemble, rust):
        model = getattr(module, name)(**opts, max_samples=1.).fit(x, y)
        explicit = getattr(module, name)(**opts, max_samples=count).fit(x, y)
        assert model._n_samples_bootstrap == explicit._n_samples_bootstrap == count
        if module is ensemble:
            assert_array_equal(model.estimators_samples_, explicit.estimators_samples_)
            assert all(len(s) == count for s in model.estimators_samples_)
        assert_array_equal(model.apply(x), explicit.apply(x))
        assert_array_equal(model.predict_proba(x), explicit.predict_proba(x))


@pytest.mark.parametrize("n", [127, 129, 8193, 17001])
def test_fractional_counts_across_numpy_reduction_boundaries(n):
    x = np.arange(float(n))[:, None]
    codes = np.arange(n) % 11
    w = np.linspace(1., 2., 2 * n)[::-2]
    opts = dict(n_estimators=1, bootstrap=True, class_weight="balanced",
                random_state=11, max_samples=2 / 3, max_depth=1)
    ref = ensemble.RandomForestClassifier(**opts).fit(x, codes, sample_weight=w)
    model = rust.RandomForestClassifier(**opts).fit(x, codes, sample_weight=w)
    assert model._n_samples_bootstrap == len(ref.estimators_samples_[0])


@pytest.mark.parametrize("name", [
    "DecisionTreeClassifier", "ExtraTreeClassifier", "DecisionTreeRegressor", "ExtraTreeRegressor",
    "RandomForestClassifier", "ExtraTreesClassifier", "RandomForestRegressor", "ExtraTreesRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
])
def test_direct_leaf_and_newton_weights_require_nonnegative_mass(name):
    x = np.array([[0.], [0.], [1.]])
    y = [0, 0, 1] if name.endswith("Classifier") else [0., 0., 8.]
    opts = dict(random_state=42)
    if name.startswith(("RandomForest", "ExtraTrees")):
        opts.update(bootstrap=False, n_estimators=3)
    elif name.startswith("Hist"):
        opts.update(max_iter=1, min_samples_leaf=1)
    elif name.startswith("Gradient"):
        opts.update(n_estimators=1)
    model = getattr(rust, name)(**opts).fit(x, y, sample_weight=[2., 1., 1.])
    before = model.predict(x)
    for weights in (-1., [-2., -1., -1.], [2., 1., -1.]):
        with pytest.raises(ValueError, match="nonnegative"):
            model.fit(x, y, sample_weight=weights)
        assert_array_equal(model.predict(x), before)
