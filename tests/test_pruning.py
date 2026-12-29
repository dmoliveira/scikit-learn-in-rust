"""Compare the exact transition from a split to a weighted parent leaf."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import ensemble, tree
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("family", [
    "DecisionTree", "ExtraTree", "RandomForest", "ExtraTrees", "GradientBoosting",
])
@pytest.mark.parametrize("task", ["Classifier", "Regressor"])
def test_each_estimator_prunes_on_the_boundary_and_recovers_legacy_defaults(family, task, restore):
    name = family + task
    ref = tree if family in ("DecisionTree", "ExtraTree") else ensemble
    x = np.array([[0.], [0.], [1.], [1.]])
    y = np.array([0, 0, 1, 1])
    weights = np.array([1., 3., 2., 2.])
    opts = dict(random_state=7)
    if ref is ensemble:
        opts.update(n_estimators=1)
        if family != "GradientBoosting":
            opts.update(bootstrap=False)
    # Gini is 1/2. The variance of [0, 1] or the first pair of negative
    # gradients [-1/2, 1/2] is 1/4. Each branch has half the total weight.
    cost = .5 if task == "Classifier" and family != "GradientBoosting" else .25
    for alpha, leaves in [(np.nextafter(cost, 0.), 2), (cost, 1)]:
        cfg = getattr(rust, name)(ccp_alpha=alpha, **opts)
        expected = getattr(ref, name)(ccp_alpha=alpha, **opts).fit(x, y, sample_weight=weights)
        model = clone(cfg).fit(sparse.csr_array(x), y, sample_weight=weights)
        for fit in (model, restore(model)):
            assert clone(fit).ccp_alpha == alpha
            assert np.unique(fit.apply(x)).size == leaves
            assert_array_equal(fit.apply(x), expected.apply(x))
            assert_allclose(fit.predict(x), expected.predict(x), atol=1e-15)
            assert_array_equal(fit.feature_importances_, expected.feature_importances_)
    before = model.predict(x)
    for invalid in (-1., np.inf, np.nan, None, "0.1"):
        with pytest.raises(ValueError, match="ccp_alpha"):
            model.set_params(ccp_alpha=invalid).fit(x, y)
        assert_array_equal(model.predict(x), before)
    del model.ccp_alpha
    legacy = restore(model)
    assert clone(legacy).ccp_alpha == 0.
    assert_array_equal(legacy.predict(x), before)
    assert np.unique(legacy.fit(x, y).apply(x)).size == 2


@pytest.mark.parametrize("multiple", [False, True])
def test_prune_subtrees_before_recomputing_importance(multiple, restore):
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = np.array([0., 2., 10., 10.])
    if multiple:
        y = np.column_stack((y, -y))
    for alpha, leaves in [(.25, 3), (.5, 2), (20.25, 1)]:
        expected = tree.DecisionTreeRegressor(ccp_alpha=alpha).fit(x, y)
        model = restore(rust.DecisionTreeRegressor(ccp_alpha=alpha).fit(x, y))
        assert model.get_n_leaves() == leaves
        assert model.get_depth() == expected.get_depth()
        assert_array_equal(model.predict(sparse.csr_matrix(x)), expected.predict(x))
        assert_array_equal(model.apply(x), expected.apply(x))
        assert_allclose(model.feature_importances_, expected.feature_importances_)
