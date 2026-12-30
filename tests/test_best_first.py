"""A leaf limit changes growth order, while fitted node IDs remain local."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import ensemble, tree
from sklearn.base import clone

import sklearn_rust as rust


def _membership(ids):
    ids = np.asarray(ids).ravel()
    return ids[:, None] == ids


@pytest.mark.parametrize("multiple", [False, True])
def test_weighted_best_first_growth_and_pruning(multiple, restore):
    x = np.arange(8.)[:, None]
    y = np.repeat([0., 2., 10., 17.], 2)
    if multiple:
        y = np.column_stack((y, -y))
    for w in (None, np.repeat([1., 1. / 16.], 4)):
        for limit, alpha in [(2, 0.), (3, 0.), (4, 0.), (4, .5), (4, 100.)]:
            cfg = dict(max_leaf_nodes=np.int64(limit), ccp_alpha=alpha, random_state=43)
            expected = tree.DecisionTreeRegressor(**cfg).fit(x, y, sample_weight=w)
            fit = rust.DecisionTreeRegressor(**cfg).fit(sparse.csc_matrix(x), y, sample_weight=w)
            for saved in (fit, restore(fit)):
                assert saved.get_n_leaves() == expected.get_n_leaves() <= limit
                assert saved.get_depth() == expected.get_depth()
                assert_array_equal(saved.apply(x), fit.apply(x))
                # The reference allocates children in pairs. Rust stores
                # complete subtrees contiguously, including after reload.
                assert_array_equal(_membership(saved.apply(x)), _membership(expected.apply(x)))
                assert_allclose(saved.predict(sparse.csr_array(x)), expected.predict(x))
                assert_allclose(saved.feature_importances_, expected.feature_importances_)


@pytest.mark.parametrize("family", [
    "DecisionTree", "ExtraTree", "RandomForest", "ExtraTrees", "GradientBoosting",
])
@pytest.mark.parametrize("task", ["Classifier", "Regressor"])
def test_leaf_limits_reach_each_tree_and_invalid_refits_keep_predictions(family, task, restore):
    name = family + task
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = np.array([0, 1, 1, 0])
    ref = tree if family in ("DecisionTree", "ExtraTree") else ensemble
    opts = dict(random_state=13, max_features=None)
    if ref is ensemble:
        opts["n_estimators"] = 1
        if family != "GradientBoosting":
            opts["bootstrap"] = False
    model = getattr(rust, name)(max_leaf_nodes=3, **opts)
    expected = getattr(ref, name)(max_leaf_nodes=3, **opts).fit(x, y)
    model = clone(model).fit(sparse.csr_matrix(x), y)
    assert np.unique(model.apply(x)).size == np.unique(expected.apply(x)).size == 3
    # Both features tie at the root; either can be chosen.
    assert_allclose(np.sort(model.predict(x)), np.sort(expected.predict(x)))
    saved = restore(model)
    assert clone(saved).max_leaf_nodes == 3
    assert_array_equal(saved.apply(x), model.apply(x))
    for bad in (True, -1, 0, 1, 2.5, "3"):
        with pytest.raises(ValueError, match="max_leaf_nodes"):
            saved.set_params(max_leaf_nodes=bad).fit(x, y)
        assert_array_equal(saved.predict(x), model.predict(x))
    del saved.max_leaf_nodes
    legacy = restore(saved)
    assert clone(legacy).max_leaf_nodes is None
    assert_array_equal(legacy.apply(x), model.apply(x))
    assert np.unique(legacy.fit(x, y).apply(x)).size == 4
