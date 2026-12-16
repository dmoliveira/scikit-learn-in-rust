"""A fitted forest keeps its original partitions, including rows with no votes."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust


@pytest.mark.parametrize("family", ["DecisionTree", "ExtraTree", "RandomForest", "ExtraTrees"])
@pytest.mark.parametrize("task", ["Classifier", "Regressor"])
def test_restored_trees_keep_leaf_ids_and_column_order(restore, family, task):
    rng = np.random.default_rng(327)
    x = rng.normal(size=(257, 5))
    x[::4, 0] = np.nan
    x[:, 4] = 11.
    y = np.where(np.isnan(x[:, 0]), -4., x[:, 1] + x[:, 2]**2)
    if task == "Classifier":
        y = np.select([y < -2., y < .5], ["west", "east"], default="north")
    forest = family in ("RandomForest", "ExtraTrees")
    options = dict(n_estimators=24, bootstrap=True, oob_score=True) if forest else {}
    model = getattr(rust, family + task)(random_state=41, max_depth=6, **options)
    model.fit(x, y)
    query = rng.normal(size=(61, 5))
    query[0] = np.nan
    query[1] = 1e10
    leaves = model.apply(query)
    # Constructor settings can change before a save. They only apply on refit.
    model.set_params(random_state=7, max_depth=1)
    saved = restore(model)
    assert saved._model is not model._model
    assert_array_equal(saved.apply(query), leaves)
    assert_array_equal(saved.predict(query), model.predict(query))
    assert_array_equal(saved.feature_importances_, model.feature_importances_)
    assert saved.feature_importances_[-1] == 0.
    if task == "Classifier":
        assert_array_equal(saved.classes_, ["east", "north", "west"])
        assert_array_equal(saved.predict_proba(query), model.predict_proba(query))
    if forest:
        assert_array_equal(saved._model.importance(), model.feature_importances_)
        for actual, expected in zip(saved._model.oob(), model._model.oob(), strict=True):
            assert_array_equal(actual, expected)
    else:
        assert saved.get_depth() == model.get_depth() > 1
        assert saved.get_n_leaves() == model.get_n_leaves()
    with pytest.raises(ValueError):
        saved.apply(query[:, :-1])


@pytest.mark.parametrize("tree", [rust.DecisionTreeClassifier, rust.ExtraTreeClassifier])
def test_finite_and_missing_are_distinct_even_with_one_observed_value(restore, tree):
    model = tree(random_state=1).fit([[2.], [np.nan], [2.], [np.nan]], [42, 7, 42, 7])
    saved = restore(model)
    query = [[-1e30], [2.], [1e30], [np.nan]]
    assert_array_equal(saved.apply(query), [1, 1, 1, 2])
    assert_array_equal(saved.predict(query), [42, 42, 42, 7])


def test_a_missing_vote_is_distinct_from_a_prediction_of_zero(restore):
    # Every tree draws only row 1. Its label is zero, so the predictions
    # alone cannot tell which row never received a prediction.
    x = [[0.], [1.], [2.]]
    model = rust.RandomForestRegressor(8, oob_score=True, random_state=0)
    with pytest.warns(RuntimeWarning, match="no out-of-bag"):
        model.fit(x, [4., 0., 9.], sample_weight=[0., 1., 0.])
    saved = restore(model)
    score, counts, predictions = saved._model.oob()
    assert score == saved.oob_score_ == model.oob_score_
    assert_array_equal(counts, [8, 0, 8])
    assert_array_equal(counts, saved.oob_counts_)
    assert_array_equal(predictions[:, 0], [0., 0., 0.])
    assert_array_equal(predictions[:, 0], saved.oob_prediction_)
