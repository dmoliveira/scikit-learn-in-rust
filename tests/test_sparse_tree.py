"""The sparse splitter uses observed zeros, including entire empty rows."""
from copy import deepcopy
import pickle

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse
from sklearn import tree
from sklearn.base import clone, get_tags
from sklearn.exceptions import NotFittedError

import sklearn_rust as rust


NAMES = [family + kind for family in ("DecisionTree", "ExtraTree", "RandomForest", "ExtraTrees")
         for kind in ("Classifier", "Regressor")]


def estimator(name, **kwargs):
    if name.startswith(("RandomForest", "ExtraTrees")):
        kwargs.setdefault("n_estimators", 13)
    return getattr(rust, name)(random_state=162, **kwargs)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("layout", [sparse.csr_array, sparse.csc_matrix, sparse.coo_array])
def test_sparse_fit_query_and_refit_keep_dense_results(name, layout):
    rng = np.random.default_rng(166)
    x = rng.integers(-3, 4, (169, 17)).astype(float)
    x[rng.uniform(size=x.shape) < .82] = 0.
    x[::17] = 0.
    x[:, [2, 11]] = 0.
    q = np.tile(x, (4, 1))[::-1]
    w = rng.integers(0, 8, len(x)) / 4.
    classification = name.endswith("Classifier")
    y = (2**53 + rng.integers(0, 3, len(x)) if classification
         else x[:, 4] ** 2 - x[:, 6] + 1e9)
    opts = dict(max_depth=5, min_samples_split=.07, min_samples_leaf=.025, max_features=.55)
    if classification:
        opts.update(criterion="entropy", class_weight="balanced")
    dense = estimator(name, **opts).fit(x, y, sample_weight=w)
    model = clone(dense)
    assert get_tags(model).input_tags.sparse
    with pytest.raises(NotFittedError):
        model.predict(layout(q))
    rows = layout(x)
    model.fit(rows, y, sample_weight=w)
    rows.data[:] = 0.
    assert model.n_features_in_ == x.shape[1]
    assert_array_equal(model.feature_importances_, dense.feature_importances_)
    assert_array_equal(model.apply(q), dense.apply(layout(q)))
    assert_array_equal(model.apply(layout(q)), dense.apply(q))
    assert_array_equal(model.predict(layout(q)), dense.predict(q), strict=True)
    assert model.score(layout(x), y, w) == dense.score(x, y, w)
    if classification:
        assert_array_equal(model.classes_, dense.classes_, strict=True)
        assert_array_equal(model.predict_proba(layout(q)), dense.predict_proba(q))
        assert_array_equal(model.predict_log_proba(q), dense.predict_log_proba(layout(q)))
    for restored in [deepcopy(model), pickle.loads(pickle.dumps(model))]:
        assert_array_equal(restored.predict(layout(q)), dense.predict(q))
    for bad in [np.nan, np.inf, np.finfo(np.float64).max, 1j]:
        broken = layout(([bad], ([3], [1])), shape=x.shape)
        with pytest.raises(ValueError):
            model.fit(broken, y)
        with pytest.raises(ValueError):
            model.predict(broken)
    with pytest.raises(ValueError):
        model.apply(layout(q[:, 1:]))
    assert_array_equal(model.predict(q), dense.predict(q))


@pytest.mark.parametrize("name", NAMES)
def test_duplicate_byte_readings_are_widened_before_summing(name):
    rows = sparse.coo_matrix((np.array([150, 150, 200, 200], dtype=np.uint8),
                              ([2, 2, 3, 3], [1, 1, 1, 1])), shape=(4, 2))
    expected = np.array([[0., 0.], [0., 0.], [0., 300.], [0., 400.]])
    y = [0, 0, 1, 1]
    cfg = estimator(name)
    if hasattr(cfg, "bootstrap"):
        cfg.set_params(bootstrap=False)
    model = cfg.fit(rows, y)
    ref = clone(cfg).fit(expected, y)
    assert_array_equal(model.apply(expected), ref.apply(rows))
    assert_array_equal(model.predict(rows), ref.predict(expected))
    assert_array_equal(model.predict(expected), ref.predict(expected))
    assert_array_equal(rows.data, [150, 150, 200, 200])


@pytest.mark.parametrize("name", NAMES[4:])
def test_weighted_bootstrap_and_out_of_bag_predictions(name):
    rng = np.random.default_rng(42)
    x = rng.integers(-1, 2, (82, 7)).astype(float)
    x[::5] = 0.
    w = np.arange(len(x)) % 4
    classifying = name.endswith("Classifier")
    y = np.where(x[:, 0] > x[:, 3], "late", "early") if classifying else x[:, 4] - x[:, 5]
    model = estimator(name, bootstrap=True, max_samples=.25, n_estimators=27, oob_score=True)
    if classifying:
        model.set_params(class_weight="balanced_subsample")
    ref = clone(model).fit(x, y, w)
    model.fit(sparse.csc_array(x), y, w)
    attr = "oob_decision_function_" if classifying else "oob_prediction_"
    assert model._n_samples_bootstrap == ref._n_samples_bootstrap
    assert_array_equal(model.oob_counts_, ref.oob_counts_)
    assert_array_equal(getattr(model, attr), getattr(ref, attr))
    assert model.oob_score_ == ref.oob_score_


@pytest.mark.parametrize("name", NAMES[:2])
def test_weighted_leaf_values_match_reference_and_search(name):
    x = sparse.csr_matrix([[-3.], [-3.], [0.], [0.], [2.], [2.]])
    y = np.array([4, 4, 7, 7, 8, 8])
    w = np.array([.25, .75, 1., 1., .5, 1.])
    ref = getattr(tree, name)(random_state=162).fit(x, y, w)
    model = estimator(name).fit(x, y, w)
    assert_array_equal(model.apply(x), ref.apply(x))
    assert_allclose(model.predict(x), ref.predict(x))
    assert_allclose(model.feature_importances_, ref.feature_importances_)
    search = rust.GridSearchCV(estimator(name), {"max_depth": [1, 2]},
                               cv=[([0, 2, 4], [1, 3, 5])]).fit(x, y, sample_weight=w)
    assert search.best_params_ == {"max_depth": 2}
    assert_array_equal(search.predict(x), y)


def test_no_dense_matrix_for_a_single_nonzero_column(monkeypatch):
    n, p = 4096, 32768
    x = sparse.csr_matrix(([3.], ([n - 1], [p - 1])), shape=(n, p))
    y = np.zeros(n, dtype=int)
    y[-1] = 1

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected dense conversion")
    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbidden)
    model = rust.ExtraTreesClassifier(n_estimators=3, max_features=1, random_state=0).fit(x, y)
    assert_array_equal(model.predict(x), y)
    assert model.feature_importances_[-1] == 1.
