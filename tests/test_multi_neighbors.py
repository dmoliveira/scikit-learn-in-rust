"""One neighbor search serves all outputs, including unequal class vocabularies."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse
from sklearn import neighbors
from sklearn.base import get_tags
from sklearn.exceptions import DataConversionWarning

import sklearn_rust as sr


@pytest.mark.parametrize("name", [
    "KNeighborsClassifier", "KNeighborsRegressor",
    "RadiusNeighborsClassifier", "RadiusNeighborsRegressor",
])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_shared_search_matches_brute_force_and_preserves_graphs(name, weights, restore):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(102, 8))
    q = rng.normal(size=(17, 8))
    for a in (x, q):
        a[:, 3:] *= rng.random(a[:, 3:].shape) < .4
    classification = name.endswith("Classifier")
    k = name.startswith("K")
    settings = {"n_neighbors": 7} if k else {"radius": 5.0}
    y = (rng.integers(0, [2, 3, 1, 5], size=(len(x), 4)) if classification
         else rng.normal(size=(len(x), 4)))
    ref = getattr(neighbors, name)(weights=weights, algorithm="brute", **settings).fit(x, y)
    for train, query in [(np.asarray, sparse.csc_array), (sparse.csr_array, np.asarray),
                         (sparse.coo_matrix, sparse.csr_matrix)]:
        fit = getattr(sr, name)(weights=weights, **settings).fit(train(x), y)
        tags = get_tags(fit)
        assert tags.target_tags.multi_output and tags.target_tags.single_output
        for model in (fit, restore(fit)):
            if classification:
                assert tags.classifier_tags.multi_label and model.outputs_2d_
                assert_array_equal(model.predict(query(q)), ref.predict(q))
                actual, expected = model.predict_proba(query(q)), ref.predict_proba(q)
                assert isinstance(actual, list) and len(actual) == 4
                for j, (a, b) in enumerate(zip(actual, expected)):
                    assert_array_equal(model.classes_[j], ref.classes_[j])
                    assert_allclose(a, b, atol=1e-13, rtol=1e-13)
            else:
                assert_allclose(model.predict(query(q)), ref.predict(q), atol=1e-13, rtol=1e-13)
                assert_allclose(model.score(query(x), y), ref.score(x, y), atol=1e-13)
            method = "kneighbors_graph" if k else "radius_neighbors_graph"
            opts = {} if k else {"sort_results": True}
            actual_graph = getattr(model, method)(query(q), mode="distance", **opts)
            expected_graph = getattr(ref, method)(q, mode="distance", **opts)
            assert_array_equal(actual_graph.indptr, expected_graph.indptr)
            assert_array_equal(actual_graph.indices, expected_graph.indices)
            assert_allclose(actual_graph.data, expected_graph.data, atol=1e-13)


def test_empty_balls_resolve_each_fallback_in_its_own_vocabulary(restore):
    x = sparse.csr_matrix([[0.], [1.], [2.], [6.]])
    y = [[1, 7], [1, 2], [4, 7], [4, 9]]
    q = [[.3], [5.75], [100.]]
    m = sr.RadiusNeighborsClassifier(1.25).fit(x, y)
    with pytest.raises(ValueError, match="multiclass-multioutput"):
        m.score(x, y)
    with pytest.raises(ValueError, match="no neighbors"):
        m.predict_proba(q)
    m.set_params(outlier_label="most_frequent").fit(x, y)
    assert m.outlier_label_ == [1, 7]
    assert_array_equal(m.predict(q), [[1, 2], [4, 9], [1, 7]])
    m.set_params(outlier_label=[-1, 2]).fit(x, y)
    saved = restore(m)
    assert_array_equal(saved.predict(q)[2], [-1, 2])
    with pytest.warns(UserWarning, match="zero probabilities"):
        a, b = saved.predict_proba(q)
    assert_array_equal(a, [[1., 0.], [0., 1.], [0., 0.]])
    assert_array_equal(b, [[.5, .5, 0.], [0., 0., 1.], [1., 0., 0.]])
    for bad in [[42], [42, 43, 44], [[-1], [2]]]:
        with pytest.raises(ValueError, match="outlier_label"):
            m.set_params(outlier_label=bad).fit(x, y)
        assert_array_equal(m.predict(q), saved.predict(q))
    reg = sr.RadiusNeighborsRegressor(1.25).fit(x, y)
    with pytest.warns(UserWarning, match="NaN"):
        assert_allclose(reg.predict(q), [[1., 4.5], [4., 9.], [np.nan, np.nan]])


def test_exact_matches_keep_wide_ids_including_a_negative_fallback():
    x = [[0.], [0.], [5.]]
    y = np.array([[2**63+1, 1], [2**63, 2], [0, 1]], dtype=np.uint64)
    m = sr.RadiusNeighborsClassifier(1., weights="distance", outlier_label=-1).fit(x, y)
    result = m.predict([[0.], [20.]])
    assert result.tolist() == [[2**63, 1], [-1, -1]]
    m.fit(x, [[2**63, "red"], [2**63 + 1, "blue"], [2**63 + 1, "green"]])
    assert m.predict([[0.], [5.]]).tolist() == [[2**63, "blue"], [2**63 + 1, "green"]]


@pytest.mark.parametrize("name", ["KNeighborsClassifier", "RadiusNeighborsClassifier"])
def test_multilabel_score_and_one_column_refit(name):
    x = np.arange(5.)[:, None] * 2.
    y = np.array([[0, 1], [1, 0], [1, 1], [0, 0], [1, 0]])
    weights = [1., 4., 2., 2., 1.]
    m = getattr(sr, name)(1).fit(x, y)
    ref = getattr(neighbors, name)(1).fit(x, y)
    test = y.copy()
    test[1, 0] = 0
    assert m.score(x, test, sample_weight=weights) == ref.score(x, test, sample_weight=weights) == .6
    with pytest.raises(ValueError):
        m.score(x, y[:, 0])
    with pytest.warns(DataConversionWarning, match="column-vector"):
        m.fit(x, y[:, :1])
    assert not m.outputs_2d_
    assert_array_equal(m.classes_, [0, 1])
    assert_array_equal(m.predict(x), y[:, 0])
    assert m.predict_proba(x).shape == (5, 2)
    assert m.score(x, y[:, :1]) == 1.


@pytest.mark.parametrize("name", ["KNeighborsRegressor", "RadiusNeighborsRegressor"])
def test_multioutput_means_preserve_small_responses_after_reload(name, restore):
    high = 2.**60
    tiny = np.nextafter(0., 1.)
    largest = np.finfo(float).max
    for x, y, weights in [
        ([0., 0., 0.], [high, 3., -high], "uniform"),
        ([1., 2., 4.], [high, 3.5, -4. * high], "distance"),
        ([0., 0., 0., 2.], [high, 3., -high, largest], "distance"),
    ]:
        targets = np.column_stack([y, np.full(len(y), tiny), np.full(len(y), largest)])
        cfg = getattr(sr, name)(len(x) if name.startswith("K") else 4., weights=weights)
        model = restore(cfg.fit(sparse.csr_array(np.asarray(x)[:, None]), targets))
        assert_array_equal(model.predict([[0.]]), [[1., tiny, largest]])


@pytest.mark.parametrize("name", ["KNeighborsRegressor", "RadiusNeighborsRegressor"])
def test_one_regression_column_is_still_a_matrix(name):
    x = sparse.csr_matrix([[0.], [1.], [4.]])
    y = np.array([2., 4., 9.])
    m = getattr(sr, name)(1).fit(x, y[:, None])
    vector = getattr(sr, name)(1).fit(x, y)
    assert_array_equal(m.predict(x), vector.predict(x)[:, None])
    assert_array_equal(m.fit(x, y).predict(x), vector.predict(x))


@pytest.mark.parametrize("name", ["KNeighborsRegressor", "RadiusNeighborsClassifier"])
def test_invalid_second_column_does_not_overwrite_previous_model(name):
    x = np.array([[0.], [2.], [3.]])
    y = np.array([[1, 2], [3, 4], [1, 5]])
    m = getattr(sr, name)(1).fit(x, y)
    before = m.predict(x)
    for bad in [y[:-1], y[:, :0], y[None], np.column_stack((y[:, 0], [1., np.nan, 2.])),
                np.column_stack((y[:, 0], [1., 1j, 2.]))]:
        with pytest.raises(ValueError):
            m.fit(x, bad)
        assert_array_equal(m.predict(x), before)


@pytest.mark.parametrize("name", [
    "NearestNeighbors", "KNeighborsTransformer", "RadiusNeighborsTransformer", "LocalOutlierFactor",
])
def test_unsupervised_neighbor_estimators_ignore_matrix_targets(name):
    opts = {} if name.startswith("Radius") else {"n_neighbors": 2}
    x = np.arange(10.)[:, None]
    y = np.column_stack((x, x**2))
    fit = getattr(sr, name)(**opts).fit(x, y)
    control = getattr(sr, name)(**opts).fit(x)
    assert get_tags(fit).target_tags.multi_output == get_tags(getattr(neighbors, name)()).target_tags.multi_output
    if name == "LocalOutlierFactor":
        assert_array_equal(fit.negative_outlier_factor_, control.negative_outlier_factor_)
    elif name.endswith("Transformer"):
        assert_array_equal(fit.transform(x).toarray(), control.transform(x).toarray())
    else:
        assert_array_equal(fit.kneighbors(x)[1], control.kneighbors(x)[1])
