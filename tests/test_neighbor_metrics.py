"""Distances for voting, regression and local density must agree with the fitted search."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neighbors
from sklearn.base import clone

import sklearn_rust as sr


SUPERVISED = ("KNeighborsClassifier", "KNeighborsRegressor",
              "RadiusNeighborsClassifier", "RadiusNeighborsRegressor")
ALL = (*SUPERVISED, "LocalOutlierFactor")


@pytest.mark.parametrize("name", SUPERVISED)
@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize("metric,algorithm", [
    ("manhattan", "kd_tree"), ("sqeuclidean", "brute"), ("minkowski", "auto"),
])
def test_distances_weights_and_graphs_survive_reloading(name, multiple, metric, algorithm):
    rng = np.random.default_rng(167)
    x = rng.normal(size=(101, 3))
    q = rng.normal(size=(13, 3))
    y = (rng.integers(0, [2, 4], size=(len(x), 2)) if name.endswith("Classifier")
         else rng.normal(size=(len(x), 2)))
    if not multiple:
        y = y[:, 0]
    k = name.startswith("K")
    options = {"n_neighbors": 5} if k else {"radius": 4.}
    options.update(metric=metric, p=1, weights="distance")
    ref = getattr(neighbors, name)(algorithm="brute", **options).fit(x, y)
    train = sparse.csr_matrix(x) if metric == "minkowski" else x
    query = sparse.csc_array(q) if metric == "manhattan" else q
    model = getattr(sr, name)(algorithm=algorithm, **options).fit(train, y)
    assert clone(model).get_params() == model.get_params()
    model.set_params(metric="euclidean", p=2)
    saved = pickle.loads(pickle.dumps(model))
    assert saved.effective_metric_ == ref.effective_metric_
    assert saved.effective_metric_params_ == ref.effective_metric_params_ == {}
    assert_allclose(saved.predict(query), ref.predict(q), atol=1e-13, rtol=1e-13)
    if name.endswith("Classifier"):
        actual = saved.predict_proba(query)
        expected = ref.predict_proba(q)
        if multiple:
            assert len(actual) == len(expected) == 2
            for a, b in zip(actual, expected):
                assert_allclose(a, b, atol=1e-13, rtol=1e-13)
        else:
            assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)
    method = "kneighbors_graph" if k else "radius_neighbors_graph"
    args = {} if k else {"sort_results": True}
    graph = getattr(saved, method)(query, mode="distance", **args)
    control = getattr(ref, method)(q, mode="distance", **args)
    assert_array_equal(graph.indptr, control.indptr)
    assert_array_equal(graph.indices, control.indices)
    assert_allclose(graph.data, control.data, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("metric", ["cityblock", "sqeuclidean"])
def test_training_density_and_novelty_use_the_same_distance(metric, restore):
    rng = np.random.default_rng(166)
    x, q = rng.normal(size=(101, 4)), rng.normal(size=(13, 4))
    opts = dict(metric=metric, n_neighbors=4, contamination=.1)
    ref = neighbors.LocalOutlierFactor(algorithm="brute", novelty=True, **opts).fit(x)
    model = sr.LocalOutlierFactor(novelty=True, **opts)
    train = sparse.csr_array(x) if metric == "cityblock" else x
    saved = restore(model.fit(train))
    assert saved.effective_metric_ == ref.effective_metric_
    assert_allclose(saved.negative_outlier_factor_, ref.negative_outlier_factor_)
    assert_allclose(saved.offset_, ref.offset_)
    assert_allclose(saved.score_samples(q), ref.score_samples(q))
    assert_allclose(saved.decision_function(q), ref.decision_function(q))
    assert_array_equal(saved.predict(q), ref.predict(q))
    labels = clone(model).set_params(novelty=False).fit_predict(train)
    assert_array_equal(labels, np.where(ref.negative_outlier_factor_ < ref.offset_, -1, 1))


@pytest.mark.parametrize("name", ALL)
def test_legacy_euclidean_pickle_accepts_a_new_power_on_refit(name):
    x, y = [[3., 0.], [2., 2.]], [7, 4]
    q = [[0., 0.]]
    cls = getattr(sr, name)
    k = not name.startswith("Radius")
    model = cls(1 if k else 3.).fit(x, y)
    defaults = model.get_params()
    for attr in ("algorithm", "metric", "p", "metric_params", "effective_metric_params_"):
        delattr(model, attr)
    assert b"metric" not in model._model.__reduce__()[1][2]
    saved = pickle.loads(pickle.dumps(model))
    assert clone(saved).get_params() == defaults
    assert saved.effective_metric_ == "euclidean" and saved.effective_metric_params_ == {}
    method = saved.kneighbors if k else saved.radius_neighbors
    assert method(q, return_distance=False)[0].tolist() == ([1] if k else [0, 1])
    params = {"p": 1, "w": None}
    with pytest.warns(SyntaxWarning, match="metric_params"):
        saved.set_params(metric_params=params).fit(x, y)
    assert saved.metric_params is params and params == {"p": 1, "w": None}
    assert saved.effective_metric_ == "manhattan"
    assert method(q, return_distance=False)[0].tolist() == [0]
    if name != "LocalOutlierFactor":
        assert_array_equal(saved.predict(q), [7])


@pytest.mark.parametrize("name", ALL)
def test_rejected_settings_preserve_fitted_queries_and_predictions(name):
    x = np.arange(1., 10.)[:, None]
    y = np.arange(len(x))
    q = np.array([[.5]])
    opts = {"novelty": True} if name == "LocalOutlierFactor" else {}
    model = getattr(sr, name)(2, metric="sqeuclidean", **opts).fit(x, y)
    before = model.predict(q)
    for algorithm, train in (("kd_tree", x), ("ball_tree", x), ("auto", sparse.csr_matrix(x))):
        with pytest.raises(ValueError):
            model.set_params(algorithm=algorithm).fit(train, y)
    with pytest.raises(ValueError, match="Minkowski"):
        model.set_params(metric="minkowski", p=3).fit(x, y)
    assert model.effective_metric_ == "sqeuclidean"
    queries = [model.predict, model.radius_neighbors if name.startswith("Radius") else model.kneighbors]
    if name.endswith("Classifier"):
        queries.append(model.predict_proba)
    if name == "LocalOutlierFactor":
        queries.append(model.score_samples)
    for query in queries:
        with pytest.raises(ValueError, match="dense"):
            query(sparse.csr_matrix(q))
        with pytest.raises(ValueError, match="overflow"):
            query([[1e200]])
    assert_array_equal(model.predict(q), before)
    with pytest.warns(UserWarning, match="using brute force"):
        model.set_params(algorithm="kd_tree", p=1).fit(sparse.csc_array(x), y)
    assert model.effective_metric_ == "manhattan"


def test_squared_queries_are_dense_only_for_all_classifier_outputs():
    x = [[1.], [2.]]
    q = sparse.csr_matrix([[0.]])
    model = sr.KNeighborsClassifier(2, metric="sqeuclidean").fit(x, [[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="dense"):
        model.predict_proba(q)
