"""A sparse feature zero is a value. A stored graph zero is an edge."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neighbors
from sklearn.base import clone
from sklearn.utils import get_tags

import sklearn_rust as rust


TRANSFORMERS = [
    ("KNeighborsTransformer", {"n_neighbors": 4}),
    ("RadiusNeighborsTransformer", {"radius": 2.5}),
]


@pytest.mark.parametrize("name,settings", TRANSFORMERS)
@pytest.mark.parametrize("mode", ["connectivity", "distance"])
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("train,query", [
    (sparse.csr_array, np.asarray), (np.asarray, sparse.csc_matrix),
    (sparse.coo_matrix, sparse.csr_array),
])
def test_mixed_graphs_preserve_training_columns(name, settings, mode, p, train, query):
    rng = np.random.default_rng(578)
    x, q = rng.normal(size=(137, 9)), rng.normal(size=(23, 9))
    for z in (x, q):
        z[:, 2:] *= rng.integers(2, size=z[:, 2:].shape)
    x, q = train(x), query(q)
    options = dict(settings, mode=mode, p=p)
    est = getattr(rust, name)(**options)
    ref = getattr(neighbors, name)(algorithm="brute", **options)
    assert get_tags(est).input_tags.sparse
    assert clone(est).get_params() == est.get_params()
    graphs = [(est.fit_transform(x), ref.fit_transform(x)),
              (pickle.loads(pickle.dumps(est)).transform(q), ref.transform(q))]
    assert est.effective_metric_ == ref.effective_metric_
    assert est.effective_metric_params_ == ref.effective_metric_params_ == {}
    assert_array_equal(est.get_feature_names_out(), ref.get_feature_names_out())
    for training, (a, b) in zip((True, False), graphs, strict=True):
        assert a.format == "csr" and a.shape == b.shape
        # Dense equality would miss removed self edges or an extra zero.
        assert_array_equal(a.indptr, b.indptr)
        assert_array_equal(a.indices, b.indices)
        if training and mode == "distance":
            # Dense brute force can leave roundoff on the diagonal when
            # subtracting norms. Require the actual stored edge and exact
            # self distance, then compare every other edge separately.
            diagonal = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr)) == a.indices
            assert diagonal.sum() == x.shape[0]
            assert_array_equal(a.data[diagonal], 0.)
            assert_allclose(b.data[diagonal], 0., atol=1e-7)
            assert_allclose(a.data[~diagonal], b.data[~diagonal], rtol=1e-12, atol=1e-12)
        else:
            assert_allclose(a.data, b.data, rtol=1e-12, atol=1e-12)
        if "n_neighbors" in settings:
            assert_array_equal(np.diff(a.indptr), 4 + (mode == "distance"))


@pytest.mark.parametrize("name,settings", TRANSFORMERS)
def test_width_is_not_a_storage_cost(name, settings):
    width = 2**32 + 1
    x = sparse.csr_array(([1., 2., 5., 9.], [width - 1, 0, 1, 2], [0, 1, 2, 2, 3, 4]),
                         shape=(5, width))
    q = sparse.csr_array(([1.], [width - 1], [0, 1]), shape=(1, width))
    model = getattr(rust, name)(**settings)
    assert model.fit_transform(x).shape == (5, 5)
    data = pickle.dumps(model)
    assert len(data) < 2048
    graph = pickle.loads(data).transform(q)
    assert graph.shape == (1, 5)
    assert_array_equal(graph.indices, [0, 2, 1, 3, 4] if "n_neighbors" in settings else [0, 2, 1])
    assert_array_equal(graph.data[:2], [0., 1.])


def test_duplicate_and_empty_rows_are_not_omitted_queries():
    x = sparse.csr_matrix(([2., -2., 0., 1., np.nextafter(1., 2.)], [0] * 5, [0, 2, 3, 3, 4, 5]),
                          shape=(5, 1))
    k = rust.KNeighborsTransformer(n_neighbors=1)
    graph = k.fit_transform(x)
    # At the cutoff Rust chooses the smallest row IDs, even for row 2.
    assert_array_equal(graph.indices[:6], [0, 1, 0, 1, 0, 1])
    assert_array_equal(graph.data[:6], np.zeros(6))
    assert_array_equal(k.kneighbors_graph().indices[:3], [1, 0, 0])
    radius = rust.RadiusNeighborsTransformer(radius=1.).fit(x)
    assert not x.has_canonical_format and x.nnz == 5
    x.data[:] = 9.
    explicit = radius.transform(sparse.csr_matrix((1, 1)))
    assert_array_equal(explicit.indices, [0, 1, 2, 3])
    assert_array_equal(explicit.data, [0., 0., 0., 1.])
    omitted = radius.radius_neighbors_graph(radius=0., mode="distance")
    assert_array_equal(omitted.indptr, [0, 2, 4, 6, 6, 6])
    assert_array_equal(omitted.indices, [1, 2, 0, 2, 0, 1])


@pytest.mark.parametrize("name,settings", TRANSFORMERS)
def test_failed_refit_and_reload_preserve_the_fitted_metric(restore, name, settings):
    x = sparse.csr_array([[3., 0.], [2., 2.], [6., 0.], [0., 9.], [5., 5.]])
    q = [[0., 0.]]
    if "radius" in settings:
        settings = {"radius": 3.}
    model = getattr(rust, name)(**settings, metric_params={"p": 1})
    with pytest.warns(SyntaxWarning, match="metric_params"):
        model.fit(x)
    saved = restore(model.set_params(metric_params=None))
    assert saved.effective_metric_ == "manhattan"
    assert saved.transform(q).indices[0] == 0
    for bad in (dict(mode="bad"), dict(p=3), dict(metric="cosine"), dict(metric_params={"w": [1, 2]})):
        with pytest.raises(ValueError):
            saved.set_params(**bad).fit([[4.]])
        saved.set_params(**model.get_params())
    with pytest.raises(ValueError):
        saved.fit(sparse.csr_matrix([[np.nan]]))
    assert saved.effective_metric_ == "manhattan"
    assert saved.n_samples_fit_ == 5 and saved.n_features_in_ == 2
    assert saved.transform(q).indices[0] == 0
    assert saved.fit(x).transform(q).indices[0] == 1
    assert model.transform(q).indices[0] == 0


@pytest.mark.parametrize("name,settings", TRANSFORMERS)
def test_legacy_euclidean_graph_reloads_and_refits(name, settings):
    cls = getattr(rust, name)
    x = [[1., 1.], [1.5, 0.], [4., 0.], [0., 4.], [6., 2.]]
    model = cls(**settings).fit(x)
    for field in ("algorithm", "metric", "p", "metric_params", "effective_metric_params_"):
        delattr(model, field)
    saved = pickle.loads(pickle.dumps(model))
    assert clone(saved).get_params() == cls(**settings).get_params()
    assert saved.effective_metric_params_ == {}
    q = sparse.csr_array((1, 2))
    assert saved.transform(q).indices[0] == 0
    assert saved.set_params(metric="cityblock").fit(x).transform(q).indices[0] == 1


@pytest.mark.parametrize("name,settings", TRANSFORMERS)
@pytest.mark.parametrize("metric,algorithm", [
    (metric, route) for metric in ("euclidean", "manhattan", "sqeuclidean")
    for route in ("auto", "brute", "kd_tree") if (metric, route) != ("sqeuclidean", "kd_tree")
])
def test_dense_routes_match_held_out_graphs(name, settings, metric, algorithm):
    rng = np.random.default_rng(583)
    x, q = rng.normal(size=(193, 3)), rng.normal(size=(29, 3))
    options = dict(settings, metric=metric, algorithm=algorithm)
    model = getattr(rust, name)(**options).fit(x)
    assert clone(model).get_params() == model.get_params()
    expected = getattr(neighbors, name)(**options).fit(x).transform(q)
    for est in (model, pickle.loads(pickle.dumps(model))):
        actual = est.transform(q)
        assert_array_equal(actual.indptr, expected.indptr)
        assert_array_equal(actual.indices, expected.indices)
        assert_allclose(actual.data, expected.data, rtol=1e-12, atol=1e-12)


def test_squared_graphs_separate_a_rounded_tie_before_selection_and_radius():
    x = [[2.**26, 1.], [2.**26, 0.], [0., 0.]]
    q = [[0., 0.]]
    # Both positive distances round to 2**26 after a square root.
    ordinary = rust.KNeighborsTransformer(n_neighbors=1).fit(x).transform(q)
    assert_array_equal(ordinary.indices, [2, 0])
    for lib in (neighbors, rust):
        k = lib.KNeighborsTransformer(n_neighbors=1, metric="sqeuclidean")
        ball = lib.RadiusNeighborsTransformer(radius=2.**52, metric="sqeuclidean")
        for est in (k, ball):
            graph = est.fit(x).transform(q)
            assert_array_equal(graph.indices, [2, 1])
            assert_array_equal(graph.data, [0., 2.**52])


@pytest.mark.parametrize("name", ["NearestNeighbors", "KNeighborsTransformer",
                                  "RadiusNeighborsTransformer"])
def test_invalid_route_preserves_squared_fit_and_sparse_tree_warns(name):
    x = np.arange(12.).reshape(-1, 1)
    est = getattr(rust, name)(metric="sqeuclidean").fit(x)
    for algorithm, rows in [("kd_tree", x), ("ball_tree", x), ("auto", sparse.csr_matrix(x))]:
        with pytest.raises(ValueError):
            est.set_params(algorithm=algorithm).fit(rows)
    method = est.radius_neighbors_graph if "Radius" in name else est.kneighbors_graph
    assert est.effective_metric_ == "sqeuclidean"
    with pytest.raises(ValueError, match="dense"):
        method(sparse.csr_matrix(x))
    with pytest.raises(ValueError, match="overflow"):
        method([[1e200]])
    assert method([[.5]], mode="distance").data[0] == .25
    with pytest.warns(UserWarning, match="using brute force"):
        est.set_params(algorithm="kd_tree", metric="euclidean").fit(sparse.csr_array(x))
    assert est.algorithm == "kd_tree"
    assert method([[.5]], mode="distance").data[0] == .5
