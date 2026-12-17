"""Independent checks for exact search, sparse graphs and novelty scores."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neighbors
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("width", [3, 17])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_exact_queries_and_training_self_exclusion(width, metric):
    rng = np.random.default_rng(73)
    x = rng.normal(size=(330, width))
    query = rng.normal(size=(24, width))[:, ::-1]
    radius = .8*np.sqrt(width) if metric == "euclidean" else .8*width
    args = dict(n_neighbors=11, radius=radius, metric=metric)
    index = rust.NearestNeighbors(**args).fit(x)
    ref = neighbors.NearestNeighbors(**args, algorithm="brute").fit(x)
    for q in (None, query):
        distances, ids = index.kneighbors(q)
        expected, expected_ids = ref.kneighbors(q)
        assert_array_equal(ids, expected_ids)
        assert_allclose(distances, expected, atol=1e-12)
        assert_array_equal(index.kneighbors(q, 2, False), ids[:, :2])
        d, j = index.radius_neighbors(q, sort_results=True)
        rd, rj = ref.radius_neighbors(q, sort_results=True)
        assert d.ndim == j.ndim == 1 and j.dtype == object
        for a, b, c, e in zip(d, j, rd, rj, strict=True):
            assert_array_equal(b, e)
            assert_allclose(a, c, atol=1e-12)
    for method, options in (("kneighbors_graph", {}), ("radius_neighbors_graph", {"sort_results": True})):
        for mode in ("connectivity", "distance"):
            actual = getattr(index, method)(query, mode=mode, **options)
            expected = getattr(ref, method)(query, mode=mode, **options)
            assert_array_equal(actual.indptr, expected.indptr)
            assert_array_equal(actual.indices, expected.indices)
            assert_allclose(actual.data, expected.data, atol=1e-12)
    assert_array_equal(index.kneighbors_graph().toarray(), ref.kneighbors_graph().toarray())


@pytest.mark.parametrize("settings", [
    {}, {"metric": "euclidean"}, {"metric": "manhattan"}, {"metric": "l1"},
    {"metric": "cityblock"}, {"metric": "l2"}, {"metric": "minkowski", "p": 1.},
    {"p": None, "metric_params": {"p": 2, "w": None}},
])
def test_one_parameter_changes_the_closest_row_and_the_closed_ball(settings):
    x, q = [[3., 0.], [2., 2.]], [[0., 0.]]
    args = dict(n_neighbors=1, radius=3., **settings)
    model = rust.NearestNeighbors(**args).fit(x)
    ref = neighbors.NearestNeighbors(**args).fit(x)
    assert model.effective_metric_ == ref.effective_metric_
    assert model.effective_metric_params_ == ref.effective_metric_params_ == {}
    copy = clone(model)
    assert copy.get_params() == model.get_params()
    assert not hasattr(copy, "effective_metric_")
    distance, ids = model.kneighbors(q)
    expected, expected_ids = ref.kneighbors(q)
    assert_array_equal(ids, expected_ids)
    assert_allclose(distance, expected)
    for r in (np.nextafter(3., 0.), 3.):
        actual = model.radius_neighbors_graph(q, radius=r, mode="distance", sort_results=True)
        expected = ref.radius_neighbors_graph(q, radius=r, mode="distance", sort_results=True)
        assert_array_equal(actual.indices, expected.indices)
        assert_allclose(actual.data, expected.data)


def test_metric_params_override_is_fitted_once_and_does_not_mutate_the_caller():
    x, q = [[3., 0.], [2., 2.]], [[0., 0.]]
    params = {"p": 1}
    for cls in (rust.NearestNeighbors, neighbors.NearestNeighbors):
        model = cls(n_neighbors=1, p=2, metric_params=params)
        with pytest.warns(SyntaxWarning, match="metric_params"):
            model.fit(x)
        assert model.effective_metric_ == "manhattan"
        assert model.effective_metric_params_ == {}
        assert model.metric_params is params and params == {"p": 1}
        copy = clone(model)
        assert copy.metric_params is not params
        model.set_params(metric_params=None)
        assert_array_equal(model.kneighbors(q, return_distance=False), [[0]])
        assert_array_equal(model.fit(x).kneighbors(q, return_distance=False), [[1]])


def test_tied_cutoff_prefers_the_lowest_training_ids():
    x, q = [[3., 0.], [2., 2.], [3., 0.], [0., 3.]], [[0., 0.]]
    args = dict(n_neighbors=2, radius=3., metric="manhattan")
    ours = rust.NearestNeighbors(**args).fit(x)
    ref = neighbors.NearestNeighbors(**args, algorithm="brute").fit(x)
    assert_array_equal(ours.kneighbors(q, return_distance=False), [[0, 2]])
    # The reference can visit or retain different tied row IDs. Compare
    # the distances at the cutoff and all IDs in the closed ball.
    assert_array_equal(ours.kneighbors(q)[0], ref.kneighbors(q)[0])
    assert_array_equal(ours.radius_neighbors(q, return_distance=False)[0], [0, 2, 3])
    assert_array_equal(ours.radius_neighbors_graph(q).indices, ref.radius_neighbors_graph(q).indices)
    assert_array_equal(ours.radius_neighbors_graph(radius=0., mode="distance").indices, [2, 0])


@pytest.mark.parametrize("options", [
    {"metric": "cosine"}, {"metric": "precomputed"}, {"metric": None},
    {"p": 0}, {"p": 3}, {"p": None}, {"p": True}, {"p": np.nan}, {"p": "1"},
    {"metric_params": []}, {"metric_params": {"w": [1., 2.]}},
    {"metric_params": {"unknown": 2}}, {"metric": "manhattan", "metric_params": {"p": 2}},
    {"p": None, "metric_params": {"p": 3}},
])
def test_unsupported_search_settings_do_not_replace_a_fitted_metric(options):
    x = [[3., 0.], [2., 2.]]
    model = rust.NearestNeighbors(n_neighbors=1).fit(x)
    with pytest.raises(ValueError):
        model.set_params(**options).fit(x)
    assert model.effective_metric_ == "euclidean"
    assert_array_equal(model.kneighbors([[0., 0.]], return_distance=False), [[1]])


def test_dense_search_rejects_invalid_rows_before_casting_or_copying():
    model = rust.NearestNeighbors(n_neighbors=1, metric="manhattan").fit([[1.], [2.]])
    for bad in ([[1j]], [[np.nan]], [[np.inf]], [1.], np.empty((0, 1)), np.empty((3, 0)),
                sparse.csr_matrix([[np.nan]]), sparse.csc_array([[1j]])):
        for method in (model.fit, model.kneighbors, model.radius_neighbors):
            with pytest.raises(ValueError):
                method(bad)
    assert_array_equal(model.kneighbors([[1.]], return_distance=False), [[0]])


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_duplicate_zero_distance_edges_are_explicit(metric):
    x = [[1.], [1.], [4.]]
    index = rust.NearestNeighbors(radius=0., metric=metric).fit(x)
    assert_array_equal(index.kneighbors(None, 1, False), [[1], [0], [0]])
    assert_array_equal(index.radius_neighbors(return_distance=False)[0], [1])
    assert_array_equal(index.radius_neighbors(x, return_distance=False)[0], [0, 1])
    graph = index.radius_neighbors_graph(mode="distance")
    assert graph.nnz == 2 and graph.data.sum() == 0.
    with pytest.raises(ValueError):
        index.kneighbors(n_neighbors=len(x))
    with pytest.raises(ValueError):
        index.radius_neighbors(radius=-.5)


@pytest.mark.parametrize("width", [3, 17])
def test_radius_neighbors_includes_exact_boundary(width):
    # Keep the query at the origin so subtraction preserves the one-ULP gaps.
    x = np.zeros((330, width))
    x[:, 0] = np.arange(len(x)) + 2.
    x[:3, 0] = [np.nextafter(1., 2.), 1., np.nextafter(1., 0.)]
    query = np.zeros((1, width))
    model = rust.NearestNeighbors(radius=1.).fit(x)
    ref = neighbors.NearestNeighbors(radius=1., algorithm="brute").fit(x)

    distances, ids = model.radius_neighbors(query, sort_results=True)
    expected, expected_ids = ref.radius_neighbors(query, sort_results=True)
    assert_array_equal(ids[0], [2, 1])
    assert_array_equal(ids[0], expected_ids[0])
    assert_array_equal(distances[0], expected[0])


@pytest.mark.parametrize("name", ["KNeighborsTransformer", "RadiusNeighborsTransformer"])
@pytest.mark.parametrize("mode", ["distance", "connectivity"])
def test_graph_transformers(name, mode):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(131, 3))
    model = getattr(rust, name)(mode=mode)
    ref = getattr(neighbors, name)(mode=mode)
    actual = model.fit_transform(x)
    expected = ref.fit_transform(x)
    assert clone(model).get_params() == model.get_params()
    assert actual.format == "csr" and actual.nnz == expected.nnz
    assert_allclose(actual.toarray(), expected.toarray(), atol=1e-12)
    q = rng.normal(size=(25, 3))
    assert_allclose(model.transform(q).toarray(), ref.transform(q).toarray(), atol=1e-12)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_radius_supervision_and_outliers(weights):
    x = [[0.], [0.], [1.], [3.], [4.]]
    y = ["a", "b", "b", "c", "b"]
    query = [[0.], [.6], [1.5], [3.1], [20.]]
    args = dict(radius=1., weights=weights, outlier_label="most_frequent")
    cls = rust.RadiusNeighborsClassifier(**args).fit(x, y)
    ref = neighbors.RadiusNeighborsClassifier(**args).fit(x, y)
    assert_array_equal(cls.predict(query), ref.predict(query))
    assert_allclose(cls.predict_proba(query), ref.predict_proba(query))
    with pytest.raises(ValueError, match="no neighbors"):
        rust.RadiusNeighborsClassifier().fit(x, y).predict(query)
    cls.set_params(outlier_label="unknown").fit(x, y)
    assert cls.predict(query)[-1] == "unknown"
    with pytest.warns(UserWarning, match="zero probabilities"):
        assert cls.predict_proba(query)[-1].sum() == 0.
    values = [1., 2., 4., 7., 11.]
    actual = rust.RadiusNeighborsRegressor(weights=weights).fit(x, values)
    expected = neighbors.RadiusNeighborsRegressor(weights=weights).fit(x, values)
    assert_allclose(actual.predict(query[:-1]), expected.predict(query[:-1]))
    with pytest.warns(UserWarning, match="NaN"):
        assert np.isnan(actual.predict(query)[-1])


@pytest.mark.parametrize("family,options,graph", [
    ("KNeighbors", {"n_neighbors": 3}, "kneighbors_graph"),
    ("RadiusNeighbors", {"radius": 1.}, "radius_neighbors_graph"),
])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_sparse_supervised_neighbors_mix_storage_after_reload(restore, family, options, graph, weights):
    # Two exact matches share the distance weight. No ties across the k cutoff.
    x = np.array([[0., 0.], [0., 0.], [1., 0.], [3., 0.], [4., 1.], [2.5, .5]])
    q = np.array([[0., 0.], [.75, 0.], [2., 0.]])
    for kind, y in [("Classifier", ["a", "b", "b", "c", "b", "b"]),
                    ("Regressor", [1., 2., 4., 7., 11., 5.])]:
        name = family + kind
        model = getattr(rust, name)(weights=weights, **options)
        ref = getattr(neighbors, name)(algorithm="brute", weights=weights, **options).fit(x, y)
        fitted = model.fit(sparse.coo_array(x), y)
        saved = restore(fitted)
        with pytest.raises(ValueError):
            saved.fit(sparse.csr_array(x), y[:-1])
        with pytest.raises(ValueError):
            saved.predict(sparse.csc_matrix((1, 3)))
        assert (saved.n_samples_fit_, saved.n_features_in_) == x.shape
        for current, query in [(saved, q), (saved, sparse.csc_matrix(q)),
                               (model.fit(x, y), sparse.csr_array(q))]:
            for rows, expected_rows in [(None, None), (query, q)]:
                actual = getattr(current, graph)(rows, mode="distance")
                expected = getattr(ref, graph)(expected_rows, mode="distance")
                # Brute force can visit tied rows in a different order.
                actual.sort_indices()
                expected.sort_indices()
                assert_array_equal(actual.indptr, expected.indptr)
                assert_array_equal(actual.indices, expected.indices)
                assert_allclose(actual.data, expected.data, atol=1e-14)
            if kind == "Classifier":
                assert_array_equal(current.classes_, ref.classes_)
                assert_array_equal(current.predict(query), ref.predict(q))
                assert_allclose(current.predict_proba(query), ref.predict_proba(q))
            else:
                assert_allclose(current.predict(query), ref.predict(q))


def test_sparse_radius_fallback_and_distance_weights_keep_duplicate_zero_rows(restore):
    # One dense row would need 32 GiB. The cancelling pair and the
    # empty row are tied at zero; the last training point is one unit away.
    width = 2**32 + 1
    x = sparse.csr_array(([4., -4., 1.], [0, 0, width - 1], [0, 2, 2, 3]), shape=(3, width))
    q = sparse.csr_matrix(([5.], [width - 1], [0, 0, 1]), shape=(2, width))
    y = [7, 4, 7]
    vote = rust.RadiusNeighborsClassifier(weights="distance", outlier_label=99).fit(x, y)
    mean = rust.RadiusNeighborsRegressor(weights="distance").fit(x, [2., 4., 7.])
    assert not x.has_canonical_format and x.nnz == 3
    x.data[:] = 9.
    vote, mean = restore((vote, mean))
    assert_array_equal(vote.predict(q), [4, 99])
    with pytest.warns(UserWarning, match="zero probabilities"):
        assert_array_equal(vote.predict_proba(q), [[.5, .5], [0., 0.]])
    with pytest.warns(UserWarning, match="NaN"):
        assert_array_equal(mean.predict(q), [3., np.nan])
    with pytest.raises(ValueError, match="no neighbors"):
        rust.RadiusNeighborsClassifier().fit(x, y).predict(q)


@pytest.mark.parametrize("fraction", ["auto", .12])
def test_local_outlier_factor_and_novelty_are_distinct(fraction):
    rng = np.random.default_rng(870)
    x = rng.normal(size=(400, 4))
    x[::21] *= 4.
    query = rng.normal(size=(103, 4))
    args = dict(n_neighbors=13, contamination=fraction)
    model = rust.LocalOutlierFactor(**args)
    ref = neighbors.LocalOutlierFactor(**args)
    assert_array_equal(model.fit_predict(x), ref.fit_predict(x))
    assert_allclose(model.negative_outlier_factor_, ref.negative_outlier_factor_, atol=1e-12)
    assert_allclose(model.offset_, ref.offset_, atol=1e-12)
    with pytest.raises(AttributeError):
        model.predict(query)
    model = clone(model).set_params(novelty=True).fit(x)
    ref = clone(ref).set_params(novelty=True).fit(x)
    with pytest.raises(AttributeError):
        model.fit_predict(x)
    assert_allclose(model.score_samples(query), ref.score_samples(query), atol=1e-12)
    assert_allclose(model.decision_function(x), ref.decision_function(x), atol=1e-12)
    assert_array_equal(model.predict(query), ref.predict(query))


@pytest.mark.parametrize("fraction", ["auto", .2])
def test_sparse_local_outlier_factor_mixes_training_and_query_formats(restore, fraction):
    rng = np.random.default_rng(625)
    x, q = [rng.integers(-1000, 1001, (n, 7)) / 256. for n in (47, 12)]
    x[:, 2:][np.abs(x[:, 2:]) < 2.] = 0.
    q[0] = x[3]
    opts = dict(n_neighbors=5, contamination=fraction)
    model = rust.LocalOutlierFactor(**opts)
    ref = neighbors.LocalOutlierFactor(algorithm="brute", **opts)
    assert_array_equal(model.fit_predict(sparse.coo_array(x)), ref.fit_predict(x))
    assert_allclose(model.negative_outlier_factor_, ref.negative_outlier_factor_, atol=1e-13)
    assert_allclose(model.offset_, ref.offset_, atol=1e-13)
    ref.set_params(novelty=True).fit(x)
    saved = restore(model.set_params(novelty=True).fit(sparse.csr_matrix(x)))
    with pytest.raises(ValueError):
        saved.fit(sparse.csr_array(x[:1]))
    with pytest.raises(ValueError):
        saved.score_samples(sparse.coo_array(q[:, :-1]))
    for fitted, query in [(saved, q), (saved, sparse.csc_array(q)),
                          (model.fit(x), sparse.csr_matrix(q))]:
        assert_allclose(fitted.score_samples(query), ref.score_samples(q), atol=1e-13)
        assert_allclose(fitted.decision_function(query), ref.decision_function(q), atol=1e-13)
        assert_array_equal(fitted.predict(query), ref.predict(q))
        for new, expected in [(None, None), (query, q)]:
            graph = fitted.kneighbors_graph(new, mode="distance")
            control = ref.kneighbors_graph(expected, mode="distance")
            assert_array_equal(graph.indices, control.indices)
            assert_allclose(graph.data, control.data, atol=1e-13)


def test_sparse_outlier_rows_keep_duplicates_and_clip_k(restore):
    width = 2**32 + 1
    # The first two rows are duplicates after summing coordinates. Only
    # training excludes the third row from its own neighborhood.
    x = sparse.csr_array(([2., -2., 1.], [0, 0, width - 1], [0, 2, 2, 3]), shape=(3, width))
    model = rust.LocalOutlierFactor(n_neighbors=1, novelty=True).fit(x)
    assert not x.has_canonical_format and x.nnz == 3
    saved = restore(model)
    assert_array_equal(saved.negative_outlier_factor_, [-1., -1., -10000000001.])
    assert_array_equal(saved.score_samples(x), [-1., -1., -1.])
    with pytest.warns(UserWarning, match="training size"):
        clipped = rust.LocalOutlierFactor(n_neighbors=4).fit(x)
    assert clipped.n_neighbors_ == 2
    assert_array_equal(clipped.negative_outlier_factor_, [-1., -1., -1.])


@pytest.mark.parametrize("rank", [2, 3, 4])
def test_nca_automatic_starting_metric(rank):
    from sklearn.datasets import load_iris
    x, y = load_iris(return_X_y=True)
    # Stop before the first update to isolate LDA, PCA and identity initialization.
    args = dict(n_components=rank, tol=1e9)
    a = rust.NeighborhoodComponentsAnalysis(**args).fit(x, y).components_
    b = neighbors.NeighborhoodComponentsAnalysis(**args).fit(x, y).components_
    assert_allclose(a.T @ a, b.T @ b, atol=1e-10)


def test_nca_seeded_start_and_warm_start_stream_consumption():
    x = np.random.default_rng(174).normal(size=(56, 4))
    y = np.arange(len(x)) % 3
    state = np.random.RandomState(42)
    reference_state = np.random.RandomState(42)
    opts = dict(n_components=2, tol=1e9, init="random", warm_start=True)
    model = rust.NeighborhoodComponentsAnalysis(**opts, random_state=state)
    ref = neighbors.NeighborhoodComponentsAnalysis(**opts, random_state=reference_state)
    for _ in range(2):
        assert_allclose(model.fit(x, y).components_, ref.fit(x, y).components_)
        assert state.randint(2**32) == reference_state.randint(2**32)
    with pytest.raises(ValueError, match="seed"):
        model.set_params(random_state=2**32).fit(x, y)


def test_nca_first_step_and_leave_one_out_objective():
    rng = np.random.default_rng(908)
    x = rng.normal(size=(125, 4))
    y = np.where(x[:, 0] > x[:, 2], "left", "right")
    params = dict(n_components=2, init="identity", max_iter=1)
    # The reference accepts numeric class IDs only; NCA uses equality alone.
    ref = neighbors.NeighborhoodComponentsAnalysis(**params).fit(x, (y == "left").astype(int))
    model = rust.NeighborhoodComponentsAnalysis(**params).fit(x, y)
    assert_allclose(model.components_, ref.components_, atol=1e-10)
    score = model.objective_
    z = model.set_params(warm_start=True, max_iter=15).fit_transform(x, y)
    assert model.objective_ > score
    assert_allclose(z, x @ model.components_.T, atol=1e-10)
    # The independent dense definition materializes pairwise weights for this small case.
    logp = -np.sum((z[:, None] - z[None, :])**2, axis=2)
    np.fill_diagonal(logp, -np.inf)
    weights = np.exp(logp - logp.max(1, keepdims=True))
    expected = ((weights / weights.sum(1, keepdims=True)) * (y[:, None] == y)).sum()
    assert_allclose(model.objective_, expected, atol=1e-10)
    with pytest.raises(ValueError):
        model.fit(x[:, :3], y)
