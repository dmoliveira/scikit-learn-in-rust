"""Independent checks for exact search, sparse graphs and novelty scores."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neighbors
from sklearn.base import clone

import sklearn_rust as rust


def test_kernel_density_preserves_standardized_distances_after_reload(restore):
    largest = np.finfo(float).max
    for h in (1., 1e200, 1e-200, np.nextafter(0., 1.), largest):
        fit = rust.KernelDensity(bandwidth=h).fit([[-h], [h]])
        query = [[-h], [0.], [h]]
        # At either endpoint the other kernel is two bandwidths away.
        edge = np.log((1 + np.exp(-2.)) / 2)
        expected = np.array([edge, -.5, edge]) - np.log(h) - .5 * np.log(2 * np.pi)
        for model in (fit, restore(fit)):
            assert_allclose(model.score_samples(query), expected, atol=1e-12, rtol=0.)


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_matrix])
def test_outlier_reachability_and_ratio_overflow(rows, restore):
    model = rust.LocalOutlierFactor(n_neighbors=3, novelty=True)
    x = rows([[0.], [0.], [0.], [np.finfo(float).max]])
    fitted = restore(model.fit(x))
    assert_array_equal(fitted.negative_outlier_factor_, [-1.] * 4)
    assert_array_equal(fitted.score_samples(x), [-1.] * 4)
    x = rows([[0.], [0.], [0.], [0.], [1e298]])
    fitted = restore(model.fit(x))
    assert_allclose(fitted.negative_outlier_factor_[-1], -1e308, rtol=1e-14)
    assert_allclose(fitted.score_samples(rows([[-1e298]])), [-1e308], rtol=1e-14)
    with pytest.raises(ValueError, match="overflow"):
        fitted.fit(rows([[0.], [0.], [0.], [0.], [2e298]]))
    with pytest.raises(ValueError, match="overflow"):
        fitted.score_samples(rows([[-2e298]]))
    assert_allclose(fitted.score_samples(rows([[-1e298]])), [-1e308], rtol=1e-14)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_neighbor_regression_and_imputation_retain_finite_means(weights, restore):
    a = 2.**60
    tiny = np.nextafter(0., 1.)
    largest = np.finfo(np.float64).max
    for values, expected in [([a, 3., -a], 1.), ([a, -a, 3.], 1.),
                             ([tiny] * 3, tiny), ([largest] * 11, largest)]:
        n = len(values)
        x = np.ones((n, 1))
        for model in (rust.KNeighborsRegressor(n_neighbors=n, weights=weights),
                      rust.RadiusNeighborsRegressor(radius=1., weights=weights)):
            fit = restore(model.fit(sparse.csr_matrix(x), values))
            assert_array_equal(fit.predict([[1.]]), [expected])
            assert_array_equal(fit.predict(sparse.csc_array([[1.]])), [expected])
        imputer = rust.KNNImputer(n_neighbors=n, weights=weights)
        fit = restore(imputer.fit(np.column_stack((x, values))))
        filled = fit.transform([[1., np.nan], [np.nan, np.nan]])
        assert_array_equal(filled[:, 1], [expected, expected])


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


@pytest.mark.parametrize("fraction", ["auto", .12])
def test_local_outlier_factor_and_novelty_are_distinct(fraction):
    rng = np.random.default_rng(870)
    x = rng.normal(size=(400, 4))
    x[::21] *= 4.
    query = rng.normal(size=(103, 4))
    args = dict(n_neighbors=13, contamination=fraction)
    model = rust.LocalOutlierFactor(**args)
    ref = neighbors.LocalOutlierFactor(**args)
    responses = ("fit_predict", "score_samples", "decision_function", "predict")
    assert [hasattr(model, name) for name in responses] == [True, False, False, False]
    assert [hasattr(model, name) for name in responses] == [hasattr(ref, name) for name in responses]
    assert_array_equal(model.fit_predict(x), ref.fit_predict(x))
    assert_allclose(model.negative_outlier_factor_, ref.negative_outlier_factor_, atol=1e-12)
    assert_allclose(model.offset_, ref.offset_, atol=1e-12)
    with pytest.raises(AttributeError):
        model.predict(query)
    model = clone(model).set_params(novelty=True).fit(x)
    ref = clone(ref).set_params(novelty=True).fit(x)
    assert [hasattr(model, name) for name in responses] == [False, True, True, True]
    assert [hasattr(model, name) for name in responses] == [hasattr(ref, name) for name in responses]
    with pytest.raises(AttributeError):
        model.fit_predict(x)
    assert_allclose(model.score_samples(query), ref.score_samples(query), atol=1e-12)
    assert_allclose(model.decision_function(x), ref.decision_function(x), atol=1e-12)
    assert_array_equal(model.predict(query), ref.predict(query))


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
