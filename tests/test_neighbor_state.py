"""Restored search graphs still refer to the original training rows."""
import os
import pickle

import joblib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import neighbors as reference
from sklearn.base import clone

import sklearn_rust as rust


def _same_graph(result, expected):
    assert result.format == "csr" and result.shape == expected.shape
    for attr in ("data", "indices", "indptr"):
        assert_array_equal(getattr(result, attr), getattr(expected, attr))


def test_old_euclidean_wrapper_and_v1_index_still_clone_and_refit():
    # A pre-metric pickle has neither a native distance field nor the new
    # constructor keys. Simulate its Python state, preserving the v1 payload.
    x, q = [[3., 0.], [2., 2.]], [[0., 0.]]
    old = rust.NearestNeighbors(n_neighbors=1).fit(x)
    for name in ("metric", "metric_params", "p", "effective_metric_params_"):
        delattr(old, name)
    assert b"metric" not in old._model.__reduce__()[1][2]
    loaded = pickle.loads(pickle.dumps(old))
    assert clone(loaded).get_params() == rust.NearestNeighbors(n_neighbors=1).get_params()
    assert loaded.effective_metric_params_ == {}
    assert_array_equal(loaded.kneighbors(q, return_distance=False), [[1]])
    assert_array_equal(loaded.set_params(p=1).fit(x).kneighbors(q, return_distance=False), [[0]])


def test_reloaded_search_uses_fitted_power_until_refit(restore):
    x, q = [[3., 0.], [2., 2.]], [[0., 0.]]
    index = rust.NearestNeighbors(n_neighbors=1, p=1, radius=3.).fit(x)
    index.set_params(p=2)
    saved = restore(index)
    assert saved.p == 2 and saved.effective_metric_ == "manhattan"
    assert_array_equal(saved.kneighbors(q, return_distance=False), [[0]])
    assert_array_equal(saved.radius_neighbors_graph(q, mode="distance").data, [3.])
    assert_array_equal(saved.fit(x).kneighbors(q, return_distance=False), [[1]])
    assert_array_equal(index.kneighbors(q, return_distance=False), [[0]])


def test_truncated_matrix_does_not_reserve_the_claimed_length():
    # The CBOR sequence claims 2**64 - 1 doubles, then ends immediately.
    # Even a malformed record must report an error instead of overflowing
    # a capacity calculation or requesting an unbounded allocation.
    search = rust.NearestNeighbors().fit([[1.]])
    restore, (version, cls, record) = search._model.__reduce__()
    prefix, key, data = record.partition(b"ddata")
    assert data.startswith(b"\x81")
    truncated = prefix + key + b"\x9b" + b"\xff" * 8
    with pytest.raises(ValueError, match="invalid fitted model"):
        restore(version, cls, truncated)


def test_odd_matrix_beyond_the_initial_reservation_keeps_its_last_cell():
    # Only the final value distinguishes the answer from 1,024 other rows.
    x = np.zeros((1025, 1025))
    x[-1, -1] = .5
    model = rust.NearestNeighbors(n_neighbors=1).fit(x)
    saved = pickle.loads(pickle.dumps(model, protocol=5))
    assert_array_equal(saved.kneighbors(x[-1:], return_distance=False), [[1024]])


@pytest.mark.parametrize("width", [3, 17])
def test_rebuilt_search_excludes_self_but_keeps_zero_distance_duplicates(restore, width):
    # Enough rows for the KD-tree, or the panel scan on wide inputs.
    x = np.zeros((131, width))
    x[:, 0] = np.arange(len(x)) + 2.
    x[:5, 0] = [0., 0., -1., 1., np.nextafter(1., 2.)]
    query = x[:9].copy()
    model = rust.NearestNeighbors(n_neighbors=3, radius=1.).fit(x)
    native, saved = restore((model._model, model))
    assert native is saved._model and native is not model._model
    for q in (None, query):
        for actual, expected in zip(saved.kneighbors(q), model.kneighbors(q), strict=True):
            assert_array_equal(actual, expected)
        for method in ("kneighbors_graph", "radius_neighbors_graph"):
            _same_graph(getattr(saved, method)(q, mode="distance"),
                        getattr(model, method)(q, mode="distance"))
    model.fit([[90.], [80.]])
    # An explicit query includes both copies. The closed radius contains
    # the two points one unit away, but excludes the next float above 1.
    assert_array_equal(saved.kneighbors(return_distance=False)[0], [1, 2, 3])
    d, ids = saved.radius_neighbors(query[:1], sort_results=True)
    assert_array_equal(ids[0], [0, 1, 2, 3])
    assert_array_equal(d[0], [0., 0., 1., 1.])
    zeros = saved.radius_neighbors_graph(radius=0., mode="distance")
    assert_array_equal(zeros.indices, [1, 0])
    assert_array_equal(zeros.data, [0., 0.])


@pytest.mark.parametrize("name", ["KNeighborsTransformer", "RadiusNeighborsTransformer"])
@pytest.mark.parametrize("mode", ["distance", "connectivity"])
def test_reloaded_graph_columns_match_held_out_queries(restore, name, mode):
    rng = np.random.default_rng(326)
    x, q = rng.normal(size=(257, 4)), rng.normal(size=(23, 4))
    model = getattr(rust, name)(mode=mode).fit(x)
    actual = restore(model).transform(q)
    _same_graph(actual, model.transform(q))
    expected = getattr(reference, name)(mode=mode).fit(x).transform(q)
    assert_allclose(actual.toarray(), expected.toarray(), atol=1e-12)


@pytest.mark.parametrize("family", ["KNeighbors", "RadiusNeighbors"])
@pytest.mark.parametrize("weights", ["distance", "uniform"])
def test_restored_votes_and_means_use_the_saved_neighborhood(restore, family, weights):
    x = np.array([[0.], [0.], [1.], [3.], [4.]])
    q = [[0.], [.6], [1.25], [3.1]]
    opts = dict(n_neighbors=3) if family == "KNeighbors" else dict(radius=1.)
    for kind, y in [("Classifier", ["a", "b", "b", "c", "b"]),
                    ("Regressor", [1., 2., 4., 7., 11.])]:
        fit = getattr(rust, family + kind)(weights=weights, **opts).fit(x, y)
        expected = getattr(reference, family + kind)(weights=weights, **opts).fit(x, y)
        saved = restore(fit)
        assert_array_equal(saved.predict(q), fit.predict(q))
        if kind == "Classifier":
            assert_array_equal(saved.classes_, expected.classes_)
            assert_array_equal(saved.predict(q), expected.predict(q))
            assert_allclose(saved.predict_proba(q), expected.predict_proba(q))
        else:
            assert_allclose(saved.predict(q), expected.predict(q))


@pytest.mark.parametrize("a,b,fallback", [
    (2**63, 2**63 + 1, -1),
    (2**62, 2**62 + 1, np.uint64(2**63 + 1)),
    (1, 2, "other"),
    ("a", "b", 5),
    (2**62, 2**62 + 1, np.uint64(2**62 + 1)),
    (2**62 + 1, 2**62 + 2, float(2**62)),
])
def test_fitted_outlier_never_changes_a_training_label_or_probability_column(a, b, fallback):
    x = [[0.], [1.]]
    query = [*x, [3.]]
    model = rust.RadiusNeighborsClassifier(.25, outlier_label=fallback).fit(x, [a, b])
    value = fallback.item() if isinstance(fallback, np.generic) else fallback
    for fit in (model, pickle.loads(pickle.dumps(model))):
        assert fit.classes_.tolist() == [a, b]
        assert fit.predict(query).tolist() == [a, b, value]
        if value == b:
            assert_array_equal(fit.predict_proba(query), [[1., 0.], [0., 1.], [0., 1.]])
        else:
            with pytest.warns(UserWarning, match="zero probabilities"):
                assert_array_equal(fit.predict_proba(query), [[1., 0.], [0., 1.], [0., 0.]])


def test_restored_empty_radius_respects_the_fitted_fallback(restore):
    x, y, q = [[0.], [1.], [2.]], ["wet", "dry", "wet"], [[99.]]
    cls = rust.RadiusNeighborsClassifier(.2, outlier_label="unknown").fit(x, y)
    cls.set_params(outlier_label=None, radius=100.)
    saved = restore(cls)
    assert_array_equal(saved.predict(q), ["unknown"])
    with pytest.warns(UserWarning, match="zero probabilities"):
        assert_array_equal(saved.predict_proba(q), [[0., 0.]])
    frequent = rust.RadiusNeighborsClassifier(outlier_label="most_frequent").fit(x, y)
    assert_array_equal(restore(frequent).predict_proba(q), [[0., 1.]])
    with pytest.raises(ValueError, match="no neighbors"):
        restore(rust.RadiusNeighborsClassifier().fit(x, y)).predict(q)
    with pytest.warns(UserWarning, match="NaN"):
        assert np.isnan(restore(rust.RadiusNeighborsRegressor().fit(x, [1., 2., 3.])).predict(q)[0])


@pytest.fixture
def observations():
    rng = np.random.default_rng(901)
    x, q = rng.normal(size=(113, 4)), rng.normal(size=(19, 4))
    return x, np.where(x[:, 0] < x[:, 2], "a", "b"), q


def test_restored_novelty_uses_training_reachability_and_cutoff(restore, observations):
    x, _, q = observations
    opts = dict(n_neighbors=7, contamination=.1, novelty=True)
    model = rust.LocalOutlierFactor(**opts).fit(x)
    saved = restore(model)
    assert_array_equal(saved.negative_outlier_factor_, model.negative_outlier_factor_)
    assert_array_equal(saved.decision_function(q), model.decision_function(q))
    assert_array_equal(saved.predict(q), model.predict(q))
    assert_allclose(saved.score_samples(q), reference.LocalOutlierFactor(**opts).fit(x).score_samples(q))


def test_restored_density_uses_the_fitted_bandwidth(restore, observations):
    x, _, q = observations
    model = rust.KernelDensity(bandwidth=.25).fit(x)
    model.set_params(bandwidth=1.)
    saved = restore(model)
    assert_array_equal(saved.score_samples(q), model.score_samples(q))
    assert_allclose(saved.score_samples(q), reference.KernelDensity(bandwidth=.25).fit(x).score_samples(q))


def test_density_rejects_complex_coordinates_before_casting():
    model = rust.KernelDensity().fit([[0.], [1.]])
    before = model.score_samples([[.5]])
    for op in (model.fit, model.score_samples):
        with pytest.raises(ValueError, match="Complex"):
            op(np.array([[1. + 2j]]))
    assert_array_equal(model.score_samples([[.5]]), before)


def test_restored_class_means_keep_label_order(restore, observations):
    x, y, q = observations
    model = rust.NearestCentroid().fit(x, y)
    saved = restore(model)
    assert_array_equal(saved.centroids_, model.centroids_)
    assert_array_equal(saved.predict(q), model.predict(q))
    assert_array_equal(saved.predict(q), reference.NearestCentroid().fit(x, y).predict(q))


def test_restored_embedding_can_warm_start_the_next_fit(restore, observations):
    x, y, q = observations
    model = rust.NeighborhoodComponentsAnalysis(n_components=2, init="random", warm_start=True,
                                                 max_iter=2, random_state=9).fit(x, y)
    saved = restore(model)
    assert_array_equal(saved.transform(q), model.transform(q))
    assert_array_equal(saved.fit(x, y).transform(q), model.fit(x, y).transform(q))


def test_nca_training_projection_owns_one_batch(observations):
    x, y, _ = observations
    original = x.copy()

    class Batch:
        reads = 0

        def __array__(self, dtype=None, copy=None):
            self.reads += 1
            return np.asarray(x if self.reads == 1 else x[::-1], dtype=dtype)

    class Labels:
        def __array__(self, dtype=None, copy=None):
            x.fill(0.)
            return np.asarray(y, dtype=dtype)

    batch = Batch()
    opts = dict(init="identity", n_components=2, max_iter=2)
    expected = rust.NeighborhoodComponentsAnalysis(**opts).fit(original, y)
    model = rust.NeighborhoodComponentsAnalysis(**opts)
    projected = model.fit_transform(batch, Labels())
    assert_array_equal(projected, expected.transform(original))
    assert_array_equal(model.components_, expected.components_)
    assert batch.reads == 1


def test_nca_warm_start_and_names_use_fitted_projection(restore, observations):
    x, y, q = observations
    model = rust.NeighborhoodComponentsAnalysis(n_components=2, init="identity",
                                                warm_start=True, max_iter=2).fit(x, y)
    expected = model.transform(q)
    components = model.components_.copy()
    model.components_ = np.zeros((1, x.shape[1]))
    saved = restore(model)
    assert len(saved.get_feature_names_out()) == expected.shape[1]
    assert_array_equal(saved.transform(q), expected)
    saved.set_params(n_components=1, tol=1e9).fit(x, y)
    assert_array_equal(saved.transform(q), expected)
    assert_array_equal(saved.components_, components)


def test_failed_nca_projection_preserves_previous_fit(observations):
    x, y, q = observations
    model = rust.NeighborhoodComponentsAnalysis(n_components=1, init="identity", max_iter=2).fit(x, y)
    before = model.transform(q)
    report = model.components_, model.n_iter_, model.objective_, model.gradient_norm_
    model.set_params(init=np.array([[2.]]))
    with pytest.raises(ValueError, match="projection"):
        model.fit_transform(np.full((4, 1), np.finfo(float).max), [0, 1, 0, 1])
    assert model.n_features_in_ == x.shape[1]
    assert_array_equal(model.transform(q), before)
    assert model.components_ is report[0]
    assert (model.n_iter_, model.objective_, model.gradient_norm_) == report[1:]


def test_worker_returns_a_fitted_neighbor_index():
    def train():
        return os.getpid(), rust.NearestNeighbors(n_neighbors=1).fit([[1.], [1.], [4.]])

    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        (pid, model), = joblib.Parallel(n_jobs=2)([joblib.delayed(train)()])
    assert pid != os.getpid()
    assert_array_equal(model.kneighbors(return_distance=False), [[1], [0], [0]])
    assert_array_equal(model.kneighbors([[3.]], return_distance=False), [[2]])
