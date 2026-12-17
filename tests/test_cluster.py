"""Density connectivity, weighted centroid fits and streaming updates."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import cluster, impute, pipeline
from sklearn.base import clone, get_tags
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

import sklearn_rust as rust
from sklearn_rust import cluster as native


@pytest.mark.parametrize("weighted", [True, False])
def test_dbscan_nonconvex_partition_and_outliers(weighted):
    x, _ = make_moons(n_samples=900, noise=0.045, random_state=201)
    x = np.vstack([x, x[:5], [8, 12], [-4, 6]])[::-1, ::-1]
    w = None if not weighted else np.random.default_rng(8).integers(-1, 4, size=len(x))
    kwargs = dict(eps=0.105, min_samples=8)
    model = rust.DBSCAN(**kwargs)
    ref = DBSCAN(**kwargs).fit(x, sample_weight=w)
    pred = model.fit_predict(x, sample_weight=w)
    assert clone(model).get_params() == kwargs
    assert adjusted_rand_score(ref.labels_, pred) == 1
    assert_array_equal(pred == -1, ref.labels_ == -1)
    assert_array_equal(model.core_sample_indices_, ref.core_sample_indices_)
    assert_array_equal(model.components_, ref.components_)
    assert model.n_clusters_ == len(set(ref.labels_) - {-1})


def test_dbscan_border_tie_and_inhibitory_weights():
    x = np.array([[0], [1], [1.5], [1.5], [1.5], [-1], [-1.5], [-1.5], [-1.5]])
    model = rust.DBSCAN(eps=1, min_samples=4)
    ref = DBSCAN(eps=1, min_samples=4)
    for batch in [x, -x, x[::-1]]:
        assert_array_equal(model.fit_predict(batch), ref.fit_predict(batch))
    assert_array_equal(model.fit_predict([[1], [1], [10]], sample_weight=[4, -1, 5]), [-1, -1, 0])
    with pytest.raises(ValueError):
        model.fit(x, sample_weight=[1])
    assert_array_equal(model.labels_, [-1, -1, 0])
    model.fit(x[:1])
    assert model.components_.shape == (0, 1)
    assert model.n_clusters_ == 0


def test_dbscan_scalar_weights_and_failed_refit():
    x = [[0.], [1.], [2.], [8.]]
    fit = rust.DBSCAN(eps=1, min_samples=3)
    for w in (1., 2, -.5, np.float32(1.5), [2., 1., -3., 0.]):
        ref = DBSCAN(eps=1, min_samples=3).fit(x, sample_weight=w)
        assert_array_equal(fit.fit_predict(x, sample_weight=w), ref.labels_)
        assert_array_equal(fit.core_sample_indices_, ref.core_sample_indices_)
    for w, error in [(0, ValueError), (-0., ValueError), ([0., 0., -0., 0.], ValueError),
                     (np.array(1.), TypeError), (np.ones((4, 1)), ValueError)]:
        with pytest.raises(error):
            DBSCAN().fit(x, sample_weight=w)
        with pytest.raises(error):
            fit.fit(x, sample_weight=w)
        assert_array_equal(fit.labels_, [0, 0, -1, -1])
        assert_array_equal(fit.core_sample_indices_, [0])


@pytest.mark.parametrize("factory", [sparse.csr_matrix, sparse.csc_matrix,
                                     sparse.csr_array, sparse.csc_array])
@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
def test_dbscan_core_rows_keep_sparse_storage_and_dtype(factory, dtype):
    # Empty and explicitly zero rows coincide. Both touch (3,4) at eps.
    x = factory(sparse.csr_matrix((np.array([0, 3, 4, 6, 8, 100], dtype=dtype),
                                   [0, 0, 1, 0, 1, 1], [0, 0, 1, 3, 5, 6]), (5, 2)))
    model = rust.DBSCAN(eps=5, min_samples=3)
    for weights in (None, [1, 1, 1, -3, 0], -1., 2):
        ref = DBSCAN(**model.get_params()).fit(x, sample_weight=weights)
        assert_array_equal(model.fit_predict(x, sample_weight=weights), ref.labels_)
        assert_array_equal(model.core_sample_indices_, ref.core_sample_indices_)
        assert model.n_clusters_ == len(set(ref.labels_) - {-1})
        actual, expected = model.components_, ref.components_
        assert type(actual) is type(expected)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        if sparse.issparse(expected):
            assert not np.shares_memory(actual.data, x.data)
            for field in ("indptr", "indices", "data"):
                assert_array_equal(getattr(actual, field), getattr(expected, field))
        else:
            assert actual.shape == (0, 2)


def test_dbscan_duplicate_coordinates_and_failed_sparse_refits(monkeypatch):
    # In row 0, two entries cancel. Its distance from the empty row is 3.
    x = sparse.csr_matrix(([3., 4., 0., -4.], [2, 0, 1, 0], [0, 4, 4]), (2, 3))
    before = x.copy()
    monkeypatch.setattr(sparse.csr_matrix, "toarray", lambda *_: pytest.fail("densified CSR"))
    model = rust.DBSCAN(eps=3, min_samples=2).fit(x)
    assert_array_equal(model.labels_, [0, 0])
    assert_array_equal(model.core_sample_indices_, [0, 1])
    for field in ("indptr", "indices", "data"):
        assert_array_equal(getattr(x, field), getattr(before, field))
        assert_array_equal(getattr(model.components_, field), getattr(before, field))
    for bad in [sparse.csr_array([[np.nan]]), sparse.csc_matrix([[np.inf]]),
                sparse.csr_matrix([[1j]]), sparse.csr_matrix((2, 0))]:
        with pytest.raises(ValueError):
            model.fit(bad)
    for w in [[0, -0.], [1, np.nan], [1]]:
        with pytest.raises(ValueError):
            model.fit(x, sample_weight=w)
    assert model.n_features_in_ == 3
    assert_array_equal(model.labels_, [0, 0])
    assert_array_equal(model.components_.data, before.data)


@pytest.mark.parametrize("family", ["matrix", "array"])
@pytest.mark.parametrize("dtype,readings,total", [
    (np.int8, [100, 100], 200), (bool, [True, True], 2),
    (np.float32, [1e8, 1, -1e8], 1),
    (np.float32, [2**60, 1, -(2**60)], 1),
    (np.float64, [2**54, 1, -(2**54)], 1),
    (np.int64, [2**53 + 1, -(2**53)], 1),
])
def test_dbscan_clusters_and_returns_the_same_duplicate_readings(family, dtype, readings, total):
    values = np.array(readings, dtype=dtype)
    n = len(values)
    # Premature rounding would turn 200 into -56, 2 into True, or 1 into 0.
    # Compare with a reference that has already summed the coordinates exactly.
    ref = DBSCAN(eps=abs(total) / 2, min_samples=1).fit([[total], [0]])
    for name, args in [
        ("coo", (values, ([0] * n, [0] * n))),
        ("csr", (values, [0] * n, [0, n, n])),
        ("csc", (values, [0] * n, [0, n])),
    ]:
        rows = getattr(sparse, f"{name}_{family}")(args, shape=(2, 1))
        model = rust.DBSCAN(eps=ref.eps, min_samples=1).fit(rows)
        assert_array_equal(model.labels_, ref.labels_)
        assert_array_equal(model.core_sample_indices_, ref.core_sample_indices_)
        assert_array_equal(model.components_.toarray(), ref.components_)
        assert type(model.components_) is getattr(sparse, f"csr_{family}")
        assert model.components_.dtype == (np.int64 if dtype is np.int64 else np.float64)
        assert_array_equal(rows.data, readings)
        assert rows.nnz == n


def test_dbscan_keeps_unique_unsorted_integer_components_exact():
    value = 2**53 + 1
    x = sparse.csr_array(([value, 7], [1, 0], [0, 2]), shape=(1, 2))
    fit = rust.DBSCAN(min_samples=1).fit(x)
    assert fit.components_.dtype == x.dtype
    assert fit.components_[0, 1] == value
    assert_array_equal(x.indices, [1, 0])


@pytest.mark.parametrize("dtype,key", [(np.int64, -2**53 - 1), (np.uint64, 2**63 + 1)])
def test_dbscan_duplicate_count_does_not_round_a_core_coordinate(dtype, key):
    # The same key appears once as a singleton and once as a sum.
    data = np.array([key, 2, 3, key - 1, 1, 5], dtype=dtype)
    cols = [1, 0, 0, 1, 1, 0]
    for rows in [sparse.coo_array((data, ([0, 0, 0, 1, 1, 1], cols)), shape=(3, 2)),
                 sparse.csr_matrix((data, cols, [0, 3, 6, 6]), shape=(3, 2))]:
        model = rust.DBSCAN(min_samples=2).fit(rows)
        assert_array_equal(model.labels_, [0, 0, -1])
        assert_array_equal(model.components_.toarray(), np.array([[5, key]] * 2, dtype=dtype), strict=True)
        assert rows.nnz == 6


def test_dbscan_checks_integer_storage_before_replacing_the_fit():
    def counts(key):
        values = np.array([2**63, key, 2**63], dtype=np.uint64)
        return sparse.csc_array((values, [0, 1, 0], [0, 3]), shape=(2, 1))

    model = rust.DBSCAN(min_samples=1).fit(counts(3))
    # 2**64 fits only in floating storage. An adjacent odd key above 2**53
    # would lose a unit there, even though it fits the original dtype.
    with pytest.raises(ValueError, match="integer precision"):
        model.fit(counts(2**53 + 1))
    assert model.components_.toarray().tolist() == [[2**64], [3]]
    assert_array_equal(model.labels_, [0, 1])


@pytest.mark.parametrize("factory", [sparse.csr_matrix, sparse.csr_array])
def test_dbscan_core_rows_cannot_lose_a_unit_when_scipy_reorders_equal_columns(factory):
    # An unstable sort can put the large terms together and produce the
    # correct result by accident. Reading the original row still gives zero.
    data = np.zeros(32)
    indices = np.ones(32, dtype=int)
    positions = [0, 23, 30]
    data[positions] = [2.**54, 1., -2.**54]
    indices[positions] = 0
    x = factory((data, indices, [0, 32, 32]), shape=(2, 2))
    model = rust.DBSCAN(eps=.5, min_samples=1).fit(x)
    assert_array_equal(model.labels_, [0, 1])
    assert_array_equal(model.components_.toarray(), [[1., 0.], [0., 0.]])
    assert x.nnz == 32
    assert_array_equal(x.data[positions], [2.**54, 1., -2.**54])


def test_dbscan_common_column_cannot_make_an_isolated_row_core():
    # Squaring the shared coordinate gives 2**72, where even adding 5**2
    # rounds away. The reference sparse norm/dot-product path loses the gap.
    for common in [0., 2.**36]:
        x = sparse.csr_matrix([[common, v] for v in [0., 1., 2., 5.]])
        ref = DBSCAN(eps=1, min_samples=2).fit(x)
        assert_array_equal(ref.labels_, [0, 0, 0, 0 if common else -1])
        for data in (x, x.toarray()):
            result = rust.DBSCAN(eps=1, min_samples=2).fit(data)
            assert_array_equal(result.labels_, [0, 0, 0, -1])
            assert_array_equal(result.core_sample_indices_, [0, 1, 2])


@pytest.mark.parametrize("flags", [False, True])
def test_dbscan_missingness_flag_changes_a_weighted_border_after_imputation(flags):
    x = sparse.csc_matrix([[0., 0., 0.], [0., 0., np.nan], [3., 4., 0.],
                           [6., 8., 0.], [0., 100., 0.]])
    weights = [2, 1, 1, 0, -4]
    model = rust.Pipeline([("fill", rust.SimpleImputer(strategy="median")),
                           ("group", rust.DBSCAN(eps=5, min_samples=4))])
    tags = get_tags(model).input_tags
    assert tags.sparse and tags.allow_nan
    fitted = clone(model).set_params(fill__add_indicator=flags).fit(x, group__sample_weight=weights)
    result = pickle.loads(pickle.dumps(fitted)).named_steps["group"]
    ref = pipeline.Pipeline([("fill", impute.SimpleImputer(strategy="median", add_indicator=flags)),
                             ("group", DBSCAN(eps=5, min_samples=4))])
    expected = ref.fit(x, group__sample_weight=weights).named_steps["group"]
    assert_array_equal(result.labels_, expected.labels_)
    assert_array_equal(result.core_sample_indices_, expected.core_sample_indices_)
    assert result.components_.format == "csr"
    assert_array_equal(result.components_.toarray(), expected.components_.toarray())
    assert_array_equal(result.core_sample_indices_, [0] if flags else [0, 1, 2])
    assert_array_equal(result.labels_, [0, 0, 0, -1 if flags else 0, -1])


def cloud():
    rng = np.random.default_rng(791)
    x = rng.normal(size=(537, 13))
    x[np.abs(x) < .96] = 0
    x[:, :3] += rng.normal(size=(5, 3))[np.arange(len(x)) % 5]
    w = rng.uniform(.2, 2.8, len(x))
    w[::13] = 0
    return x, w


@pytest.mark.parametrize("name", ["KMeans", "MiniBatchKMeans"])
@pytest.mark.parametrize("init", ["k-means++", "random", "explicit"])
@pytest.mark.parametrize("compressed", [False, True])
def test_weighted_clusters_and_unseen_distances(name, init, compressed):
    x, w = cloud()
    settings = dict(n_clusters=5, random_state=13, max_iter=25, n_init=3,
                    tol=1e-5, init=init)
    if init == "explicit":
        settings.update(init=x[1:6].copy(), n_init=1)
    if name == "MiniBatchKMeans":
        settings.update(batch_size=48, init_size=113, max_no_improvement=15)
    if compressed:
        x = sparse.csc_matrix(x)
    query = x[463:]
    train = x[:463]
    actual = getattr(rust, name)(**settings)
    ref = getattr(cluster, name)(**settings).fit(train, sample_weight=w[:463])
    labels = actual.fit_predict(train, sample_weight=w[:463])
    assert clone(actual).n_clusters == 5
    assert_allclose(actual.cluster_centers_, ref.cluster_centers_, atol=1e-12)
    assert_array_equal(labels, ref.labels_)
    assert_allclose(actual.inertia_, ref.inertia_, rtol=1e-12)
    assert actual.n_iter_ == ref.n_iter_
    if name == "MiniBatchKMeans":
        assert actual.n_steps_ == ref.n_steps_
        assert_allclose(actual._counts, ref._counts, atol=1e-13)
    assert_array_equal(actual.get_feature_names_out(), ref.get_feature_names_out())
    assert_array_equal(actual.predict(query), ref.predict(query))
    assert_allclose(actual.transform(query), ref.transform(query), atol=1e-12)
    assert_allclose(actual.score(query, sample_weight=w[463:]),
                    ref.score(query, sample_weight=w[463:]), rtol=1e-12)


@pytest.mark.parametrize("reassignment_ratio", [0., .5])
@pytest.mark.parametrize("init", ["k-means++", "random", "explicit"])
def test_online_assignment_counts_inertia_and_reassignment(reassignment_ratio, init):
    x, w = cloud()
    if init == "explicit":
        init = x[5:10].copy()
        init[0] += 1000  # deliberately leave one centroid with no neighbors
    settings = dict(n_clusters=5, init=init, batch_size=28, random_state=118,
                    reassignment_ratio=reassignment_ratio)
    actual = rust.MiniBatchKMeans(**settings)
    ref = cluster.MiniBatchKMeans(**settings)
    for i, part in enumerate(np.array_split(np.arange(len(x)), [81, 82, 99, 153, 311, 401])):
        batch = sparse.csr_matrix(x[part]) if i % 2 else x[part]
        for model in [actual, ref]:
            model.partial_fit(batch, sample_weight=w[part])
        assert actual.n_steps_ == ref.n_steps_
        assert_allclose(actual.cluster_centers_, ref.cluster_centers_, atol=1e-12)
        assert_allclose(actual._counts, ref._counts, atol=1e-12)
        assert_array_equal(actual.labels_, ref.labels_)
        assert_allclose(actual.inertia_, ref.inertia_, rtol=1e-12)
    before = actual.cluster_centers_.copy()
    with pytest.raises(ValueError):
        actual.partial_fit(x[:, :-1])
    assert_array_equal(actual.cluster_centers_, before)
    assert_array_equal(actual.predict(x), ref.predict(x))


@pytest.mark.parametrize("tol", [0., .02])
def test_minibatch_smoothed_inertia_and_stopping(tol):
    x, _ = cloud()
    opts = dict(n_clusters=4, random_state=19, compute_labels=False, max_iter=8,
                max_no_improvement=None, tol=tol, batch_size=47)
    ours = rust.MiniBatchKMeans(**opts).fit(x)
    ref = cluster.MiniBatchKMeans(**opts).fit(x)
    assert ours.n_steps_ == ref.n_steps_
    assert not hasattr(ours, "labels_")
    assert_allclose(ours.inertia_, ref.inertia_, rtol=1e-12)
    assert_allclose(ours.cluster_centers_, ref.cluster_centers_, atol=1e-12)
    assert_allclose(ours.score(x), ref.score(x), rtol=1e-12)


@pytest.mark.parametrize("strategy", ["biggest_inertia", "largest_cluster"])
@pytest.mark.parametrize("init", ["k-means++", "random"])
@pytest.mark.parametrize("compressed", [False, True])
def test_bisection_tree_routes_and_flat_distances(strategy, init, compressed):
    x, w = cloud()
    if compressed:
        x = sparse.csr_matrix(x)
    opts = dict(n_clusters=9, n_init=3, init=init, random_state=24, bisecting_strategy=strategy)
    ours = rust.BisectingKMeans(**opts)
    ref = cluster.BisectingKMeans(**opts).fit(x[:400], sample_weight=w[:400])
    distances = ours.fit_transform(x[:400], sample_weight=w[:400])
    assert clone(ours).bisecting_strategy == strategy
    assert_allclose(ours.cluster_centers_, ref.cluster_centers_, atol=1e-12)
    assert_allclose(distances, ref.transform(x[:400]), atol=1e-12)
    assert_allclose(ours.inertia_, ref.inertia_, rtol=1e-12)
    assert_array_equal(ours.labels_, ref.labels_)
    query = x[400:]
    assert_array_equal(ours.predict(query), ref.predict(query))
    assert np.any(ours.predict(query) != ours.transform(query).argmin(axis=1))
    assert_allclose(ours.score(query, sample_weight=w[400:]),
                    ref.score(query, sample_weight=w[400:]), rtol=1e-12)


@pytest.mark.parametrize("settings", [
    {}, {"bandwidth": .43, "bin_seeding": True, "min_bin_freq": 4, "cluster_all": False},
    {"bandwidth": .5, "seeds": [[-1., 0.], [1., 0.], [0., 2.], [20., -30.]], "max_iter": 2},
    {"bandwidth": .6, "max_iter": 0},
])
def test_mean_shift_density_order_and_orphans(settings):
    rng = np.random.default_rng(291)
    centers = np.array([[-1., 0.], [1., 0.], [0., 2.]])
    x = centers[rng.integers(3, size=217)] + rng.normal(size=(217, 2)) * .29
    x[-1] = [8, 6]
    ref = cluster.MeanShift(**settings).fit(x)
    fit = rust.MeanShift(**settings)
    assert_array_equal(fit.fit_predict(x), ref.labels_)
    assert_allclose(fit.cluster_centers_, ref.cluster_centers_, atol=1e-12)
    assert ref.n_iter_ == fit.n_iter_
    assert_array_equal(fit.predict(centers), ref.predict(centers))
    assert_array_equal(fit.predict(x[-1:]), ref.predict(x[-1:]))
    assert clone(fit).get_params() == fit.get_params()


def test_bandwidth_subsampling_grid_and_empty_neighborhood():
    x, _ = cloud()
    for size in [None, 125, 12]:
        opts = dict(n_samples=size, quantile=.21, random_state=36)
        assert_allclose(native.estimate_bandwidth(x, **opts), cluster.estimate_bandwidth(x, **opts))
    assert_allclose(native.get_bin_seeds(x[:, :2], .5, 4), cluster.get_bin_seeds(x[:, :2], .5, 4))
    with pytest.raises(ValueError):
        rust.MeanShift(bandwidth=1., seeds=[[100, 100]]).fit(x[:, :2])


@pytest.mark.parametrize("kind", ["dense", "csr", "precomputed"])
@pytest.mark.parametrize("preference", ["median", "scalar", "vector"])
def test_affinity_messages_exemplars_and_convergence(kind, preference):
    x = np.random.default_rng(15).normal(size=(73, 4))
    train, query = x[:64], x[64:]
    opts = dict(random_state=79, damping=.72, convergence_iter=11, max_iter=300,
                preference={"median": None, "scalar": -4., "vector": np.linspace(-7, -1, 64)}[preference])
    if kind == "csr":
        train, query = sparse.csr_matrix(train), sparse.csr_matrix(query)
    if kind == "precomputed":
        opts["affinity"] = "precomputed"
        train = -(np.abs(train[:, None] - train[None, :])).sum(axis=2)
        train[:, 2] *= .7  # asymmetric similarities are valid
    ref = cluster.AffinityPropagation(**opts).fit(train)
    fit = rust.AffinityPropagation(**opts)
    assert_array_equal(fit.fit_predict(train), ref.labels_)
    assert fit.converged_ and fit.n_iter_ == ref.n_iter_
    assert_allclose(fit.affinity_matrix_, ref.affinity_matrix_, atol=1e-12)
    assert_array_equal(fit.cluster_centers_indices_, ref.cluster_centers_indices_)
    if kind == "precomputed":
        assert not hasattr(fit, "cluster_centers_")
        with pytest.raises(ValueError):
            fit.predict(train)
    else:
        if kind == "csr":
            assert sparse.issparse(fit.cluster_centers_)
            assert_array_equal(fit.cluster_centers_.toarray(), ref.cluster_centers_.toarray())
        else:
            assert_array_equal(fit.cluster_centers_, ref.cluster_centers_)
        assert_array_equal(fit.predict(query), ref.predict(query))


def test_precomputed_refit_clears_centers_and_failed_convergence_is_visible():
    x = np.array([[0.], [2.], [5.]])
    m = rust.AffinityPropagation(max_iter=1, preference=-1e5, random_state=0).fit(x)
    assert not m.converged_
    assert m.cluster_centers_.shape == (0, 1)
    assert_array_equal(m.predict(x), [-1, -1, -1])
    m.set_params(affinity="precomputed", preference=1.).fit(np.zeros((3, 3)))
    assert not hasattr(m, "cluster_centers_")
    assert_array_equal(m.labels_, [0, 1, 2])
