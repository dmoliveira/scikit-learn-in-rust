"""Check density trees, core radii, Xi valleys and re-extraction against sklearn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn import cluster
from sklearn.cluster._hdbscan._linkage import make_single_linkage, mst_from_mutual_reachability
from sklearn.cluster._hdbscan._tree import tree_to_labels
from sklearn.metrics import pairwise_distances

import sklearn_rust as rust


def clouds():
    rng = np.random.default_rng(335)
    return np.vstack([rng.normal(center, width, (count, 2)) for center, width, count in [
        ([0, 0], .11, 36), ([.6, .3], .07, 30), ([2, -1], .25, 58),
        ([3, 2], .4, 51), ([1, 1], 2., 17),
    ]])


@pytest.mark.parametrize("options", [
    {}, dict(max_eps=.32, min_samples=.04, min_cluster_size=.1),
    dict(metric="manhattan", xi=.1, predecessor_correction=False),
    dict(metric="precomputed", min_samples=8),
    dict(metric="minkowski", p=3, min_cluster_size=8),
    dict(cluster_method="dbscan", eps=.2, max_eps=.65),
    dict(cluster_method="dbscan", max_eps=.29, metric="manhattan"),
])
def test_optics_ordering_and_multiple_extractions(options):
    x = clouds()
    if options.get("metric") == "precomputed":
        x = pairwise_distances(x)
    ours, ref = rust.OPTICS(**options), cluster.OPTICS(**options)
    assert_array_equal(ours.fit_predict(x), ref.fit_predict(x))
    assert_array_equal(ours.ordering_, ref.ordering_)
    assert_allclose(ours.reachability_, ref.reachability_, atol=1e-12)
    assert_allclose(ours.core_distances_, ref.core_distances_, atol=1e-12)
    assert_array_equal(ours.predecessor_, ref.predecessor_)
    if ours.cluster_method == "xi":
        assert_array_equal(ours.cluster_hierarchy_, ref.cluster_hierarchy_)
    else:
        assert not hasattr(ours, "cluster_hierarchy_")
    for eps in [.08, .22]:
        expected = cluster.cluster_optics_dbscan(
            reachability=ref.reachability_, core_distances=ref.core_distances_,
            ordering=ref.ordering_, eps=eps)
        assert_array_equal(ours.dbscan_clustering(eps), expected)
    alt, intervals = ours.xi_clustering(.12, 10, False)
    expected, spans = cluster.cluster_optics_xi(
        reachability=ref.reachability_, predecessor=ref.predecessor_, ordering=ref.ordering_,
        xi=.12, min_cluster_size=10, min_samples=ref.min_samples, predecessor_correction=False)
    assert_array_equal(alt, expected)
    assert_array_equal(intervals, spans)


def test_optics_unlimited_cut_starts_at_the_root():
    model = rust.OPTICS(min_samples=2, cluster_method="dbscan").fit([[0.], [1.], [3.]])
    assert_array_equal(model.labels_, [0, 0, 0])
    assert_array_equal(model.dbscan_clustering(1.), [0, 0, -1])
    assert_array_equal(model.dbscan_clustering(np.inf), model.labels_)


def test_sparse_optics_duplicate_boundaries_and_noise():
    x = np.array([[0., 1], [0., 1], [1., 2], [4., 0], [4., 0], [6., 1], [0., 1]])
    opts = dict(min_samples=2, cluster_method="dbscan", eps=0., metric="manhattan")
    ours = rust.OPTICS(**opts).fit(sparse.csr_matrix(x))
    ref = cluster.OPTICS(**opts).fit(x)
    assert_array_equal(ours.labels_, ref.labels_)
    assert_array_equal(ours.ordering_, ref.ordering_)
    with pytest.raises(ValueError):
        ours.set_params(max_eps=.5, eps=1.).fit(x)


def same_groups(labels, expected):
    """Cluster IDs can permute if equal-weight MST edges are reordered."""
    assert_array_equal(labels < 0, expected < 0)
    assert_array_equal(labels[labels < 0], expected[expected < 0])
    assert_array_equal(labels[:, None] == labels, expected[:, None] == expected)


def test_hdbscan_merges_only_above_the_recorded_height():
    x = np.array([[0.], [1.], [94.], [96.], [500.], [503.]])
    for eps in [np.nextafter(93., 0.), 93., np.nextafter(93., np.inf)]:
        model = rust.HDBSCAN(min_cluster_size=2, cluster_selection_method="leaf",
                             cluster_selection_epsilon=eps)
        expected = [0, 0, 1, 1, 2, 2] if eps <= 93 else [0, 0, 0, 0, 1, 1]
        same_groups(model.fit_predict(x), np.array(expected))


def stable_reference(x, ref):
    """Use sklearn's MST and condensation with equal weights in insertion order.

    HDBSCAN has many exact ties even for continuous data because one core
    radius can set the weight of several edges. NumPy's default quicksort
    may reverse them and change which side loses a point at a split.
    """
    if ref.metric == "precomputed":
        dist = x
    else:
        dist = cdist(x, x, metric="cityblock" if ref.metric == "manhattan" else ref.metric)
        np.fill_diagonal(dist, 0)
    k = (ref.min_samples or ref.min_cluster_size) - 1
    core = np.partition(dist, k, axis=1)[:, k]
    mutual = np.maximum(np.maximum(core, core[:, None]), dist / ref.alpha)
    edges = mst_from_mutual_reachability(mutual)
    tree = make_single_linkage(edges[np.argsort(edges["distance"], kind="stable")])
    return tree_to_labels(tree, ref.min_cluster_size, ref.cluster_selection_method,
                          ref.allow_single_cluster, ref.cluster_selection_epsilon, ref.max_cluster_size)


@pytest.mark.parametrize("options", [
    {}, dict(min_samples=2, min_cluster_size=8),
    dict(cluster_selection_method="leaf", min_cluster_size=7),
    dict(max_cluster_size=45), dict(allow_single_cluster=True),
    dict(metric="manhattan", min_samples=6), dict(alpha=1.31),
    dict(metric="precomputed"), dict(metric="cosine", min_samples=4),
])
def test_hdbscan_branches_memberships_and_dbscan_star(options):
    x = clouds()
    if options.get("metric") == "precomputed":
        x = pairwise_distances(x)
    ours, ref = rust.HDBSCAN(**options), cluster.HDBSCAN(**options)
    labels, probabilities = stable_reference(x, ref)
    same_groups(ours.fit_predict(x), labels)
    assert_allclose(ours.probabilities_, probabilities, atol=2e-10)
    ref.fit(x)
    for eps in [.08, .19, 1.2]:
        same_groups(ours.dbscan_clustering(eps, 4), ref.dbscan_clustering(eps, 4))


@pytest.mark.parametrize("options", [
    dict(cluster_selection_method="leaf", cluster_selection_epsilon=.37),
    dict(allow_single_cluster=True, cluster_selection_epsilon=2.8),
])
def test_hdbscan_epsilon_merges(options):
    x = clouds()
    ours = rust.HDBSCAN(**options).fit(x)
    # sklearn 1.10's epsilon traversal casts one-element arrays to scalars,
    # which raises TypeError on NumPy >=2.4. CI uses NumPy 2.3 for this check.
    if np.lib.NumpyVersion(np.__version__) < "2.4.0":
        ref = cluster.HDBSCAN(**options).fit(x)
        same_groups(ours.labels_, ref.labels_)
        assert_allclose(ours.probabilities_, ref.probabilities_, atol=1e-12)
    if options.get("allow_single_cluster"):
        same_groups(ours.labels_, ours.dbscan_clustering(2.8))
    else:
        fine = rust.HDBSCAN(cluster_selection_method="leaf").fit_predict(x)
        assert len(np.unique(fine)) > len(np.unique(ours.labels_))
        for group in np.unique(fine[fine >= 0]):
            assert len(np.unique(ours.labels_[fine == group])) == 1


def test_hdbscan_centers_dense_sparse_and_nonfinite_rows():
    x = clouds()
    settings = dict(min_cluster_size=10, store_centers="both")
    ref = cluster.HDBSCAN(**settings).fit(x)
    for data in (x, sparse.csr_matrix(x)):
        ours = rust.HDBSCAN(**settings).fit(data)
        same_groups(ours.labels_, ref.labels_)
        for i, mean in enumerate(ours.centroids_):
            j = ref.labels_[ours.labels_ == i][0]
            assert_allclose(mean, ref.centroids_[j], atol=1e-12)
            assert_array_equal(ours.medoids_[i], ref.medoids_[j])
    x[13, 1], x[35, 0], x[127] = np.inf, np.nan, [-np.inf, np.nan]
    ref = cluster.HDBSCAN().fit(x)
    ours.set_params(min_cluster_size=5, store_centers=None).fit(x)
    assert not hasattr(ours, "centroids_")
    same_groups(ours.labels_, ref.labels_)
    assert_allclose(ours.probabilities_, ref.probabilities_, atol=1e-12)
    same_groups(ours.dbscan_clustering(.2), ref.dbscan_clustering(.2))
