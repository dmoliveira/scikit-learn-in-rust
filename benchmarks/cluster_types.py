"""Strict caller checks for cluster estimators on Python 3.10 and later."""

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_array, csr_matrix  # type: ignore[import-untyped]
from typing_extensions import assert_type

from sklearn_rust import (
    DBSCAN, HDBSCAN, OPTICS, AffinityPropagation, AgglomerativeClustering,
    Birch, BisectingKMeans, FeatureAgglomeration, KMeans, MeanShift,
    MiniBatchKMeans, SpectralBiclustering, SpectralClustering, SpectralCoclustering,
)
from sklearn_rust.cluster import estimate_bandwidth, get_bin_seeds


class Stream(MiniBatchKMeans):
    pass


class Groups(DBSCAN):
    pass


class Summaries(Birch):
    pass


class ColumnGroups(FeatureAgglomeration):
    pass


class Blocks(SpectralBiclustering):
    pass


def check_clusters() -> None:
    rows = np.asarray([[0., 0.], [0., 2.], [8., 0.], [8., 2.]])
    weights = [3., 1., 1., 3.]
    sparse = csr_matrix(rows)
    batch = csc_array([[0., 2.], [8., 0.]])
    initial = [[0., 0.], [8., 0.]]

    model = KMeans(n_clusters=2, init=initial).fit(sparse, sample_weight=weights)
    assert_type(model, KMeans)
    assert_type(model.labels_, NDArray[np.intp])
    assert_type(model.cluster_centers_, NDArray[np.float64])
    assert_type(model.inertia_, float)
    assert_type(model.fit_predict(rows, sample_weight=weights), NDArray[np.intp])
    assert_type(model.transform(batch), NDArray[np.float64])
    assert_type(model.get_feature_names_out(["x", "y"]), NDArray[np.object_])

    split = BisectingKMeans(2, random_state=5).fit(rows, sample_weight=weights)
    assert_type(split, BisectingKMeans)
    assert_type(split.predict(sparse), NDArray[np.intp])
    assert_type(split.cluster_centers_, NDArray[np.float32] | NDArray[np.float64])
    assert_type(split.fit_transform(sparse, sample_weight=weights), NDArray[np.float32] | NDArray[np.float64])
    assert split.fit_transform(rows.astype(np.float32)).dtype == np.float32
    assert_type(split.score(rows, sample_weight=weights), float)

    stream = Stream(2, init=initial, compute_labels=False, random_state=42).set_params(reassignment_ratio=0.)
    first = stream.partial_fit(rows, sample_weight=weights)
    assert_type(first, Stream)
    updated = first.partial_fit(batch, sample_weight=[2., 2.])
    assert_type(updated, Stream)
    assert_type(updated.n_steps_, int)
    assert_type(updated.cluster_centers_, NDArray[np.float64])
    assert_type(updated.transform(sparse), NDArray[np.float64])
    assert_type(updated.predict(rows), NDArray[np.intp])
    assert_type(updated.score(sparse, sample_weight=weights), float)
    assert_type(stream.fit(rows, sample_weight=weights), Stream)
    assert_type(stream.fit_predict(sparse, sample_weight=weights), NDArray[np.intp])

    groups = Groups(eps=2., metric="minkowski", p=np.int64(1)).set_params(min_samples=2)
    assert_type(groups.fit(sparse, sample_weight=weights), Groups)
    assert_type(DBSCAN(metric="minkowski", metric_params={"p": 1.5}).fit(batch), DBSCAN)
    assert_type(groups, Groups)
    assert_type(groups.labels_, NDArray[np.intp])
    assert_type(groups.core_sample_indices_, NDArray[np.intp])
    assert_type(groups.n_clusters_, int)
    assert_type(groups.components_.shape[0], int)
    assert_type(groups.fit_predict(rows, sample_weight=1.), NDArray[np.intp])


def check_density_and_linkage() -> None:
    rows = np.array([[0., 1.], [0., 1.1], [0., 1.3], [7., 0.], [7., .1], [7., .3]])
    sparse = csr_matrix(rows)
    graph = OPTICS(min_samples=np.int64(2), min_cluster_size=.4).fit(sparse)
    assert_type(graph, OPTICS)
    assert_type(graph.predecessor_, NDArray[np.intp])
    assert_type(graph.reachability_, NDArray[np.float64])
    assert_type(graph.dbscan_clustering(.5), NDArray[np.intp])
    labels, spans = graph.xi_clustering(min_cluster_size=2)
    assert_type(labels, NDArray[np.intp])
    assert_type(spans, NDArray[np.intp])
    assert labels.dtype == spans.dtype == np.intp

    density = HDBSCAN(2, metric="minkowski", metric_params={"p": 2}, store_centers="both").fit(rows)
    assert_type(density, HDBSCAN)
    assert_type(density.probabilities_, NDArray[np.float64])
    assert_type(density.centroids_, NDArray[np.float64])
    assert_type(density.medoids_, NDArray[np.float64])
    assert_type(density.dbscan_clustering(.5, 2), NDArray[np.intp])

    width = estimate_bandwidth(rows, quantile=.5)
    assert_type(width, float)
    seeds = get_bin_seeds(rows, width)
    assert_type(seeds, NDArray[np.float64])
    modes = MeanShift(bandwidth=width, seeds=seeds).fit(rows)
    assert_type(modes, MeanShift)
    assert_type(modes.predict(rows), NDArray[np.intp])
    assert_type(modes.cluster_centers_, NDArray[np.float64])
    exemplars = AffinityPropagation(preference=-3., random_state=7).fit(sparse)
    assert_type(exemplars, AffinityPropagation)
    assert_type(exemplars.cluster_centers_indices_, NDArray[np.intp])
    assert_type(exemplars.predict(rows), NDArray[np.intp])

    tree = AgglomerativeClustering(None, distance_threshold=.5).fit(rows)
    assert_type(tree, AgglomerativeClustering)
    assert_type(tree.distances_, NDArray[np.float64])
    assert_type(tree.children_, NDArray[np.intp])
    assert_type(tree.cut(2), NDArray[np.intp])
    columns = ColumnGroups(1).fit(sparse)
    assert_type(columns, ColumnGroups)
    pooled = columns.transform(rows)
    assert_type(pooled, NDArray[np.float64])
    assert_type(columns.inverse_transform(pooled), NDArray[np.float64])
    assert_type(columns.get_feature_names_out(), NDArray[np.object_])
    assert pooled.shape == (6, 1)
    online = Summaries(n_clusters=None).partial_fit(sparse).set_params(n_clusters=2).partial_fit()
    assert_type(online, Summaries)
    assert_type(online.subcluster_sizes_, NDArray[np.intp])
    assert_type(online.n_samples_seen_, int)
    assert_type(online.predict(sparse), NDArray[np.intp])
    assert_type(online.transform(rows), NDArray[np.float32] | NDArray[np.float64])
    assert_type(online.subcluster_centers_, NDArray[np.float32] | NDArray[np.float64])
    assert online.fit_transform(rows.astype(np.float32)).dtype == np.float32
    assert_type(online.get_feature_names_out(), NDArray[np.object_])


def check_spectral() -> None:
    rows = np.random.default_rng(627).uniform(.25, 1., (12, 8))
    graph = SpectralClustering(2, random_state=4).fit(rows)
    assert_type(graph, SpectralClustering)
    assert_type(graph.labels_, NDArray[np.intp])
    assert_type(graph.embedding_, NDArray[np.float64])
    assert_type(graph.affinity_matrix_.shape[0], int)
    joint = SpectralCoclustering(2, random_state=4).fit(csr_matrix(rows))
    assert_type(joint, SpectralCoclustering)
    assert_type(joint.biclusters_, tuple[NDArray[np.bool_], NDArray[np.bool_]])
    assert_type(joint.get_indices(0), tuple[NDArray[np.intp], NDArray[np.intp]])
    blocks = Blocks((2, 2), n_components=3, n_best=2, random_state=4).fit(rows)
    assert_type(blocks, Blocks)
    assert_type(blocks.get_shape(0), tuple[int, int])
    subset = blocks.get_submatrix(0, rows.astype(np.float32))
    assert_type(subset, NDArray[np.float32])
    assert subset.shape == blocks.get_shape(0) and subset.dtype == np.float32


if __name__ == "__main__":
    check_clusters()
    check_density_and_linkage()
    check_spectral()
