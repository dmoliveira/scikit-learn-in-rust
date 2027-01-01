"""Exercise strict projection callers against both installed extensions."""
from typing_extensions import assert_type

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_array, csr_matrix  # type: ignore[import-untyped]
from sklearn_rust import IncrementalPCA, Isomap, KernelPCA, LocallyLinearEmbedding, PCA, TruncatedSVD

Coordinates = NDArray[np.float32] | NDArray[np.float64]


class Paths(Isomap):
    pass


class Patches(LocallyLinearEmbedding):
    pass


class Topics(TruncatedSVD):
    pass


class Readings(PCA):
    pass


class Stream(IncrementalPCA):
    pass


class Similarities(KernelPCA):
    pass


def check_projections() -> None:
    rows = np.array([[0., 1., 0.], [1., 0., 1.], [3., 0., 2.],
                     [2., 4., 0.], [2., 1., 1.], [0., 0., 1.]])
    train = csr_matrix(rows)
    query = csc_array([[0., 0., 0.], [2., 1., 0.]])
    names = ["goal", "rain", "rose"]

    topics = Topics(random_state=42).set_params(n_components=2).fit(train)
    assert_type(topics, Topics)
    assert_type(topics.n_features_in_, int)
    assert_type(topics.n_components_, int)
    assert_type(topics.components_, Coordinates)
    assert_type(topics.singular_values_, Coordinates)
    assert_type(topics.explained_variance_, Coordinates)
    assert_type(topics.explained_variance_ratio_, Coordinates)
    assert_type(topics.get_feature_names_out(names), NDArray[np.object_])
    coordinates = topics.transform(query)
    assert_type(coordinates, Coordinates)
    assert_type(topics.inverse_transform(coordinates), Coordinates)
    assert_type(TruncatedSVD(2).fit_transform(rows), Coordinates)

    centered = Readings(2, random_state=42).fit(train)
    assert_type(centered, Readings)
    assert_type(centered.mean_, Coordinates)
    assert_type(centered.n_samples_, int)
    assert_type(centered.noise_variance_, float | np.float32)
    assert_type(centered.transform(query), Coordinates)
    assert_type(centered.fit_transform(rows), Coordinates)
    assert centered.fit_transform(rows.astype(np.float32)).dtype == np.float32
    assert_type(centered.get_feature_names_out(), NDArray[np.object_])

    stream = Stream(np.int64(2), batch_size=np.int32(3), whiten=True).fit(train)
    assert_type(stream, Stream)
    assert_type(stream.batch_size_, int)
    updated = stream.partial_fit(rows[:3]).partial_fit(rows[3:])
    assert_type(updated, Stream)
    assert_type(updated.n_samples_seen_, int)
    assert_type(updated.var_, NDArray[np.float64])
    assert_type(updated.transform(query), NDArray[np.float64])
    assert_type(IncrementalPCA(2).fit_transform(train), NDArray[np.float64])

    kernel = Similarities(np.int32(2), kernel="rbf", gamma=np.float32(.7), eigen_solver="dense").fit(train)
    assert_type(kernel, Similarities)
    assert_type(kernel.transform(query), Coordinates)
    assert_type(kernel.eigenvalues_, Coordinates)
    assert_type(kernel.eigenvectors_, Coordinates)
    assert_type(kernel.get_feature_names_out(names), NDArray[np.object_])
    inverse = KernelPCA(2, fit_inverse_transform=True)
    axes = inverse.fit_transform(rows.astype(np.float32))
    assert_type(axes, Coordinates)
    assert axes.dtype == np.float32
    assert_type(inverse.dual_coef_, Coordinates)
    assert_type(inverse.X_transformed_fit_, Coordinates)
    assert_type(inverse.inverse_transform(axes), Coordinates)


def check_neighbors() -> None:
    rows = np.random.default_rng(166).normal(size=(36, 4)).astype(np.float32)
    graph = Paths(n_neighbors=np.int32(6), path_method="FW").fit(csr_matrix(rows))
    assert_type(graph, Paths)
    assert_type(graph.dist_matrix_, Coordinates)
    assert_type(graph.eigenvalues_, Coordinates)
    assert_type(graph.n_connected_components_, int)
    assert_type(graph.embedding_, Coordinates)
    assert_type(graph.reconstruction_error(), float)
    assert_type(graph.get_feature_names_out(), NDArray[np.object_])
    assert_type(graph.transform(csc_array(rows[:3])), Coordinates)
    assert assert_type(graph.fit_transform(rows), Coordinates).dtype == np.float32
    local = Patches(n_neighbors=9, method="standard", reg=np.float64(.001)).fit(rows)
    assert_type(local, Patches)
    assert_type(local.embedding_, NDArray[np.float64])
    assert_type(local.reconstruction_error_, float)
    assert_type(local.transform(rows[:3]), NDArray[np.float64])
    assert_type(local.fit_transform(rows), NDArray[np.float64])
    assert local.get_feature_names_out().shape == (2,)


if __name__ == "__main__":
    check_projections()
    check_neighbors()
