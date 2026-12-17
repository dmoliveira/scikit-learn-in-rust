"""Downstream Python 3.12: mypy --follow-imports=silent benchmarks/neighbor_types.py"""
from typing import Any, Literal, assert_type

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from sklearn_rust import KNeighborsTransformer, NearestCentroid, NearestNeighbors, RadiusNeighborsTransformer


class Search(NearestNeighbors):
    pass


class Topics(NearestCentroid):
    pass


class Links(KNeighborsTransformer):
    pass


class Neighborhood(RadiusNeighborsTransformer):
    pass


def check_queries(distances: bool) -> None:
    rows = np.asarray([[0., 1.], [1., 1.], [3., 1.]])
    sparse = csr_matrix(rows)
    index = Search(n_neighbors=2).set_params(radius=1.).fit(sparse)
    assert_type(index, Search)
    assert_type(index.n_features_in_, int)
    assert_type(index.n_samples_fit_, int)
    assert_type(index.effective_metric_, str)
    assert_type(index.kneighbors(), tuple[NDArray[np.float64], NDArray[np.intp]])
    assert_type(index.kneighbors(rows, 1, False), NDArray[np.intp])
    assert_type(index.kneighbors(sparse, return_distance=True),
                tuple[NDArray[np.float64], NDArray[np.intp]])
    assert_type(index.kneighbors(return_distance=False), NDArray[np.intp])
    assert_type(index.kneighbors(rows, return_distance=distances),
                tuple[NDArray[np.float64], NDArray[np.intp]] | NDArray[np.intp])
    assert_type(index.kneighbors(return_distance=np.bool_(distances)),
                tuple[NDArray[np.float64], NDArray[np.intp]] | NDArray[np.intp])
    assert_type(index.radius_neighbors(sort_results=True),
                tuple[NDArray[np.object_], NDArray[np.object_]])
    assert_type(index.radius_neighbors(rows, 1., False), NDArray[np.object_])
    assert_type(index.radius_neighbors(return_distance=False), NDArray[np.object_])
    assert_type(index.radius_neighbors(rows, return_distance=distances),
                tuple[NDArray[np.object_], NDArray[np.object_]] | NDArray[np.object_])
    assert_type(index.kneighbors_graph().data, NDArray[np.float64])
    assert_type(index.radius_neighbors_graph(sparse).shape, tuple[int, int])

    links = Links(n_neighbors=1, p=1).fit(sparse)
    assert_type(links, Links)
    assert_type(links.effective_metric_, str)
    assert_type(links.get_feature_names_out(), NDArray[np.object_])
    graph = links.transform(rows)
    assert_type(graph.format, Literal["csr"])
    assert_type(graph.nnz, int)
    assert_type(graph.indices, NDArray[np.int32] | NDArray[np.int64])
    assert_type(links.fit_transform(sparse).data, NDArray[np.float64])
    ball = Neighborhood(radius=1., mode="connectivity").set_params(p=2).fit(rows)
    assert_type(ball, Neighborhood)
    assert_type(ball.n_samples_fit_, int)
    assert_type(ball.transform(sparse).dtype, np.dtype[np.float64])
    assert_type(ball.fit_transform(graph).indptr, NDArray[np.int32] | NDArray[np.int64])
    assert_type(ball.radius_neighbors_graph().toarray(), NDArray[np.float64])

    topics = Topics().fit(rows, ["red", "blue", "blue"])
    assert_type(topics, Topics)
    assert_type(topics.centroids_, NDArray[np.float64])
    assert_type(topics.classes_, NDArray[Any])
    assert_type(topics.predict(rows), NDArray[Any])
    assert_type(NearestCentroid().fit(sparse, [7, 99, 99]).predict(rows), NDArray[Any])
    assert_type(topics.predict(sparse), NDArray[Any])
    assert_type(topics.score(rows, ["red", "blue", "blue"]), float)
    assert_type(topics.score(sparse, ["red", "blue", "blue"], sample_weight=[1., 0., 2.]), float)


if __name__ == "__main__":
    check_queries(True)
    check_queries(False)
