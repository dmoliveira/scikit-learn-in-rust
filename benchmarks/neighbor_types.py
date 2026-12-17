"""Downstream Python 3.12: mypy --follow-imports=silent benchmarks/neighbor_types.py"""
from typing import Any, assert_type

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from sklearn_rust import NearestCentroid, NearestNeighbors


class Search(NearestNeighbors):
    pass


class Topics(NearestCentroid):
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
