"""Downstream Python 3.10+: mypy --follow-imports=silent benchmarks/neighbor_types.py"""
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from typing_extensions import assert_type

from sklearn_rust import (
    KernelDensity, KNeighborsClassifier, KNeighborsRegressor, KNeighborsTransformer, LocalOutlierFactor,
    NearestCentroid, NearestNeighbors, RadiusNeighborsClassifier, RadiusNeighborsRegressor,
    RadiusNeighborsTransformer,
)


class Search(NearestNeighbors):
    pass


class Topics(NearestCentroid):
    pass


class ArrivalTimes(KernelDensity):
    pass


class Links(KNeighborsTransformer):
    pass


class Neighborhood(RadiusNeighborsTransformer):
    pass


class Vote(KNeighborsClassifier):
    pass


class Outliers(LocalOutlierFactor):
    pass


def check_queries(distances: bool) -> None:
    rows = np.asarray([[0., 1.], [1., 1.], [3., 1.]])
    sparse = csr_matrix(rows)
    index = Search(n_neighbors=2, leaf_size=np.int64(1)).set_params(radius=1.).fit(sparse)
    assert_type(index, Search)
    assert_type(index.leaf_size, int | np.integer[Any])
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

    links = Links(n_neighbors=1, p=1, leaf_size=2).fit(sparse)
    assert_type(links, Links)
    assert_type(links.effective_metric_, str)
    assert_type(links.get_feature_names_out(), NDArray[np.object_])
    graph = links.transform(rows)
    assert_type(graph.format, Literal["csr"])
    assert_type(graph.nnz, int)
    assert_type(graph.indices, NDArray[np.int32] | NDArray[np.int64])
    assert_type(links.fit_transform(sparse).data, NDArray[np.float64])
    ball = Neighborhood(radius=1., mode="connectivity", leaf_size=2).set_params(p=2).fit(rows)
    assert_type(ball, Neighborhood)
    assert_type(ball.n_samples_fit_, int)
    assert_type(ball.transform(sparse).dtype, np.dtype[np.float64])
    assert_type(ball.fit_transform(graph).indptr, NDArray[np.int32] | NDArray[np.int64])
    assert_type(ball.radius_neighbors_graph().toarray(), NDArray[np.float64])

    topics = Topics(metric="manhattan").fit(rows, ["red", "blue", "blue"])
    assert_type(topics, Topics)
    assert_type(topics.metric, str)
    assert_type(topics.centroids_, NDArray[np.float64])
    assert_type(topics.class_prior_, NDArray[np.float64])
    assert_type(Topics(priors="empirical", shrink_threshold=.5).fit(sparse, [7, 99, 99]), Topics)
    assert_type(NearestCentroid(priors=[.7, .3]).fit(rows, [7, 99, 99]).predict(sparse), NDArray[Any])
    assert_type(topics.classes_, NDArray[Any])
    assert_type(topics.predict(rows), NDArray[Any])
    assert_type(NearestCentroid().fit(sparse, [7, 99, 99]).predict(rows), NDArray[Any])
    assert_type(topics.predict(sparse), NDArray[Any])
    assert_type(topics.score(rows, ["red", "blue", "blue"]), float)
    assert_type(topics.score(sparse, ["red", "blue", "blue"], sample_weight=[1., 0., 2.]), float)
    density = ArrivalTimes("silverman", kernel="linear").fit(rows, sample_weight=[1., 2., 1.])
    assert_type(density, ArrivalTimes)
    assert_type(density.bandwidth_, float)
    assert_type(density.score_samples(rows), NDArray[np.float64])
    assert_type(density.score(rows), float)
    y = [2, 7, 7]
    vote = assert_type(Vote(2, algorithm="brute", p=1, leaf_size=3).fit(sparse, y), Vote)
    assert_type(vote.effective_metric_, str)
    assert_type(vote.effective_metric_params_, dict[str, Any])
    assert_type(vote.predict(rows), NDArray[Any])
    p = assert_type(vote.predict_proba(sparse), NDArray[np.float64] | list[NDArray[np.float64]])
    assert isinstance(p, np.ndarray)
    assert_type(p, NDArray[np.float64])
    assert_type(vote.score(sparse, y), float)
    multi = assert_type(Vote(2).fit(rows, [[2, 9], [7, 9], [7, 3]]), Vote)
    assert_type(multi.outputs_2d_, bool)
    ps = multi.predict_proba(sparse)
    assert isinstance(ps, list)
    assert_type(ps[0], NDArray[np.float64])
    assert_type(multi.predict(sparse), NDArray[Any])
    assert_type(multi.classes_, NDArray[Any] | list[NDArray[Any]])
    assert_type(KNeighborsRegressor(2, p=None, metric_params={"p": 2}, leaf_size=2).fit(sparse, y).predict(rows),
                NDArray[np.float64])
    assert_type(RadiusNeighborsClassifier(radius=2., metric="manhattan", leaf_size=2).fit(rows, y).predict(sparse),
                NDArray[Any])
    mean = assert_type(RadiusNeighborsRegressor(radius=2., algorithm="kd_tree", leaf_size=1).fit(rows, y),
                       RadiusNeighborsRegressor)
    assert_type(mean.predict(sparse), NDArray[np.float64])
    assert_type(mean.score(sparse, y), float)
    lof = assert_type(Outliers(2, novelty=True, metric="l1", leaf_size=1).fit(sparse), Outliers)
    assert_type(lof.effective_metric_, str)
    assert_type(lof.score_samples(sparse), NDArray[np.float64])
    assert_type(lof.decision_function(rows), NDArray[np.float64])
    assert_type(lof.predict(sparse), NDArray[np.int_])
    assert_type(LocalOutlierFactor(2).fit_predict(sparse), NDArray[np.int_])


if __name__ == "__main__":
    check_queries(True)
    check_queries(False)
