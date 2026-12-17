"""Downstream Python 3.12: mypy --follow-imports=silent benchmarks/cluster_types.py"""
from typing import assert_type

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_array, csr_matrix  # type: ignore[import-untyped]
from sklearn_rust import DBSCAN, BisectingKMeans, KMeans, MiniBatchKMeans


class Stream(MiniBatchKMeans):
    pass


class Groups(DBSCAN):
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
    assert_type(split.fit_transform(sparse, sample_weight=weights), NDArray[np.float64])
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

    groups = Groups(eps=2.).set_params(min_samples=2).fit(sparse, sample_weight=weights)
    assert_type(groups, Groups)
    assert_type(groups.labels_, NDArray[np.intp])
    assert_type(groups.core_sample_indices_, NDArray[np.intp])
    assert_type(groups.n_clusters_, int)
    assert_type(groups.components_.shape[0], int)
    assert_type(groups.fit_predict(rows, sample_weight=1.), NDArray[np.intp])


if __name__ == "__main__":
    check_clusters()
