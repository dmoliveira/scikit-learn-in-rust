"""Strict caller checks for seeded dense and sparse projections."""
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array  # type: ignore[import-untyped]
from typing_extensions import assert_type

from sklearn_rust import GaussianRandomProjection, SparseRandomProjection
from sklearn_rust.random_projection import johnson_lindenstrauss_min_dim


class Sensors(GaussianRandomProjection):
    pass


class Topics(SparseRandomProjection):
    pass


def check_maps() -> None:
    x = np.eye(9, dtype=np.float32)
    sparse = csr_array(x)
    assert_type(johnson_lindenstrauss_min_dim(20, eps=.5), int)
    model = Sensors(3, random_state=7, compute_inverse_components=True).fit(sparse)
    assert_type(model, Sensors)
    assert_type(model.n_components_, int)
    assert_type(model.n_features_in_, int)
    assert_type(model.components_, NDArray[np.float32] | NDArray[np.float64])
    assert_type(model.inverse_components_, NDArray[np.float32] | NDArray[np.float64])
    assert_type(model.get_feature_names_out(), NDArray[np.object_])
    assert_type(model.transform(sparse), NDArray[np.float32] | NDArray[np.float64])
    reduced = assert_type(model.fit_transform(x), NDArray[np.float32] | NDArray[np.float64])
    assert reduced.dtype == np.float32

    topics = Topics(np.int64(3), density=.4, random_state=11).set_params(eps=.2).fit(x)
    assert_type(topics, Topics)
    assert_type(topics.density_, float)
    projected = topics.fit_transform(sparse)
    if isinstance(projected, np.ndarray):
        raise AssertionError("expected sparse coordinates")
    assert_type(projected.format, Literal["csr"])
    assert projected.format == "csr"
    assert_type(projected.nnz, int)
    assert_type(topics.inverse_transform(projected), NDArray[np.float32] | NDArray[np.float64])
    assert isinstance(topics.transform(x), np.ndarray)


if __name__ == "__main__":
    check_maps()
