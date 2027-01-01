"""Strict downstream types for sparse PCA on Python 3.10 and later."""
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from typing_extensions import assert_type

from sklearn_rust import MiniBatchSparsePCA, SparsePCA

Output = NDArray[np.float32] | NDArray[np.float64]


class Axes(SparsePCA):
    pass


class BatchAxes(MiniBatchSparsePCA):
    pass


def check() -> None:
    rows = np.random.default_rng(166).normal(size=(48, 4))
    sparse = csr_matrix(rows[:3])
    names = ["a", "b", "c", "d"]
    model = assert_type(
        Axes(np.int64(2), method="cd", alpha=.4, ridge_alpha=.1, max_iter=np.int64(3),
             random_state=np.random.RandomState(7)).fit(rows),
        Axes,
    )
    assert_type(model.components_, Output)
    assert_type(model.mean_, Output)
    assert_type(model.error_, list[float])
    assert isinstance(model.error_, list)
    assert_type(model.n_components_, int)
    assert_type(model.n_iter_, int)
    assert_type(model.n_features_in_, int)
    assert_type(model.get_feature_names_out(names), NDArray[np.object_])
    codes = assert_type(model.transform(sparse), Output)
    assert_type(model.inverse_transform(codes), Output)
    assert_type(Axes(2, max_iter=2, random_state=7).fit_transform(rows), Output)

    batch = assert_type(
        BatchAxes(np.int64(2), batch_size=np.int64(8), max_iter=3, random_state=7).fit(rows),
        BatchAxes,
    )
    assert_type(batch.components_, Output)
    assert_type(batch.mean_, Output)
    assert_type(batch.n_components_, int)
    assert_type(batch.transform(sparse), Output)
    assert_type(batch.inverse_transform(batch.transform(rows[:3])), Output)
    assert_type(batch.fit_transform(rows), Output)
    assert batch.fit_transform(rows.astype(np.float32)).dtype == np.float32
    assert_type(batch.get_feature_names_out(names), NDArray[np.object_])

    if TYPE_CHECKING:
        Axes(2, U_init=[[1., 2.]], V_init=[[1., 2.]])
        Axes(2, method="bad")  # type: ignore[arg-type]
        Axes(2, max_iter=2.5)  # type: ignore[arg-type]
        Axes(2, random_state=np.random.default_rng())  # type: ignore[arg-type]
        BatchAxes(2, alpha="bad")  # type: ignore[arg-type]
        BatchAxes(2, batch_size="eight")  # type: ignore[arg-type]
        batch.inverse_transform()  # type: ignore[call-arg]
        assert_type(batch.set_params(n_components=1), BatchAxes)
        assert_type(batch.get_params(deep=False), dict[str, Any])


if __name__ == "__main__":
    check()
