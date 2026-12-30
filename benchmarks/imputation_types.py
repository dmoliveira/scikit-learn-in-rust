"""Downstream Python 3.12: mypy --follow-imports=silent benchmarks/imputation_types.py"""
from typing import Literal, assert_type

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_array  # type: ignore[import-untyped]
from sklearn_rust import (IterativeImputer, KNNImputer, LinearRegression,
                          MissingIndicator, SimpleImputer)
from sklearn_rust._row_types import _SparseRows


class Fill(SimpleImputer):
    pass


class Flags(MissingIndicator):
    pass


class Donors(KNNImputer):
    pass


class Chain(IterativeImputer):
    pass


def check_imputation() -> None:
    rows = np.array([[1, 3], [np.nan, 1], [4, np.nan], [6, 2]], dtype=np.float32)
    # Give the inputs a row interface even when the optional SciPy stubs are absent.
    sparse: _SparseRows = csr_array(rows)
    mask: _SparseRows = coo_matrix(np.isnan(rows))

    fill = Fill(add_indicator=True).set_params(strategy="median").fit(sparse)
    assert_type(fill, Fill)
    assert_type(fill.statistics_, NDArray[np.float64])
    assert_type(fill.get_feature_names_out(["east", "west"]), NDArray[np.object_])
    dense = fill.transform(rows)
    assert_type(dense, NDArray[np.float64])
    assert_type(fill.fit_transform(rows), NDArray[np.float64])
    columns = fill.transform(sparse)
    assert_type(columns.format, Literal["csc"])
    assert_type(columns.data, NDArray[np.float32 | np.float64])
    assert_type(columns.toarray(), NDArray[np.float32 | np.float64])
    assert_type(fill.fit_transform(sparse).nnz, int)
    assert columns.dtype == np.float32 and dense.dtype == np.float64
    np.testing.assert_array_equal(columns.toarray(), dense)
    sentinels = SimpleImputer(missing_values=-99, strategy="median", add_indicator=True)
    assert_type(sentinels.fit([[1., -99.], [0., 3.]]), SimpleImputer)
    assert_type(sentinels.transform([[-99., 1.]]), NDArray[np.float64])
    np.testing.assert_array_equal(sentinels.transform([[-99., 1.]]), [[.5, 1., 0.]])
    mode = Fill(strategy="most_frequent").fit(sparse)
    assert_type(mode, Fill)
    np.testing.assert_array_equal(mode.statistics_, [1., 1.])
    fixed = Fill(strategy="constant", fill_value=np.float32(-2.5)).fit(sparse)
    np.testing.assert_array_equal(fixed.transform([[np.nan, 1.]]), [[-2.5, 1.]])

    assert_type(fill.indicator_, MissingIndicator | None)
    assert fill.indicator_ is not None
    assert_type(fill.indicator_.features_, NDArray[np.intp])
    assert_type(fill.indicator_.transform(mask).data, NDArray[np.bool_])
    flags = Flags().fit(rows)
    assert_type(flags, Flags)
    assert_type(flags.fit_transform(sparse).toarray(), NDArray[np.bool_])
    assert_type(flags.transform(rows), NDArray[np.bool_])
    assert_type(flags.fit_transform(rows), NDArray[np.bool_])
    np.testing.assert_array_equal(fill.indicator_.transform(mask).toarray(), flags.transform(rows))
    custom = MissingIndicator(missing_values="?", sparse=True)
    forced = custom.fit_transform(np.array([["x", "?"], ["y", "z"]], dtype=object))
    assert_type(custom.features_, NDArray[np.intp])
    assert not isinstance(forced, np.ndarray)
    assert_type(forced.format, Literal["csc"])
    assert_type(forced.toarray(), NDArray[np.bool_])
    dense_flags = MissingIndicator(missing_values=-2, sparse=False).fit_transform(csr_array([[1., -2.]]))
    assert isinstance(dense_flags, np.ndarray)
    assert_type(dense_flags, NDArray[np.bool_])

    donors = Donors(n_neighbors=2).fit(rows)
    assert_type(donors, Donors)
    assert_type(donors.transform(rows), NDArray[np.float64])
    assert_type(donors.fit_transform(rows), NDArray[np.float64])
    sent = [[1., -9.], [2., 3.], [3., 7.]]
    near = Donors(missing_values=-9, n_neighbors=np.int64(1), weights="distance").fit(sent)
    assert_type(near, Donors)
    np.testing.assert_array_equal(near.transform([[3., -9.]]), [[3., 7.]])
    initial = Chain(missing_values=-9., max_iter=0, random_state=1).fit(sent)
    assert_type(initial, Chain)
    np.testing.assert_array_equal(initial.transform([[3., -9.]]), [[3., 5.]])
    fixed_chain = Chain(initial_strategy="constant", fill_value=3, max_iter=0).fit(rows)
    assert_type(fixed_chain, Chain)
    np.testing.assert_array_equal(fixed_chain.initial_statistics_, [3., 3.])
    assert_type(Chain(initial_strategy="most_frequent").fit(rows), Chain)
    chain = Chain(random_state=42).fit(rows)
    assert_type(chain, Chain)
    assert_type(chain.fit_transform(rows), NDArray[np.float64])
    assert_type(chain.transform(rows), NDArray[np.float64])
    assert_type(chain.converged_, bool)
    assert_type(chain.n_iter_, int)
    assert_type(chain.initial_statistics_, NDArray[np.float64])
    step = chain.imputation_sequence_[0]
    assert_type(step.feat_idx, int)
    assert_type(step.neighbor_feat_idx, NDArray[np.intp])
    assert_type(step.estimator, LinearRegression)


if __name__ == "__main__":
    check_imputation()
