"""A writable view need not have a distinct destination for every answer."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse

import sklearn_rust as rust


@pytest.mark.parametrize("factory", [
    rust.StandardScaler, rust.MinMaxScaler, rust.MaxAbsScaler, rust.RobustScaler,
    rust.PowerTransformer, rust.QuantileTransformer, rust.Normalizer,
])
def test_sliding_windows_keep_both_values_of_the_shared_reading(factory):
    step = factory(copy=False).fit([[0., 0.], [2., 4.], [4., 8.]])
    for method in ("transform", "inverse_transform"):
        if not hasattr(step, method):
            continue
        apply = getattr(step, method)
        data = np.array([.25, .5, .75])
        rows = np.lib.stride_tricks.sliding_window_view(data, 2, writeable=True)
        expected = apply(rows.copy())
        assert expected[0, 1] != expected[1, 0]
        actual = apply(rows)
        assert_array_equal(actual, expected, strict=True)
        assert not np.shares_memory(actual, data)
        assert_array_equal(data, [.25, .5, .75])


def test_partial_byte_overlap_and_interleaved_but_disjoint_rows():
    # Two positive int16 readings share one byte. Two ones cannot.
    raw = np.ones(3, np.uint8)
    x = np.ndarray((1, 2), np.int16, buffer=raw, strides=(3, 1))
    assert_array_equal(rust.Binarizer(copy=False).transform(x), [[1, 1]])
    assert_array_equal(raw, [1, 1, 1])

    # The column spans overlap, but they use opposite parities of the buffer.
    data = np.arange(8.)
    rows = np.ndarray((3, 2), float, buffer=data, strides=(16, 24))[::-1]
    expected = rows / [2., 4.]
    step = rust.MaxAbsScaler(copy=False).fit([[2., 4.]])
    assert step.transform(rows) is rows
    assert_array_equal(rows, expected)
    assert_array_equal(data[[1, 6]], [1., 6.])


@pytest.mark.parametrize("step", [
    rust.StandardScaler(with_mean=False, copy=False), rust.MaxAbsScaler(copy=False),
    rust.RobustScaler(with_centering=False, copy=False), rust.Normalizer(copy=False),
])
def test_separate_sparse_scores_need_separate_values(step):
    step.fit([[0., 0.], [2., 4.], [4., 8.]])
    x = sparse.csr_array([[4., 4.], [4., 0.]])
    for method in ("transform", "inverse_transform"):
        if not hasattr(step, method):
            continue
        apply = getattr(step, method)
        # All three stored cells read from the same writable float.
        value = np.array([4.])
        x.data = np.ndarray((3,), float, buffer=value, strides=(0,))
        expected = apply(x.copy())
        assert np.ptp(expected.data) > 0
        actual = apply(x)
        assert_array_equal(actual.toarray(), expected.toarray(), strict=True)
        assert type(actual) is sparse.csr_array
        assert not np.shares_memory(actual.data, value)
        assert_array_equal(value, [4.])


@pytest.mark.parametrize("factory", [sparse.csr_matrix, sparse.csc_array])
@pytest.mark.parametrize("shared", ["indices", "indptr"])
def test_sparse_values_cannot_rewrite_their_own_coordinates(factory, shared):
    x = factory([[0, 1, 0], [0, 0, 1]], dtype=np.int32)
    if x.format == "csc":
        x = factory(x.toarray().T)
    # Two positive counts, both mapped to 1, but the second index
    # and the final offset must stay at 2.
    x.data = x.indices if shared == "indices" else x.indptr[1:]
    result = rust.Binarizer(copy=False).transform(x)
    assert_array_equal(x.indices, [1, 2])
    assert_array_equal(x.indptr, [0, 1, 2])
    assert_array_equal(x.data, [1, 2])
    assert type(result) is factory
    assert_array_equal(result.indices, [1, 2])
    assert_array_equal(result.indptr, [0, 1, 2])
    assert_array_equal(result.data, [1, 1])


def test_sparse_writeback_checks_bytes_and_accepts_disjoint_interleaving():
    x = sparse.csr_matrix([[0, 1, 1]], dtype=np.int32)
    raw = np.ones(6, np.uint8)
    x.data = np.ndarray((2,), np.int32, buffer=raw, strides=(2,))
    step = rust.Binarizer(copy=False)
    assert_array_equal(step.transform(x).data, [1, 1])
    assert_array_equal(raw, np.ones_like(raw))

    # Values and indices share an allocation, but no byte belongs to both.
    storage = np.array([1, 3, 2, 4], np.int32)
    x.indices, x.data = storage[::2], storage[::-2]
    assert step.transform(x) is x
    assert_array_equal(storage, [1, 1, 2, 1])
