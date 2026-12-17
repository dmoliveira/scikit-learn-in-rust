"""A writable view need not have a distinct destination for every answer."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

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
