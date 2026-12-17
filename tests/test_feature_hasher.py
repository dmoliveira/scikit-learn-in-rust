"""Compare the actual sparse coordinates, including cancellations."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.base import clone
from sklearn.feature_extraction import FeatureHasher as Reference
from sklearn.utils import get_tags

from sklearn_rust import FeatureHasher


def check_csr(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.format == "csr" and actual.has_canonical_format
    for field in ("indptr", "indices", "data"):
        a, b = getattr(actual, field), getattr(expected, field)
        assert a.dtype == b.dtype
        assert a.tobytes() == b.tobytes(), field


def records(kind):
    # The next iteration overwrites the same objects. In pair mode even
    # an individual pair can be a one-shot iterator over a changing list.
    row, pair = {}, [None, None]
    for i in range(9):
        row.clear()
        if i != 3:
            row.update({"dog": i - 4, b"\x80\xff": 2., "café": "東京",
                        b"cafe\xcc\x81": -1, b"cat": 0., "cat": 1., b"id": "new"})
        if kind == "dict":
            yield row
        elif kind == "pair":
            def pairs():
                for key, value in row.items():
                    pair[:] = key, value
                    yield iter(pair)
                if row:
                    yield ("dog", 1)
                    yield [b"dog", -1]
            yield pairs()
        else:
            yield iter([*row, "dog", b"dog", "cafe\u0301"] if row else [])


@pytest.mark.parametrize("kind", ["dict", "pair", "string"])
@pytest.mark.parametrize("sign", [True, False])
@pytest.mark.parametrize("width", [1, 11, 2**31 - 1])
def test_one_pass_values_bytes_and_tags(kind, sign, width):
    opts = dict(n_features=np.int64(width), input_type=kind, alternate_sign=np.bool_(sign))
    model, ref = FeatureHasher(**opts), Reference(**opts)
    assert not get_tags(model).requires_fit
    assert get_tags(model).input_tags == get_tags(ref).input_tags
    expected = ref.fit_transform(records(kind))
    check_csr(clone(model).fit_transform(records(kind)), expected)
    check_csr(pickle.loads(pickle.dumps(model)).transform(records(kind)), expected)
    if width < 100:
        assert_array_equal(model.set_params(sparse_output=False).transform(records(kind)),
                           expected.toarray())


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.float32, np.float64, np.complex64])
def test_each_contribution_is_cast_before_summing_duplicates(dtype):
    rows = [[("a", 1.), ("b", -1.)], [("z", -0.)], [], [("a", 1.9), ("a", 1.9)],
            [("b", .25)], [("x", 100), ("x", 100)]]
    if dtype == np.float32:
        rows.append([("x", 2**24), ("x", 1.), ("x", -(2**24))])
    opts = dict(n_features=1, input_type="pair", alternate_sign=False, dtype=dtype)
    expected = Reference(**opts).transform(rows)
    actual = FeatureHasher(**opts).transform(rows)
    check_csr(actual, expected)
    assert_array_equal(actual.indptr[:4], [0, 1, 1, 1])
    assert actual.data[0] == 0
    dense = FeatureHasher(**opts, sparse_output=False).transform(rows)
    assert dense.dtype == dtype
    assert_array_equal(dense, expected.toarray())


def test_mapping_protocol_cancellation_and_old_pickle_defaults():
    class Stream:
        def iteritems(self):
            return iter([("cat", 1.), ("dog", 1.)])

    model = FeatureHasher(1)
    for key in ("input_type", "alternate_sign", "dtype"):
        delattr(model, key)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params() == FeatureHasher(1).get_params()
    x = restored.transform([Stream(), {"dog": 0.}])
    assert_array_equal(x.indptr, [0, 1, 1])
    assert_array_equal(x.data, [0.])


def test_generator_cannot_discard_stored_cancellation_by_changing_output():
    model = FeatureHasher(1)

    def rows():
        yield {"cat": 1., "dog": 1.}
        model.set_params(sparse_output=False)
        yield {"cat": -0.}

    counts = model.transform(rows())
    assert_array_equal(counts.indptr, [0, 1, 1])
    assert_array_equal(counts.data, [0.])
    assert isinstance(model.transform([{}]), np.ndarray)


@pytest.mark.parametrize("opts", [
    {"n_features": True}, {"n_features": 0}, {"n_features": 2**31},
    {"input_type": "pairs"}, {"alternate_sign": 1}, {"dtype": object},
])
def test_parameter_errors_precede_stream_consumption(opts):
    def rows():
        raise AssertionError("read the stream")
        yield {}

    with pytest.raises(ValueError):
        FeatureHasher(**opts).fit(rows())
    with pytest.raises(ValueError):
        FeatureHasher(**opts).transform(rows())


def test_bad_entries_stop_at_the_offending_row():
    model = FeatureHasher(7, input_type="pair")
    for pair in [(), iter(("missing",)), ("long", 1, 2), ("bad", np.nan)]:
        with pytest.raises(ValueError):
            model.transform([[pair]])
    with pytest.raises(TypeError, match="feature names"):
        model.transform([[(1, 2.)]])
    with pytest.raises(OverflowError):
        model.set_params(dtype=np.int8).transform([[("x", 256.)]])
    with pytest.raises(ValueError, match="single string"):
        model.set_params(input_type="string").transform([["first"], "bare row"])

    def broken():
        yield "valid"
        raise RuntimeError("source stopped")

    with pytest.raises(RuntimeError, match="source stopped"):
        model.transform([broken()])
    with pytest.raises(ValueError, match="empty sequence"):
        model.transform(iter(()))
