"""Column identities are dictionary keys, not necessarily their display names."""
from collections import OrderedDict, UserDict

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust

sp = pytest.importorskip("scipy.sparse")
ref = pytest.importorskip("sklearn.feature_extraction").DictVectorizer


def dense(x):
    return x.toarray() if sp.issparse(x) else x


def same_readings(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    if sp.issparse(expected):
        assert actual.has_canonical_format
        assert_array_equal(actual.indptr, expected.indptr)
        assert_array_equal(actual.indices, expected.indices)
        assert_array_equal(actual.data, expected.data)
    else:
        assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("sparse", [True, False])
def test_adjacent_integer_readings_survive_both_lookup_paths(dtype, sparse, restore):
    lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    rows = [{"z": hi, "b": 2**53 + 1, "a": 2**53, "low": lo}, {}, {"b": 0}]
    model, reference = [cls(dtype=dtype, sparse=sparse) for cls in (rust.DictVectorizer, ref)]
    same_readings(model.fit_transform(rows), reference.fit_transform(rows))
    # Fewer rows than keys: search the sorted vocabulary. With a larger
    # batch the borrowed index must find exactly the same columns.
    for query in [rows[:1], tuple(rows * 3)]:
        same_readings(model.transform(query), reference.transform(query))
    model.fit(rows).restrict([3, 1, 0], indices=True)
    reference.restrict([3, 1, 0], indices=True)
    queries = [{"a": dtype(hi), "z": 2**53, "b": 2**53 + 1, "low": 10**400}, {}]
    saved = restore(model)
    for query in [queries, iter(queries)]:
        same_readings(saved.transform(query), reference.transform(queries))
    row, empty = saved.inverse_transform(saved.transform(queries))
    assert int(row["a"]) == hi and int(row["b"]) - int(row["z"]) == 1
    assert isinstance(row["b"], dtype) and empty == {}


@pytest.mark.parametrize("dtype", [np.int64, np.uint64, np.int8, np.uint8])
@pytest.mark.parametrize("sparse", [True, False])
def test_integer_tag_collisions_round_before_summing_and_wrap_only_at_the_output(dtype, sparse):
    limit = np.iinfo(dtype)
    wide = 2**53 + 1 if limit.bits == 64 else 9
    # The reference stores repeated tags separately. Compare against the
    # canonical sum, including an explicit zero when unsigned counts wrap.
    rows = [{1: wide, "1": limit.max, "tag=x": limit.max, "tag": ["x"]},
            {"tag": ["x", "x"], "tag=x": -1.75 if limit.min < 0 else 1.75}, {}]
    model, reference = [cls(dtype=dtype, sparse=sparse, sort=False) for cls in (rust.DictVectorizer, ref)]
    expected = reference.fit_transform(rows)
    if sparse:
        expected.sum_duplicates()
    actual = model.fit_transform(iter(rows))
    same_readings(actual, expected)
    same_readings(model.transform(rows), expected)
    assert model.feature_names_ == [1, "1", "tag=x"]
    assert int(dense(actual)[0, 2]) == limit.min
    model.restrict([2, 0], indices=True)
    assert_array_equal(dense(model.transform({1: wide, "1": 10**400, "tag": "x"})),
                       np.array([[1, wide]], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.int64, np.uint64, np.int8, np.uint8])
def test_fit_does_not_cast_and_failed_integer_refits_keep_the_old_dictionary(dtype):
    model = rust.DictVectorizer(dtype=dtype).fit([{"keep": 10**400}])
    assert model.transform({"drop": 10**400}).nnz == 0
    for bad in [np.iinfo(dtype).max + 1, np.iinfo(dtype).min - 1]:
        with pytest.raises(OverflowError):
            model.fit_transform([{"new": 1}, {"new": bad}])
        with pytest.raises(OverflowError):
            model.transform({"keep": bad})
        assert model.feature_names_ == ["keep"]
        assert_array_equal(model.transform({"keep": 7}).data, [7])


@pytest.mark.parametrize("sparse", [False, True])
def test_zero_dimensional_readings_are_consumed_before_the_buffer_is_refilled(sparse):
    def records():
        count = np.array(0, dtype=np.uint64)
        color = np.array("red", dtype="U4")
        for value, tag in [(2**64 - 1, "red"), (2**53 + 1, "blue")]:
            count[()], color[()] = value, tag
            yield {"count": count, "color": color}

    model = rust.DictVectorizer(sparse=sparse, dtype=np.uint64, sort=False)
    expected = np.array([[2**64 - 1, 1, 0], [2**53 + 1, 0, 1]], np.uint64)
    assert_array_equal(dense(model.fit_transform(records())), expected, strict=True)
    assert model.feature_names_ == ["count", "color=red", "color=blue"]
    model.fit(records())
    assert_array_equal(dense(model.transform(records())), expected, strict=True)
    unknown = np.array(10**400, dtype=object)
    assert_array_equal(dense(model.transform({"unknown": unknown})), [[0, 0, 0]])
    with pytest.raises(OverflowError):
        model.fit_transform([{"new": unknown}])
    assert_array_equal(dense(model.transform(records())), expected, strict=True)


def test_fit_never_converts_custom_numbers_or_consumes_a_tag_twice():
    calls = []

    class Reading(int):
        def __float__(self):
            calls.append(self)
            return 2.5

    model = rust.DictVectorizer().fit([{"a": Reading(1)}, {"b": iter(["x", "x"])}])
    assert model.feature_names_ == ["a", "b=x"] and calls == []
    result = model.transform([{"a": Reading(3)}, {"b": iter(["x", "x"])}])
    assert_array_equal(result.toarray(), [[2.5, 0.], [0., 2.]])
    assert calls == [3]


@pytest.mark.parametrize("sparse", [True, False])
def test_display_names_can_collide_before_and_after_selection(sparse, restore):
    rows = [{1: 2, "1": 3, "0": -1, (2, 3): 7}, {1: 0, "1": 4}, {}]
    query = [{1: 5, "1": 6, "2": 91, (2, 3): 3}, {}, {"0": 8, 0: 10}]
    actual = rust.DictVectorizer(sparse=sparse, sort=False)
    expected = ref(sparse=sparse, sort=False)
    z = actual.fit_transform(iter(rows))
    assert_array_equal(dense(z), dense(expected.fit_transform(rows)))
    assert actual.feature_names_ == [1, "1", "0", (2, 3)]
    assert actual.vocabulary_ == expected.vocabulary_
    assert_array_equal(actual.get_feature_names_out(), ["1", "1", "0", "(2, 3)"])
    assert actual.inverse_transform(z) == expected.inverse_transform(z)
    saved = restore(actual)
    assert saved.restrict(iter([3, 1, 0]), indices=True) is saved
    expected.restrict([3, 1, 0], indices=True)
    for model in [saved, restore(saved)]:
        z = model.transform(query)
        assert_array_equal(dense(z), dense(expected.transform(query)))
        assert model.vocabulary_ == expected.vocabulary_
        assert model.inverse_transform(z) == expected.inverse_transform(z)
        assert not hasattr(model, "n_features_in_")
    saved.restrict([False, True, True])
    assert saved.feature_names_ == ["1", 1]
    assert_array_equal(dense(saved.transform(query)), [[6, 5], [0, 0], [0, 0]])
    assert actual.feature_names_ == [1, "1", "0", (2, 3)]


def test_numeric_sort_and_unknown_key_identity_survive_refits():
    keys = [2**53 + 1, 2**53, 10, 2]
    rows = [dict(zip(keys, [1., 2., 3., 4.]))]
    model = rust.DictVectorizer(sparse=False).fit(rows)
    assert model.feature_names_ == sorted(keys)
    assert_array_equal(model.transform(rows), [[4, 3, 2, 1]])
    assert_array_equal(model.transform({"2": 1., "0": 4.}), [[0, 0, 0, 0]])
    with pytest.raises(TypeError):
        model.fit_transform([{1: 5, "1": 6}])
    assert_array_equal(model.transform(rows), [[4, 3, 2, 1]])
    model.fit([{"2": 3}])
    assert_array_equal(model.transform([{2: 4}, {"2": 7}]), [[0], [7]])


def test_interned_columns_keep_their_numeric_order_past_ten_keys():
    cases = [{i: i + 1} for i in reversed(range(13))]
    cases.append({"00": 101, "12": 102})
    model = rust.DictVectorizer(sort=False)
    z = model.fit_transform(iter(cases))
    assert model._columns is None
    expected = ref(sort=False).fit_transform(cases)
    assert_array_equal(z.toarray(), expected.toarray())
    assert model.inverse_transform(z) == cases
    model.fit(iter(cases)).restrict((i % 2 == 0 for i in range(15)))
    assert_array_equal(model.transform(cases).toarray(), expected[:, ::2].toarray())


def test_each_record_and_tag_iterator_is_finished_before_the_next_yield():
    def records():
        tags = []
        row = UserDict()
        for i in [1, 3, 0]:
            tags[:] = ["fog"] * i
            row["tag"] = iter(tags)
            row["height"] = i
            yield row

    model = rust.DictVectorizer(sort=False, dtype=np.float32)
    x = model.fit_transform(records())
    assert model.feature_names_ == ["tag=fog", "height"]
    assert_array_equal(x.toarray(), [[1, 1], [3, 3], [0, 0]])
    assert_array_equal(model.transform(records()).toarray(), x.toarray())
    assert_array_equal(x.indptr, [0, 2, 4, 5])
    for matrix in [x, x.tocsc(), x.tocoo(), x.toarray()]:
        decoded = model.inverse_transform(matrix, dict_type=OrderedDict)
        assert all(isinstance(row, OrderedDict) for row in decoded)
        assert list(decoded[0]) == ["tag=fog", "height"]
        assert isinstance(decoded[0]["height"], np.float32)
        assert decoded == [{"tag=fog": 1., "height": 1.}, {"tag=fog": 3., "height": 3.}, {}]


@pytest.mark.parametrize("sparse", [False, True])
def test_stream_keeps_the_initial_order_separator_and_reading_type(sparse):
    model = rust.DictVectorizer(sort=False, sparse=sparse, separator=":", dtype=np.uint64)

    def records():
        yield {"z": 2**53 + 1}
        model.set_params(sort=True, sparse=not sparse, separator="=", dtype=np.float32)
        yield {"tag": ["x", "x"], "a": 3}

    x = model.fit_transform(records())
    assert model.feature_names_ == ["z", "tag:x", "a"]
    assert sp.issparse(x) == sparse
    assert_array_equal(dense(x), np.array([[2**53 + 1, 0, 0], [0, 2, 3]], np.uint64), strict=True)
    next_x = model.transform({"tag": "x", "a": 4})
    assert sp.issparse(next_x) != sparse
    assert_array_equal(dense(next_x), np.array([[0, 0, 4]], np.float32), strict=True)


def test_refit_during_query_only_changes_later_queries():
    model = rust.DictVectorizer(sort=False).fit([{"z": 1, "a": 2}])

    def records():
        yield {"a": 3}
        model.fit([{1: 0, "1": 0}])
        yield {"z": 4, 1: 5}

    assert_array_equal(model.transform(records()).toarray(), [[0, 3], [4, 0]])
    assert_array_equal(model.transform({1: 6, "1": 7}).toarray(), [[6, 7]])


def test_selection_keeps_the_key_map_that_its_indices_refer_to(restore):
    model = rust.DictVectorizer(sort=False).fit([{1: 1, "1": 2, "z": 3}])

    def columns():
        yield 2
        model.fit([{"new": 0}])
        yield 0

    model.restrict(columns(), indices=True)
    assert model.feature_names_ == ["z", 1]
    saved = restore(model)
    assert_array_equal(saved.transform({1: 4, "1": 5, "z": 6}).toarray(), [[6, 4]])


@pytest.mark.parametrize("key", ["a", 1])
def test_public_reports_cannot_relabel_a_query_or_its_inverse(key, restore):
    model = rust.DictVectorizer(sort=False).fit([{key: 1, "tag": "x"}])

    def make_row():
        model.feature_names_.reverse()
        model.vocabulary_.clear()
        return OrderedDict()

    row, = model.inverse_transform([[4, 2]], dict_type=make_row)
    assert list(row.items()) == [(key, 4), ("tag=x", 2)]
    saved = restore(model)
    assert_array_equal(saved.get_feature_names_out(), [str(key), "tag=x"])
    assert_array_equal(saved.transform(iter([{key: 7, "tag": "x"}])).toarray(), [[7, 1]])
    saved.restrict([1], indices=True)
    assert saved.inverse_transform([[2]]) == [{"tag=x": 2}]


def test_inverse_coalesces_privately_and_preserves_exact_input_values():
    model = rust.DictVectorizer().fit([{"a": 0, "b": 2, "c": -1}])
    x = sp.csr_matrix(([3., -0., 5., -3., 4.], [2, 0, 1, 2, 1], [0, 4, 4, 5]), shape=(3, 3))
    before = [v.tobytes() for v in (x.indptr, x.indices, x.data)]
    assert model.inverse_transform(x) == [{"b": 5.}, {}, {"b": 4.}]
    assert before == [v.tobytes() for v in (x.indptr, x.indices, x.data)]
    assert not x.has_canonical_format
    wide = np.array([[2**53 + 1, 0, 2**53]], dtype=np.int64)
    for matrix in [wide, sp.csr_array(wide)]:
        row, = model.inverse_transform(matrix)
        assert int(row["a"]) == 2**53 + 1 and int(row["c"]) == 2**53
    for bad in [x[:, :2], [[np.nan, 1., 2.]], sp.coo_matrix([[1., np.inf, 2.]]),
                [[1j, 2, 3]], np.ones(3), np.ones((0, 3))]:
        with pytest.raises(ValueError):
            model.inverse_transform(bad)


def test_selection_errors_leave_the_model_usable_and_an_empty_selection_is_valid():
    model = rust.DictVectorizer(sort=False).fit([{"z": 1, "a": 2, "b": 3}])
    for support, indices in [([0, 3], True), ([0, 1, 0], True), ([False], False), ([[True]], False)]:
        with pytest.raises((IndexError, ValueError)):
            model.restrict(support, indices=indices)
        assert_array_equal(model.transform({"b": 4, "z": 5}).toarray(), [[5, 0, 4]])
    model.restrict([False, False, False])
    assert model.transform([{}, {"z": 5}]).shape == (2, 0)
    assert model.feature_names_ == [] and model.vocabulary_ == {}


def test_select_before_dense_transform_and_inverse_before_any_dense_conversion():
    class SparseOnly(sp.csr_matrix):
        def toarray(self, *args, **kwargs):
            raise AssertionError("inverse should only inspect stored coordinates")

    n = 32_768
    rows = [{f"sensor{i:05}": -float(i)} for i in range(n)]
    model = rust.DictVectorizer(sort=False)
    encoded = model.fit_transform(rows)
    assert encoded.nnz == n and np.signbit(encoded.data[0])
    recovered = model.inverse_transform(SparseOnly(encoded))
    assert recovered[0] == {} and recovered[1:] == rows[1:]
    model.restrict([n - 1, 0], indices=True)
    assert len(model._model.vocabulary()) == 2
    sparse = model.transform(rows)
    assert sparse.nnz == 2 and np.signbit(sparse.data[0])
    result = model.set_params(sparse=False).transform(rows)
    assert result.shape == (n, 2)
    assert np.signbit(result[0, 1])
    assert_array_equal(result, sparse.toarray())
    assert_array_equal(result[-1], [1 - n, 0])


def test_input_tags_follow_the_first_active_mapping_step():
    from sklearn.utils import get_tags

    model = rust.DictVectorizer()
    pipe = rust.Pipeline([("skip", "passthrough"), ("read", model)])
    for step in [model, pipe]:
        tags = get_tags(step).input_tags
        assert tags.dict and not tags.two_d_array and not tags.string
    pipe.fit([{"city": "Oslo"}, {}])
    assert not hasattr(pipe, "n_features_in_")
    assert_array_equal(pipe.get_feature_names_out(), ["city=Oslo"])
    pipe.set_params(read=rust.CountVectorizer())
    assert not get_tags(pipe).input_tags.dict
