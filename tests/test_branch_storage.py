"""Storage counts are measured before summation, but weights see logical values."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse

from sklearn_rust import ColumnTransformer, FeatureUnion, FunctionTransformer


def _repeated(dtype, entries, fmt):
    # One repeated key and one explicitly stored zero per row.
    n = len(entries)
    raw = sparse.csr_array((np.array([*entries, 0] * 2, dtype=dtype),
                            [0] * n + [2] + [1] * n + [3], [0, n + 1, 2 * (n + 1)]),
                           shape=(2, 8))
    return raw.asformat(fmt)


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
@pytest.mark.parametrize("dtype, parts, total", [
    (bool, [True, True], 2),
    (np.int8, [100, 60], 160),
    (np.float32, [2**30, 1, -(2**30)], 1),
    (float, [2**60, 1, -(2**60)], 1),
    (float, [2**60, np.nan, -(2**60)], np.nan),
])
def test_density_counts_source_entries_including_repeats_and_zeros(fmt, dtype, parts, total):
    raw = _repeated(dtype, parts, fmt)
    before = raw.data.copy()
    x = np.zeros((2, 2))
    expected = np.zeros((2, 9))
    expected[[0, 1], [0, 1]] = total
    density = (len(parts) + 2) / 9  # Plus a stored zero and a dense zero.
    for cutoff in (density, np.nextafter(density, 1.)):
        model = ColumnTransformer([
            ("raw", FunctionTransformer(lambda _: raw), [0]),
            ("empty", FunctionTransformer(lambda a: a[:, :0]), [0]),
        ], remainder="passthrough", sparse_threshold=cutoff)
        for result in (model.fit_transform(x), model.transform(x)):
            assert sparse.issparse(result) == (cutoff > density)
            if sparse.issparse(result):
                assert result.format == "csr" and result.nnz == 4
                assert result.has_canonical_format
                result = result.toarray()
            assert_array_equal(result, expected)
        assert model.output_indices_["empty"] == slice(8, 8)
    assert_array_equal(raw.data, before)


@pytest.mark.parametrize("weight", [0, -2, .5])
@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
def test_union_weights_follow_coordinate_reduction(weight, fmt):
    limit = np.finfo(float).max
    raw = _repeated(float, [limit, 3., -limit], fmt)
    model = FeatureUnion([("sensor", FunctionTransformer(lambda _: raw)),
                          ("unchanged", "passthrough")], transformer_weights={"sensor": weight})
    x = np.array([[5.], [7.]])
    expected = np.zeros((2, 9))
    expected[[0, 1], [0, 1]] = 3 * weight
    expected[:, -1:] = x
    with np.errstate(over="raise", invalid="raise"):
        for z in (model.fit_transform(x), model.transform(x)):
            assert z.format == "csr" and z.nnz == 6
            assert_array_equal(z.toarray(), expected)


@pytest.mark.parametrize("kind", ["columns", "union"])
def test_sparse_join_preserves_neighboring_wide_values_and_fails_atomically_on_overflow(kind):
    key = 2**63 + 1
    raw = sparse.coo_matrix((np.array([key, 2, 3], dtype=np.uint64),
                             ([0, 0, 0], [1, 0, 0])), shape=(1, 4))
    step = FunctionTransformer(lambda _: raw)
    x = np.zeros((1, 1))
    if kind == "columns":
        model = ColumnTransformer([("ok", "passthrough", [0])]).fit(x)
        model.set_params(transformers=[("ids", step, [0])])
    else:
        model = FeatureUnion([("ok", "passthrough")]).fit(x)
        model.set_params(transformer_list=[("ids", step)])
    raw.data[1] = np.iinfo(np.uint64).max
    with pytest.raises(ValueError, match="64-bit"):
        model.fit_transform(x)
    assert_array_equal(model.transform(x), x)
    raw.data[1] = 2
    for result in (model.fit_transform(x), model.transform(x)):
        values = result.toarray() if sparse.issparse(result) else result
        assert values.tolist() == [[5, key, 0, 0]]


@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("weight", [0., 1.])
def test_even_a_zero_weight_branch_cannot_round_an_unweighted_id(sparse_input, weight):
    x = np.array([[2**63 + 1], [2**63 + 2]], dtype=np.uint64)
    raw = sparse.csc_array(x) if sparse_input else x
    model = FeatureUnion([("ids", "passthrough"),
                          ("empty", FunctionTransformer(lambda _: sparse.csr_matrix((2, 1))))],
                         transformer_weights={"empty": weight})
    for data in (x - 1, x):
        # Only the other branch is weighted. Its dtype can still change
        # the result of hstack even if it stores no entries at all.
        with pytest.raises(ValueError, match="ids.*integer precision"):
            model.fit_transform(sparse.csc_array(data) if sparse_input else data)
    safe = raw.copy()
    safe[:] = 2**63
    assert model.fit_transform(safe).toarray().tolist() == [[2**63, 0], [2**63, 0]]


@pytest.mark.parametrize("fmt", ["dense", "coo", "csr", "csc"])
@pytest.mark.parametrize("dtype, values, weight", [
    (np.int8, [80, -110], 2),
    (np.uint8, [80, 200], -2),
    (np.int8, [0, -1], 250),
    (np.uint64, [0, 2**63], -1),
    (np.int64, [0, -(2**63)], -1),
    (np.uint64, [2**63+1, 2**63+2], np.int64(1)),
    (np.int64, [2**53+1, -2**53-1], np.uint64(2)),
    (np.int8, [2, -3], 3),
])
def test_union_integer_weights_use_the_range_of_the_products(fmt, dtype, values, weight):
    x = np.array(values, dtype=dtype)[:, None]
    raw = x if fmt == "dense" else sparse.csr_array(x).asformat(fmt)
    model = FeatureUnion([("scaled", "passthrough")], transformer_weights={"scaled": weight})
    for z in (model.fit_transform(raw), model.transform(raw)):
        assert (z.toarray() if sparse.issparse(z) else z).tolist() == [[v * int(weight)] for v in values]
        if values == [2, -3]:
            assert z.dtype == (x * weight).dtype


def test_union_out_of_range_product_rejects_only_the_new_fit():
    x = sparse.csr_matrix([[2**63]], dtype=np.uint64)
    model = FeatureUnion([("key", "passthrough")]).fit(x)
    model.set_params(transformer_weights={"key": 2})
    with pytest.raises(ValueError, match="64-bit"):
        model.fit_transform(x)
    assert model.transform(x).toarray().tolist() == [[2**63]]


@pytest.mark.parametrize("source", ["callback", "passthrough"])
def test_union_captures_sequence_values_before_inferring_a_common_dtype(source):
    rows = [[2**53+1, .25], [2**53, .5]]
    step = "passthrough" if source == "passthrough" else FunctionTransformer(lambda _: rows)
    model = FeatureUnion([("readings", step)])
    for z in (model.fit_transform(rows), model.transform(rows)):
        assert z.tolist() == rows


def test_sparse_join_checks_boxed_ids_before_and_after_promoting_the_block():
    from sklearn_rust import OneHotEncoder

    key = 2**53
    model = ColumnTransformer([("x", OneHotEncoder(), [2])], remainder="passthrough",
                              sparse_threshold=1.)
    rows = [[key, .25, "red"], [-1, .75, "blue"]]
    assert model.fit_transform(rows).toarray().tolist() == [[0, 1, key, .25], [1, 0, -1, .75]]
    for extra in (.25, -1, np.int16(7)):
        with pytest.raises(ValueError, match="remainder.*lose integer precision"):
            model.transform([[key+1, extra, "red"]])
    assert model.transform(rows).toarray()[0, 2] == key


def test_column_and_union_differ_on_an_active_empty_sparse_branch():
    x = np.arange(3.)[:, None]
    empty = FunctionTransformer(lambda a: sparse.csr_matrix((len(a), 0)))
    for branches in ([("empty", empty)], [("empty", empty), ("raw", "passthrough")]):
        columns = ColumnTransformer([(name, step, [0]) for name, step in branches], sparse_threshold=1.)
        union = FeatureUnion(branches, transformer_weights={"empty": 0.})
        a, b = columns.fit_transform(x), union.fit_transform(x)
        assert not sparse.issparse(a) and b.format == "csr"
        assert_array_equal(a, b.toarray())
