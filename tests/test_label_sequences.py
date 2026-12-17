"""One-shot target sequences, checked against the equivalent eager labels."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from sklearn import preprocessing

import sklearn_rust as rust


class Once:
    def __init__(self, values):
        self.values = values

    def __iter__(self):
        assert self.values is not None, "labels were requested twice"
        values, self.values = self.values, None
        return iter(values)


@pytest.mark.parametrize("name,sparse", [
    ("LabelEncoder", False), ("LabelBinarizer", False), ("LabelBinarizer", True),
])
@pytest.mark.parametrize("values", [
    np.array(["b", "a", "b", "a"]),
    np.array([9, -3, 9, 4], dtype=np.int16),
    np.array([2**64 - 1, 2**63 + 1, 0, 2**63], dtype=np.uint64),
])
def test_single_pass_target_sequences(name, sparse, values):
    kwargs = {"sparse_output": True} if sparse else {}
    ref = getattr(preprocessing, name)(**kwargs).fit(values)
    estimator = getattr(rust, name)
    model = estimator(**kwargs)
    first = model.fit_transform(Once(values))
    separate = estimator(**kwargs).fit(v for v in values)
    query = values[::-2]
    for fitted in (model, separate):
        assert_array_equal(fitted.classes_, ref.classes_, strict=True)
    for out, target in [(first, values), (separate.transform(iter(query)), query)]:
        expected = ref.transform(target)
        if sparse:
            assert out.format == "csr"
            assert_array_equal(out.indptr, expected.indptr)
            assert_array_equal(out.indices, expected.indices)
            assert_array_equal(out.data, expected.data)
        else:
            assert_array_equal(out, expected, strict=name == "LabelEncoder")
        assert_array_equal(model.inverse_transform(out), target, strict=True)


@pytest.mark.parametrize("estimator", [rust.LabelEncoder, rust.LabelBinarizer])
@pytest.mark.parametrize("keys", [
    ["ok", "ok\0", "ok\0\0"], [b"a", b"a\0", b"a\0\0"],
    [1, b"1", "1"], [2**63 + 1, b"\xff", "ø"],
])
def test_sequence_labels_keep_text_bytes_and_padding_distinct(estimator, keys):
    y = [keys[i] for i in [2, 0, 1, 0]]
    model = estimator()
    encoded = model.fit_transform(Once(y))
    assert model.classes_.tolist() == keys
    assert model.inverse_transform(encoded).tolist() == y
    assert_array_equal(model.transform(tuple(y[::-1])), encoded[::-1])


def test_binarizer_uses_the_same_labels_for_shape_and_encoding():
    class Source:
        def __init__(self):
            self.reads = 0

        def __array__(self, dtype=None, copy=None):
            self.reads += 1
            return np.array([3, 7, 3] if self.reads == 1 else [70, 30, 30], dtype=dtype)

    model = rust.LabelBinarizer()
    for encode in (model.fit_transform, model.transform):
        source = Source()
        assert_array_equal(encode(source), [[0], [1], [0]])
        assert_array_equal(model.classes_, [3, 7])
        assert source.reads == 1


def test_binarizer_treats_a_single_column_as_lossless_label_keys():
    keys = [2**63 + 1, b"\xff", "ø"]
    model = rust.LabelBinarizer(sparse_output=True).fit([[key] for key in keys])
    assert model.classes_.tolist() == keys
    encoded = model.transform(tuple((key,) for key in reversed(keys)))
    assert_array_equal(encoded.toarray(), np.eye(3)[::-1])
    assert model.inverse_transform(encoded).tolist() == keys[::-1]


@pytest.mark.parametrize("estimator", [rust.LabelEncoder, rust.LabelBinarizer])
@pytest.mark.parametrize("negative", [False, True])
def test_high_integer_labels_do_not_merge_before_encoding(estimator, negative):
    a = 2**63
    low = -1 if negative else 0
    values = [a + 2, low, a + 1, low]
    codes = [2, 0, 1, 0]
    expected = codes if estimator is rust.LabelEncoder else np.eye(3)[codes]
    for data in [values, iter(values)]:
        model = estimator()
        result = model.fit_transform(data)
        assert_array_equal(result, expected)
        assert model.classes_.tolist() == [low, a + 1, a + 2]
        assert model.inverse_transform(result).tolist() == values
        assert_array_equal(model.transform(iter([low, a + 2])), np.asarray(expected)[[1, 0]])
        if estimator is rust.LabelEncoder:
            with pytest.raises(ValueError, match="unseen"):
                model.transform(iter([low, a + 3]))
        else:
            assert_array_equal(model.transform(iter([low, a + 3]))[1], [0, 0, 0])
    binary = estimator().fit_transform(iter([a + 1, a + 2, a + 1]))
    assert_array_equal(binary.ravel(), [0, 1, 0])


@pytest.mark.parametrize("estimator", [rust.LabelEncoder, rust.LabelBinarizer])
def test_invalid_sequences_do_not_replace_the_vocabulary(estimator):
    model = estimator().fit(np.array([False, True]))
    before = model.transform([True, False])

    def broken():
        yield "first"
        raise RuntimeError("source failed")

    with pytest.raises(RuntimeError, match="source failed"):
        model.fit_transform(broken())
    for invalid in ["ab", b"ab", 3, iter([[1], [2]]), np.array(1)]:
        with pytest.raises(ValueError, match="1D"):
            model.fit_transform(invalid)
    assert_array_equal(model.classes_, np.array([False, True]), strict=True)
    assert_array_equal(model.transform([True, False]), before)


def test_empty_inputs_follow_the_estimator_contract():
    model = rust.LabelEncoder()
    assert_array_equal(model.fit_transform(iter(())), np.empty(0, dtype=np.intp), strict=True)
    assert model.classes_.size == 0
    assert model.inverse_transform([]).size == 0
    with pytest.raises(ValueError):
        model.transform(["unseen"])
    assert model.fit(["a"]).transform(iter(())).size == 0
    binary = rust.LabelBinarizer().fit([1, 2])
    for method in [binary.fit, binary.fit_transform, binary.transform]:
        with pytest.raises(ValueError):
            method(iter(()))
    assert_array_equal(binary.classes_, [1, 2])


def test_failed_sparse_encoding_keeps_the_last_complete_fit():
    model = rust.LabelBinarizer(neg_label=-1).fit(iter(["a", "b"]))
    before = model.transform(["b", "a"])
    model.set_params(sparse_output=True)
    with pytest.raises(ValueError, match="zero negative"):
        model.fit_transform(iter(["x", "y", "z"]))
    assert_array_equal(model.classes_, ["a", "b"])
    assert model.y_type_ == "binary"
    model.set_params(sparse_output=False)
    assert_array_equal(model.transform(["b", "a"]), before)


@pytest.mark.parametrize("storage", [np.asarray, sparse.coo_array, sparse.csr_matrix])
@pytest.mark.parametrize("options", [
    {}, dict(neg_label=-3, pos_label=0), dict(sparse_output=True, pos_label=4),
])
def test_binarizer_keeps_indicator_columns_including_absent_labels(storage, options, restore):
    # Two labels can occur together, and the last class never occurs at fit.
    y = storage([[1, 0, 1, 0], [0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    model = rust.LabelBinarizer(**options)
    ref = preprocessing.LabelBinarizer(**options)
    encoded, expected = model.fit_transform(y), ref.fit_transform(y)
    assert model.y_type_ == ref.y_type_ == "multilabel-indicator"
    assert model.sparse_input_ == ref.sparse_input_
    assert_array_equal(model.classes_, np.arange(4), strict=True)
    if model.sparse_output:
        assert sparse.isspmatrix_csr(encoded)
        encoded, expected = encoded.toarray(), expected.toarray()
    assert_array_equal(encoded, expected, strict=True)
    restored = restore(model)
    query = np.array([[0, 0, 1, 1], [0, 1, 0, 0]])
    scores = restored.transform(query)
    decoded = restored.inverse_transform(scores)
    if sparse.issparse(y):
        assert sparse.isspmatrix_csr(decoded)
        decoded = decoded.toarray()
    assert_array_equal(decoded, query, strict=True)


def test_sparse_indicator_inverse_counts_implicit_zeros_and_sums_duplicates():
    model = rust.LabelBinarizer().fit([[1, 1], [0, 0]])
    scores = sparse.csr_array(([.25, .25, -1., .75], [0, 0, 0, 1], [0, 2, 4]), shape=(2, 2))
    assert_array_equal(model.inverse_transform(scores), [[0, 0], [0, 1]])
    assert_array_equal(model.inverse_transform(scores, threshold=-.5), [[1, 1], [0, 1]])
    assert_array_equal(scores.data, [.25, .25, -1., .75])


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array, sparse.csc_matrix])
def test_indicator_inverse_keeps_scores_strictly_above_the_cutoff(storage):
    model = rust.LabelBinarizer().fit([[0, 1]])
    a = 2**53
    scores = storage(np.array([[a, a + 1], [a + 1, a + 2]], np.uint64))
    assert_array_equal(model.inverse_transform(scores, threshold=a), [[0, 1], [1, 1]])
    assert_array_equal(model.inverse_transform(scores, threshold=a + 1), [[0, 0], [0, 1]])
    half = storage(np.array([[.5, .25]], np.float32))
    below = np.nextafter(.5, 0.)
    assert_array_equal(model.inverse_transform(half, threshold=below), [[1, 0]])
    assert_array_equal(model.inverse_transform(half, threshold=.5), [[0, 0]])
    # The half-integer midpoint rounds up to the positive score in float64.
    model = rust.LabelBinarizer(neg_label=a + 1, pos_label=a + 2).fit([[0, 1]])
    assert_array_equal(model.inverse_transform(storage([[float(a), float(a + 2)]])), [[0, 1]])


@pytest.mark.parametrize("sparse_fit", [False, True])
def test_indicator_inverse_compares_the_exact_coordinate_sum(sparse_fit):
    model = rust.LabelBinarizer().fit(sparse.csr_array([[1, 0]]) if sparse_fit else [[1, 0]])
    big = float(2**54)
    for parts, threshold, expected in [
        ([big, 1., -big], .5, [1, 0]),
        ([big, -1., -big], -.5, [0, 1]),
        ([.5, np.nextafter(0., 1.)], .5, [1, 0]),
        (np.array([2**63, 2**63], np.uint64), 2**64 - 1, [1, 0]),
    ]:
        x = sparse.csr_matrix((parts, [0] * len(parts), [0, len(parts)]), shape=(1, 2))
        out = model.inverse_transform(x, threshold=threshold)
        assert sparse.isspmatrix_csr(out) == sparse_fit
        assert_array_equal(out.toarray() if sparse_fit else out, [expected])
        assert_array_equal(x.data, parts)


def test_indicator_encoding_preserves_integer_precision_and_checks_combined_values():
    y = np.array([[0, 1], [1, 0]], dtype=np.int8)
    for data in (y, sparse.coo_array(y)):
        assert_array_equal(rust.LabelBinarizer().fit_transform(data), y, strict=True)
    model = rust.LabelBinarizer(neg_label=2**53 + 1, pos_label=2**53 + 2)
    assert_array_equal(model.inverse_transform(model.fit_transform(y)), y)
    # The sum is 257, which would wrap to 1 in the input dtype.
    bad = sparse.csr_matrix((np.array([127, 127, 3], np.int8), [0, 0, 0], [0, 3]), shape=(1, 2))
    with pytest.raises(ValueError, match="zero or one"):
        model.fit(bad)


@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
def test_indicator_targets_are_checked_before_duplicate_sums_can_round_or_wrap(layout):
    def repeated(parts):
        zeros = np.zeros(len(parts), dtype=np.int32)
        if layout == "coo":
            return sparse.coo_array((parts, (zeros, zeros)), shape=(1, 2))
        if layout == "csr":
            return sparse.csr_matrix((parts, zeros, [0, len(parts)]), shape=(1, 2))
        return sparse.csc_array((parts, zeros, [0, len(parts), len(parts)]), shape=(1, 2))

    model = rust.LabelBinarizer(sparse_output=True)
    # The large readings cancel, leaving exactly one label.
    big = float(2**54)
    data = repeated([big, 1., -big])
    assert_array_equal(model.fit_transform(data).toarray(), [[1, 0]])
    for parts in ([True, True], [1., np.nextafter(0., 1.)],
                  np.array([2**63, 2**63, 1], dtype=np.uint64)):
        invalid = repeated(parts)
        for method in (model.fit, model.transform):
            with pytest.raises(ValueError, match="zero or one"):
                method(invalid)
            assert_array_equal(invalid.data, parts)
    assert_array_equal(model.transform(data).toarray(), [[1, 0]])
    assert_array_equal(data.data, [big, 1., -big])


def test_custom_indicator_values_are_not_cast_back_to_boolean_or_unsigned():
    # Storing the codes in the input dtype would turn both -2 and 3 into True.
    for dtype in (bool, np.uint64):
        y = np.eye(2, dtype=dtype)
        model = rust.LabelBinarizer(neg_label=-2, pos_label=3)
        assert_array_equal(model.fit_transform(y), [[3, -2], [-2, 3]])
        model.set_params(sparse_output=True, neg_label=0, pos_label=7)
        assert_array_equal(model.fit_transform(sparse.coo_array(y)).data, [7, 7])


def test_sparse_indicator_round_trip_scales_with_stored_entries(monkeypatch):
    y = sparse.eye(32_768, format="csr")

    def reject_dense(*args, **kwargs):
        pytest.fail("expanded a sparse indicator matrix")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", reject_dense)
    model = rust.LabelBinarizer(sparse_output=True)
    z = model.fit_transform(y)
    assert z.shape == y.shape and z.nnz == y.nnz
    out = model.inverse_transform(z, threshold=0.)
    assert sparse.isspmatrix_csr(out) and (out != y).nnz == 0


def test_bad_indicators_do_not_replace_fitted_labels_or_change_width():
    y = np.array([[1, 0], [0, 1], [1, 1]])
    model = rust.LabelBinarizer().fit(y)
    for invalid in (np.empty((0, 2)), y[:, :0], y + .5, y * 2, sparse.coo_matrix(y * np.nan)):
        with pytest.raises(ValueError):
            model.fit_transform(invalid)
    for invalid in (np.eye(3), sparse.csc_matrix(np.eye(3)), y[:, 0]):
        with pytest.raises(ValueError):
            model.transform(invalid)
        with pytest.raises(ValueError):
            model.inverse_transform(invalid)
    assert_array_equal(model.transform(y), y)
    model.fit(np.array([["red"], ["blue"], ["red"]]))
    assert model.y_type_ == "binary"
    assert_array_equal(model.inverse_transform(model.transform([["red"]])), ["red"])
    with pytest.raises(ValueError):
        model.transform(sparse.csr_matrix(y))
