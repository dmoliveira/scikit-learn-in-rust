"""One-shot target sequences, checked against the equivalent eager labels."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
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


@pytest.mark.parametrize("sparse", [False, True])
def test_multilabel_declaration_keeps_absent_columns_without_reading_training_rows(sparse):
    classes = ["west", "absent", "east", "north"]
    rows = [["north", "west", "west"], [], ["east"], [], ["north", "east"]]
    expected = preprocessing.MultiLabelBinarizer(classes=classes).fit_transform(rows)
    source = Once([Once(row) for row in rows])
    model = rust.MultiLabelBinarizer(classes=classes, sparse_output=sparse).fit(source)
    for actual in (model.transform(source), model.fit_transform(Once([Once(row) for row in rows]))):
        if sparse:
            assert actual.has_canonical_format
            assert_array_equal(actual.indptr, [0, 2, 2, 3, 3, 5])
            assert_array_equal(actual.indices, [0, 3, 2, 2, 3])
        assert_array_equal(actual.toarray() if sparse else actual, expected)
    assert model.inverse_transform(expected) == [("west", "north"), (), ("east",), (), ("east", "north")]
    assert model.inverse_transform(model.transform([["new"], [], ["absent"]])) == [(), (), ("absent",)]


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("classes, rows, width", [
    (None, [], 0), (None, [[], [], []], 0), ([], [["unknown"], []], 0), (["x", "y"], [], 2),
])
def test_multilabel_empty_axes_retain_every_row_and_the_fitted_width(classes, rows, width, sparse):
    model = rust.MultiLabelBinarizer(classes=classes, sparse_output=sparse)
    z = model.fit_transform(iter(rows))
    assert z.shape == (len(rows), width)
    if sparse:
        assert_array_equal(z.indptr, np.zeros(len(rows) + 1))
        z = z.tocsc()
    assert model.inverse_transform(z) == [()] * len(rows)
    assert model.transform(iter(())).shape == (0, width)
    assert model.inverse_transform(model.transform([[], ["unknown"]])) == [(), ()]
    with pytest.raises(ValueError):
        model.inverse_transform(np.empty((0, width + 1)))


def test_multilabel_declaration_errors_and_failed_rows_preserve_the_last_axis():
    model = rust.MultiLabelBinarizer(classes=["z", "a"]).fit(None)
    for bad in [["a", "b", "a"], [True, 1], [1, 1.], [[1], [2]], "ab", {"z", "a"}, iter([1, 2])]:
        with pytest.raises(ValueError):
            model.set_params(classes=bad).fit_transform(Once([["a"]]))

    def faulty():
        yield [7]
        raise RuntimeError("lost the next row")

    with pytest.raises(RuntimeError, match="next row"):
        model.set_params(classes=[7, 6, 5]).fit_transform(faulty())
    assert model.classes_.tolist() == ["z", "a"]
    assert model.inverse_transform(model.transform([["a", "z"]])) == [("z", "a")]


@pytest.mark.parametrize("classes", [None, [2.5, 4, -2]])
def test_multilabel_public_axis_and_inverse_keep_the_same_numeric_representatives(classes):
    model = rust.MultiLabelBinarizer(classes=classes).fit([[2.5, 4, -2]])
    expected = classes or [-2, 2.5, 4]
    for values in [model.classes_.tolist(), model.inverse_transform([[1, 1, 1]])[0]]:
        assert list(values) == expected
        assert list(map(type, values)) == list(map(type, expected))
