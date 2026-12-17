"""A column belongs to its declared label, even if no example activates it."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.base import clone
from sklearn.preprocessing import MultiLabelBinarizer as Reference
from sklearn.utils import get_tags

from sklearn_rust import MultiLabelBinarizer


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("combined", [False, True])
def test_declared_order_never_replays_a_row(sparse, combined):
    classes = ["wind", "snow", "rain"]
    rows = [["rain", "wind", "rain"], [], ["wind"]]
    model = MultiLabelBinarizer(classes=classes, sparse_output=sparse)
    assert model.get_params()["classes"] is classes
    expected = Reference(classes=classes, sparse_output=sparse).fit_transform(rows)
    consumed = []

    def stream():
        buffer = []
        for i, row in enumerate(rows):
            consumed.append(i)
            buffer[:] = row
            yield iter(buffer)

    source = stream()
    if combined:
        actual = model.fit_transform(source)
    else:
        assert model.fit(source) is model
        assert not consumed
        actual = model.transform(source)
    assert consumed == [0, 1, 2]
    assert_array_equal(model.classes_, classes)
    assert actual.dtype == expected.dtype
    if sparse:
        assert actual.format == "csr" and actual.has_canonical_format
        assert_array_equal(actual.indptr, [0, 2, 2, 3])
        assert_array_equal(actual.indices, [0, 2, 0])
        assert_array_equal(actual.toarray(), expected.toarray())
    else:
        assert_array_equal(actual, expected)
    assert model.inverse_transform(actual) == [("wind", "rain"), (), ("wind",)]
    classes.reverse()
    assert model.inverse_transform(actual)[-1] == ("wind",)
    assert model.fit(None).inverse_transform(actual)[-1] == ("rain",)


@pytest.mark.parametrize("classes", [None, [2, 3, 1]])
def test_unknown_warning_is_once_per_batch_in_lexical_order(classes):
    rows = [[2, 11, 11], [4, 1, 11], []]
    ref = Reference(classes=classes).fit([[2, 1, 3]])
    model = MultiLabelBinarizer(classes=classes).fit([[2, 1, 3]])
    with pytest.warns(UserWarning) as expected:
        z = ref.transform(rows)
    with pytest.warns(UserWarning) as actual:
        assert_array_equal(model.transform(iter(rows)), z)
    assert len(expected) == len(actual) == 1
    assert str(actual[0].message) == str(expected[0].message)


def test_bad_declaration_or_failed_transform_cannot_replace_the_previous_order():
    model = MultiLabelBinarizer(classes=[7, 3]).fit(None)

    def unreadable():
        raise RuntimeError("unexpected target access")
        yield

    for duplicate in ([True, 4, 1], [0, -0.], [2**53, 1, float(2**53)], [("a", 1)] * 2):
        model.set_params(classes=duplicate)
        with pytest.raises(ValueError, match="duplicate classes"):
            model.fit_transform(unreadable())
    model.set_params(classes=[3, 7, 8])
    with pytest.raises(RuntimeError, match="unexpected target access"):
        model.fit_transform(unreadable())
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="unknown class"):
            model.fit_transform([[3, 9]])
    assert_array_equal(model.classes_, [7, 3])
    assert_array_equal(model.transform([[7]]), [[1, 0]])
    assert_array_equal(model.fit_transform([[7]]), [[0, 1, 0]])


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("classes", [[], None, ["rain"]])
@pytest.mark.parametrize("rows", [[], [[], []]])
def test_empty_axes_keep_the_declared_width(sparse, classes, rows):
    model = MultiLabelBinarizer(classes=classes, sparse_output=sparse)
    expected = Reference(classes=classes, sparse_output=sparse).fit_transform(rows)
    actual = model.fit_transform(iter(rows))
    assert actual.shape == expected.shape
    assert model.inverse_transform(actual) == [()] * len(rows)
    assert model.transform([]).shape == (0, len(classes or []))
    if not classes:
        with pytest.warns(UserWarning, match="unknown class"):
            assert model.transform([["new"]]).shape == (1, 0)


def test_tuple_names_are_atomic_for_cloning_discovery_and_queries():
    classes = [("wind", 7), ("rain", 1)]
    model = MultiLabelBinarizer(classes=classes)
    assert model.get_params() == Reference(classes=classes).get_params()
    with pytest.raises(ValueError):
        model.set_params(wind=5)
    cloned = clone(model)
    assert cloned.classes == classes and cloned.classes is not classes
    z = cloned.fit_transform([[classes[1]], [classes[0], classes[0]]])
    assert cloned.classes_.shape == (2,)
    assert cloned.classes_.tolist() == classes
    assert cloned.inverse_transform(z) == [(classes[1],), (classes[0],)]
    with pytest.warns(UserWarning):
        assert_array_equal(cloned.transform([[str(classes[1])]]), [[0, 0]])
    tags = get_tags(cloned)
    assert not tags.input_tags.two_d_array and tags.target_tags.two_d_labels


@pytest.mark.parametrize("sparse", [False, True])
def test_saved_vocabulary_keeps_adjacent_ids_and_constructor_separate(restore, sparse):
    low = float(2**53)
    high = 2**53 + 1
    classes = [high, 2**64 - 1, low, ("tag", high), -1, b"\xff\x00"]
    model = MultiLabelBinarizer(classes=classes.copy(), sparse_output=sparse).fit(None)
    model.set_params(classes=["future"])
    restored = restore(model)
    assert restored.classes == ["future"]
    assert restored.classes_.tolist() == classes
    query = [[value] for value in classes]
    result = restored.transform(iter(query))
    assert_array_equal(result.toarray() if sparse else result, np.eye(len(classes)))
    assert restored.inverse_transform(result) == [(v,) for v in classes]
    restored.fit(None)
    assert restored.classes_.tolist() == ["future"]
    assert model.classes_.tolist() == classes


def test_large_sparse_declaration_only_materializes_positives():
    # More than 2**32 logical cells, one active column per nonempty row.
    width, count = 131_073, 32_769
    model = MultiLabelBinarizer(classes=range(width, 0, -1), sparse_output=True)
    out = model.fit_transform([] if i % 3 == 0 else [i, i] for i in range(count))
    assert out.shape == (count, width)
    active = np.flatnonzero(np.arange(count) % 3)
    assert out.nnz == len(active)
    assert_array_equal(out.indices, width - active)
    assert model.inverse_transform(out) == [() if i % 3 == 0 else (i,) for i in range(count)]
