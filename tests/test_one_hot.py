"""One name per retained indicator, in the order used by the fitted encoder."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import OneHotEncoder as Reference

from sklearn_rust import MultiLabelBinarizer, OneHotEncoder, OrdinalEncoder


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("drop", [None, "if_binary", "first"])
def test_names_and_drop_indices_match_one_hot_blocks(drop, sparse):
    x = np.array([["b", 5, "green"], ["a", 5, None], ["b", 5, np.nan]], dtype=object)
    opts = dict(drop=drop, sparse_output=sparse)
    model, ref = OneHotEncoder(**opts), Reference(**opts)
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    result, expected = model.fit_transform(x), ref.fit_transform(x)
    if sparse:
        assert result.format == "csr"
        result, expected = result.toarray(), expected.toarray()
    assert_array_equal(result, expected)
    if drop is None:
        assert model.drop_idx_ is None
    else:
        assert_array_equal(model.drop_idx_, ref.drop_idx_, strict=True)
    for names in (None, ["group", "constant", "color"]):
        actual = model.get_feature_names_out(names)
        assert_array_equal(actual, ref.get_feature_names_out(names), strict=True)
        assert actual.shape == (result.shape[1],)
    for bad in (["short"], [["one"], ["two"], ["three"]]):
        with pytest.raises(ValueError):
            model.get_feature_names_out(bad)
    model.set_params(drop="first" if drop is None else None)
    with pytest.raises(ValueError):
        model.fit([["broken"], ["wrong", "width"]])
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    model.fit(x)
    assert_array_equal(model.get_feature_names_out(), Reference(drop=model.drop).fit(x).get_feature_names_out())


def test_custom_names_receive_fitted_category_types_and_skip_dropped_values():
    def combine(feature, category):
        return f"{feature}:{type(category).__name__}:{category!s}"

    x = np.array([[.3, .7], [.1, .4], [.2, .4]], dtype=np.float32)
    options = dict(drop="if_binary", feature_name_combiner=combine)
    model = clone(OneHotEncoder(**options)).fit(x)
    ref = Reference(**options).fit(x)
    assert_array_equal(model.get_feature_names_out(["a", "b"]), ref.get_feature_names_out(["a", "b"]))
    model.set_params(feature_name_combiner="concat")
    assert_array_equal(model.get_feature_names_out(), ["x0_0.1", "x0_0.2", "x0_0.3", "x1_0.7"])
    for cls in (OneHotEncoder, Reference):
        with pytest.raises(ValueError, match="feature_name_combiner"):
            cls(feature_name_combiner="join").fit(x)
        with pytest.raises(TypeError, match="string"):
            cls(feature_name_combiner=lambda f, c: 0).fit(x).get_feature_names_out()


@pytest.mark.parametrize("declared", [False, True])
def test_names_follow_the_encoded_axis_after_report_edits_and_reload(restore, declared):
    x = np.array([[.2, .5], [.1, .5]], dtype=np.float32)
    levels = [[.1, .2, .3], [.5]] if declared else "auto"
    model = OneHotEncoder(categories=levels, drop="first").fit(x)
    model.categories_[0][:] = 77
    model.categories_.pop()
    model.n_features_in_ = 1
    saved = restore(model.set_params(categories="auto", drop=None))
    expected = ["x0_0.2", "x0_0.3"] if declared else ["x0_0.2"]
    assert saved.get_feature_names_out().tolist() == expected
    encoded = saved.transform(x)
    assert encoded.shape == (2, len(expected))
    assert_array_equal(saved.inverse_transform(encoded), x)


def test_name_combiner_sees_one_fitted_snapshot_and_must_name_each_retained_level():
    names = np.array(["color", "count"], dtype=object)
    model = OneHotEncoder().fit([["red", 1], ["green", 2]])

    def combine(name, value):
        if name == "feature":
            names[1] = "changed"
            model.fit([["replacement"]])
        return f"{name}:{value}"

    model.set_params(feature_name_combiner=combine)
    assert model.get_feature_names_out(names).tolist() == [
        "color:green", "color:red", "count:1", "count:2"]
    model.set_params(feature_name_combiner=lambda name, key: "probe" if key == "category" else [name])
    with pytest.raises(TypeError, match="string"):
        model.get_feature_names_out()


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.float32, bool])
@pytest.mark.parametrize("x", [
    np.array([[True, b"\xff", 2**64 - 1], [False, b"\x00", 2**64 - 2]], dtype=object),
    np.array([[1.03], [5.8]], dtype=np.float32),
    np.array([[0], [2**64 - 1], [2**64 - 2]], dtype=np.uint64),
])
def test_output_dtype_does_not_change_category_keys_or_names(sparse, dtype, x):
    opts = dict(sparse_output=sparse, dtype=dtype, drop="if_binary")
    model, ref = clone(OneHotEncoder(**opts)).fit(x), Reference(**opts).fit(x)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out(), strict=True)
    for a, b in zip(model.categories_, ref.categories_):
        assert_array_equal(a, b, strict=True)
    actual, expected = model.transform(x), ref.transform(x)
    assert actual.dtype == expected.dtype == dtype
    if sparse:
        actual, expected = actual.toarray(), expected.toarray()
    assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("sparse", [True, False])
def test_dropping_all_constants_keeps_rows_and_checks_unknown_values(sparse):
    x = [[1, 2], [1, 2], [1, 2]]
    for cls in (OneHotEncoder, Reference):
        model = cls(drop="first", sparse_output=sparse).fit(x)
        out = model.transform(x)
        assert out.shape == (3, 0)
        if sparse:
            assert out.format == "csr" and out.nnz == 0
        assert_array_equal(model.get_feature_names_out(), np.empty(0, dtype=object), strict=True)
        with pytest.raises(ValueError):
            model.transform([[1, 3]])
        with pytest.raises(ValueError):
            model.transform([[1]])


@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_zero_width_sparse_inverse_uses_the_fitted_baselines(layout):
    model = OneHotEncoder(drop="first", handle_unknown="ignore").fit([[b"a\0", 7]])
    z = model.transform([[b"a\0", 7], [b"b", 9], [b"a", 7]]).asformat(layout)
    model.set_params(drop=None, handle_unknown="error")
    assert z.shape == (3, 0) and z.nnz == 0
    assert model.inverse_transform(z).tolist() == [[b"a\0", 7]] * 3
    assert_array_equal(model.inverse_transform(z), model.inverse_transform(z.toarray()))
    with pytest.raises(ValueError):
        model.inverse_transform(z[:0])
    with pytest.raises(ValueError):
        OneHotEncoder().fit([[1]]).inverse_transform(z)


@pytest.mark.parametrize("cls,options", [
    (OrdinalEncoder, {}), (OneHotEncoder, dict(drop="first")),
    (OneHotEncoder, dict(drop="if_binary", sparse_output=False)),
])
def test_single_pass_fit_transform_uses_each_categorical_row_at_its_yield(cls, options):
    rows = [["b", 1, b"x"], ["a", 1, b"x\0"], ["b", 1, b"x\0"]]

    def source():
        work = []
        for row in rows:
            work[:] = row
            yield iter(work)
        work.clear()

    model = cls(**options)
    out = model.fit_transform(source())
    assert model.inverse_transform(out).tolist() == rows
    assert [c.tolist() for c in model.categories_] == [["a", "b"], [1], [b"x", b"x\0"]]
    expected = cls(**options).fit(rows).transform(rows)
    if hasattr(out, "tocsr"):
        assert_array_equal(out.indptr, expected.indptr)
        assert_array_equal(out.indices, expected.indices)
        out, expected = out.toarray(), expected.toarray()
    assert_array_equal(out, expected)


def test_failed_indicator_conversion_does_not_publish_the_new_vocabulary():
    model = OneHotEncoder(drop="first").fit([[1], [2]])
    with pytest.raises(ValueError, match="dtype"):
        model.set_params(dtype=np.float16, drop=None).fit_transform([[7], [8], [9]])
    assert model.categories_[0].tolist() == [1, 2]
    assert model.get_feature_names_out().tolist() == ["x0_2"]
    assert_array_equal(model.set_params(dtype=bool).transform([[2]]).toarray(), [[True]])


@pytest.mark.parametrize("cls", [OneHotEncoder, MultiLabelBinarizer])
@pytest.mark.parametrize("sparse", [True, False])
def test_indicator_inverse_checks_both_parts_of_a_complex_number(cls, sparse):
    rows = [[1], [2]]
    model = cls(sparse_output=sparse)
    indicators = model.fit_transform(rows).astype(np.complex64)
    assert_array_equal(model.inverse_transform(indicators), rows)
    if sparse:
        # Duplicate coordinates denote their sum. Do not change the input.
        from scipy.sparse import csr_matrix
        z = csr_matrix(([1 + 1j, -1j], [0, 0], [0, 2]), shape=(1, 2))
        assert_array_equal(model.inverse_transform(z), rows[:1])
        assert z.nnz == 2
        damaged = csr_matrix([[1, 1j]])
    else:
        damaged = np.array([[1 + 1j, 0]], dtype=object)
    with pytest.raises(ValueError, match="real"):
        model.inverse_transform(damaged)


@pytest.mark.parametrize("cls", [OneHotEncoder, MultiLabelBinarizer])
@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
def test_inverse_combines_duplicate_indicators_before_rounding(cls, layout):
    from scipy import sparse

    model = cls().fit([[1], [2]])

    def repeated(parts):
        col = np.zeros(len(parts), dtype=np.int32)
        if layout == "coo":
            return sparse.coo_matrix((parts, (col, col)), shape=(1, 2))
        if layout == "csr":
            return sparse.csr_matrix((parts, col, [0, len(parts)]), shape=(1, 2))
        return sparse.csc_matrix((parts, col, [0, len(parts), len(parts)]), shape=(1, 2))

    big = 2**54
    for parts in ([big + 1, -big], [float(big), 1., -float(big)]):
        x = repeated(parts)
        assert_array_equal(model.inverse_transform(x), [[1]])
        assert_array_equal(x.data, parts)
    for parts in ([big + 2, -big], [big * 1j, 1 + 1j, -big * 1j],
                  [1., np.nextafter(0., 1.)]):
        with pytest.raises(ValueError):
            model.inverse_transform(repeated(parts))


@pytest.mark.parametrize("cls", [OneHotEncoder, MultiLabelBinarizer])
def test_indicator_inverse_cannot_round_an_object_into_a_bit(cls):
    from decimal import Decimal
    from fractions import Fraction

    model = cls().fit([[1], [2]])
    for value in (Fraction(2**60 + 1, 2**60), Decimal("1.0000000000000000001"),
                  "1.0000000000000000001", b"1.0000000000000000001"):
        with pytest.raises(ValueError):
            model.inverse_transform(np.array([[value, 0j]], dtype=object))
    with pytest.raises(ValueError):
        model.inverse_transform([[Decimal("1e-400"), Decimal(1)]])
    valid = np.array([[Decimal("1.0"), 0j], [Fraction(0), "1e0"]], dtype=object)
    assert_array_equal(model.inverse_transform(valid), [[1], [2]])
