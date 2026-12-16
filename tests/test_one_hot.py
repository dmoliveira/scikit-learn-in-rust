"""One name per retained indicator, in the order used by the fitted encoder."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import OneHotEncoder as Reference

from sklearn_rust import OneHotEncoder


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


def test_older_checkpoint_uses_the_fitted_drop_policy_and_default_output_options(restore):
    x = np.array([[True, b"b"], [False, b"a"], [True, b"c"]], dtype=object)
    model = OneHotEncoder(drop="if_binary").fit(x)
    model.set_params(drop="first")
    # Earlier wrappers stored neither option. The fitted drop policy is in the native state.
    del model.dtype, model.feature_name_combiner
    saved = restore(model)
    template = clone(saved)
    assert template.dtype == np.float64 and template.feature_name_combiner == "concat"
    indices = saved.drop_idx_
    assert_array_equal(indices, np.array([0, None], dtype=object), strict=True)
    indices[1] = 0
    assert_array_equal(saved.get_feature_names_out(), ["x0_True", "x1_b'a'", "x1_b'b'", "x1_b'c'"])
    assert_array_equal(saved.transform(x).toarray(), model.transform(x).toarray(), strict=True)
    saved.fit(x)
    assert_array_equal(saved.drop_idx_, [0, 0])
    assert_array_equal(model.drop_idx_, [0, None])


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
