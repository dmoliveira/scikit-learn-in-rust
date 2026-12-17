"""A category can have a code, or be the baseline, without a training row."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn import preprocessing as reference
from sklearn.base import clone

import sklearn_rust as rust


ENCODERS = [rust.OrdinalEncoder, rust.OneHotEncoder]


def same_cells(actual, expected):
    assert actual.shape == expected.shape
    for a, b in zip(actual.flat, expected.flat):
        assert_array_equal(a, b)


@pytest.mark.parametrize("encoder", ENCODERS)
@pytest.mark.parametrize("x,levels,query", [
    (np.array([["M"], ["L"]]), [("small", "M", "L")], [["small"], ["L"]]),
    (np.array([["b"], ["a"]], dtype="S2"), [["b", "c", "a"]], [[b"c"], [b"b"]]),
    (np.array([[1], [3]], dtype=np.uint16), [[1, 2, 3]], [[2], [1]]),
    (np.array([[2**64 - 1]], dtype=np.uint64),
     [[2**64 - 3, 2**64 - 2, 2**64 - 1]], np.array([[2**64 - 2], [2**64 - 3]], dtype=np.uint64)),
    (np.array([[3], [1]], dtype=object), [[3, 2, 1]], np.array([[1], [3], [2]], dtype=object)),
    (np.array([[1.1], [2.1]], dtype=np.float32), [[1.1, 1.8, 2.1]],
     np.array([[2.1], [1.8]], dtype=np.float32)),
])
def test_vocabulary_order_and_precision_survive_clone_and_query(encoder, x, levels, query):
    source = encoder(categories=levels)
    model = clone(source)
    ref = getattr(reference, encoder.__name__)(categories=levels)
    assert source.categories is levels and model.categories is not levels
    # In particular ("small", "M", "L") must not add a "small" estimator.
    assert model.get_params().keys() == model.get_params(deep=False).keys()
    assert model.get_params()["categories"] == ref.get_params()["categories"]
    assert model.__sklearn_tags__().input_tags.categorical
    model.fit(x)
    ref.fit(x)
    assert_array_equal(model.categories_[0], ref.categories_[0], strict=True)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out(), strict=True)
    z, expected = model.transform(query), ref.transform(query)
    if encoder is rust.OneHotEncoder:
        assert_array_equal(z.indptr, expected.indptr)
        assert_array_equal(z.indices, expected.indices)
        assert_array_equal(z.data, expected.data)
    else:
        assert_array_equal(z, expected, strict=True)
    same_cells(model.inverse_transform(z), ref.inverse_transform(expected))


@pytest.mark.parametrize("encoder", ENCODERS)
@pytest.mark.parametrize("dtype,keys", [
    (np.float16, [2**11, 2**11 + 1]),
    (np.float32, [2**24, np.int64(2**24 + 1)]),
    (np.float64, [float(2**53), np.uint64(2**53 + 1)]),
    (np.int16, [1, 1.25, 2**64 - 1]),
    (np.uint64, [0, np.bool_(True), 2**64 - 1]),
    ("S1", [b"a", b"a\0", b"ab"]),
    (object, [b"a", b"\xff", b"a\0"]),
])
def test_absent_keys_need_not_fit_training_storage(restore, encoder, dtype, keys):
    train = np.array([[keys[0]]], dtype=dtype)
    model = encoder(categories=[keys])
    model.fit_transform(train)
    model = restore(model)
    expected = [v.item() if isinstance(v, np.generic) else v for v in keys]
    query = [[v] for v in reversed(expected)]
    z = model.transform(query)
    if encoder is rust.OneHotEncoder:
        assert_array_equal(z.toarray(), np.eye(len(keys))[::-1])
        assert model.get_feature_names_out().tolist() == [f"x0_{v}" for v in expected]
    else:
        assert_array_equal(z[:, 0], np.arange(len(keys))[::-1])
    for values in (model.categories_[0].tolist(), model.inverse_transform(z)[::-1, 0].tolist()):
        assert values == expected
        assert list(map(type, values)) == list(map(type, expected))


@pytest.mark.parametrize("encoder", ENCODERS)
def test_an_unrepresentable_declaration_cannot_approve_its_rounded_neighbor(encoder):
    low = 2**53
    train = np.array([[float(low)]])
    model = encoder().fit(train)
    original = model._model
    with pytest.raises(ValueError, match="unknown"):
        model.set_params(categories=[[low + 1]]).fit_transform(train)
    with pytest.raises(ValueError, match="Unsorted"):
        model.set_params(categories=[[np.uint64(low + 1), float(low)]]).fit(train)
    assert model._model is original
    assert_array_equal(model.inverse_transform(model.transform(train)), train)


@pytest.mark.parametrize("encoder", [*ENCODERS, rust.TargetEncoder])
@pytest.mark.parametrize("dtype,bits", [(np.float16, 11), (np.float32, 24),
                                        (np.float32, 1024), (np.float64, 16384)])
def test_exact_integer_fallback_does_not_change_the_precision_of_float_levels(encoder, dtype, bits):
    absent = 2**bits + 1
    x = np.array([[.1], [.2]] * 2, dtype=dtype)
    levels = [-absent, .1, .2, absent, absent + 1]
    model = encoder(categories=[levels])
    query = [[absent + 1], [-absent], [absent]]
    if encoder is rust.TargetEncoder:
        model.set_params(target_type="continuous", smooth=0.).fit(x, [0., 10., 2., 8.])
        assert_array_equal(model.transform(x)[:, 0], [1., 9., 1., 9.])
        assert_array_equal(model.transform(query)[:, 0], [5., 5., 5.])
    else:
        z = model.fit_transform(x)
        assert_array_equal(model.inverse_transform(z), x)
        assert model.inverse_transform(model.transform(query)).tolist() == query
    assert model.categories_[0].tolist() == [-absent, *x[:2, 0].tolist(), absent, absent + 1]


@pytest.mark.parametrize("encoder", [*ENCODERS, rust.TargetEncoder])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("extra", [None, True, np.bool_(False)])
def test_mixed_declarations_keep_float_hits_and_literal_representatives(encoder, dtype, extra):
    x = np.array([[.1], [.2]] * 2, dtype=dtype)
    levels = [extra, .1, .2] if extra is not None and not extra else [.1, .2, extra]
    model = encoder(categories=[levels])
    if encoder is rust.TargetEncoder:
        model.set_params(target_type="continuous", smooth=0., cv=2, shuffle=False)
        assert_array_equal(model.fit_transform(x, [0., 10., 2., 8.])[:, 0], [2., 8., 0., 10.])
        assert_array_equal(model.transform(x)[:, 0], [1., 9., 1., 9.])
    else:
        model.set_params(min_frequency=2)
        if encoder is rust.OneHotEncoder:
            model.set_params(drop=[.2], handle_unknown="infrequent_if_exist")
        else:
            model.set_params(handle_unknown="use_encoded_value", unknown_value=-1)
        z = model.fit_transform(x)
        assert_array_equal(model.inverse_transform(z), x)
        assert model.infrequent_categories_[0].tolist() == [extra]
    assert model.categories_[0].dtype == object
    assert model.categories_[0][levels.index(extra)] is (None if extra is None else bool(extra))


def test_declared_missing_is_separate_from_none_and_unknown_on_an_integer_fit():
    model = rust.OrdinalEncoder(categories=[[1, None, np.nan], [2, 3]],
                                handle_unknown="use_encoded_value", unknown_value=-1,
                                encoded_missing_value=-2)
    model.fit(np.array([[1, 2]], dtype=np.uint16))
    z = model.transform([[None, np.nan], [np.nan, 3], [0, 2]])
    assert_array_equal(z, [[1, -1], [-2, 1], [-1, 0]])
    same_cells(model.inverse_transform(z), np.array([[None, None], [np.nan, 3], [None, 2]], object))


@pytest.mark.parametrize("drop", [None, "first", "if_binary"])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("policy", ["warn", "ignore", "infrequent_if_exist"])
def test_dropped_and_unseen_both_give_zero_but_only_unseen_warns(drop, sparse, policy):
    train = [["M", "east"], ["L", "east"]]
    query = [["S", "west"], ["L", "north"], ["XL", "east"], ["XL", "north"]]
    options = dict(categories=[["S", "M", "L"], ["west", "east"]], drop=drop,
                   sparse_output=sparse, handle_unknown=policy)
    model = rust.OneHotEncoder(**options).fit(train)
    ref = reference.OneHotEncoder(**options).fit(train)
    assert_array_equal(model.drop_idx_, ref.drop_idx_)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.transform(query[:1])
    with warnings.catch_warnings(record=True) as actual:
        z = model.transform(query)
    with warnings.catch_warnings(record=True) as expected:
        other = ref.transform(query)
    assert [str(w.message) for w in actual] == [str(w.message) for w in expected]
    assert len(actual) == int(policy == "warn" or drop is not None)
    if sparse:
        assert z.has_canonical_format
        assert_array_equal(z.toarray(), other.toarray())
    else:
        assert_array_equal(z, other)
    same_cells(model.inverse_transform(z), ref.inverse_transform(other))


@pytest.mark.parametrize("encoder", ENCODERS)
def test_invalid_refit_cannot_publish_a_partial_vocabulary(encoder):
    train = [[1, 2], [2, 1]]
    model = encoder(categories=[[1, 2], [1, 2]]).fit(train)
    original = model._model
    for invalid in ("bad", [], [[1, 2]], [[1, 2], []], [[1], [1, 2]], [[1, 2], [2, 1]],
                    [[1, 2], [1, 2, 2]], [[1, 2], [[1], [2]]]):
        model.set_params(categories=invalid)
        with pytest.raises(ValueError):
            model.fit(train)
        assert model._model is original
    for bad in ([np.nan, "a"], ["a", np.nan, np.nan], ["a", None, "a"]):
        with pytest.raises(ValueError):
            model.set_params(categories=[bad]).fit([["a"]])
        assert model._model is original
    assert model.n_features_in_ == 2
    assert_array_equal(model.inverse_transform(model.transform(train)), train)


@pytest.mark.parametrize("encoder", ENCODERS)
def test_missing_values_do_not_allow_mixed_key_families_or_equal_numeric_keys(encoder):
    x = np.array([[1]], dtype=object)
    for cls in (encoder, getattr(reference, encoder.__name__)):
        with pytest.raises(TypeError):
            cls(categories=[[1, None, "1", np.nan]]).fit(x)
        for duplicate in ([True, None, 1], [2**53, 1, float(2**53)], [0., 1, -0.]):
            with pytest.raises(ValueError, match="duplicate"):
                cls(categories=[duplicate]).fit(x)


@pytest.mark.parametrize("encoder", ENCODERS)
def test_fit_transform_materializes_the_input_only_once(encoder):
    rows = [["M", 1], ["L", 2]]
    levels = [["S", "M", "L"], [2, 1]]
    actual = encoder(categories=levels).fit_transform(iter(rows))
    expected = getattr(reference, encoder.__name__)(categories=levels).fit_transform(rows)
    if encoder is rust.OneHotEncoder:
        actual, expected = actual.toarray(), expected.toarray()
    assert_array_equal(actual, expected)


def test_warning_as_error_does_not_publish_new_fitted_categories():
    model = rust.OneHotEncoder(categories=[["M", "L"]], handle_unknown="warn").fit([["M"]])
    model.set_params(categories=[["S", "M", "L"]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="columns \\[0\\]"):
            model.fit_transform([["XL"]])
    assert_array_equal(model.get_feature_names_out(), ["x0_M", "x0_L"])
    assert_array_equal(model.transform([["M"]]).toarray(), [[1, 0]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, object])
def test_a_declared_nan_is_not_an_unseen_nan(dtype):
    train = np.array([[3., 1.], [1., 3.]], dtype=dtype)
    query = np.array([[np.nan, np.nan], [2., 2.], [4., 3.]], dtype=dtype)
    opts = dict(categories=[[1., 2., 3., np.nan], [1., 2., 3.]],
                encoded_missing_value=-2, handle_unknown="use_encoded_value", unknown_value=-1)
    model = rust.OrdinalEncoder(**opts).fit(train)
    ref = reference.OrdinalEncoder(**opts).fit(train)
    codes = model.transform(query)
    assert_array_equal(codes, [[-2., -1.], [1., 1.], [-1., 2.]])
    assert_array_equal(codes, ref.transform(query))
    same_cells(model.inverse_transform(codes), ref.inverse_transform(codes.copy()))
    for conflict in (dict(unknown_value=2), dict(encoded_missing_value=2)):
        with pytest.raises(ValueError):
            model.set_params(**conflict).fit(train)
        assert_array_equal(model.transform(query), codes)


@pytest.mark.parametrize("encoder", ENCODERS)
def test_reload_keeps_absent_levels_exact_ids_none_and_nan(restore, encoder):
    top = 2**64 - 1
    train = np.array([["red", top], [None, top - 1]], dtype=object)
    levels = [[None, "red", "blue", np.nan], [top, top - 2, top - 1]]
    query = np.array([["blue", top - 2], [np.nan, top], [None, top - 1], ["?", 0]], dtype=object)
    opts = (dict(handle_unknown="ignore") if encoder is rust.OneHotEncoder else
            dict(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2))
    model = encoder(categories=levels, **opts).fit(train)
    levels[0][2] = "changed"
    model.set_params(categories="auto", handle_unknown="error")
    saved = restore(model)
    assert saved.categories_[0][2] == "blue"
    z = saved.transform(query)
    if encoder is rust.OneHotEncoder:
        assert_array_equal(z.indptr, [0, 2, 4, 6, 6])
        assert_array_equal(z.indices, [2, 5, 3, 4, 0, 6])
    else:
        assert_array_equal(z, [[2, 1], [-2, 0], [0, 2], [-1, -1]])
    decoded = saved.inverse_transform(z)
    same_cells(decoded[:3], query[:3])
    assert decoded[3].tolist() == [None, None]


def test_fully_dropped_schema_still_validates_and_decodes_sparse_rows():
    model = rust.OneHotEncoder(categories=[["fixed"], ["west"]], drop="first",
                               handle_unknown="ignore").fit([["other", "west"]])
    with pytest.warns(UserWarning, match="columns \\[1\\]"):
        z = model.transform([["fixed", "west"], ["fixed", "east"]])
    assert z.shape == (2, 0) and z.nnz == 0
    assert model.inverse_transform(z).tolist() == [["fixed", "west"]] * 2


def test_old_cbor_vocabulary_cannot_silently_switch_to_declared_order():
    native = rust._native
    a, b = b"\xa1dTextaa", b"\xa1dTextab"
    codes = b"\xf6\xf9\xc0\x00"
    legacy = b"\xa1eMixed\x83\x81\x82"
    declared = b"\xa1hDeclared\x83\x81\x82"
    load = lambda record: native._restore_fitted(1, native.OrdinalEnc, record)
    assert load(legacy + a + b + codes).categories() == [["a", "b"]]
    assert load(declared + b + a + codes).categories() == [["b", "a"]]
    for invalid in [legacy + b + a + codes, declared + b + b + codes,
                    declared + b"cNan" + a + codes]:
        with pytest.raises(ValueError):
            load(invalid)
