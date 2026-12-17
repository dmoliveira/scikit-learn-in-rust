"""Frequency groups are fitted per field, before selecting a baseline."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn import preprocessing as reference
from sklearn.base import clone

import sklearn_rust as rust


ENCODERS = [rust.OneHotEncoder, rust.OrdinalEncoder]
POOL = "infrequent_sklearn"


def same_cells(actual, expected):
    assert actual.shape == expected.shape
    for a, b in zip(actual.flat, expected.flat):
        assert_array_equal(a, b)


@pytest.mark.parametrize("encoder", ENCODERS)
@pytest.mark.parametrize("options", [
    dict(max_categories=1), dict(max_categories=3), dict(max_categories=5),
    dict(min_frequency=2), dict(min_frequency=.25), dict(min_frequency=.5, max_categories=2),
])
def test_tied_counts_preserve_declared_order_and_exact_ids(encoder, options):
    top = 2**64 - 1
    ids = [top - i for i in [1, 2, 0, 4, 3]]
    # Position 3 has no training rows; position 4 is last among four equal counts.
    x = np.array([[ids[i]] for i in [2, 0, 4, 0, 1, 2, 1, 4]], dtype=object)
    q = np.array([[i] for i in ids + [0]], dtype=object)
    special = (dict(handle_unknown="infrequent_if_exist") if encoder is rust.OneHotEncoder
               else dict(handle_unknown="use_encoded_value", unknown_value=-1))
    opts = dict(categories=[ids], **special, **options)
    model = clone(encoder(**opts)).fit(x)
    ref = getattr(reference, encoder.__name__)(**opts).fit(x)
    assert_array_equal(model.categories_[0], ids)
    assert_array_equal(model.infrequent_categories_[0], ref.infrequent_categories_[0])
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    z, expected = model.transform(q), ref.transform(q)
    if encoder is rust.OneHotEncoder:
        assert z.shape == expected.shape
        assert_array_equal(z.indptr, expected.indptr)
        assert_array_equal(z.indices, expected.indices)
        assert_array_equal(z.data, expected.data)
    else:
        assert_array_equal(z, expected)
    same_cells(model.inverse_transform(z), ref.inverse_transform(expected))


@pytest.mark.parametrize("policy", ["warn", "ignore", "infrequent_if_exist"])
@pytest.mark.parametrize("drop", ["first", "if_binary", ["b", "y"], None])
def test_unknown_warning_reports_actual_outcome_per_column(policy, drop, restore):
    opts = dict(min_frequency=2, handle_unknown=policy, drop=drop)
    train = [["a", "z"], ["b", "x"], ["a", "x"], ["b", "y"], ["b", "y"]]
    query = [["a", "?"], ["?", "x"], ["b", "z"], ["?", "?"]]
    ref = reference.OneHotEncoder(**opts).fit(train)
    model = rust.OneHotEncoder(**opts).fit(train)
    # Constructor mutations after fit must not change a fitted drop or fallback.
    model.set_params(drop=None, min_frequency=None, handle_unknown="error")
    saved = restore(model)
    assert saved.infrequent_categories_[0] is None
    assert_array_equal(saved.infrequent_categories_[1], ["z"])
    assert_array_equal(saved.drop_idx_, ref.drop_idx_)
    assert_array_equal(saved.get_feature_names_out(), ref.get_feature_names_out())
    with warnings.catch_warnings(record=True) as actual:
        z = saved.transform(query)
    with warnings.catch_warnings(record=True) as expected:
        other = ref.transform(query)
    assert [str(w.message) for w in actual] == [str(w.message) for w in expected]
    assert_array_equal(z.toarray(), other.toarray())
    same_cells(saved.inverse_transform(z), ref.inverse_transform(other))
    assert_array_equal(saved.set_params(sparse_output=False).transform(train),
                       ref.transform(train).toarray())


@pytest.mark.parametrize("dtype", [object, np.float32, np.float64])
def test_missing_is_never_pooled_by_ordinal_even_when_it_is_rare(dtype, restore):
    x = np.array([[3.], [3.], [1.], [2.], [np.nan]], dtype=dtype)
    q = np.array([[1.], [np.nan], [3.], [0.]], dtype=dtype)
    opts = dict(min_frequency=2, unknown_value=2, encoded_missing_value=3,
                handle_unknown="use_encoded_value", dtype=np.int32)
    model = restore(rust.OrdinalEncoder(**opts).fit(x))
    ref = reference.OrdinalEncoder(**opts).fit(x)
    assert_array_equal(model.infrequent_categories_[0], [1., 2.])
    assert_array_equal(model.transform(q), ref.transform(q), strict=True)
    # Raw positions are not compact codes. In particular the old NaN
    # position is outside the grouped vocabulary after two levels merge.
    codes = np.array([[3], [2], [1], [0]], dtype=np.int32)
    decoded = model.inverse_transform(codes)
    assert np.isnan(decoded[0, 0])
    assert decoded[1:, 0].tolist() == [None, POOL, 3.]
    assert_array_equal(codes[:, 0], [3, 2, 1, 0])
    for option in (dict(encoded_missing_value=1), dict(unknown_value=1)):
        with pytest.raises(ValueError):
            model.set_params(**option).fit(x)
        assert_array_equal(model.transform(q), [[1], [3], [0], [2]])


@pytest.mark.parametrize("encoder", ENCODERS)
def test_absent_levels_count_zero_and_undeclared_rows_still_affect_the_denominator(encoder):
    x = np.array([["yes"], ["yes"], ["other"], ["other"]], dtype=object)
    special = (dict(handle_unknown="ignore") if encoder is rust.OneHotEncoder
               else dict(handle_unknown="use_encoded_value", unknown_value=-1))
    model = encoder(categories=[["yes", "no"]], **special)
    assert not hasattr(model.fit(x), "infrequent_categories_")
    assert_array_equal(model.set_params(min_frequency=.5).fit(x).infrequent_categories_[0], ["no"])
    assert_array_equal(model.set_params(min_frequency=np.nextafter(.5, 1.)).fit(x)
                       .infrequent_categories_[0], ["yes", "no"])
    model.set_params(min_frequency=None, max_categories=3).fit(x)
    assert model.infrequent_categories_ == [None]
    model.set_params(max_categories=None).fit(x)
    assert not hasattr(model, "infrequent_categories_")


@pytest.mark.parametrize("encoder", ENCODERS)
def test_invalid_grouping_does_not_publish_a_new_order(encoder):
    x = [[1], [2], [1]]
    model = encoder(min_frequency=2).fit(x)
    original = model._model
    for key, invalid in [("min_frequency", [0, -1, .0, 1., np.nan, np.inf, True, "1"]),
                         ("max_categories", [0, -1, .5, 2., True, "2"])]:
        for value in invalid:
            with pytest.raises(ValueError, match=key):
                model.set_params(**{key: value}).fit_transform([[5], [6]])
            assert model._model is original
            assert_array_equal(model.infrequent_categories_[0], [2])
        model.set_params(**{key: None})


def test_drop_is_applied_after_grouping_and_still_references_the_original_category(restore):
    x = [[1, "east"], [2, "west"], [3, "east"], [3, "west"], [3, "east"]]
    opts = dict(min_frequency=2, drop=[3, "west"], handle_unknown="infrequent_if_exist")
    model = restore(rust.OneHotEncoder(**opts).fit(x))
    assert_array_equal(model.drop_idx_, [2, 1])
    assert_array_equal(model.get_feature_names_out(), ["x0_infrequent_sklearn", "x1_east"])
    with pytest.raises(ValueError, match="infrequent"):
        model.set_params(drop=[1, "east"]).fit(x)
    with pytest.raises(ValueError, match="not found"):
        model.set_params(drop=[3, "absent"]).fit(x)
    with pytest.warns(UserWarning, match="infrequent category"):
        z = model.transform([[0, "east"], [3, "west"]])
    assert_array_equal(z.toarray(), [[1, 1], [0, 0]])
    assert model.inverse_transform(z).tolist() == [[POOL, "east"], [3, "west"]]


def test_column_inverse_tracks_actual_loss_not_the_display_name(restore):
    rows = np.array([[POOL, None], [POOL, None], ["a", "x"], ["b", "y"]], dtype=object)
    model = rust.ColumnTransformer([
        ("group", rust.OneHotEncoder(min_frequency=2, handle_unknown="infrequent_if_exist"),
         [0, 1]),
    ], sparse_threshold=1.)
    model = restore(model.fit(rows))
    z = model.transform(np.array([[POOL, None], ["a", "other"], ["new", None]], dtype=object))
    assert z.format == "csr"
    with pytest.raises(ValueError, match="infrequent"):
        model.inverse_transform(z)
    part = model.inverse_transform(z, partial=True)
    assert part.values.tolist() == [[POOL, None], [None, None], [None, None]]
    assert part.missing.tolist() == [[False, False], [True, True], [True, False]]


def test_fully_pooled_zero_width_field_retains_row_count_and_reports_loss():
    model = rust.OneHotEncoder(max_categories=1, drop="first").fit([["L"], ["S"]])
    assert model.drop_idx_.tolist() == [0]
    assert not model.get_feature_names_out().size
    z = model.transform([["S"], ["L"]])
    assert z.shape == (2, 0)
    assert model.inverse_transform(z).tolist() == [[POOL], [POOL]]
    columns = rust.ColumnTransformer([
        ("zero", model, [0]), ("visible", rust.OneHotEncoder(), [1])
    ], sparse_threshold=1.)
    z = columns.fit_transform([["L", "east"], ["S", "west"]])
    assert z.format == "csr"
    partial = columns.inverse_transform(z, partial=True)
    assert partial.values.tolist() == [[None, "east"], [None, "west"]]
    assert partial.missing.tolist() == [[True, False], [True, False]]


def test_grouped_fit_transform_can_roll_back_a_warning_promoted_to_error():
    model = rust.OneHotEncoder(min_frequency=2, handle_unknown="warn")
    model.fit([["M"], ["S"], ["M"]])
    model.set_params(categories=[["S", "L"]])
    with warnings.catch_warnings(), pytest.raises(UserWarning, match="infrequent category"):
        warnings.simplefilter("error", UserWarning)
        model.fit_transform([["S"], ["XXL"]])
    assert_array_equal(model.categories_[0], ["M", "S"])
    assert_array_equal(model.infrequent_categories_[0], ["S"])
    assert_array_equal(model.transform([["M"], ["S"]]).toarray(), np.eye(2))


def test_malformed_grouped_ordinal_checkpoint_cannot_relabel_a_saved_code():
    # These are small unsigned category positions in the CBOR membership list.
    model = rust.OrdinalEncoder(min_frequency=2).fit([[0], [1], [2], [2]])
    loader, (version, cls, record) = model._model.__reduce__()
    members = b"infrequent\x81\x82\x00\x01"
    assert record.count(members) == 1
    with pytest.raises(ValueError):
        loader(version, cls, record.replace(members, b"infrequent\x81\x80"))
    for invalid in [b"\x01\x00", b"\x00\x00", b"\x00\x03"]:
        with pytest.raises(ValueError):
            loader(version, cls, record.replace(members, members[:-2] + invalid))
