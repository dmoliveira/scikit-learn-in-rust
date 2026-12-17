"""Categorical keys, fitted field names and row identities must not alias."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from sklearn import config_context
from sklearn.base import clone

import sklearn_rust as rust
from sklearn_rust._base import _fresh_estimator


ENCODERS = [rust.OrdinalEncoder, rust.OneHotEncoder]


@pytest.mark.parametrize("encoder", ENCODERS)
def test_integer_boundaries_and_mixed_float_queries_survive_reload(encoder, restore):
    # Even decimal conversion is unsuitable for the last key: it exceeds
    # CPython's default digit limit. The reference here is integer ordering.
    n = 1 << 120
    keys = [-n - 1, -n, -(2**63) - 1, -(2**63), 0, 2**64 - 1, 2**64, n, n + 1, 1 << 16384]
    x = np.array(keys[::-1], dtype=object)[:, None]
    model = restore(encoder().fit(x))
    assert model.categories_[0].tolist() == keys
    encoded = model.transform([[float(n)], [-n - 1], [float(-n)], [n + 1], [keys[-1]]])
    if encoder is rust.OneHotEncoder:
        assert_array_equal(encoded.indptr, np.arange(6))
        assert_array_equal(encoded.indices, [7, 0, 1, 8, 9])
    else:
        assert_array_equal(encoded[:, 0], [7, 0, 1, 8, 9])
    assert model.inverse_transform(encoded)[:, 0].tolist() == [n, -n - 1, -n, n + 1, keys[-1]]
    with pytest.raises(ValueError, match="duplicate"):
        model.set_params(categories=[[n, float(n)]]).fit(x)
    assert model.categories_[0].tolist() == keys


def test_only_exact_integer_queries_can_match_a_float_key():
    n = 1 << 1000
    x = np.array([[-float(n)], [.5], [float(n)]])
    for data in (x, x.astype(object)):
        model = rust.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(data)
        q = [[n - 1], [n], [n + 1], [-n], [-n + 1], [n << 500], [-(n << 500)]]
        assert_array_equal(model.transform(q)[:, 0], [-1, 2, -1, 0, -1, -1, -1])


@pytest.mark.parametrize("encoder", ENCODERS)
@pytest.mark.parametrize("small", [1, 1.0])
def test_absent_wide_ids_do_not_inherit_a_small_training_dtype(encoder, small):
    n = 1 << 90
    model = encoder(categories=[[1, n, n + 1]]).fit([[small]])
    assert model.categories_[0].tolist() == [1, n, n + 1]
    z = model.transform([[n + 1], [n]])
    assert model.inverse_transform(z).tolist() == [[n + 1], [n]]


def test_shared_label_keys_keep_wide_tuple_members_and_detect_noncanonical_records(restore):
    n = 1 << 64
    labels = [n, n + 1, -n, ("part", n + 1)]
    model = restore(rust.MultiLabelBinarizer(classes=labels).fit(None))
    assert model.inverse_transform(model.transform([labels[::-1]])) == [tuple(labels)]
    ordinal = rust.OrdinalEncoder().fit([[n]])
    load, (version, cls, record) = ordinal._model.__reduce__()
    # A wide key stores sign and little-endian base-2^32 digits. Even a
    # singleton vocabulary must reject a short integer under the wide tag.
    wide = b"dWide\x82\x01\x83\x00\x00\x01"
    assert record.count(wide) == 1
    with pytest.raises(ValueError):
        load(version, cls, record.replace(wide, b"dWide\x82\x01\x81\x01"))


@pytest.mark.parametrize("encoder", ENCODERS)
def test_bad_rows_and_sparse_categories_fail_before_refitting(encoder):
    model = encoder().fit([[1], [2]])
    before = model._model
    for bad in (iter(["AB", "BA"]), [1, 2], np.arange(2)):
        with pytest.raises(ValueError, match="Expected 2D array, got 1D"):
            model.fit_transform(bad)
    methods = [model.fit, model.fit_transform, model.transform]
    if encoder is rust.OrdinalEncoder:
        methods.append(model.inverse_transform)
    for method in methods:
        with pytest.raises(TypeError, match="dense data is required"):
            method(sparse.csr_array([[1]]))
    assert model._model is before


def test_sparse_inverse_identifies_the_failing_field_without_expanding_the_matrix():
    width, rows = 65_537, 4097
    model = rust.OneHotEncoder(categories=[[0, 1], range(width)]).fit([[0, 0]])
    # Only two stored entries per row. A dense indicator matrix would take 2 GiB.
    data = np.ones((rows, 2))
    data[[3, 4001], 1] = [0., -0.]
    bad = sparse.csr_matrix((data.ravel(), np.tile([0, width + 1], rows),
                             np.arange(0, rows * 2 + 1, 2)), shape=(rows, width + 2))
    with pytest.raises(ValueError, match=r"Samples \[3 4001\].*all zeros in feature 1"):
        model.inverse_transform(bad)
    assert bad.nnz == rows * 2
    with pytest.raises(ValueError, match=r"Samples \[0 1 2 3 4 5 6 7 8 9 …\]"):
        model.inverse_transform(sparse.csr_array(bad.shape))


@pytest.mark.parametrize("encoder", ENCODERS)
def test_frame_output_tracks_the_query_index_and_each_input_dtype(encoder, restore):
    pd = pytest.importorskip("pandas")
    n = 1 << 90
    top = 2**64 - 1
    x = pd.DataFrame({"item": np.array([top, top - 1, top], dtype=np.uint64),
                      "size": ["L", "S", "L"], "mass": np.array([.1, .2, .3], dtype=np.float32),
                      "order": np.array([n, n + 1, n + 2], dtype=object)},
                     index=pd.Index([82, 79, 82], name="receipt"))
    opts = dict(sparse_output=False) if encoder is rust.OneHotEncoder else {}
    model = encoder(**opts).set_output(transform="pandas")
    z = model.fit_transform(x)
    assert [c.dtype for c in model.categories_] == ["uint64", "object", "float32", "object"]
    assert z.index.equals(x.index)
    assert_array_equal(z.columns, model.get_feature_names_out())
    assert_array_equal(model.feature_names_in_, x.columns)
    assert_array_equal(model.inverse_transform(z), x.to_numpy(dtype=object))
    model = restore(model)
    query = x.iloc[[1, 0]].copy()
    query.index = pd.Index([12, 10], name="new")
    out = model.transform(query)
    assert out.index.equals(query.index) and out.index.name == "new"
    assert_array_equal(out.to_numpy(), z.to_numpy()[[1, 0]])
    for clone_fn in (clone, _fresh_estimator):
        fresh = clone_fn(model)
        assert not hasattr(fresh, "feature_names_in_")
        pd.testing.assert_frame_equal(fresh.fit_transform(x), z)
        fresh.set_output(transform="default")
        assert isinstance(fresh.transform(x), np.ndarray)
    with pytest.raises(ValueError, match="same order"):
        model.transform(x.iloc[:, ::-1])
    with pytest.raises(ValueError, match="feature_names_in_"):
        model.get_feature_names_out(x.columns[::-1])
    model.fit([[1], [2]])
    assert not hasattr(model, "feature_names_in_")
    assert model.transform([[1]]).columns[0].startswith("x0")


def test_frame_output_is_transactional_even_if_a_new_label_breaks_the_combiner():
    pd = pytest.importorskip("pandas")

    def combine(field, label):
        if field == "new":
            raise RuntimeError("no display name")
        return f"{field}:{label}"

    model = rust.OneHotEncoder(sparse_output=False, feature_name_combiner=combine,
                               min_frequency=2, drop="if_binary").set_output(transform="pandas")
    x = pd.DataFrame({"old": [2, 1, 2, 3]})
    z = model.fit_transform(x)
    assert z.columns.tolist() == ["old:infrequent_sklearn"]
    with pytest.raises(RuntimeError, match="no display name"):
        model.fit_transform(pd.DataFrame({"new": [4, 4, 5]}))
    pd.testing.assert_frame_equal(model.transform(x), z)
    assert model.feature_names_in_.tolist() == ["old"]
    model.set_params(sparse_output=True)
    with pytest.raises(ValueError, match="sparse_output=False"):
        model.fit_transform(x.rename(columns={"old": "other"}))
    assert model.feature_names_in_.tolist() == ["old"]


def test_global_output_is_overridable_and_preserves_a_zero_width_index():
    pd = pytest.importorskip("pandas")
    x = pd.DataFrame({"constant": [1, 1]}, index=[9, 5])
    model = rust.OneHotEncoder(sparse_output=False, drop="first").fit(x)
    with config_context(transform_output="pandas"):
        frame = model.transform(x)
        assert frame.shape == (2, 0) and frame.index.equals(x.index)
        assert isinstance(model.set_output(transform="default").set_output().transform(x), np.ndarray)
    with pytest.raises(ValueError, match="transform"):
        model.set_output(transform="bad")
    assert_array_equal(model.transform(x), np.empty((2, 0)))


def test_missing_conflicts_use_only_the_affected_compact_codebooks():
    pd = pytest.importorskip("pandas")
    x = pd.DataFrame({"never_missing": [1, 2, 3, 4], "pooled": [1, 2, 3, np.nan],
                      "pet": ["dog", "cat", "dog", np.nan]})
    model = rust.OrdinalEncoder(min_frequency=2, encoded_missing_value=1)
    with pytest.raises(ValueError, match=r"features: \['pet'\]$"):
        model.fit(x)
    assert not hasattr(model, "feature_names_in_")
    assert_array_equal(model.fit_transform(x.drop(columns="pet")).ravel(), [0, 0, 0, 0, 0, 0, 0, 1])
