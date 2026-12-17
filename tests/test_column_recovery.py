"""Audit actual fitted output boundaries, including ambiguous all-zero blocks."""
import numpy as np
import pytest
import sklearn_rust as rust


def test_restore_reordered_scaled_and_remainder_columns():
    model = rust.ColumnTransformer([("scaled", rust.StandardScaler(), [2, 0])],
                                   remainder="passthrough")
    x = np.array([[1., 3., 10.], [3., 2., 20.]])
    model.fit(x)
    query = np.array([[5., 4., 35.]])
    assert model.lineage_[0].inputs == (2, 0)
    assert model.lineage_[1].output == slice(2, 3)
    np.testing.assert_allclose(model.inverse_transform(model.transform(query)).astype(float), query)
    with pytest.raises(ValueError, match="width"):
        model.inverse_transform([[1., 2.]])


def test_nested_names_match_fitted_slices_with_empty_branch_and_scaled_remainder():
    from sklearn import preprocessing
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer

    def branches(lib):
        return [("empty", "passthrough", []),
                ("place", lib.OneHotEncoder(drop="if_binary"), [2, 0])]

    x = np.array([[4, 0, 8], [5, 2, 9], [6, 4, 8]])
    q = np.array([[6, 6, 9], [7, 8, 9]])
    names = ["area", "count", "city"]
    source = rust.Pipeline([("columns", rust.ColumnTransformer(
        branches(rust), remainder=rust.StandardScaler()))])
    fitted = clone(source).set_params(columns__place__handle_unknown="ignore").fit(x)
    reference = ColumnTransformer(branches(preprocessing), remainder=preprocessing.StandardScaler())
    reference.set_params(place__handle_unknown="ignore").fit(x)
    np.testing.assert_array_equal(fitted.get_feature_names_out(names), reference.get_feature_names_out(names))
    np.testing.assert_array_equal(fitted.get_feature_names_out(), reference.get_feature_names_out())
    with pytest.warns(UserWarning, match="unknown categories"):
        expected = reference.transform(q)
    values = fitted.transform(q)
    np.testing.assert_allclose(values, expected)
    columns = fitted.named_steps["columns"]
    assert [b.output for b in columns.lineage_] == [slice(0, 0), slice(0, 4), slice(4, 5)]
    columns.set_params(remainder="drop")
    columns.transformers_[1][1].set_params(drop=None, handle_unknown="error")
    np.testing.assert_array_equal(fitted.get_feature_names_out(names), reference.get_feature_names_out(names))
    decoded = columns.inverse_transform(values, partial=True)
    np.testing.assert_array_equal(decoded.missing, [[False, False, False], [True, False, False]])
    np.testing.assert_allclose(decoded.values[0].astype(float), q[0])
    np.testing.assert_allclose(decoded.values[:, 1].astype(float), q[:, 1])
    assert source.get_params()["columns__place__handle_unknown"] == "error"


def test_zero_width_one_hot_remainder_is_not_an_empty_input_selection():
    m = rust.ColumnTransformer([("keep", "passthrough", [0])], remainder=rust.OneHotEncoder(
        drop="first", handle_unknown="ignore", sparse_output=False))
    z = m.fit_transform([[10, 3], [11, 3]])
    assert m.get_feature_names_out().tolist() == ["keep__x0"]
    assert m.lineage_[-1].output == slice(1, 1)
    with pytest.raises(ValueError, match="ambiguous"):
        m.inverse_transform(z)
    assert m.inverse_transform(z, partial=True).missing.tolist() == [[False, True]] * 2


@pytest.mark.parametrize("drop", [None, "first", "if_binary"])
def test_sparse_unknown_or_dropped_category_keeps_other_rows_and_fields(drop):
    pytest.importorskip("scipy")
    onehot = rust.OneHotEncoder(handle_unknown="ignore", drop=drop)
    model = rust.ColumnTransformer([("city", onehot, [1]), ("flag", "passthrough", [0])],
                                   sparse_threshold=1.)
    model.fit([[1, 10], [2, 20]])
    z = model.transform([[3, 99], [4, 20], [5, 10]])
    assert hasattr(z, "tocsr")
    with pytest.raises(ValueError, match="column 1.*ambiguous"):
        model.inverse_transform(z)
    partial = model.inverse_transform(z, partial=True)
    np.testing.assert_array_equal(partial.missing[:, 1], [True, False, drop is not None])
    np.testing.assert_array_equal(partial.values[:, 0], [3, 4, 5])
    assert partial.values[1, 1] == 20


def test_repeated_dropped_and_many_to_one_branches_are_labeled():
    encoder = rust.TargetEncoder(target_type="continuous", cv=2, smooth=0, shuffle=False)
    model = rust.ColumnTransformer([
        ("twice", "passthrough", [0, 0]), ("mean", encoder, [2]), ("discard", "drop", [1])])
    z = model.fit_transform([[1, 5, 1], [2, 6, 2], [3, 7, 1], [4, 8, 2]], [0.] * 4)
    np.testing.assert_array_equal(z[:, 2], [0.] * 4)
    with pytest.raises(ValueError, match="repeated.*dropped.*no verified inverse"):
        model.inverse_transform(z)
    result = model.inverse_transform(z, partial=True)
    assert sorted(result.reasons) == [0, 1, 2]
    assert result.missing.all()


@pytest.mark.parametrize("step", [
    rust.StandardScaler(), rust.StandardScaler(with_std=False),
    rust.StandardScaler(with_mean=False), rust.MaxAbsScaler(),
    rust.MinMaxScaler(), rust.RobustScaler(),
])
def test_missing_fitted_statistic_is_not_a_recovered_nan(step, restore):
    model = rust.ColumnTransformer([("scaled", step, [1, 0])])
    x = [[0., np.nan], [2., np.nan]]
    fitted = restore(model.fit(x))
    z = fitted.transform([[np.nan, 7.], [1., 2.]])
    assert np.isnan(z[:, 0]).all()
    with pytest.raises(ValueError, match="column 1: undefined fitted"):
        fitted.inverse_transform(z)
    part = fitted.inverse_transform(z, partial=True)
    np.testing.assert_array_equal(part.missing, [[False, True], [False, True]])
    np.testing.assert_allclose(part.values[:, 0].astype(float), [np.nan, 1.])
    assert part.values[:, 1].tolist() == [None, None]


def test_identity_standardizer_and_known_none_are_recoverable():
    model = rust.ColumnTransformer([
        ("identity", rust.StandardScaler(with_std=False, with_mean=False), [0]),
        ("none", rust.OneHotEncoder(drop="first"), [1]),
    ])
    model.fit(np.array([[np.nan, None], [np.nan, None]], dtype=object))
    z = model.transform(np.array([[7., None]], dtype=object))
    assert z.shape == (1, 1)
    part = model.inverse_transform(z, partial=True)
    assert part.values.tolist() == [[7., None]]
    assert not part.missing.any()
    assert not part.reasons


def test_branch_width_changes_cannot_silently_move_the_next_slice():
    step = rust.FunctionTransformer(lambda x: x if len(x) > 1 else np.hstack([x, x]),
                                    feature_names_out=lambda step, names: ["too", "many"])
    model = rust.ColumnTransformer([("variable", step, [0])], remainder="passthrough")
    model.fit([[1., 2.], [3., 4.]])
    with pytest.raises(ValueError, match="variable.*fitted output width"):
        model.get_feature_names_out()
    with pytest.raises(ValueError, match="variable.*fitted output width"):
        model.transform([[5., 6.]])


def test_sparse_indicators_stay_sparse_across_zero_width_fields(monkeypatch):
    sp = pytest.importorskip("scipy.sparse")
    model = rust.ColumnTransformer([
        ("size", rust.StandardScaler(copy=False), [0]),
        ("flags", rust.OneHotEncoder(drop="first", handle_unknown="ignore"), [1, 2, 3]),
    ], sparse_threshold=1)
    model.fit([[0, 1, 3, 4], [2, 2, 3, 5], [4, 7, 3, 6]])
    z = model.transform([[1, 2, 3, 5], [3, 7, 9, 4], [5, 10, 3, 6]])
    # Insert cancelling entries in an otherwise empty category. Don't
    # normalize or overwrite the caller's noncanonical input.
    x = z.tocoo()
    data = np.r_[x.data, 1., -1.]
    rows = np.r_[x.row, 2, 2]
    cols = np.r_[x.col, 1, 1]
    ordered = rows.argsort(kind="stable")
    x = sp.csr_matrix((data[ordered], cols[ordered], np.r_[0, np.bincount(rows).cumsum()]),
                      shape=z.shape)
    original = sp.csr_matrix.toarray

    def numeric_only(self, *args, **kwargs):
        assert self.shape[1] == 1, "expanded a sparse one-hot block"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(sp.csr_matrix, "toarray", numeric_only)
    part = model.inverse_transform(x, partial=True)
    np.testing.assert_array_equal(x.data, data[ordered])
    np.testing.assert_allclose(part.values[:, 0].astype(float), [1., 3., 5.])
    assert part.values[:, 1:].tolist() == [[2, None, 5], [7, None, None], [None, None, 6]]
    assert part.missing[:, 1:].tolist() == [[False, True, False], [False, True, True],
                                           [True, True, False]]
    with pytest.raises(ValueError, match="active indicator"):
        model.inverse_transform(sp.csr_matrix([[0, 1, 1, 0, 0]]), partial=True)


def test_string_stacking_does_not_turn_an_ambiguous_zero_into_a_baseline():
    model = rust.ColumnTransformer([
        ("city", rust.OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), [1]),
    ], remainder="passthrough")
    z = model.fit([["a", "A"], ["b", "B"]]).transform([["c", "C"], ["d", "B"]])
    assert z.dtype.kind == "U"
    part = model.inverse_transform(z, partial=True)
    assert part.values.tolist() == [["c", None], ["d", "B"]]
    assert part.missing.tolist() == [[False, True], [False, False]]


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("dtype, key", [(np.int64, -(2**53)), (np.uint64, 2**63)])
def test_promotion_cannot_quietly_round_passthrough_keys(sparse, dtype, key):
    model = rust.ColumnTransformer(
        [("hot", rust.OneHotEncoder(sparse_output=sparse), [1])],
        remainder="passthrough", sparse_threshold=1.,
    )
    x = np.array([[key, 1], [0, 2]], dtype=dtype)
    bad = x.copy()
    bad[0, 0] = key - 1 if key < 0 else key + 1
    z = model.fit_transform(x)
    assert hasattr(z, "tocsr") == sparse
    for method in (model.transform, model.fit_transform):
        with pytest.raises(ValueError, match="remainder.*lose integer precision"):
            method(bad)
    assert model.inverse_transform(z).tolist() == x.tolist()
    identity = rust.ColumnTransformer([], remainder="passthrough")
    assert identity.inverse_transform(identity.fit_transform(bad)).tolist() == bad.tolist()


@pytest.mark.parametrize("threshold", [0., 1.])
def test_sparse_passthrough_checks_logical_keys_before_float_promotion(threshold):
    sp = pytest.importorskip("scipy.sparse")
    # The two stored parts are each exactly representable. Their sum isn't.
    parts = np.array([2**63, 1, 5], dtype=np.uint64)
    bad = sp.csr_array((parts, [0, 0, 1], [0, 2, 3]))
    good = sp.csr_array(np.array([[2**63, 0], [0, 5]], dtype=np.uint64))
    model = rust.ColumnTransformer(
        [("scale", rust.StandardScaler(with_mean=False), [1])],
        remainder="passthrough", sparse_threshold=threshold,
    ).fit(good)
    for method in (model.transform, model.fit_transform):
        with pytest.raises(ValueError, match="remainder.*lose integer precision"):
            method(bad)
        assert bad.nnz == 3
        assert bad.data.tolist() == [2**63, 1, 5]
    assert model.inverse_transform(model.transform(good)).tolist() == good.toarray().tolist()
    identity = rust.ColumnTransformer([], remainder="passthrough", sparse_threshold=threshold)
    assert identity.inverse_transform(identity.fit_transform(bad)).tolist() == [[2**63 + 1, 0], [0, 5]]


@pytest.mark.parametrize("threshold", [0., 1.])
def test_sparse_column_sums_survive_reordering_and_inverse_queries(threshold, restore):
    sp = pytest.importorskip("scipy.sparse")
    parts = np.array([-100, 5, -100, 5], dtype=np.int8)
    x = sp.coo_array((parts, ([0, 1, 0, 1], [0, 1, 0, 1])), shape=(2, 2))
    model = rust.ColumnTransformer([("last", "passthrough", [1])],
                                   remainder="passthrough", sparse_threshold=threshold)
    train = model.fit_transform(x)
    model = restore(model)
    for result in (train, model.transform(x)):
        assert sp.issparse(result) == (threshold == 1.)
        if sp.issparse(result):
            assert isinstance(result, sp.csr_array)
            result = result.toarray()
        assert result.tolist() == [[0, -200], [10, 0]]
        assert model.inverse_transform(result).tolist() == [[-200, 0], [0, 10]]

    # A fresh inverse query can have repeated coordinates of its own.
    query = sp.csc_matrix((parts, [0, 0, 0, 0], [0, 0, 4]), shape=(1, 2))
    assert model.inverse_transform(query).tolist() == [[-190, 0]]
    assert x.nnz == query.nnz == 4
    assert x.data.tolist() == query.data.tolist() == [-100, 5, -100, 5]


def test_old_fitted_layout_needs_refit_only_for_recovery():
    model = rust.ColumnTransformer([], remainder="passthrough").fit([[1, 2]])
    del model.lineage_
    assert model.get_feature_names_out().tolist() == ["remainder__x0", "remainder__x1"]
    values = model.transform([[3, 4]])
    with pytest.raises(ValueError, match="Refit ColumnTransformer"):
        model.inverse_transform(values)
    model.fit([[1, 2]])
    assert model.inverse_transform(values).tolist() == [[3, 4]]
