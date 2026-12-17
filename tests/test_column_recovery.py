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


@pytest.mark.parametrize("step", [
    rust.StandardScaler(copy=False), rust.MaxAbsScaler(), rust.MinMaxScaler(), rust.RobustScaler(),
])
def test_reconstruction_uses_the_same_statistics_as_the_scaler(step, restore):
    model = rust.ColumnTransformer([("scaled", step, [1, 0])]).fit([[0., np.nan], [4., np.nan]])
    query = np.array([[np.nan, 3.], [2., 5.]], dtype=np.float32)
    z = model.transform(query)
    fitted = model.transformers_[0][1]
    for report in ("scale_", "mean_", "center_", "min_"):
        if hasattr(fitted, report):
            getattr(fitted, report)[:] = [1., np.nan]
    saved = restore(model)
    np.testing.assert_array_equal(saved.transform(query), z)
    part = saved.inverse_transform(z, partial=True)
    np.testing.assert_array_equal(part.missing, [[False, True]] * 2)
    np.testing.assert_array_equal(part.values[:, 0].astype(float), query[:, 0])
    assert part.values[:, 1].tolist() == [None, None]
    with pytest.raises(ValueError, match="column 1: undefined fitted"):
        saved.inverse_transform(z)


def test_scale_only_can_recover_a_column_with_an_undefined_running_mean(restore):
    model = rust.ColumnTransformer([("std", rust.StandardScaler(with_mean=False), [0])])
    model.fit([[np.nan], [np.nan]])
    step = model.transformers_[0][1].partial_fit([[2.], [8.]])
    assert np.isnan(step.mean_[0]) and step.scale_[0] == 3.
    fitted = restore(model)
    query = [[9.], [np.nan]]
    z = fitted.transform(query)
    np.testing.assert_array_equal(z, [[3.], [np.nan]])
    np.testing.assert_array_equal(fitted.inverse_transform(z).astype(float), query)
    assert not fitted.inverse_transform(z, partial=True).missing.any()


@pytest.mark.parametrize("step", [
    rust.MinMaxScaler((-1., 1.), clip=True, copy=False),
    rust.MaxAbsScaler(clip=True, copy=False),
])
def test_clipping_hides_endpoints_but_keeps_interior_readings_and_gaps(step, restore):
    model = rust.ColumnTransformer([("scale", step, [2, 0])], remainder="passthrough")
    saved = restore(model.fit([[-2., 7., -4.], [2., 8., 4.]]))
    q = np.array([[-2., 1., 1.], [-8., 2., np.nan], [1., 3., 4.], [np.nan, 4., 9.]])
    z = saved.transform(q)
    before = z.copy()
    # Standalone inverse scaling returns the boundary, even for the outliers.
    back = saved.transformers_[0][1].inverse_transform(z[:, :2].copy())
    np.testing.assert_array_equal(back, [[1., -2.], [np.nan, -2.], [4., 1.], [4., np.nan]])
    with pytest.raises(ValueError, match="column 0: .*clipp.*column 2: .*clipp"):
        saved.inverse_transform(z)
    part = saved.inverse_transform(z, partial=True)
    np.testing.assert_array_equal(part.missing, [[True, False, False]] * 2 + [[False, False, True]] * 2)
    assert part.values[part.missing].tolist() == [None] * 4
    np.testing.assert_array_equal(part.values[~part.missing].astype(float), q[~part.missing])
    np.testing.assert_array_equal(z, before)
    near = np.nextafter([[-2., 1., 4.]], 0.)
    np.testing.assert_array_equal(saved.inverse_transform(saved.transform(near)).astype(float), near)
    saved.transformers_[0][1].set_params(clip=False)
    np.testing.assert_array_equal(saved.inverse_transform(saved.transform(q)).astype(float), q)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("sparse_output", [False, True])
def test_current_clipping_bounds_survive_a_wider_indicator_join(dtype, sparse_output, restore):
    pytest.importorskip("scipy")
    model = rust.ColumnTransformer([
        ("key", rust.OneHotEncoder(sparse_output=sparse_output), [0]),
        ("scale", rust.MinMaxScaler((-1., 1.), copy=False), [1, 2]),
    ], sparse_threshold=1.)
    model.fit([[-1., -2., np.nan], [1., 2., np.nan]])
    step = model.transformers_[1][1]
    step.set_params(clip=True, feature_range=(.3, .7))
    step.min_[:] = np.nan
    step.scale_[:] = 1.
    model = restore(model)
    q = np.array([[-1., -3., 1.], [1., 1., 2.], [-1., 6., 3.], [1., np.nan, 4.]], dtype)
    z = model.transform(q)
    assert z.dtype == np.float64
    assert hasattr(z, "tocsr") == sparse_output
    part = model.inverse_transform(z, partial=True)
    assert part.missing[:, 1].tolist() == [True, False, True, False]
    assert part.values[[0, 2], 1].tolist() == [None, None]
    np.testing.assert_array_equal(part.values[[1, 3], 1].astype(float), [1., np.nan])
    assert part.missing[:, 2].all() and "undefined" in part.reasons[2]
    assert "clipp" in part.reasons[1]
    np.testing.assert_array_equal(part.values[:, 0], q[:, 0])


def test_rounded_clipping_bound_is_only_ambiguous_at_a_possible_precision():
    model = rust.ColumnTransformer([("scale", rust.MinMaxScaler(clip=True), [0])],
                                   remainder="passthrough").fit([[0., 0.], [1., 1.]])
    model.transformers_[0][1].set_params(feature_range=(0., .7))
    # Passthrough cannot widen this stack. With a wider indicator branch
    # the second reading rules out a narrower floating-point query.
    q = np.array([[float(np.float32(.7)), 1.], [np.nextafter(.7, 0.), 0.]])
    np.testing.assert_array_equal(model.inverse_transform(model.transform(q[:1])).astype(float), q[:1])
    model.set_params(remainder=rust.OneHotEncoder(sparse_output=False)).fit([[0., 0.], [1., 1.]])
    model.transformers_[0][1].set_params(feature_range=(0., .7))
    np.testing.assert_array_equal(model.inverse_transform(model.transform(q)).astype(float), q)
    with pytest.raises(ValueError, match="infinity|finite"):
        model.inverse_transform([[np.inf, 1., 0.]], partial=True)


@pytest.mark.parametrize("sparse_output", [False, True])
@pytest.mark.parametrize("step", [
    rust.StandardScaler(copy=False), rust.MaxAbsScaler(), rust.MinMaxScaler(), rust.RobustScaler(),
])
def test_real_scaled_columns_in_a_complex_indicator_stack(step, sparse_output):
    sp = pytest.importorskip("scipy.sparse")
    model = rust.ColumnTransformer([
        ("scaled", step, [1]),
        ("key", rust.OneHotEncoder(dtype=complex, sparse_output=sparse_output), [0]),
    ], sparse_threshold=1.)
    model.fit([[1., -1.], [2., 3.]])
    z = model.transform([[1., 3.]])
    assert np.iscomplexobj(z)
    assert model.inverse_transform(z).tolist() == [[1., 3.]]
    if sparse_output:
        # z[0, 0] is one for all four scalers. Combine the entire
        # coordinate before checking the imaginary part or unscaling.
        parts = [2.**60 + 2j, 1., -(2.**60) - 2j, 1.]
        z = sp.coo_array((parts, ([0] * 4, [0, 0, 0, 1])), shape=z.shape)
        assert model.inverse_transform(z).tolist() == [[1., 3.]]
        z.data[0] += 1j
    else:
        z[0, 0] += 1j
    with pytest.raises(ValueError, match="real"):
        model.inverse_transform(z, partial=True)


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


def test_old_fitted_layout_needs_refit_only_for_recovery():
    model = rust.ColumnTransformer([], remainder="passthrough").fit([[1, 2]])
    del model.lineage_
    assert model.get_feature_names_out().tolist() == ["remainder__x0", "remainder__x1"]
    values = model.transform([[3, 4]])
    with pytest.raises(ValueError, match="Refit ColumnTransformer"):
        model.inverse_transform(values)
    model.fit([[1, 2]])
    assert model.inverse_transform(values).tolist() == [[3, 4]]


@pytest.mark.parametrize("key", [2**53+1, 2**63+1, b"x\0", "x\0", True])
def test_inverse_does_not_cast_a_passthrough_list_to_the_indicator_dtype(key):
    model = rust.ColumnTransformer([("id", rust.OneHotEncoder(), [1])], remainder="passthrough")
    model.fit([[0, 1], [0, 2]])
    value, label = model.inverse_transform([[0., 1., key]])[0]
    assert type(value) is type(key) and value == key
    assert label == 2


def test_separate_text_and_integer_passthrough_slices_keep_their_source_types():
    rows = [[2**63+1, "w"], [2**63+2, "e"]]
    model = rust.ColumnTransformer([("text", "passthrough", [-1])], remainder="passthrough")
    z = model.fit_transform(rows)
    assert z.tolist() == [row[::-1] for row in rows]
    assert model.inverse_transform(z).tolist() == rows


@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
@pytest.mark.parametrize("policy", ["ignore", "error"])
def test_recovery_validates_each_indicator_before_sparse_conversion(layout, policy):
    sp = pytest.importorskip("scipy.sparse")
    step = rust.OneHotEncoder(drop="first", handle_unknown=policy)
    model = rust.ColumnTransformer([("n", "passthrough", [0]), ("u", step, [1])])
    model.fit([[4, 7], [9, 8]])
    model.transformers_[1][1].set_params(handle_unknown="error", drop=None)

    def matrix(parts):
        # Repeated indicators in the first row, a legitimate non-binary
        # passthrough and an all-zero indicator in the second.
        n = len(parts)
        data = np.array([3, 4, *parts])
        if layout == "coo":
            return sp.coo_matrix((data, ([0, 1] + [0] * n, [0, 0] + [1] * n)), shape=(2, 2))
        if layout == "csc":
            return sp.csc_matrix((data, [0, 1] + [0] * n, [0, 2, n + 2]), shape=(2, 2))
        return sp.csr_matrix((np.array([3, *parts, 4]), [0] + [1] * n + [0], [0, n + 1, n + 2]),
                             shape=(2, 2))

    for parts in ([2**54 + 1, -(2**54)], [1e100, 1., -1e100], [1 + 2j, -2j]):
        x = matrix(parts)
        before = x.data.copy()
        partial = model.inverse_transform(x, partial=True)
        assert partial.values.tolist() == [[3, 8], [4, None if policy == "ignore" else 7]]
        assert partial.missing.tolist() == [[False, False], [False, policy == "ignore"]]
        np.testing.assert_array_equal(x.data, before)
    for parts in ([1., np.nextafter(0., 1.)], [1 + 1j], [2**54 + 2, -(2**54)]):
        with pytest.raises(ValueError):
            model.inverse_transform(matrix(parts), partial=True)


def test_coo_boolean_duplicates_are_two_positives_not_one():
    sp = pytest.importorskip("scipy.sparse")
    model = rust.ColumnTransformer([("u", rust.OneHotEncoder(), [0])]).fit([[1], [2]])
    x = sp.coo_array(([True, True], ([0, 0], [0, 0])), shape=(1, 2))
    with pytest.raises(ValueError):
        model.inverse_transform(x, partial=True)


@pytest.mark.parametrize("dtype", [bool, np.complex64])
@pytest.mark.parametrize("storage", ["S", "U", object])
def test_mixed_stack_keeps_boolean_and_complex_indicator_spellings(dtype, storage):
    step = rust.OneHotEncoder(dtype=dtype, handle_unknown="ignore", sparse_output=False)
    model = rust.ColumnTransformer([("u", step, [1])], remainder="passthrough")
    x = np.array([["x", "A"], ["y", "B"]], dtype=storage)
    z = model.fit_transform(x)
    assert model.inverse_transform(z).tolist() == x.tolist()


def test_fitted_mask_distinguishes_known_none_from_an_unrecoverable_key(restore):
    step = rust.OneHotEncoder(handle_unknown="ignore")
    model = rust.ColumnTransformer([("u", step, [0])])
    fitted = restore(model.fit(np.array([[None], [1]], object)))
    z = fitted.transform(np.array([[None], [7], [1]], object))
    part = fitted.inverse_transform(z, partial=True)
    assert part.values.tolist() == [[None], [None], [1]]
    assert part.missing.tolist() == [[False], [True], [False]]
