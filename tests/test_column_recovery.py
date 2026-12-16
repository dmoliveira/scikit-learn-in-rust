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
