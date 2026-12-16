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
