"""Column selections and the fitted remainder must survive held-out transforms."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import preprocessing
from sklearn.compose import ColumnTransformer as Reference
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold

import sklearn_rust as rust


@pytest.mark.parametrize("threshold", [0., 1.])
def test_fitted_slices_distinguish_skips_from_empty_outputs(restore, threshold):
    x = np.array([[1., 7., 3., 2.], [2., 7., 4., 0.], [1., 7., 5., 1.]])

    def make(cls, lib):
        return cls([
            ("ordered", "passthrough", [2, 0, 2]),
            ("z", lib.OneHotEncoder(drop="first", sparse_output=False), [1]),
            ("off", "drop", [0]),
            ("none", "passthrough", []),
            ("a", lib.OneHotEncoder(drop="first", sparse_output=False), [1]),
            ("hot", lib.OneHotEncoder(), [0]),
        ], sparse_threshold=threshold, remainder="passthrough")

    # The reference's sparse hstack rejects an active zero-column block.
    # Its dense mode gives the same offsets and independent cell values.
    ref = make(Reference, preprocessing).set_params(sparse_threshold=0.).fit(x)
    model = make(rust.ColumnTransformer, rust).fit(x)
    saved = restore(model.set_params(transformers=[], remainder="drop"))
    assert saved.output_indices_ == ref.output_indices_
    assert saved.output_indices_["z"] == saved.output_indices_["a"] == slice(3, 3)
    assert saved.output_indices_["off"] == saved.output_indices_["none"] == slice(0, 0)
    query = x[::-1]
    actual, expected = saved.transform(query), ref.transform(query)
    if threshold:
        assert actual.format == "csr"
        actual = actual.toarray()
    for name, sl in saved.output_indices_.items():
        assert_array_equal(actual[:, sl], expected[:, ref.output_indices_[name]])
    assert saved.fit_transform(x).shape == (3, 0)
    assert saved.output_indices_ == {"remainder": slice(0, 0)}


def test_selectors_are_resolved_before_transformer_callbacks():
    x = np.arange(12.).reshape(3, 4)
    later = [-1]
    branches = []

    def change_plan(block):
        later[:] = [0, 1]
        branches.clear()
        return block

    branches.extend([("first", rust.FunctionTransformer(change_plan), [1]),
                     ("last", "passthrough", later)])
    model = rust.ColumnTransformer(branches, remainder="passthrough")
    assert_array_equal(model.fit_transform(x), x[:, [1, 3, 0, 2]])
    assert_array_equal(model.transform(x), x[:, [1, 3, 0, 2]])


def test_callable_selector_cannot_rewrite_explicit_positions_or_input_values():
    x = np.arange(12.).reshape(3, 4)
    original = x.copy()
    later = [1]

    def choose(arr):
        later.clear()
        arr[:, 2] = -10.
        return [-1]

    model = rust.ColumnTransformer([("choose", "passthrough", choose),
                                    ("later", "passthrough", later)], remainder="passthrough")
    assert_array_equal(model.fit_transform(x), original[:, [3, 1, 0, 2]])
    assert_array_equal(x, original)
    assert model.transformers_[-1][2] == [0, 2]


@pytest.mark.parametrize("bad", [[1.25], ["1"], [[1]], True, [True, 0], [1, np.bool_(False)]])
def test_invalid_column_cannot_silently_select_another_feature(bad):
    x = np.arange(12.).reshape(3, 4)
    model = rust.ColumnTransformer([("keep", "passthrough", [2])]).fit(x)
    with pytest.raises(ValueError):
        model.set_params(transformers=[("bad", "passthrough", bad)]).fit(x)
    assert_array_equal(model.transform(x), x[:, 2:3])
    assert model.output_indices_["keep"] == slice(0, 1)


def test_column_positions_keep_integer_identity_before_mask_detection():
    x = np.arange(12.).reshape(3, 4)
    ids = [np.uint64(3), np.int64(-4), -1]
    mask = [np.bool_(False), True, False, False]
    model = rust.ColumnTransformer([("ids", "passthrough", ids), ("mask", "drop", mask)],
                                   remainder="passthrough")
    assert_array_equal(model.fit_transform(x), x[:, [3, 0, 3, 2]])
    assert_array_equal(model.transform(x[::-1]), x[::-1, [3, 0, 3, 2]])
    assert_array_equal(model.get_feature_names_out(), ["ids__x3", "ids__x0", "ids__x3", "remainder__x2"])


@pytest.mark.parametrize("keys,other", [
    ([2**53, 2**53 + 1], [1., 2.]),
    ([2**63, 2**63 + 1], [-1, 0]),
    ([False, True], [1, 2]),
    ([1, 2], ["red", "blue"]),
    ([b"x", b"x\0"], [1, 2]),
    (["x", "x\0"], [1, 2]),
    ([b"\xfe", b"\xff"], ["red", "blue"]),
])
@pytest.mark.parametrize("declared", [False, True])
def test_branch_keys_do_not_depend_on_unselected_columns(restore, keys, other, declared):
    rows = list(zip(other, keys))
    levels = [keys] if declared else "auto"
    model = rust.ColumnTransformer([
        ("drop", "drop", [0]),
        ("id", rust.OneHotEncoder(categories=levels), [-1]),
    ], sparse_threshold=1.)
    assert_array_equal(model.fit_transform(rows).toarray(), np.eye(2))
    model = restore(model)
    assert model.get_feature_names_out().tolist() == [f"id__x1_{k}" for k in keys]
    # The query can arrive with a different neighbor and in a different order.
    query = [[None, keys[1]], [None, keys[0]]]
    z = model.transform(query)
    assert_array_equal(z.toarray(), np.eye(2)[::-1])
    part = model.inverse_transform(z, partial=True)
    assert part.values.tolist() == query
    assert list(map(type, part.values[:, 1])) == list(map(type, keys[::-1]))
    assert part.missing.tolist() == [[True, False]] * 2


def test_callable_and_remainder_read_the_same_exact_snapshot():
    base = 2**53
    rows = [[base, .25], [base+1, .75]]

    def choose(table):
        assert table[1, 0] - table[0, 0] == 1
        rows[1][0] = table[1, 0] = base
        return [1]

    model = rust.ColumnTransformer([("keep", "passthrough", choose)],
                                   remainder=rust.OrdinalEncoder())
    assert_array_equal(model.fit_transform(rows), [[.25, 0], [.75, 1]])
    assert_array_equal(model.transform([[base+1, 1.5], [base, 2.5]]), [[1.5, 1], [2.5, 0]])


def test_cross_fitted_remainder_uses_source_ids_before_any_float_conversion():
    key = 2**53
    rows = [[.25, key], [.5, key+1], [.75, key], [1., key+1]]
    enc = rust.TargetEncoder(target_type="continuous", cv=KFold(2), smooth=0.)
    model = rust.ColumnTransformer([("skip", "drop", [0])], remainder=enc)
    z = model.fit_transform(rows, [0., 10., 2., 8.])
    assert_array_equal(z[:, 0], [2., 8., 0., 10.])
    assert_array_equal(model.transform([[1., key+1], [2., key+2]])[:, 0], [9., 5.])


def test_mixed_sequence_keeps_selected_precision_and_numeric_sparse_passthrough():
    rows = [[np.float32(.1), 1, "x"], [np.float32(.2), 2, "y"]]
    hot = rust.OneHotEncoder(categories=[[.1, .2]])
    model = rust.ColumnTransformer([("hot", hot, [0]), ("count", "passthrough", [1])],
                                   sparse_threshold=1.)
    z = model.fit_transform(rows)
    assert_array_equal(z.toarray(), [[1, 0, 1], [0, 1, 2]])
    assert model.get_feature_names_out().tolist() == ["hot__x0_0.1", "hot__x0_0.2", "count__x1"]
    assert_array_equal(model.transform(rows[::-1]).toarray(), z.toarray()[::-1])


@pytest.mark.parametrize("rows,levels", [
    (list(np.array([[.1], [.2]], dtype=np.float32)), [.1, .2]),
    (list(np.array([[2], [1]], dtype=object)), [2, 1]),
])
def test_sequence_of_typed_rows_retains_its_category_policy(rows, levels):
    model = rust.ColumnTransformer([("x", rust.OrdinalEncoder(categories=[levels]), [0])])
    assert_array_equal(model.fit_transform(rows), [[0], [1]])
    assert model.transformers_[0][1].categories_[0].dtype == rows[0].dtype


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_remainder_fits_remaining_columns_in_input_order(method):
    x = np.array([[1., 5., 7., 4.], [2., 7., 3., 8.], [3., 9., 5., 12.]])
    query = [[4., 11., 0., 8.]]

    def make(cls, template):
        return cls([("first", template, [-1]), ("omit", "drop", [1])], remainder=template)

    template = rust.StandardScaler().fit([[11.], [13.]])
    model = make(rust.ColumnTransformer, template)
    ref = make(Reference, preprocessing.StandardScaler())
    train, expected = getattr(model, method)(x), getattr(ref, method)(x)
    if method == "fit_transform":
        assert_allclose(train, expected, atol=1e-14)
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-14)
    name, other, columns = model.transformers_[-1]
    assert (name, columns) == ("remainder", [0, 2])
    assert other is not template and other is not model.transformers_[0][1]
    assert_array_equal(template.mean_, [12.])
    model.set_params(remainder="drop")
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-14)
    assert model.fit_transform(x).shape == (3, 1)


def test_remainder_clones_templates_but_respects_a_frozen_mapping():
    x = np.array([[1., 10.], [2., 20.], [3., 30.]])
    columns = [("id", "passthrough", [0])]
    template = rust.StandardScaler()
    model = rust.ColumnTransformer(columns, remainder=template).fit(x)
    assert not hasattr(template, "mean_")
    assert_allclose(model.transform([[4., 40.]]), [[4., np.sqrt(6.)]])

    # A frozen remainder should use its existing mean of 5, not learn 20.
    frozen = rust.FrozenEstimator(template.fit([[4.], [6.]]))
    model.set_params(remainder=frozen).fit(x)
    assert_array_equal(model.transform([[4., 40.]]), [[4., 35.]])
    # With no columns left the remainder must not even be asked to fit.
    unused = rust.FrozenEstimator(rust.StandardScaler())
    assert_array_equal(model.set_params(remainder=unused).fit_transform(x[:, :1]), x[:, :1])
    assert len(model.transformers_) == 1


def test_sparse_remainder_uses_training_density_and_skips_empty_selection():
    def make(cls, lib):
        return cls([("unused", lib.StandardScaler(), []), ("id", "drop", [0])],
                   remainder=lib.OneHotEncoder(handle_unknown="ignore"))

    x = np.arange(16).reshape(8, 2)
    model = make(rust.ColumnTransformer, rust)
    ref = make(Reference, preprocessing)
    a, b = model.fit_transform(x), ref.fit_transform(x)
    assert model.sparse_output_ and a.format == b.format == "csr"
    assert_array_equal(a.toarray(), b.toarray())
    q = [[2, 9], [0, 30]]
    assert_array_equal(model.transform(q).toarray(), ref.transform(q).toarray())
    assert not hasattr(model.transformers_[0][1], "n_features_in_")


def test_supervised_remainder_keeps_cross_fitted_training_rows():
    x = np.array([[1, 0], [2, 1], [3, 0], [4, 1]])
    y = np.array([1., 2., 7., 8.])
    opts = dict(cv=KFold(2), target_type="continuous", smooth=0.)
    steps = [("original", "passthrough", [0])]
    model = rust.ColumnTransformer(steps, remainder=rust.TargetEncoder(**opts))
    ref = Reference(steps, remainder=preprocessing.TargetEncoder(**opts))
    training = model.fit_transform(x, y)
    assert_allclose(training, ref.fit_transform(x, y))
    assert_allclose(model.transform(x), ref.transform(x))
    assert not np.array_equal(training[:, 1], model.transform(x)[:, 1])


def test_invalid_remainder_or_query_cannot_change_the_fitted_schema():
    x = np.arange(12.).reshape(4, 3)
    model = rust.ColumnTransformer([("keep", "passthrough", [2])], remainder="passthrough")
    with pytest.raises(NotFittedError):
        model.transform(x)
    old = model.fit_transform(x)
    for bad in (None, "typo", rust.Ridge(), rust.OneHotEncoder(handle_unknown="bad")):
        with pytest.raises((ValueError, TypeError)):
            model.set_params(remainder=bad).fit(x)
        assert_array_equal(model.transform(x), old)
    for invalid in (x[:, :2], np.c_[x, x], x[0]):
        with pytest.raises(ValueError):
            model.transform(invalid)
