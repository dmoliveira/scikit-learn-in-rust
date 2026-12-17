"""Column selections and the fitted remainder must survive held-out transforms."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import preprocessing
from sklearn.compose import ColumnTransformer as Reference
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold
from sklearn.utils import get_tags

import sklearn_rust as rust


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


@pytest.mark.parametrize("storage", [sparse.csr_matrix, sparse.csc_matrix,
                                     sparse.csr_array, sparse.csc_array])
@pytest.mark.parametrize("threshold", [.25, .5])
def test_sparse_input_preserves_column_order_and_training_density(storage, threshold, restore):
    def make(cls, lib):
        scale = lib.StandardScaler(with_mean=False, copy=False)
        return cls([("scaled", scale, [3, 1])], remainder="passthrough",
                   sparse_threshold=threshold)

    # Training density is exactly 1/4. All query entries are nonzero.
    x = np.diag([4., 8., 12., 16.])
    q = np.arange(1., 9.).reshape(2, 4)
    train = storage(x)
    model = make(rust.ColumnTransformer, rust)
    ref = make(Reference, preprocessing)
    assert get_tags(model).input_tags.sparse and get_tags(ref).input_tags.sparse
    actual, expected = model.fit_transform(train), ref.fit_transform(storage(x))
    assert_array_equal(train.toarray(), x)
    assert model.sparse_output_ == ref.sparse_output_ == (threshold > .25)
    model = restore(model)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    query = model.transform(storage(q))
    for a, b in [(actual, expected), (query, ref.transform(storage(q)))]:
        assert type(a) is type(b)
        if sparse.issparse(b):
            a, b = a.toarray(), b.toarray()
        assert_allclose(a, b, rtol=1e-14)
    assert_allclose(model.inverse_transform(query).astype(float), q, rtol=1e-14)
    assert sparse.issparse(model.transform(q)) == model.sparse_output_


def test_column_scaling_uses_the_sum_before_float32_cancellation():
    # The first observation is 1, not 0. With 3 as the other observation
    # the two-point population standard deviation is exactly 1.
    parts = np.array([2**25, 1, -(2**25), 3], dtype=np.float32)
    x = sparse.csr_matrix((parts, [0, 0, 0, 0], [0, 3, 4]), shape=(2, 1))
    model = rust.ColumnTransformer([("scale", rust.StandardScaler(with_mean=False), [0])])
    assert_array_equal(model.fit_transform(x), [[1.], [3.]])
    assert_array_equal(model.transform([[5.]]), [[5.]])
    assert x.nnz == 4


def test_sparse_column_selection_never_expands_the_input(monkeypatch):
    def forbid_dense(*args, **kwargs):
        raise AssertionError("expanded a sparse feature matrix")

    def choose(x):
        assert sparse.issparse(x)
        x.data[:] = -1
        return [6, 1, 6]

    x = sparse.csr_array(([3., 7.], ([0, 2], [1, 6])), shape=(4, 9))
    model = rust.ColumnTransformer([("raw", "passthrough", choose)], sparse_threshold=1.)
    monkeypatch.setattr(sparse.csr_array, "toarray", forbid_dense)
    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbid_dense)
    model.fit(x)
    assert_array_equal(x.data, [3., 7.])
    result = model.transform(x)
    assert isinstance(result, sparse.csr_array)
    assert_array_equal(result.indptr, [0, 1, 1, 3, 3])
    assert_array_equal(result.indices, [1, 0, 2])
    assert_array_equal(result.data, [3., 7., 7.])
    with pytest.raises(ValueError, match="feature count"):
        model.transform(x[:, :-1])
    model.set_params(remainder=rust.StandardScaler())
    assert not get_tags(model).input_tags.sparse
    with pytest.raises(ValueError, match="center sparse"):
        model.fit(x)
    assert_array_equal(model.transform(x).data, result.data)
