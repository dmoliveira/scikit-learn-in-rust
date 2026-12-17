"""Conditional naming and validation of callable transforms."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from sklearn import preprocessing
from sklearn.base import clone
from sklearn.utils import get_tags

import sklearn_rust as rust


def test_function_transformer_names_are_optional_and_follow_the_callable():
    assert not hasattr(rust.FunctionTransformer(), "get_feature_names_out")
    x = np.arange(15).reshape(5, 3)

    def select(values, *, index):
        return values[:, [index]]

    def name(transformer, inputs):
        return [f"selected({inputs[transformer.kw_args['index']]})"]

    opts = dict(func=select, kw_args={"index": 2}, feature_names_out=name)
    model = clone(rust.FunctionTransformer(**opts)).fit(x)
    ref = preprocessing.FunctionTransformer(**opts).fit(x)
    for inputs in (None, ["a", "b", "c"]):
        assert_array_equal(model.get_feature_names_out(inputs), ref.get_feature_names_out(inputs), strict=True)
    with pytest.raises(ValueError):
        model.get_feature_names_out(["a", "b"])
    assert_array_equal(model.transform(x), x[:, [2]])
    model = rust.FunctionTransformer(feature_names_out="one-to-one")
    assert_array_equal(model.get_feature_names_out(["left", "right"]), ["left", "right"])
    assert_array_equal(model.fit(x.tolist()).get_feature_names_out(), ["x0", "x1", "x2"])


def test_function_transformer_validates_sparse_inverse_without_densifying():
    x = sparse.csr_matrix(([2., 3.], [1, 99999], [0, 1, 2]), shape=(2, 100000))
    opts = dict(func=lambda x, scale: x * scale, inverse_func=lambda x, scale: x / scale,
                kw_args={"scale": 3.}, inv_kw_args={"scale": 3.}, validate=True)
    model = rust.FunctionTransformer(**opts)
    assert not get_tags(model).input_tags.sparse
    with pytest.raises(TypeError):
        model.fit(x)
    model.set_params(accept_sparse=True).fit(x)
    assert (model.inverse_transform(model.transform(x)) != x).nnz == 0
    with pytest.raises(ValueError):
        model.transform(x[:, :3])
    with pytest.warns(UserWarning, match="inverse"):
        model.set_params(inv_kw_args={"scale": 2.}).fit(x)
    with pytest.raises(ValueError):
        model.set_params(feature_names_out="invalid").fit(x)


def test_one_to_one_names_use_the_fitted_column_labels_until_refit():
    class Named(np.ndarray):
        columns = ("weight", "height")

    x = np.ones((2, 2)).view(Named)
    model = rust.FunctionTransformer(feature_names_out="one-to-one").fit(x)
    assert_array_equal(model.get_feature_names_out(), x.columns)
    with pytest.raises(ValueError):
        model.get_feature_names_out(["height", "weight"])
    model.fit(np.ones((3, 1)))
    assert_array_equal(model.get_feature_names_out(), ["x0"])


@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("bad_call", ["forward", "inverse"])
def test_inverse_probe_cannot_rewrite_its_own_control(sparse_input, bad_call):
    x = np.arange(1., 501.).reshape(250, 2)
    source = sparse.csr_array(x) if sparse_input else x.copy()

    def overwrite(rows):
        values = rows.data if sparse_input else rows
        values.fill(9.)
        return rows

    funcs = [overwrite if name == bad_call else lambda v: v for name in ("forward", "inverse")]
    step = rust.FunctionTransformer(*funcs, validate=True, accept_sparse=True)
    with pytest.warns(UserWarning, match="inverse"):
        step.fit(source)
    assert_array_equal(source.toarray() if sparse_input else source, x)


@pytest.mark.parametrize("inverse", [lambda x: x[:, :1], lambda x: x[:1], lambda x: x.ravel(), lambda x: 1.])
def test_inverse_check_never_broadcasts_or_flattens_the_return_value(inverse):
    with pytest.warns(UserWarning, match="inverse"):
        rust.FunctionTransformer(lambda x: x, inverse).fit(np.ones((4, 3)))


def test_validated_training_and_probe_share_readings_but_not_mutable_rows_or_settings():
    class Changing:
        calls = 0

        def __array__(self, dtype=None, **kwargs):
            self.calls += 1
            return np.full((201, 1), self.calls, dtype=dtype or float)

    source = Changing()
    calls = []
    forward, inverse = {"scale": 3.}, {"scale": 3.}

    def multiply(rows, scale):
        calls.append((len(rows), scale, rows[0, 0]))
        rows *= scale
        forward.clear()
        inverse.clear()
        model.set_params(func=None, inverse_func=None)
        return rows

    model = rust.FunctionTransformer(multiply, lambda z, scale: z / scale, kw_args=forward,
                                     inv_kw_args=inverse, validate=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = model.fit_transform(source)
    assert source.calls == 1
    assert calls == [(101, 3., 1.), (201, 3., 1.)]
    assert_array_equal(z, np.full((201, 1), 3.))
    assert model.func is model.inverse_func is None


def test_full_callback_failure_keeps_prior_schema_and_validated_caller_storage():
    class Named(np.ndarray):
        columns = ["weight", "height"]

    model = rust.FunctionTransformer(validate=True, feature_names_out="one-to-one")
    model.fit(np.ones((3, 2)).view(Named))
    data = np.ones((230, 4))

    def fail_on_full_batch(rows):
        if len(rows) == len(data):
            rows.fill(99.)
            raise RuntimeError("whole batch")
        return rows

    model.set_params(func=fail_on_full_batch, inverse_func=lambda x: x)
    with pytest.raises(RuntimeError, match="whole batch"):
        model.fit_transform(data)
    assert_array_equal(data, 1.)
    assert model.n_features_in_ == 2
    assert_array_equal(model.get_feature_names_out(), Named.columns)


@pytest.mark.parametrize("factory", [sparse.csr_array, sparse.csc_matrix, sparse.coo_array])
def test_sparse_inverse_probe_compares_logical_readings_before_reduction(factory):
    original = sparse.csr_matrix(([2.**60, 1., -(2.**60), 2., -2.],
                                  [1, 1, 1, 8, 8], [0, 0, 3, 5]), shape=(3, 10))
    data = factory(original)
    assert data.nnz == 5
    expected = np.zeros(data.shape)
    expected[1, 1] = 1.
    def inverse(x):
        return factory(expected)

    model = rust.FunctionTransformer(lambda x: x, inverse, validate=True, accept_sparse=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_array_equal(model.fit_transform(data).toarray(), expected)
        model.set_params(inverse_func=lambda x: data).fit(factory(expected))
    assert data.nnz == 5
    with pytest.warns(UserWarning, match="inverse"):
        model.set_params(inverse_func=lambda x: factory(np.zeros_like(expected))).fit(data)
    with pytest.raises(ValueError, match="Complex"):
        model.fit(data.astype(complex))
    with pytest.raises(ValueError, match="Complex"):
        model.fit(np.array([[1j]], dtype=object))


@pytest.mark.parametrize("dtype", [np.int64, np.uint64, np.int8, np.uint8, bool])
def test_private_sparse_sums_never_round_a_neighboring_integer(dtype):
    wide = 2**61 + 1 if np.dtype(dtype).itemsize == 8 else 1
    data = np.array([wide, 120, 120, 16], dtype)
    x = sparse.csr_array((data, [0, 1, 1, 1], [0, 4]), shape=(1, 2))
    step = rust.FunctionTransformer(validate=True, accept_sparse=True)
    for raw in (x, x.tocoo(), x.tocsc()):
        z = step.fit_transform(raw)
        assert z.format == raw.format and z.dtype.kind in "iu"
        assert z.toarray().tolist() == [[wide, 3 if dtype is bool else 256]]
        assert raw.nnz == 4
    overflow = sparse.csr_matrix((np.full(2, 2**63, np.uint64), [1, 1], [0, 2]), shape=(1, 3))
    with pytest.raises(ValueError, match="64-bit"):
        step.fit(overflow)
    assert step.n_features_in_ == 2


@pytest.mark.parametrize("option", ["func", "inverse_func", "kw_args", "inv_kw_args", "check_inverse",
                                    "validate", "accept_sparse", "feature_names_out"])
def test_invalid_probe_configuration_fails_before_forward_call(option):
    calls = []
    step = rust.FunctionTransformer(lambda x: calls.append(1) or x, lambda x: x)
    step.set_params(**{option: 1})
    with pytest.raises(ValueError, match=option):
        step.fit_transform(np.ones((1, 2)))
    assert not calls and not hasattr(step, "n_features_in_")


def test_feature_name_buffers_are_private_before_and_after_naming(restore):
    class Named(np.ndarray):
        columns = np.array(["weight", "height"], dtype=object)

    model = rust.FunctionTransformer(feature_names_out="one-to-one").fit(np.ones((1, 2)).view(Named))
    Named.columns[0] = "changed"
    model = restore(model)
    names = model.get_feature_names_out()
    names[1] = "edited"
    scratch = np.empty(2, object)

    def rename(step, cols):
        cols[0] = "new"
        scratch[:] = cols
        return scratch

    model.set_params(feature_names_out=rename)
    supplied = np.array(["weight", "height"], dtype=object)
    result = model.get_feature_names_out(supplied)
    scratch.fill("reused")
    assert_array_equal(result, ["new", "height"])
    assert_array_equal(supplied, ["weight", "height"])
    assert_array_equal(model.feature_names_in_, supplied)


def test_unvalidated_identity_preserves_opaque_data_without_coercion():
    class Opaque:
        def __array__(self, **kwargs):
            raise AssertionError("unrequested conversion")

    data = Opaque()
    assert rust.FunctionTransformer().fit_transform(data) is data
