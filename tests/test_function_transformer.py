"""Conditional naming and validation of callable transforms."""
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
