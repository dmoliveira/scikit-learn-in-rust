"""Compare the actual seeded maps, projected data and pseudoinverses."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import random_projection as ref
from sklearn.base import clone

from sklearn_rust import random_projection as rust


def dense(x):
    return x.toarray() if sparse.issparse(x) else x


@pytest.mark.parametrize("name,params", [
    ("GaussianRandomProjection", {}),
    ("SparseRandomProjection", {}),
    ("SparseRandomProjection", {"density": 1.}),
    ("SparseRandomProjection", {"dense_output": True}),
])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("cache", [False, True])
def test_float32_projection_uses_the_fitted_coefficients(name, params, compressed, cache):
    x = np.random.default_rng(12).normal(size=(21, 19)).astype(np.float32)
    if compressed:
        x = sparse.csr_array(x)
    opts = dict(n_components=5, random_state=42, compute_inverse_components=cache, **params)
    model = getattr(rust, name)(**opts)
    ref_model = getattr(ref, name)(**opts)
    z, target = model.fit_transform(x), ref_model.fit_transform(x)
    assert model.__sklearn_tags__().transformer_tags.preserves_dtype == ["float64", "float32"]
    assert z.dtype == target.dtype == model.components_.dtype == np.float32
    assert sparse.issparse(z) == sparse.issparse(target)
    assert_array_equal(dense(model.components_), dense(ref_model.components_))
    assert_allclose(dense(z), dense(target), atol=2e-6, rtol=2e-6)
    assert_array_equal(dense(model.transform(x)), dense(z))
    assert model.inverse_transform(z).dtype == np.float32
    assert_allclose(model.inverse_transform(z), ref_model.inverse_transform(target),
                    atol=5e-6, rtol=5e-6)
    if cache:
        assert model.inverse_components_.dtype == np.float32
        assert_allclose(model.inverse_components_, ref_model.inverse_components_, atol=2e-6)
    wide = x.astype(np.float64)
    mixed = model.transform(wide)
    assert mixed.dtype == model.inverse_transform(mixed).dtype == np.float64
    assert_allclose(dense(mixed), dense(wide) @ dense(model.components_).T, atol=1e-13, rtol=1e-13)
    with pytest.raises(ValueError):
        model.set_params(n_components=0).fit(wide)
    assert_array_equal(dense(model.transform(x)), dense(z))
    model.set_params(n_components=5).fit(wide)
    assert model.components_.dtype == model.transform(x).dtype == np.float64


@pytest.mark.parametrize("name,params", [
    ("GaussianRandomProjection", {}),
    ("SparseRandomProjection", {}),
    ("SparseRandomProjection", {"density": 1.}),
    ("SparseRandomProjection", {"density": .35, "dense_output": True}),
    ("SparseRandomProjection", {"density": .007}),
])
@pytest.mark.parametrize("compressed", [False, True])
def test_seeded_projection_and_reconstruction(name, params, compressed):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(44, 61))[:, ::-1]
    x[np.abs(x) < 1.1] = 0
    if compressed:
        x = sparse.csc_array(x)
    opts = dict(n_components=15, random_state=811, compute_inverse_components=True, **params)
    model = getattr(rust, name)(**opts)
    reference = getattr(ref, name)(**opts)
    z = model.fit_transform(x[:30])
    rz = reference.fit_transform(x[:30])
    assert clone(model).get_params() == model.get_params()
    assert_array_equal(model.get_feature_names_out(), reference.get_feature_names_out())
    assert sparse.issparse(z) == sparse.issparse(rz)
    assert_allclose(dense(model.components_), dense(reference.components_), atol=1e-13)
    assert_allclose(dense(z), dense(rz), atol=1e-12)
    assert_allclose(model.inverse_components_, reference.inverse_components_, atol=1e-10)
    target = reference.transform(x[30:])
    actual = model.transform(x[30:])
    assert_allclose(dense(actual), dense(target), atol=1e-12)
    assert_allclose(model.inverse_transform(actual), reference.inverse_transform(target), atol=1e-10)
    model.set_params(compute_inverse_components=False).fit(x[:30])
    assert not hasattr(model, "inverse_components_")
    assert_allclose(model.inverse_transform(actual), reference.inverse_transform(target), atol=1e-10)


@pytest.mark.parametrize("width,density", [
    (128, .5), (4096, "auto"), (521, .73), (500, .997), (200_000, .0004),
])
def test_large_binomial_and_distinct_support_draws(width, density):
    x = sparse.csr_array((3, width), dtype=float)
    opts = dict(n_components=67, density=density, random_state=155)
    ours = rust.SparseRandomProjection(**opts).fit(x)
    expected = ref.SparseRandomProjection(**opts).fit(x)
    assert_allclose(ours.density_, expected.density_)
    a, b = ours.components_, expected.components_
    b.sort_indices()
    assert a.has_canonical_format
    assert_array_equal(a.indptr, b.indptr)
    assert_array_equal(a.indices, b.indices)
    assert_allclose(a.data, b.data, atol=1e-14)


def test_dimension_selection_and_input_errors():
    x = sparse.csr_matrix((78, 1500))
    for eps in [.2, .4, .7]:
        k = ref.johnson_lindenstrauss_min_dim(78, eps=eps)
        assert rust.johnson_lindenstrauss_min_dim(78, eps=eps) == k
        model = rust.SparseRandomProjection(eps=eps, random_state=0).fit(x)
        assert model.n_components_ == k
        assert model.transform(x).shape == (78, k)
    with pytest.raises(ValueError):
        rust.GaussianRandomProjection().fit(np.ones((9, 5)))
    with pytest.raises(ValueError):
        rust.SparseRandomProjection(5, density=0.).fit(x)
    with pytest.raises(ValueError):
        model.transform(np.zeros((1, 5)))
