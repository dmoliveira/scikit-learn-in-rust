"""Check spectra, projectors and held-out reconstructions against scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import decomposition
from sklearn.base import clone
from sklearn.datasets import load_digits

import sklearn_rust as rust


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "cosine", "precomputed"])
def test_kernel_pca_centering_and_reconstruction(kernel):
    from sklearn.metrics.pairwise import rbf_kernel
    rng = np.random.default_rng(729)
    train = rng.normal(size=(68, 8)) + np.arange(8)/4
    query = rng.normal(size=(347, 8))
    inverse = kernel != "precomputed"
    if not inverse:
        query, train = rbf_kernel(query, train), rbf_kernel(train)
    opts = dict(kernel=kernel, n_components=5, fit_inverse_transform=inverse, alpha=.4)
    ref = decomposition.KernelPCA(**opts)
    model = rust.KernelPCA(**opts)
    z = model.fit_transform(train)
    assert_allclose(z, ref.fit_transform(train), atol=1e-9)
    assert_allclose(model.eigenvalues_, ref.eigenvalues_, atol=1e-10)
    assert_allclose(model.eigenvectors_, ref.eigenvectors_, atol=1e-10)
    assert_allclose(model.transform(train), z, atol=1e-9)
    expected = ref.transform(query)
    assert_allclose(model.transform(sparse.csr_array(query)), expected, atol=1e-9)
    if inverse:
        assert_allclose(model.dual_coef_, ref.dual_coef_, atol=1e-8)
        assert_allclose(model.inverse_transform(expected), ref.inverse_transform(expected), atol=1e-8)
    model.set_params(fit_inverse_transform=False).fit(sparse.csr_matrix(train))
    assert_allclose(model.transform(query), expected, atol=1e-9)
    assert not hasattr(model, "dual_coef_")
    with pytest.raises(ValueError):
        model.inverse_transform(z)


def test_kernel_pca_null_directions_and_non_psd_input():
    x = np.arange(10).reshape(-1, 1)
    assert rust.KernelPCA().fit_transform(x).shape == (10, 1)
    fit = rust.KernelPCA(4).fit(x)
    assert_allclose(fit.transform(x)[:, 1:], 0.)
    assert rust.KernelPCA(4, remove_zero_eig=True).fit_transform(x).shape == (10, 1)
    with pytest.raises(ValueError):
        rust.KernelPCA(kernel="precomputed").fit(-np.eye(4))
    with pytest.raises(ValueError):
        rust.KernelPCA(kernel="precomputed", fit_inverse_transform=True).fit(np.eye(4))


@pytest.mark.parametrize("k,whiten", [(5, False), (8, True), (0.91, False)])
def test_pca_held_out_digits(k, whiten):
    x = load_digits().data[:, ::-1]
    train, test = x[:1400], x[1400:]
    pca = rust.PCA(k, whiten=whiten).fit(train)
    ref = decomposition.PCA(k, whiten=whiten, svd_solver="full").fit(train)
    assert clone(pca).get_params() == pca.get_params()
    assert pca.n_components_ == ref.n_components_
    for attr in ["mean_", "components_", "explained_variance_", "explained_variance_ratio_",
                 "noise_variance_", "singular_values_"]:
        assert_allclose(getattr(pca, attr), getattr(ref, attr), atol=1e-9)
    z = pca.transform(test)
    assert_allclose(z, ref.transform(test), atol=1e-8)
    assert_allclose(pca.transform(sparse.csr_array(test)), z, atol=1e-10)
    assert_allclose(pca.inverse_transform(z), ref.inverse_transform(z), atol=1e-9)
    if whiten:
        assert_allclose(np.cov(pca.transform(train).T), np.eye(k), atol=1e-10)


def test_pca_wide_low_rank_matrix_and_invalid_fit():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(10, 4)) @ rng.normal(size=(4, 51))
    model = rust.PCA().fit(x)
    assert model.n_components_ == 10
    assert_allclose(model.inverse_transform(model.transform(x)), x, atol=1e-11)
    for k in [0, 11, True, 1.5, -1]:
        with pytest.raises(ValueError):
            rust.PCA(k).fit(x)
    with pytest.raises(ValueError):
        model.fit(x[:1])
    with pytest.raises(ValueError):
        model.transform(x[:, :-1])
    assert model.n_samples_ == len(x)


@pytest.mark.parametrize("whiten", [False, True])
@pytest.mark.parametrize("shape", [(40, 6), (12, 30), (100, 45)])
def test_sparse_pca_centered_spectrum_and_held_out(shape, whiten):
    rng = np.random.default_rng(16)
    train = rng.normal(size=shape)
    train[np.abs(train) < .8] = 0
    # A mean offset distinguishes centered PCA from TruncatedSVD.
    train[:, 0] += 7
    query = rng.normal(size=(9, shape[1])) + 2
    x = sparse.csr_matrix(train)
    k = min(5, min(shape) - 1)
    model = rust.PCA(k, whiten=whiten).fit(x)
    ref = decomposition.PCA(k, whiten=whiten, random_state=16).fit(x)
    for attr in ["mean_", "explained_variance_", "explained_variance_ratio_",
                 "singular_values_", "noise_variance_"]:
        assert_allclose(getattr(model, attr), getattr(ref, attr), atol=1e-8)
    assert_allclose(model.components_.T @ model.components_,
                    ref.components_.T @ ref.components_, atol=1e-8)
    # Compare scores after resolving the arbitrary signs of eigenvectors.
    signs = np.sign(np.sum(model.components_ * ref.components_, axis=1))
    expected = ref.transform(query) * signs
    assert_allclose(model.transform(query), expected, atol=1e-8)
    assert_allclose(model.transform(sparse.csr_array(query)), expected, atol=1e-8)
    assert_allclose(model.inverse_transform(model.transform(x)),
                    ref.inverse_transform(ref.transform(x)), atol=1e-8)
    assert model.n_samples_ == shape[0]
    if whiten:
        assert_allclose(np.cov(model.transform(x).T), np.eye(k), atol=1e-8)


@pytest.mark.parametrize("shape", [(40, 6), (6, 40)])
def test_sparse_pca_component_boundary(shape):
    x = sparse.csr_array(np.random.default_rng(16).normal(size=shape))
    limit = min(shape)
    assert rust.PCA().fit(x).n_components_ == limit - 1
    assert rust.PCA(limit - 1).fit(x).n_components_ == limit - 1
    for k in [0, limit, limit + 1, .9]:
        for cls in [rust.PCA, decomposition.PCA]:
            with pytest.raises(ValueError):
                cls(k).fit(x)


@pytest.mark.parametrize("compressed", [False, True])
def test_uncentered_svd_rotated_signal_and_offset(compressed):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(400, 37))
    x[x < 1.2] = 0
    x[:, :4] *= [30, 20, 15, 12]
    x[:, -1] += 5.0
    train, query = x[:300], x[300:]
    fit_x = sparse.csr_matrix(train) if compressed else train
    model = rust.TruncatedSVD(5, random_state=17).fit(fit_x)
    ref = decomposition.TruncatedSVD(5, algorithm="arpack", random_state=17).fit(fit_x)
    a, b = model.components_, ref.components_
    assert_allclose(a.T @ a, b.T @ b, atol=1e-7)
    for attr in ["singular_values_", "explained_variance_", "explained_variance_ratio_"]:
        assert_allclose(getattr(model, attr), getattr(ref, attr), atol=1e-7)
    z = model.transform(sparse.csr_array(query))
    assert_allclose(z, ref.transform(query), atol=1e-6)
    assert_allclose(model.inverse_transform(z), ref.inverse_transform(z), atol=1e-6)


def test_sparse_svd_uses_a_reproducible_range_for_text():
    rng = np.random.default_rng(97)
    train = sparse.random(125, 310, density=0.035, random_state=rng, format="csr")
    model = rust.TruncatedSVD(5, n_iter=3, random_state=5)
    a = model.fit_transform(train)
    b = clone(model).fit_transform(train)
    assert_allclose(a, b)
    assert_allclose(model.components_ @ model.components_.T, np.eye(5), atol=1e-10)
    optimum = np.linalg.svd(train.toarray(), compute_uv=False)[:5]
    assert np.sum(a ** 2) > 0.95 * np.sum(optimum ** 2)


@pytest.mark.parametrize("whiten", [False, True])
def test_incremental_pca_shifted_batches_and_tiny_tail(whiten):
    rng = np.random.default_rng(93)
    x = rng.normal(size=(303, 15))
    x[100:250] += np.linspace(-7., 8., 15)
    query = rng.normal(size=(21, 15))
    params = dict(n_components=7, batch_size=50, whiten=whiten)
    model = rust.IncrementalPCA(**params).fit(x)
    ref = decomposition.IncrementalPCA(**params).fit(x)
    assert model.n_samples_seen_ == len(x)
    sparse_fit = rust.IncrementalPCA(**params).fit(sparse.csc_matrix(x))
    assert_allclose(sparse_fit.transform(query), ref.transform(query), atol=1e-9)
    for attr in ["var_", "mean_", "components_", "explained_variance_ratio_", "singular_values_", "noise_variance_"]:
        assert_allclose(getattr(model, attr), getattr(ref, attr), atol=1e-9)
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-9)
    before = model.transform(query)
    with pytest.raises(ValueError):
        model.partial_fit(np.ones((4, 16)))
    assert_allclose(model.transform(query), before)
    for fit in [ref, model]:
        fit.partial_fit(x[-1:])
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-9)


def test_truncated_svd_accepts_none_random_state():
    x = np.arange(20., dtype=float).reshape(5, 4)
    z = rust.TruncatedSVD(n_components=2, random_state=None).fit_transform(x)
    assert z.shape == (5, 2)
    with pytest.raises(ValueError):
        rust.TruncatedSVD(n_components=2, random_state=-1).fit(x)
