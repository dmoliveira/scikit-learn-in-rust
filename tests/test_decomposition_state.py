"""A saved basis should still score new rows and learn from the next batch."""
import os

import joblib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix
from sklearn import decomposition, kernel_approximation
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("cls,options", [(rust.PCA, {}), (rust.PCA, {"whiten": True}),
                                         (rust.TruncatedSVD, {})])
@pytest.mark.parametrize("make", [np.asarray, csr_matrix])
def test_projection_precision_and_mixed_queries(restore, cls, options, make):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(38, 9)).astype(np.float32)
    model = cls(3, random_state=9, **options)
    assert model.fit_transform(make(x)).dtype == np.float32
    saved = restore(model)
    for attr in ("components_", "singular_values_", "explained_variance_", "explained_variance_ratio_"):
        assert getattr(saved, attr).dtype == np.float32
    if cls is rust.PCA:
        assert saved.mean_.dtype == np.float32
    d = saved.components_.astype(float)
    mean = getattr(saved, "mean_", 0.)
    scale = np.maximum(saved.explained_variance_**.5, np.finfo(np.float32).eps) if options else 1.
    for dtype in (np.float32, np.float64):
        q = rng.normal(size=(5, 9)).astype(dtype)
        expected = (q.astype(float) - mean) @ d.T / scale
        for query in (q, csr_matrix(q)):
            actual = saved.transform(query)
            assert actual.dtype == dtype
            assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
            restored = saved.inverse_transform(actual)
            assert restored.dtype == dtype
            assert_allclose(restored, (actual.astype(float) * scale) @ d + mean, atol=1e-7)
    with pytest.raises(ValueError):
        model.fit(x * np.float32(1e25))
    assert_array_equal(model.transform(x), saved.transform(x))
    model.fit(x.astype(float))
    assert model.transform(x).dtype == np.float64


def test_single_precision_whitening_uses_the_same_floor_in_both_directions():
    x = np.array([[-1e-10], [0.], [1e-10]], dtype=np.float32)
    model = rust.PCA(1, whiten=True).fit(x)
    z = model.transform(x)
    assert_allclose(z, x / np.finfo(np.float32).eps)
    assert_allclose(model.inverse_transform(z), x)


@pytest.mark.parametrize("cls", [rust.SparsePCA, rust.MiniBatchSparsePCA])
@pytest.mark.parametrize("ridge", [0., .25])
def test_sparse_projection_precision(restore, cls, ridge):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(40, 9)).astype(np.float32)
    opts = dict(n_components=3, method="cd", alpha=.1, max_iter=3, random_state=12,
                ridge_alpha=ridge)
    model = cls(**opts).fit(x)
    ref = getattr(decomposition, cls.__name__)(**opts).fit(x)
    assert model.components_.dtype == model.mean_.dtype == ref.components_.dtype == np.float32
    saved = restore(model)
    d = model.components_.astype(np.float64)
    a = np.vstack([d.T, np.sqrt(ridge) * np.eye(3)])
    for dtype in (np.float32, np.float64):
        q = rng.normal(size=(7, 9)).astype(dtype)
        b = np.vstack([(q.astype(np.float64) - model.mean_).T, np.zeros((3, 7))])
        expected = np.linalg.lstsq(a, b, rcond=None)[0].T
        for query in (q, csr_matrix(q)):
            actual = saved.transform(query)
            assert actual.dtype == ref.transform(q).dtype == np.float32
            assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        z = q[:, :3]
        inverse = saved.inverse_transform(z)
        assert inverse.dtype == ref.inverse_transform(z).dtype == dtype
        assert_allclose(inverse, z @ d + model.mean_, atol=1e-7)
    with pytest.raises(ValueError):
        model.fit(np.full(x.shape, np.nan))
    assert_array_equal(model.transform(x), saved.transform(x))
    model.fit(x.astype(np.float64))
    assert model.components_.dtype == model.transform(x).dtype == np.float64


@pytest.mark.parametrize("method", ["cd", "lars"])
@pytest.mark.parametrize("ridge", [0., .01, .7])
@pytest.mark.parametrize("alpha", [.01, 1e6])
def test_minibatch_ridge_uses_fitted_encoder_after_restore(restore, ridge, alpha, method):
    rng = np.random.default_rng(23)
    x = rng.normal(size=(44, 8)) + np.arange(8)
    q = rng.normal(size=(7, 8))
    q[::2] = 0.
    opts = dict(n_components=3, alpha=alpha, random_state=4, max_iter=3, method=method)
    model = rust.MiniBatchSparsePCA(ridge_alpha=ridge, **opts).fit(x)
    assert clone(model).ridge_alpha == ridge
    basis = model.components_
    assert_array_equal(basis, rust.MiniBatchSparsePCA(**opts).fit(x).components_)
    if ridge:
        encoder = np.linalg.solve(basis @ basis.T + ridge * np.eye(3), basis)
    else:
        encoder = np.linalg.pinv(basis.T)
    expected = (q - x.mean(axis=0)) @ encoder.T
    saved = restore(model.set_params(ridge_alpha=10.))
    assert_allclose(saved.transform(q), expected, atol=1e-10)
    assert_allclose(saved.transform(csr_matrix(q)), expected, atol=1e-10)
    assert_allclose(saved.inverse_transform(expected), expected @ basis + x.mean(axis=0), atol=1e-10)
    with pytest.raises(ValueError, match="cd or lars"):
        saved.set_params(method="invalid").fit(x)
    assert_array_equal(saved.transform(q), model.transform(q))
    saved.set_params(method=method)
    for bad in (-1., np.nan, np.inf):
        with pytest.raises(ValueError, match="ridge"):
            saved.set_params(ridge_alpha=bad).fit(x)
        assert_array_equal(saved.transform(q), model.transform(q))


@pytest.mark.parametrize("kernel", ["linear", "rbf", "precomputed"])
def test_kernel_pca_precision_and_centering(restore, kernel):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(22, 6)).astype(np.float32)
    q = rng.normal(size=(7, 6)).astype(np.float32)
    if kernel == "precomputed":
        q, x = q @ x.T, x @ x.T
    model = rust.KernelPCA(3, kernel=kernel, gamma=.2, fit_inverse_transform=kernel != "precomputed")
    z = model.fit_transform(x)
    saved = restore(model)
    assert z.dtype == saved.eigenvectors_.dtype == saved.eigenvalues_.dtype == saved.X_fit_.dtype == np.float32
    def gram(a, b):
        if kernel == "precomputed":
            return a.astype(float)
        if kernel == "linear":
            return a.astype(float) @ b.T
        return np.exp(-.2 * ((a.astype(float)[:, None] - b)**2).sum(axis=2))
    block = gram(q, x) - gram(x, x).mean(axis=0)
    axes = saved.eigenvectors_.astype(float)
    roots = np.sqrt(saved.eigenvalues_.astype(float))
    expected = (block - block.mean(axis=1, keepdims=True)) @ axes / roots
    for dtype in (np.float32, np.float64):
        actual = saved.transform(q.astype(dtype))
        assert actual.dtype == dtype
        assert_allclose(actual, expected, atol=1e-12)
        if kernel != "precomputed":
            assert saved.dual_coef_.dtype == saved.X_transformed_fit_.dtype == np.float32
            restored = saved.inverse_transform(actual)
            assert restored.dtype == dtype
            assert_allclose(restored, gram(actual, axes * roots) @ saved.dual_coef_, atol=1e-12)
            assert_allclose(saved.transform(csr_matrix(q.astype(dtype))), expected, atol=1e-12)
    model.fit(x.astype(float))
    assert model.transform(q).dtype == np.float64


@pytest.mark.parametrize("drop", [False, True])
def test_a_rank_two_kernel_can_have_three_named_coordinates(restore, drop):
    x = np.array([[1., 2.], [2., 5.], [3., 1.], [7., 4.], [9., 1.]])
    q = np.array([[-2., 0.], [4., 5.]])
    opts = dict(n_components=3, remove_zero_eig=drop, fit_inverse_transform=not drop, alpha=.4)
    train = csr_matrix(x) if drop else x
    model = rust.KernelPCA(**opts).fit(train)
    ref = decomposition.KernelPCA(**opts).fit(train)
    z = model.transform(q)
    assert_allclose(z, ref.transform(q), atol=1e-10, rtol=0.)
    model.set_params(kernel="rbf", n_components=1, fit_inverse_transform=drop)
    saved = restore(model)
    assert_array_equal(saved.get_feature_names_out(), ref.get_feature_names_out())
    assert_array_equal(saved.transform(q), z)
    assert_array_equal(saved.transform(csr_matrix(q)), model.transform(csr_matrix(q)))
    if drop:
        with pytest.raises(ValueError):
            saved.inverse_transform(z)
    else:
        assert_array_equal(z[:, 2], 0.)
        assert_array_equal(saved.inverse_transform(z), model.inverse_transform(z))
        assert_allclose(saved.inverse_transform(z), ref.inverse_transform(z), atol=1e-10, rtol=0.)
    with pytest.raises(ValueError):
        saved.transform(q[:, :1])


def test_an_oversized_landmark_request_keeps_the_sampled_rows(restore):
    x = csr_matrix([[1., 2.], [2., 5.], [3., 1.], [7., 4.], [9., 1.]])
    q = csr_matrix([[-2., 0.], [4., 5.]])
    with pytest.warns(UserWarning, match="n_components"):
        model = rust.Nystroem(n_components=8, random_state=17).fit(x)
    ref = kernel_approximation.Nystroem(n_components=5, random_state=17).fit(x)
    z = model.transform(q)
    assert_allclose(z, ref.transform(q), atol=1e-10, rtol=0.)
    model.set_params(n_components=1, kernel="linear", random_state=42)
    saved = restore(model)
    assert_array_equal(saved.component_indices_, ref.component_indices_)
    assert_array_equal(saved.get_feature_names_out(), ref.get_feature_names_out())
    assert_array_equal(saved.components_.toarray(), ref.components_.toarray())
    assert_array_equal(saved.transform(q), z)
    assert_array_equal(saved.transform(q.toarray()), model.transform(q.toarray()))
    with pytest.raises(ValueError):
        saved.transform(q[:, :1])


def test_refitting_sparse_axes_on_a_copy_leaves_the_original_encoder_intact(restore):
    rng = np.random.default_rng(161)
    x = rng.integers(1, 11, (72, 4)).astype(float)
    q = rng.integers(1, 11, (17, 4)).astype(float)
    opts = dict(n_components=2, max_iter=10, random_state=17)
    model = rust.SparsePCA(**opts).fit(x)
    ref = decomposition.SparsePCA(**opts).fit(x)
    z = model.transform(q)
    # Independent sparse dictionary solvers can stop at slightly different loadings.
    assert_allclose(z, ref.transform(q), atol=3e-6, rtol=0.)
    model.set_params(n_components=1, ridge_alpha=3.)
    saved = restore(model)
    assert saved._model is not model._model
    assert not np.shares_memory(saved.components_, model.components_)
    assert_array_equal(saved.get_feature_names_out(), ref.get_feature_names_out())
    assert_array_equal(saved.transform(q), z)
    assert_array_equal(saved.inverse_transform(z), model.inverse_transform(z))
    assert_allclose(saved.inverse_transform(z), ref.inverse_transform(z), atol=3e-6, rtol=0.)
    assert saved.fit(x[:, :3]).transform(q[:, :3]).shape == (17, 1)
    assert_array_equal(model.transform(q), z)


def test_worker_projects_new_rows_in_the_saved_coordinate_system():
    def project(models, query):
        return os.getpid(), [(m.transform(query), m.get_feature_names_out()) for m in models]

    rng = np.random.default_rng(161)
    x = rng.integers(1, 11, (72, 4)).astype(float)
    q = rng.integers(1, 11, (17, 4)).astype(float)
    models = [rust.KernelPCA(2).fit(x), rust.Nystroem(n_components=5, random_state=17).fit(x),
              rust.SparsePCA(2, max_iter=10, random_state=17).fit(x)]
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        (pid, outputs), = joblib.Parallel(n_jobs=2)([joblib.delayed(project)(models, q)])
    assert pid != os.getpid()
    for model, (z, names) in zip(models, outputs, strict=True):
        assert_array_equal(z, model.transform(q))
        assert_array_equal(names, model.get_feature_names_out())


@pytest.mark.parametrize("model", [
    rust.PCA(3, whiten=True, random_state=8),
    rust.TruncatedSVD(3, random_state=8),
    rust.NMF(3, shuffle=True, random_state=8),
    rust.MiniBatchNMF(3, batch_size=5, random_state=8),
], ids=["centered", "uncentered", "shuffled", "mini-batch"])
def test_sparse_fits_keep_held_out_coordinates_and_inverse(restore, model):
    rng = np.random.default_rng(20)
    x = rng.uniform(.1, 2., (39, 17))
    x[rng.random(x.shape) < .4] = 0.
    x[:, 0] += 100.
    model.fit(csr_matrix(x[:31]))
    query = csr_matrix(x[31:])
    expected = model.transform(query)  # Populate PCA's lazy centering plan.
    saved = restore(model)
    assert_array_equal(saved.transform(query), expected)
    assert_array_equal(saved.inverse_transform(expected), model.inverse_transform(expected))
    assert_array_equal(saved.transform(x[31:]), model.transform(x[31:]))


@pytest.mark.parametrize("model", [
    rust.FastICA(2, random_state=2),
    rust.FastICA(whiten=False, w_init=np.eye(4), random_state=2),
    rust.FactorAnalysis(0),
    rust.FactorAnalysis(2, rotation="varimax"),
], ids=["ica", "prewhitened", "diagonal", "rotated"])
def test_latent_maps_and_gaussian_posterior(restore, model):
    x = np.random.default_rng(141).laplace(size=(203, 4))
    train, query = x[:190], x[190:]
    if getattr(model, "whiten", None) is False:
        basis = rust.PCA(whiten=True).fit(train)
        train, query = basis.transform(train), basis.transform(query)
    model.fit(train)
    saved = restore(model)
    z = model.transform(query)
    assert_array_equal(saved.transform(query), z)
    assert_array_equal(saved.transform(csr_matrix(query)), model.transform(csr_matrix(query)))
    assert_array_equal(saved.inverse_transform(z), model.inverse_transform(z))
    if isinstance(model, rust.FactorAnalysis):
        assert_array_equal(saved.score_samples(query), model.score_samples(query))
        assert_array_equal(saved.get_precision(), model.get_precision())
    else:
        assert hasattr(saved, "whitening_") == (model.whiten is not False)
        assert_array_equal(saved.mixing_, model.mixing_)


def test_streaming_pca_keeps_the_scatter_after_a_change_of_units(restore):
    x = np.random.default_rng(4).normal(size=(62, 8))
    x[40:56] += np.arange(8)
    model = rust.IncrementalPCA(3, whiten=True).partial_fit(x[:23]).partial_fit(x[23:40])
    query = csr_matrix(x[56:])
    before = model.transform(query)
    saved = restore(model)
    assert_array_equal(saved.transform(query), before)
    saved.set_params(whiten=False).partial_fit(x[40:56])
    assert model.n_samples_seen_ == 40
    assert_array_equal(model.transform(query), before)
    model.set_params(whiten=False).partial_fit(x[40:56])
    assert saved.n_samples_seen_ == 56
    assert_array_equal(saved.var_, model.var_)
    assert_array_equal(saved.explained_variance_ratio_, model.explained_variance_ratio_)
    assert_array_equal(saved.transform(query), model.transform(query))


def test_equal_dictionaries_can_learn_differently(restore):
    # The first row leaves H=[1,1], but each denominator becomes 1+s².
    for s, answer in [(1., [4/3, 2/3]), (2., [7/6, 5/6])]:
        model = rust.MiniBatchNMF(1, init="custom", forget_factor=1.)
        model.partial_fit([[s, s]], W=[[1.]], H=[[1., 1.]])
        saved = restore(model)
        saved.partial_fit([[2., 0.]])
        assert_allclose(model.components_, [[1., 1.]], atol=1e-14, rtol=0.)
        assert_allclose(saved.components_, [answer], atol=1e-14, rtol=0.)


def test_mini_batch_nmf_keeps_discount_and_initial_loss(restore):
    x = np.random.default_rng(7).uniform(.1, 1., (43, 13))
    model = rust.MiniBatchNMF(5, batch_size=3, random_state=20, beta_loss="kullback-leibler",
                              forget_factor=.4)
    model.partial_fit(x[:10]).partial_fit(x[10:20])
    query = x[36:]
    before = model.transform(query)
    saved = restore(model)
    for branch in (saved, model):
        assert_array_equal(model.transform(query), before)
        branch.set_params(beta_loss="frobenius", forget_factor=.9, alpha_W=.1)
        branch.partial_fit(csr_matrix(x[20:36]))
    assert saved.n_steps_ == model.n_steps_ == 3
    assert_array_equal(saved.components_, model.components_)
    assert_array_equal(saved.transform(query), model.transform(query))


@pytest.mark.parametrize("start,epochs", [("fit", 0), ("fit", 3), ("partial_fit", 3)])
def test_topics_resume_sampler_and_batch_schedule(restore, start, epochs):
    x = csr_matrix(np.random.default_rng(19).poisson(.7, (46, 15)))
    model = rust.LatentDirichletAllocation(3, random_state=4, batch_size=5, max_iter=epochs,
                                          max_doc_update_iter=3, total_samples=93.)
    getattr(model, start)(x[:18])
    query = x[39:]
    before = model.transform(query, normalize=False)
    saved = restore(model)
    assert_array_equal(saved.transform(query, normalize=False), before)
    assert saved.perplexity(query) == model.perplexity(query)
    batches = model.n_batch_iter_
    for branch in (saved, model):
        assert_array_equal(model.transform(query, normalize=False), before)
        branch.set_params(batch_size=4, learning_decay=.6, random_state=37)
        branch.partial_fit(x[18:39])
    assert saved.n_batch_iter_ == model.n_batch_iter_ == batches + 6
    assert saved.n_iter_ == model.n_iter_
    assert not hasattr(saved, "bound_")
    assert_array_equal(saved.components_, model.components_)
    assert_array_equal(saved.exp_dirichlet_component_, model.exp_dirichlet_component_)
    assert_array_equal(saved.transform(query), model.transform(query))
