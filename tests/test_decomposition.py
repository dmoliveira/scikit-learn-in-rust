"""Check spectra, projectors and held-out reconstructions against scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import decomposition
from sklearn.base import clone
from sklearn.datasets import load_digits

import sklearn_rust as rust


@pytest.mark.parametrize("method,positive", [("cd", False), ("cd", True), ("lars", False)])
@pytest.mark.parametrize("atoms", [False, True])
def test_minibatch_training_options(method, positive, atoms):
    x = np.random.default_rng(167).normal(size=(24, 6))
    opts = dict(n_components=3, alpha=.2, batch_size=24, max_iter=1, shuffle=False,
                random_state=17, fit_algorithm=method, positive_dict=atoms,
                positive_code=positive, transform_algorithm="lasso_cd")
    initial = np.eye(3, 6)
    ref = decomposition.MiniBatchDictionaryLearning(dict_init=initial.copy(), **opts).fit(x)
    model = rust.MiniBatchDictionaryLearning(dict_init=initial, **opts).fit(x)
    assert_allclose(model.components_, ref.components_, atol=1e-12)
    if atoms:
        assert np.all(model.components_ >= 0.)
    before = model.transform(x)
    if positive:
        assert np.all(before >= 0.)
    assert_array_equal(clone(model).fit(x).transform(x), before)
    with pytest.raises(ValueError):
        model.set_params(fit_algorithm="lars", positive_code=True).fit(x)
    model.set_params(**opts)
    assert_array_equal(model.transform(x), before)


@pytest.mark.parametrize("algorithm", ["omp", "lars", "lasso_lars", "lasso_cd", "threshold"])
def test_minibatch_coding_after_fit(algorithm):
    rng = np.random.default_rng(167)
    x, q = rng.normal(size=(33, 9)), rng.normal(size=(6, 9))
    model = rust.MiniBatchDictionaryLearning(4, alpha=.23, max_iter=2, random_state=42).fit(x)
    atoms = model.components_.copy()
    assert_array_equal(model.transform(q), rust.SparseCoder(atoms).transform(q))
    del model.transform_algorithm
    assert model.transform_algorithm == "lasso_cd"
    original = model.transform(q)
    opts = dict(transform_algorithm=algorithm, transform_alpha=.15,
                transform_n_nonzero_coefs=2, transform_max_iter=50)
    model.set_params(**opts)
    expected = rust.SparseCoder(atoms, **opts).transform(q)
    assert_array_equal(model.transform(q), expected)
    model.set_params(split_sign=True)
    split = model.transform(q)
    assert_array_equal(split, np.hstack([expected.clip(min=0), (-expected).clip(min=0)]))
    assert_allclose(model.inverse_transform(split), expected @ atoms, atol=1e-12)
    assert len(model.get_feature_names_out()) == 8
    assert_array_equal(clone(model).fit(x).transform(q), split)
    with pytest.raises(ValueError):
        model.inverse_transform(expected)
    for bad in (dict(transform_algorithm="bad"), dict(transform_max_iter=0),
                dict(transform_alpha=np.nan), dict(transform_n_nonzero_coefs=0)):
        with pytest.raises(ValueError):
            model.set_params(**(opts | bad)).transform(q)
    model.set_params(transform_algorithm="lasso_cd", transform_alpha=None, split_sign=False,
                     transform_n_nonzero_coefs=None, transform_max_iter=1000, alpha=5.)
    assert_array_equal(model.transform(q), original)
    assert_array_equal(model.components_, atoms)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_minibatch_initial_atoms(k):
    x = np.array([[1., 2.], [3., 4.], [1., 1.], [2., 2.]])
    initial = np.asfortranarray([[2., 0.], [0., 1.]])
    original = initial.copy()
    opts = dict(n_components=k, alpha=.1, batch_size=4, max_iter=1, shuffle=False, random_state=42)
    expected = decomposition.MiniBatchDictionaryLearning(
        dict_init=initial.copy(), fit_algorithm="cd", **opts).fit(x)
    model = rust.MiniBatchDictionaryLearning(dict_init=initial, fit_algorithm="cd", **opts).fit(x)
    assert_allclose(model.components_, expected.components_, atol=1e-12)
    assert_array_equal(initial, original)
    assert_array_equal(clone(model).fit(x).components_, model.components_)
    before = model.transform(x)
    initial.fill(0.)
    assert_array_equal(model.transform(x), before)
    for bad in ([1., 2.], [[1.]], [[np.inf, 1.]], np.empty((0, 2))):
        with pytest.raises(ValueError):
            model.set_params(dict_init=bad).fit(x)
        assert_array_equal(model.transform(x), before)
    del model.dict_init
    assert clone(model).dict_init is None


@pytest.mark.parametrize("method", ["cd", "lars"])
@pytest.mark.parametrize("tol,patience", [(0., None), (0., 0), (10., None)])
def test_sparse_pca_stopping_and_saved_scores(method, tol, patience, restore):
    x = np.random.default_rng(167).normal(size=(21, 7)).astype(np.float32)
    opts = dict(n_components=3, alpha=.2, batch_size=3, max_iter=5, random_state=8,
                method=method, shuffle=False, tol=tol, max_no_improvement=patience)
    fit = clone(rust.MiniBatchSparsePCA(**opts)).fit(x)
    ref = decomposition.MiniBatchSparsePCA(**opts).fit(x.astype(float))
    assert fit.n_iter_ == ref.n_iter_ == (5 if not tol and patience is None else 2)
    scores = fit.transform(x[:4])
    assert scores.dtype == np.float32
    saved = restore(fit)
    assert saved.n_iter_ == fit.n_iter_
    assert_array_equal(saved.transform(x[:4]), scores)
    with pytest.raises(ValueError, match="tol"):
        saved.set_params(tol=-1.).fit(x)
    assert_array_equal(saved.transform(x[:4]), scores)


@pytest.mark.parametrize("cls", [rust.MiniBatchDictionaryLearning, rust.MiniBatchSparsePCA])
def test_minibatch_order_and_failed_refit(cls):
    x = np.random.default_rng(72).normal(size=(19, 11))
    original = x.copy()
    opts = dict(n_components=3, batch_size=4, max_iter=3, alpha=.2, random_state=11)
    default = cls(**opts).fit(x)
    assert_array_equal(default.components_, cls(shuffle=True, **opts).fit(x).components_)
    ordered = cls(shuffle=False, **opts).fit(x)
    assert not np.allclose(default.components_, ordered.components_)
    assert_array_equal(ordered.components_, clone(ordered).fit(x).components_)
    assert_array_equal(original, x)
    if cls is rust.MiniBatchSparsePCA:
        data = (x - ordered.mean_).T
        dictionary = rust.MiniBatchDictionaryLearning(
            shuffle=False, fit_algorithm=ordered.method,
            transform_algorithm="lasso_" + ordered.method, **opts).fit(data)
        components = dictionary.transform(data).T
        peaks = components[np.arange(3), np.argmax(abs(components), axis=1)]
        scale = np.copysign(np.linalg.norm(components, axis=1), peaks)
        assert_allclose(ordered.components_, components / scale[:, None], atol=1e-12)
    expected = ordered.transform(x)
    for bad in (0, 1, "false", None):
        with pytest.raises(ValueError, match="shuffle"):
            ordered.set_params(shuffle=bad).fit(x)
        assert_array_equal(ordered.transform(x), expected)
    del ordered.shuffle
    assert clone(ordered).shuffle is True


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


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
def test_linear_kernel_pca_centers_before_multiplying_timestamps(layout, restore):
    t = 1_700_000_000.
    x = np.array([[t], [t + 1], [t + 2]])
    model = rust.KernelPCA(1)
    z = model.fit_transform(layout(x))
    saved = restore(model)
    assert_allclose(saved.eigenvalues_, [2.], rtol=0, atol=1e-10)
    assert_allclose(np.abs(z[2] - z[0]), 2., rtol=0, atol=1e-10)
    for query in [np.asarray, sparse.csr_matrix]:
        assert_allclose(saved.transform(query(x)), z, rtol=0, atol=1e-10)
        score = saved.transform(query([[t - 1], [t + 4], [0.]]))
        assert_allclose(score[:, 0] * np.sign(z[2, 0]), [-2., 3., -t - 1], rtol=1e-12, atol=1e-10)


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


def test_constant_pca_has_no_explained_variance_or_whitened_signal(restore):
    x = np.tile([1.1, -.1], (10, 1))
    with pytest.raises(ValueError, match="constant"):
        rust.PCA(.9).fit(x)
    pca = restore(rust.PCA(1, whiten=True).fit(x))
    assert_allclose(pca.mean_, x[0], rtol=0, atol=0)
    assert_allclose(pca.explained_variance_, [0.], rtol=0, atol=0)
    assert np.isnan(pca.explained_variance_ratio_[0])
    assert_allclose(pca.transform(x), 0., rtol=0, atol=0)


@pytest.mark.parametrize("scale", [1., 1e-17, 1e-100])
def test_inverse_whitening_recovers_small_full_rank_inputs(scale, restore):
    x = scale * np.array([[-1.], [0.], [1.]])
    pca = restore(rust.PCA(1, whiten=True).fit(x))
    assert_allclose(pca.inverse_transform(pca.transform(x)), x, rtol=1e-12, atol=0.)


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


@pytest.mark.parametrize("shape,k,whiten", [
    ((40, 6), None, False), ((289, 67), 5, True), ((97, 215), 4, False),
])
def test_sparse_pca_centered_axes_and_new_rows(shape, k, whiten):
    rng = np.random.default_rng(183)
    n, p = shape
    x = rng.normal(size=(n + 37, p))
    x[np.abs(x) < 1.4] = 0.
    x[:, :5] *= [8, 6, 5, 4, 3]
    x[:, -1] += 16.
    train = sparse.csc_array(x[:n])
    query = sparse.csr_matrix(x[n:])
    opts = dict(n_components=k, whiten=whiten, random_state=17)
    expected = decomposition.PCA(**opts).fit(train)
    ours = rust.PCA(**opts).fit(train)
    assert ours.n_samples_ == n and ours.n_features_in_ == p
    assert ours.n_components_ == expected.n_components_
    assert clone(ours).get_params() == ours.get_params()
    for attr in ("mean_", "singular_values_", "explained_variance_", "explained_variance_ratio_",
                 "noise_variance_", "components_"):
        assert_allclose(getattr(ours, attr), getattr(expected, attr), atol=1e-9, rtol=1e-9)
    scores = ours.transform(query)
    assert_allclose(scores, expected.transform(query), atol=1e-8)
    assert_allclose(scores, ours.transform(x[n:]), atol=1e-10)
    assert_allclose(ours.inverse_transform(scores), expected.inverse_transform(scores), atol=1e-8)
    if whiten:
        assert_allclose(np.cov(ours.transform(train).T), np.eye(k), atol=1e-10)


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


def test_small_sparse_pca_rejects_unattained_tolerance_and_preserves_fit():
    rows = sparse.csr_array([[1., 2.], [2., -1.], [3., 1.], [0., 4.]])
    model = rust.PCA(1, random_state=11).fit(rows)
    before = model.transform(rows)
    with pytest.raises(ValueError, match="did not converge"):
        model.set_params(tol=1e-20).fit(rows)
    assert_array_equal(model.transform(rows), before)


def test_sparse_pca_passes_tolerance_to_rust_and_keeps_earlier_fit():
    axes = np.diag(np.sqrt(np.arange(128, 0, -1, dtype=float)))
    rows = sparse.csr_array(np.stack((-axes, axes), axis=1).reshape(256, 128))
    default = rust.PCA(1, random_state=11).fit(rows)
    tolerance = np.float32(1e-4)
    model = rust.PCA(1, random_state=11, tol=tolerance).fit(rows)
    assert clone(model).get_params() == model.get_params()
    before = model.components_.copy()
    assert not np.array_equal(before, default.components_)
    for tol in [-1., np.inf, np.nan, None, "1e-4", 10**400]:
        with pytest.raises(ValueError, match="tolerance"):
            model.set_params(tol=tol).fit(rows)
        assert_array_equal(model.components_, before)
    del default.tol
    assert clone(default).get_params()["tol"] == 0.
    assert_array_equal(default.fit(rows).components_, rust.PCA(1, random_state=11, tol=0.).fit(rows).components_)
    dense = [[-1., 0.], [0., 1.], [1., -1.]]
    assert_array_equal(rust.PCA(1, tol=tolerance).fit(dense).components_,
                       rust.PCA(1).fit(dense).components_)


def test_sparse_pca_requires_truncation_and_keeps_previous_fit_on_failure():
    x = sparse.csr_matrix([[1., 0., 5.], [1., 1., 0.], [1., 2., 3.], [1., 4., 0.]])
    model = rust.PCA(1).fit(x)
    before = model.transform(x)
    for k in (0, .8, 3, 4):
        for estimator in (model, decomposition.PCA()):
            with pytest.raises(ValueError):
                estimator.set_params(n_components=k).fit(x)
        assert_array_equal(model.transform(x), before)


@pytest.mark.parametrize("rows", [sparse.csr_matrix, sparse.csr_array])
@pytest.mark.parametrize("rank", [1, 2])
def test_sparse_pca_rejects_unrepresentable_workspace_before_refit(rows, rank):
    control = rows([[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
    model = rust.PCA(rank).fit(control)
    components = model.components_.copy()
    scores = model.transform(control)
    max_elements = np.iinfo(np.intp).max // np.dtype(np.float64).itemsize
    too_wide = rows(([-1., 0., 1.], [0, 0, 0], [0, 1, 2, 3]),
                    shape=(3, max_elements // rank + 1))
    with pytest.raises(ValueError, match="CSR PCA workspace is too large"):
        model.fit(too_wide)
    assert_array_equal(model.components_, components)
    assert_array_equal(model.transform(control), scores)


@pytest.mark.parametrize("compressed", [False, True])
def test_project_sparse_queries_with_large_shared_means(compressed):
    # Fit the reference in ordinary coordinates to isolate cancellation.
    x = np.array([[1., 4., 0.], [2., -1., 0.], [-1., -1., 2.], [-2., -2., -2.]])
    shift = np.array([1e12, 0., 0.])
    test = np.array([[3., 0., 5.], [0., -1., 0.], [-2., 1., 1.]])
    expected = decomposition.PCA(2, whiten=True).fit(x).transform(test)
    train = sparse.csr_matrix(x + shift) if compressed else x + shift
    fit = rust.PCA(2, whiten=True).fit(train)
    assert_allclose(fit.transform(sparse.csr_matrix(test + shift)), expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("name", ["PCA", "IncrementalPCA", "TruncatedSVD", "KernelPCA"])
def test_projection_output_names_use_the_fitted_count(name):
    x = np.random.default_rng(167).normal(size=(40, 7))
    model = getattr(rust, name)(2)
    with pytest.raises(ValueError):
        model.get_feature_names_out()
    expected = getattr(decomposition, name)(2).fit(x)
    model.fit(x)
    assert_array_equal(model.get_feature_names_out(), expected.get_feature_names_out())
    with pytest.raises(ValueError):
        model.get_feature_names_out(["wrong", "width"])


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


@pytest.mark.parametrize("rows", [sparse.csr_matrix, sparse.csr_array])
def test_sparse_svd_rejects_unrepresentable_workspace_before_refit(rows):
    data = ([1., 2.], [0, 1], [0, 1, 2])
    x = rows(data, shape=(2, 3))
    model = rust.TruncatedSVD(1, n_iter=0, random_state=7).fit(x)
    before = model.transform(x)
    components = model.components_.copy()
    limit = np.iinfo(np.intp).max // np.dtype(np.float64).itemsize
    for width in (limit // 2 + 1, limit + 1):
        with pytest.raises(ValueError, match="truncated SVD workspace is too large"):
            model.fit(rows(data, shape=(2, width)))
        assert_array_equal(model.transform(x), before)
        assert_array_equal(model.components_, components)


def test_svd_oversampling_only_controls_the_sparse_fit_and_survives_reload(restore):
    x = np.diag(np.arange(48., 0., -1.))
    rows = sparse.csr_array(x)
    config = rust.TruncatedSVD(3, n_iter=0, random_state=42)
    small = clone(config).set_params(n_oversamples=1).fit(rows)
    wide = clone(config).set_params(n_oversamples=10**100).fit(rows)
    spectrum = np.linalg.svd(x, compute_uv=False)[:3]
    assert_allclose(wide.singular_values_, spectrum, rtol=0., atol=1e-10)
    assert wide.singular_values_[0] - small.singular_values_[0] > 1.
    assert restore(wide).get_params()["n_oversamples"] == 10**100
    assert_array_equal(restore(wide).transform(rows), wide.transform(rows))

    ordinary = config.fit(rows)
    explicit = clone(config).set_params(n_oversamples=np.int64(10)).fit(rows)
    assert_array_equal(ordinary.singular_values_, explicit.singular_values_)
    assert_array_equal(ordinary.components_, explicit.components_)
    del ordinary.n_oversamples
    legacy = restore(ordinary)
    assert legacy.get_params()["n_oversamples"] == 10
    assert_array_equal(legacy.transform(rows), explicit.transform(rows))
    assert_array_equal(legacy.fit(rows).components_, explicit.components_)

    before = explicit.transform(rows)
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="n_oversamples"):
            explicit.set_params(n_oversamples=value).fit(rows)
        assert_array_equal(explicit.transform(rows), before)
    exact = clone(config).set_params(n_oversamples=1).fit(x)
    assert_allclose(exact.singular_values_, spectrum, rtol=0., atol=1e-10)


def test_incremental_noise_uses_the_stacked_axes_after_a_single_row_update(restore):
    model = restore(rust.IncrementalPCA(1).partial_fit([[-2., 0.], [2., 0.]]))
    model.partial_fit([[0., 3.]])
    assert_allclose(model.noise_variance_, 3., rtol=0, atol=1e-12)
    assert_allclose(model.explained_variance_, [4.], rtol=0, atol=1e-12)
    assert_allclose(model.explained_variance_ratio_, [4. / 7.], rtol=0, atol=1e-12)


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


def test_reconfigure_whitening_changes_readout_not_incremental_basis():
    x = np.random.default_rng(174).normal(size=(267, 11)) * np.arange(1, 12)
    model, ref = rust.IncrementalPCA(5), decomposition.IncrementalPCA(5)
    for est in (ref, model):
        est.partial_fit(x[:69])
    for whiten, batch in [(True, x[69:149]), (False, x[149:237])]:
        for est in (ref, model):
            est.set_params(whiten=whiten)
        assert_allclose(model.transform(x[237:]), ref.transform(x[237:]), atol=1e-9)
        for est in (ref, model):
            est.partial_fit(batch)
        assert_allclose(model.components_, ref.components_, atol=1e-9)
        codes = ref.transform(x[237:])
        assert_allclose(model.transform(x[237:]), codes, atol=1e-9)
        assert_allclose(model.inverse_transform(codes), ref.inverse_transform(codes), atol=1e-9)
    with pytest.raises(ValueError):
        model.set_params(n_components=4).partial_fit(x[237:])
    assert model.n_samples_seen_ == 237


def test_truncated_svd_accepts_none_random_state():
    x = np.arange(20., dtype=float).reshape(5, 4)
    z = rust.TruncatedSVD(n_components=2, random_state=None).fit_transform(x)
    assert z.shape == (5, 2)
    with pytest.raises(ValueError):
        rust.TruncatedSVD(n_components=2, random_state=-1).fit(x)
