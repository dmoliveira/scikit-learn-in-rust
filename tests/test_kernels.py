"""Check seeded maps, explicit kernels and held-out transforms against sklearn."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import kernel_approximation as maps
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.preprocessing import KernelCenterer
from sklearn.utils import get_tags

import sklearn_rust as rust


@pytest.fixture
def rows():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(811, 11))
    x[rng.uniform(size=x.shape) < .72] = 0.
    return x[:180, ::-1], x[180:, ::-1]


def test_centerer_applies_training_mean_to_test_kernel(rows):
    x, q = rows
    train, test = x @ x.T, q @ x.T
    model = rust.KernelCenterer().fit(train)
    ref = KernelCenterer().fit(train)
    assert_allclose(model.K_fit_rows_, ref.K_fit_rows_, atol=1e-14)
    assert_allclose(model.K_fit_all_, ref.K_fit_all_, atol=1e-14)
    assert_allclose(model.transform(test), (q-x.mean(0)) @ (x-x.mean(0)).T, atol=1e-13)
    with pytest.raises(ValueError):
        model.fit(test)


@pytest.mark.parametrize("name,params", [
    ("RBFSampler", {"gamma": "scale"}),
    ("RBFSampler", {"gamma": .7}),
    ("SkewedChi2Sampler", {"skewedness": .35}),
    ("PolynomialCountSketch", {"degree": 3, "gamma": .8, "coef0": 1.5}),
    ("PolynomialCountSketch", {"degree": 2, "gamma": .5}),
])
def test_seeded_random_maps_and_sparse_inputs(rows, name, params):
    x, q = rows
    if name == "SkewedChi2Sampler":
        x, q = abs(x), abs(q)
    args = dict(n_components=97, random_state=219, **params)
    ref = getattr(maps, name)(**args).fit(x)
    expected = ref.transform(q)
    for make in (np.asarray, sparse.csr_matrix):
        model = getattr(rust, name)(**args).fit(make(x))
        assert clone(model).get_params() == model.get_params()
        assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
        if name == "PolynomialCountSketch":
            assert_array_equal(model.indexHash_, ref.indexHash_)
            assert_array_equal(model.bitHash_, ref.bitHash_)
        else:
            assert_allclose(model.random_weights_, ref.random_weights_, atol=1e-13)
            assert_allclose(model.random_offset_, ref.random_offset_, atol=1e-13)
        assert_allclose(model.transform(make(q)), expected, atol=1e-11)
        with pytest.raises(ValueError):
            model.transform(q[:, 1:])


@pytest.mark.parametrize("name,params", [
    ("RBFSampler", {"gamma": "scale"}),
    ("RBFSampler", {"gamma": .7}),
    ("SkewedChi2Sampler", {"skewedness": .35}),
])
@pytest.mark.parametrize("make", [np.asarray, sparse.csr_array])
def test_float32_fourier_basis_survives_serialization_and_mixed_queries(rows, name, params, make):
    x, q = (np.abs(a).astype(np.float32) for a in rows)
    opts = dict(random_state=73, n_components=31, **params)
    ref = getattr(maps, name)(**opts).fit(x)
    model = getattr(rust, name)(**opts)
    trained = model.fit_transform(make(x))
    assert trained.dtype == np.float32
    assert get_tags(model).transformer_tags.preserves_dtype == ["float64", "float32"]
    assert_allclose(trained, ref.transform(x), atol=2e-6, rtol=2e-6)
    assert model.random_weights_.dtype == model.random_offset_.dtype == np.float32
    assert_allclose(model.random_weights_, ref.random_weights_, rtol=2e-6)
    assert_allclose(model.random_offset_, ref.random_offset_, atol=5e-7)
    saved = pickle.loads(pickle.dumps(model))
    actual = saved.transform(make(q))
    assert actual.dtype == np.float32
    assert_array_equal(actual, model.transform(make(q)))
    assert_allclose(actual, ref.transform(q), atol=2e-6, rtol=2e-6)
    wide = q.astype(np.float64)
    values = np.log(wide + .35) if name == "SkewedChi2Sampler" else wide
    expected = np.sqrt(2 / 31) * np.cos(values @ saved.random_weights_ + saved.random_offset_)
    mixed = saved.transform(make(wide))
    assert mixed.dtype == np.float64
    assert_allclose(mixed, expected, atol=1e-13, rtol=1e-13)
    with pytest.raises(ValueError):
        saved.set_params(n_components=0).fit(make(wide))
    assert_array_equal(saved.transform(make(q)), actual)
    saved.set_params(n_components=31).fit(make(wide))
    assert saved.transform(make(q)).dtype == np.float64


@pytest.mark.parametrize("name", ["RBFSampler", "SkewedChi2Sampler", "PolynomialCountSketch"])
def test_map_names_keep_fitted_width_until_refit(name):
    x = np.arange(18.).reshape(6, 3)
    model = getattr(rust, name)(n_components=5, random_state=7).fit(x)
    ref = getattr(maps, name)(n_components=5, random_state=7).fit(x)
    with pytest.raises(ValueError):
        model.set_params(n_components=0).fit(x[:, :1])
    for estimator in (ref, model):
        estimator.set_params(n_components=2)
    assert_array_equal(model.get_feature_names_out(["a", "b", "c"]), ref.get_feature_names_out())
    assert len(model.get_feature_names_out()) == model.transform(x).shape[1] == 5
    assert_array_equal(model.fit(x).get_feature_names_out(), ref.fit(x).get_feature_names_out())
    assert len(model.get_feature_names_out()) == model.transform(x).shape[1] == 2


@pytest.mark.parametrize("steps,interval", [(1, None), (2, None), (3, None), (5, .27)])
def test_nonnegative_histograms_stay_sparse(rows, steps, interval):
    x = abs(rows[0])
    args = dict(sample_steps=steps, sample_interval=interval)
    ref = maps.AdditiveChi2Sampler(**args).fit(x)
    model = rust.AdditiveChi2Sampler(**args)
    z = model.fit_transform(sparse.csr_matrix(x))
    assert z.format == "csr" and z.has_canonical_format
    assert_allclose(z.toarray(), ref.transform(x), atol=1e-13)
    assert_allclose(model.transform(x), z.toarray(), atol=1e-13)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    with pytest.raises(ValueError):
        model.transform(-x)


def test_histogram_transform_does_not_learn_a_width():
    x = np.array([[0., 1.25, 2.], [3.1, .5, 0.]])
    model, ref = rust.AdditiveChi2Sampler(), maps.AdditiveChi2Sampler()
    for query in (x, x[:, :1]):
        assert_allclose(model.transform(query), ref.transform(query), atol=1e-13)
        for estimator in (ref, model):
            assert not hasattr(estimator, "n_features_in_")
            with pytest.raises(NotFittedError):
                estimator.get_feature_names_out()
    assert not get_tags(model).requires_fit
    assert get_tags(model).input_tags.positive_only
    frozen = rust.Pipeline([("map", rust.FrozenEstimator(model))])
    assert_allclose(frozen.fit_transform(x), ref.transform(x), atol=1e-13)
    assert_allclose(frozen.transform(x[:, :1]), ref.transform(x[:, :1]), atol=1e-13)
    assert not hasattr(model, "n_features_in_")
    model.fit(x)
    with pytest.raises(ValueError):
        model.transform(x[:, :1])
    with pytest.raises(ValueError):
        model.fit(-x[:, :1])
    assert_allclose(model.transform(x), ref.transform(x), atol=1e-13)


@pytest.mark.parametrize("make", [np.asarray, sparse.csr_matrix])
def test_histogram_transform_uses_current_bands_and_interval(make):
    x = make([[0., 1.25, 2.], [3.1, .5, 0.]])
    model, ref = rust.AdditiveChi2Sampler().fit(x), maps.AdditiveChi2Sampler().fit(x)
    features = ["red", "green", "blue"]
    for opts in (dict(sample_steps=3), dict(sample_interval=.125), dict(sample_steps=1)):
        actual = model.set_params(**opts).transform(x)
        expected = ref.set_params(**opts).transform(x)
        names = model.get_feature_names_out(features)
        assert_array_equal(names, ref.get_feature_names_out(features))
        assert len(names) == actual.shape[1]
        if sparse.issparse(x):
            assert actual.format == "csr" and actual.has_canonical_format
            actual, expected = actual.toarray(), expected.toarray()
        assert_allclose(actual, expected, atol=1e-13)
    for estimator in (ref, model):
        with pytest.raises(ValueError):
            estimator.set_params(sample_steps=4, sample_interval=None).transform(x)


@pytest.mark.parametrize("metric", ["linear", "cosine", "poly", "sigmoid", "rbf",
                                    "laplacian", "chi2", "additive_chi2"])
def test_cross_kernels_including_mixed_inputs(rows, metric):
    x, q = rows
    x, q = x[:38], q[:63]
    x[0] = 0.
    if "chi2" in metric:
        x, q = abs(x), abs(q)
    options = dict(metric=metric, gamma=.31, degree=2, coef0=.7)
    expected = pairwise_kernels(x, q, filter_params=True, **options)
    for a in (x, sparse.csr_matrix(x)):
        for b in (q, sparse.csc_matrix(q)):
            assert_allclose(rust.metrics.pairwise_kernels(a, b, **options), expected, atol=1e-13)


@pytest.mark.parametrize("kernel", ["rbf", "laplacian", "linear", "cosine", "polynomial", "chi2"])
@pytest.mark.parametrize("make", [np.asarray, sparse.csr_matrix])
def test_landmark_precision_and_refits(kernel, make):
    x = np.random.default_rng(162).uniform(.1, 1., (31, 13)).astype(np.float32)
    q = x[::3].copy()
    opts = dict(kernel=kernel, n_components=5, random_state=33)
    model = rust.Nystroem(**opts).fit(make(x))
    ref = maps.Nystroem(**opts).fit(x)
    assert model.components_.dtype == ref.components_.dtype == np.float32
    assert model.normalization_.dtype == ref.normalization_.dtype
    assert ("float32" in get_tags(model).transformer_tags.preserves_dtype) == (kernel != "laplacian")
    assert_array_equal(model.component_indices_, ref.component_indices_)
    assert_allclose(model.normalization_, ref.normalization_, atol=2e-5, rtol=2e-5)
    for dtype in (np.float32, np.float64):
        query = q.astype(dtype)
        expected = ref.transform(query)
        actual = model.transform(make(query))
        assert actual.dtype == expected.dtype
        assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        assert_array_equal(pickle.loads(pickle.dumps(model)).transform(make(query)), actual)
    before = model.transform(q)
    with pytest.raises(ValueError):
        model.fit(np.full(x.shape, np.nan))
    assert_array_equal(model.transform(q), before)
    model.fit(make(x.astype(np.float64)))
    assert model.normalization_.dtype == model.transform(q).dtype == np.float64


@pytest.mark.parametrize("kernel", ["rbf", "laplacian", "polynomial", "sigmoid", "chi2"])
def test_landmark_projection_matches_svd(rows, kernel):
    x, q = rows
    x, q = abs(x) + .02, abs(q)
    opts = dict(kernel=kernel, gamma=.22, n_components=17, random_state=32)
    ref = maps.Nystroem(**opts).fit(x)
    for make in (np.asarray, sparse.csr_matrix):
        fit = rust.Nystroem(**opts).fit(make(x))
        assert_array_equal(fit.component_indices_, ref.component_indices_)
        basis = fit.components_ if make is np.asarray else fit.components_.toarray()
        assert_array_equal(basis, ref.components_)
        assert_allclose(fit.normalization_, ref.normalization_, atol=1e-8)
        assert_allclose(fit.transform(make(q)), ref.transform(q), atol=1e-8)


@pytest.mark.parametrize("kernel", ["rbf", "linear", "laplacian", "cosine", "precomputed"])
@pytest.mark.parametrize("multi", [False, True])
def test_weighted_kernel_ridge_targets(rows, kernel, multi):
    x, q = rows
    x = x[:67]
    y = np.sin(x[:, 0]) - .5*x[:, 1]
    if multi:
        y = np.stack([y, x[:, 2]**2], axis=1)
    weights = np.arange(len(x)) % 4
    opts = dict(alpha=np.array([.3, 1.2]) if multi else .6, kernel=kernel)
    if kernel == "precomputed":
        q, x = pairwise_kernels(q, x, metric="rbf"), pairwise_kernels(x, metric="rbf")
    ref = KernelRidge(**opts).fit(x, y, sample_weight=weights)
    for make in (np.asarray, sparse.csr_matrix):
        fit = rust.KernelRidge(**opts).fit(make(x), y, sample_weight=weights)
        assert_allclose(fit.dual_coef_, ref.dual_coef_, atol=1e-10)
        assert_allclose(fit.predict(make(q)), ref.predict(q), atol=1e-10)
        assert_allclose(fit.score(make(x), y), ref.score(x, y), atol=1e-11)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "precomputed"])
def test_kernel_ridge_scalar_weight_and_failed_refit(kernel):
    x = np.array([[1., 2.], [-1., 4.], [3., -2.]])
    q = np.array([[.5, 1.], [-2., 0.]])
    y = np.array([[1., -1.], [2., 7.], [-1., 0.]])
    if kernel == "precomputed":
        q, x = q @ x.T, x @ x.T
    opts = dict(alpha=np.array([.25, 1.5]), kernel=kernel)
    fit = rust.KernelRidge(**opts)
    for weight in (0., -0., np.float64(0.), 2, 0.5):
        ref = KernelRidge(**opts).fit(x, y, sample_weight=weight)
        for make in (np.asarray, sparse.csr_matrix):
            fit.fit(make(x), y, sample_weight=weight)
            assert_allclose(fit.dual_coef_, ref.dual_coef_, atol=1e-12)
            assert_allclose(fit.predict(make(q)), ref.predict(q), atol=1e-12)
    # sklearn dispatches Python floats separately from all other weights.
    expected = fit.predict(q)
    for w, error in [(0, ValueError), (np.float32(0.), ValueError), ([0., -0., 0.], ValueError),
                     (np.array(1.), TypeError), (np.ones((3, 1)), ValueError)]:
        with pytest.raises(error):
            KernelRidge(**opts).fit(x, y, sample_weight=w)
        with pytest.raises(error):
            fit.fit(x, y, sample_weight=w)
        assert_array_equal(fit.predict(q), expected)


def test_singular_kernel_minimum_norm_and_invalid_arguments():
    x = np.array([[1., 2.], [2., 4.], [2., 4.], [0., 1.]])
    y = np.array([2., -3., 5., .75])
    fit = rust.KernelRidge(0).fit(x, y)
    assert_allclose(fit.dual_coef_, np.linalg.pinv(x @ x.T) @ y, atol=1e-11)
    for opts in (dict(alpha=-1), dict(alpha=[]), dict(alpha=[1., 1.]),
                 dict(kernel="precomputed"), dict(kernel="unknown"), dict(kernel="rbf", gamma=-.1)):
        with pytest.raises(ValueError):
            rust.KernelRidge(**opts).fit(x, y)
    with pytest.raises(ValueError):
        fit.fit(x, y, sample_weight=[0, 1, 2, -1])
    with pytest.raises(ValueError):
        rust.metrics.pairwise_kernels(-x, metric="chi2")


def test_scale_on_constant_rows_and_validation_outside_landmarks():
    x = np.full((250, 3), .1)
    for data in (x, sparse.csr_matrix(x)):
        assert rust.RBFSampler(gamma="scale").fit(data)._gamma == 1.
    x[-1, 1] = -1.
    with pytest.raises(ValueError):
        rust.Nystroem(kernel="chi2", n_components=2, random_state=3).fit(x)
