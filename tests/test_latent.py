"""Independent source recovery, posterior expectations and Gaussian scores."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import decomposition as ref
from sklearn.base import clone

import sklearn_rust as rust


def sensors():
    rng = np.random.default_rng(138)
    signals = np.column_stack((rng.laplace(size=1600), rng.uniform(-2., 2., 1600),
                               rng.choice([-1., 1.], size=1600)))
    x = signals @ rng.normal(size=(3, 6)) + .04 * rng.normal(size=(1600, 6))
    return (x + np.arange(6))[:, ::-1]


@pytest.mark.parametrize("whiten", ["unit-variance", "arbitrary-variance", False])
def test_ica_fitted_precision_and_reconstruction(restore, whiten):
    x = sensors().astype(np.float32)
    if not whiten:
        x = rust.PCA(3, whiten=True).fit_transform(x)
    model = rust.FastICA(3, whiten=whiten, random_state=7)
    assert model.fit_transform(x).dtype == np.float32
    saved = restore(model)
    assert saved.components_.dtype == saved.mixing_.dtype == np.float32
    if whiten:
        assert saved.mean_.dtype == saved.whitening_.dtype == np.float32
    center = getattr(saved, "mean_", 0.)
    for dtype in (np.float32, np.float64):
        q = x[:11].astype(dtype)
        expected = (q.astype(float) - center) @ saved.components_.T
        for rows in (q, sparse.csr_matrix(q)):
            z = saved.transform(rows)
            assert z.dtype == dtype
            assert_allclose(z, expected, atol=1e-12)
            reconstructed = saved.inverse_transform(z)
            assert reconstructed.dtype == dtype
            assert_allclose(reconstructed, z.astype(float) @ saved.mixing_.T + center, atol=1e-12)
    with pytest.raises(ValueError):
        model.fit(np.full(x.shape, np.nan))
    np.testing.assert_array_equal(model.transform(x), saved.transform(x))
    assert model.fit(x.astype(float)).transform(x).dtype == np.float64


@pytest.mark.parametrize("algorithm", ["parallel", "deflation"])
@pytest.mark.parametrize("solver", ["svd", "eigh"])
@pytest.mark.parametrize("whiten", ["unit-variance", "arbitrary-variance"])
@pytest.mark.parametrize("fun", ["logcosh", "exp", "cube"])
def test_separate_sources_and_reconstruct_held_out_sensors(algorithm, solver, whiten, fun):
    x = sensors()
    train, query = x[:1370], x[1370:]
    options = dict(n_components=3, algorithm=algorithm, whiten_solver=solver, whiten=whiten,
                   fun=fun, random_state=52, tol=1e-7, fun_args={"alpha": 1.35})
    model = rust.FastICA(**options)
    expected = ref.FastICA(**options)
    z = model.fit_transform(train)
    target = expected.fit_transform(train)
    assert clone(model).get_params() == options | {"w_init": None, "max_iter": 200}
    assert model.n_iter_ == expected.n_iter_
    assert model.converged_
    assert_allclose(model.whitening_, expected.whitening_, atol=1e-11)
    assert_allclose(z, target, atol=1e-8)
    assert_allclose(model.components_, expected.components_, atol=1e-9)
    assert_allclose(model.mixing_, expected.mixing_, atol=1e-7)
    sources = model.transform(sparse.csr_array(query))
    assert_allclose(sources, expected.transform(query), atol=1e-8)
    assert_allclose(model.inverse_transform(sources),
                    expected.inverse_transform(expected.transform(query)), atol=1e-9)


def test_prewhitened_input_and_rank_checks():
    x = sensors()
    cfg = rust.FastICA(3, random_state=33)
    white = cfg.fit_transform(x)
    init = np.array([[.3, 1., .5], [1., .7, -.4], [-.1, -.8, .4]])
    expected = ref.FastICA(whiten=False, w_init=init).fit(white)
    cfg.set_params(whiten=False, w_init=init, n_components=None).fit(white)
    assert not hasattr(cfg, "mean_")
    assert not hasattr(cfg, "whitening_")
    assert_allclose(cfg.transform(white), expected.transform(white), atol=1e-9)
    assert_allclose(cfg.inverse_transform(cfg.transform(white)), white, atol=1e-11)
    redundant = np.column_stack([x[:, 0], x[:, 0], x[:, 2]])
    assert rust.FastICA(random_state=5).fit_transform(redundant).shape == (len(x), 2)
    for kw in [dict(n_components=3), dict(fun_args={"alpha": .5}), dict(w_init=np.eye(4))]:
        with pytest.raises(ValueError):
            rust.FastICA(**kw).fit(redundant)


@pytest.mark.parametrize("algorithm, per_sample", [
    ("parallel", False), ("deflation", False), ("deflation", True),
])
def test_callable_contrast_sees_every_projected_sample(algorithm, per_sample):
    train = np.tile(sensors()[:1500], (15, 1))  # larger than one native parallel block
    query = sensors()[1500:]
    observed = []

    def contrast(x, *, alpha, cubic):
        # The cubic coefficient depends on the entire direction. Giving
        # the callable smaller parallel blocks changes the update.
        kurtosis = np.mean(x**4, axis=-1, keepdims=True)
        tanh = np.tanh(alpha * x)
        slope = alpha * (1 - tanh**2) + cubic * (3 * kurtosis * x**2 + 4 * x**6 / x.shape[-1])
        derivative = slope if per_sample else slope.mean(axis=-1)
        observed.append((x.shape, derivative.shape))
        return tanh + cubic * kurtosis * x**3, derivative

    options = dict(n_components=3, algorithm=algorithm, fun=contrast,
                   w_init=np.random.RandomState(52).normal(size=(3, 3)),
                   fun_args={"alpha": 1.35, "cubic": .003}, tol=1e-7)
    model = clone(rust.FastICA(**options)).fit(train)
    shape = (len(train),) if algorithm == "deflation" else (3, len(train))
    assert observed and set(observed) == {(shape, shape if per_sample else shape[:-1])}
    calls = observed.copy()
    observed.clear()
    expected = ref.FastICA(**options).fit(train)
    assert calls == observed
    assert model.n_iter_ == expected.n_iter_
    assert_allclose(model.transform(query), expected.transform(query), atol=1e-8)
    assert_allclose(model.mixing_, expected.mixing_, atol=1e-8)


def test_contrast_errors_preserve_the_previous_fit_and_original_exception():
    x = sensors()
    model = rust.FastICA(3, random_state=52).fit(x)
    before = model.transform(x)
    error = RuntimeError("custom contrast failed")

    def fail(x):
        raise error

    with pytest.raises(RuntimeError) as caught:
        model.set_params(fun=fail).fit(x)
    assert caught.value is error
    for mode in ("parallel", "deflation"):
        for fun in (lambda u: (u[..., :-1], np.ones(3)), lambda u: (u, np.ones(2)),
                    lambda u: (u, np.full(u.shape[:-1], np.nan))):
            with pytest.raises(ValueError, match="contrast"):
                model.set_params(algorithm=mode, fun=fun).fit(x)
    assert_allclose(model.transform(x), before, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(571, 7), (203, 29), (38, 81)])
@pytest.mark.parametrize("method", ["lapack", "randomized"])
@pytest.mark.parametrize("rotation", [None, "varimax", "quartimax"])
def test_rotated_gaussian_posteriors_and_log_determinant(shape, method, rotation):
    rng = np.random.default_rng(310)
    n, p = shape
    x = rng.normal(size=(n+18, 3)) @ rng.normal(size=(3, p))
    x += rng.normal(size=x.shape) * np.linspace(.35, .72, p) + np.arange(p)/2
    train, query = x[:n], x[n:]
    options = dict(n_components=3, max_iter=70, tol=1e-3, svd_method=method, iterated_power=2,
                   noise_variance_init=np.linspace(.6, 1.1, p), rotation=rotation, random_state=73)
    model = clone(rust.FactorAnalysis(**options)).fit(train)
    expected = ref.FactorAnalysis(**options).fit(train)
    assert model.n_iter_ == expected.n_iter_
    assert_allclose(model.mean_, expected.mean_, atol=1e-11)
    if method == "randomized" and n >= p > 13:
        # The reference uses the reduced matrix's singular values for the
        # quadratic. Check each fitted covariance against all training rows.
        for i, ll in enumerate(model.loglike_, 1):
            step = clone(model).set_params(max_iter=i).fit(train)
            assert_allclose(ll, step.score_samples(train).sum(), rtol=0, atol=2e-7)
    else:
        assert_allclose(model.loglike_, expected.loglike_, atol=2e-7, rtol=1e-10)
    assert_allclose(model.loglike_[-1], model.score_samples(train).sum(), rtol=0, atol=2e-7)
    assert_allclose(model.noise_variance_, expected.noise_variance_, atol=2e-8)
    assert_allclose(model.get_covariance(), expected.get_covariance(), atol=2e-8)
    assert_allclose(model.get_precision(), expected.get_precision(), atol=2e-7)
    assert_allclose(model.score_samples(query), expected.score_samples(query), atol=2e-7)
    assert_allclose(model.score(query), expected.score(query), atol=2e-7)
    # Signs of the singular vectors depend on the SVD implementation.
    sign = np.sign((model.components_*expected.components_).sum(axis=1))
    assert_allclose(sign[:, None]*model.components_, expected.components_, atol=1e-7)
    z = model.transform(sparse.csc_matrix(query))
    assert_allclose(z*sign, expected.transform(query), atol=2e-7)
    assert_allclose(model.inverse_transform(z),
                    expected.transform(query) @ expected.components_ + expected.mean_, atol=2e-7)


@pytest.mark.parametrize("k", [1, 2])
def test_factor_history_uses_the_covariance_of_clipped_loadings(k, restore):
    x = np.array([[-2., -1.], [2., 1.], [-1., -2.], [1., 2.]])
    m = restore(rust.FactorAnalysis(k, svd_method="lapack", tol=1e-8).fit(x))
    assert m.n_iter_ > 2
    assert_allclose(np.linalg.eigvalsh(m.get_covariance()), [.5, 4.5], rtol=0, atol=1e-3)
    assert_allclose(m.loglike_[-1], m.score_samples(x).sum(), rtol=0, atol=1e-7)


def test_noise_only_model_and_rejected_refits():
    x = sensors()[:150]
    model = rust.FactorAnalysis(0).fit(x)
    expected = ref.FactorAnalysis(0, svd_method="lapack").fit(x)
    assert_allclose(model.score_samples(x), expected.score_samples(x), atol=1e-9)
    assert_allclose(model.get_precision(), expected.get_precision(), atol=1e-10)
    assert model.transform(x).shape == (len(x), 0)
    before = model.score(x)
    for kwargs in [dict(noise_variance_init=[1., 1.]), dict(rotation="bad"),
                   dict(noise_variance_init=np.zeros(6))]:
        with pytest.raises(ValueError):
            model.set_params(**kwargs).fit(x)
        assert model.score(x) == before
