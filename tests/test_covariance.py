"""Compare covariance estimates with scikit-learn on independent batches."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn import covariance
from sklearn.base import clone

import sklearn_rust as rust


@pytest.fixture
def data():
    rng = np.random.default_rng(805)
    factors = rng.normal(size=(6, 6))
    rows = rng.normal(size=(572, 6)) @ factors + rng.normal(size=6)
    rows[:165] += np.arange(6)
    return rows[:512, ::-1], rows[512:, ::-1]


@pytest.mark.parametrize("centered", [True, False])
@pytest.mark.parametrize("name,options", [
    ("EmpiricalCovariance", {}),
    ("ShrunkCovariance", {"shrinkage": .35}),
    ("LedoitWolf", {"block_size": 3}),
    ("OAS", {}),
])
def test_batch_stream_and_likelihood(data, name, options, centered):
    x, q = data
    options = dict(options, assume_centered=centered)
    ref = getattr(covariance, name)(**options).fit(x)
    batch = getattr(rust, name)(**options).fit(x)
    stream = clone(batch).set_params(store_precision=False)
    for rows in np.split(x, [1, 77, 301, 439]):
        stream.partial_fit(rows)
    assert stream.precision_ is None
    for model in [batch, stream]:
        assert model.n_samples_seen_ == len(x)
        if hasattr(ref, "shrinkage_"):
            assert_allclose(model.shrinkage_, ref.shrinkage_, atol=1e-13)
        assert_allclose(model.location_, ref.location_, atol=1e-13)
        assert_allclose(model.covariance_, ref.covariance_, atol=1e-13)
        assert_allclose(model.get_precision(), ref.get_precision(), atol=1e-11)
        assert_allclose(model.mahalanobis(q), ref.mahalanobis(q), atol=1e-10)
        assert_allclose(model.score(q), ref.score(q), atol=1e-10)
        comp = np.cov(q.T)
        for args in [("spectral", False, False), ("frobenius", True, True)]:
            assert_allclose(model.error_norm(comp, *args), ref.error_norm(comp, *args))


@pytest.mark.parametrize("name", ["OAS", "LedoitWolf"])
def test_single_feature_and_wide_singular_data(name):
    rng = np.random.default_rng(21)
    for x in (rng.normal(size=(11, 1)), rng.normal(size=(7, 35)), np.ones((5, 4))):
        model = getattr(rust, name)().fit(x)
        ref = getattr(covariance, name)().fit(x)
        assert_allclose(model.shrinkage_, ref.shrinkage_, atol=1e-13)
        assert_allclose(model.covariance_, ref.covariance_, atol=1e-13)
        assert_allclose(model.get_precision(), ref.get_precision(), atol=1e-11)
        ref = covariance.EmpiricalCovariance().fit(x)
        empirical = rust.EmpiricalCovariance().fit(x)
        assert_allclose(empirical.get_precision(), ref.get_precision(), atol=1e-11)
        if x.shape[1] > 1:
            assert empirical.score(x) == -np.inf


def test_bad_update_leaves_previous_estimate_usable(data):
    x, q = data
    model = rust.ShrunkCovariance().fit(x)
    score = model.score(q)
    with pytest.raises(ValueError):
        model.partial_fit(q[:, 1:])
    with pytest.raises(ValueError):
        model.set_params(shrinkage=1.1).partial_fit(q)
    assert model.score(q) == score and model.n_samples_seen_ == len(x)


@pytest.fixture
def graph_rows():
    x = np.random.default_rng(389).normal(size=(263, 5))
    x[:, 1] += 1.1*x[:, 0]
    x[:, 2] -= .8*x[:, 1]
    x[:, 4] += .35*x[:, 3]
    return x


@pytest.mark.parametrize("alpha", [0., .08, .35, 2.])
def test_sparse_precision_and_precomputed_input(graph_rows, alpha):
    x = graph_rows + .5
    params = dict(alpha=alpha, tol=1e-9, enet_tol=1e-10)
    ref = covariance.GraphicalLasso(**params).fit(x)
    model = rust.GraphicalLasso(**params).fit(x)
    assert model.converged_
    assert_allclose(model.precision_, ref.precision_, atol=1e-8)
    # The reference stops on the scalar gap alone. Its reported covariance
    # can still have a ~1.5e-6 inverse residual on inactive edges at alpha=.35.
    assert_allclose(model.covariance_, np.linalg.inv(ref.precision_), atol=1e-8)
    assert_allclose(model.score(graph_rows), ref.score(graph_rows), atol=1e-8)
    assert_allclose(model.covariance_ @ model.precision_, np.eye(x.shape[1]), atol=1e-9)
    if alpha:
        assert_allclose(model.costs_[-1], ref.costs_[-1], atol=1e-8)
    pre = clone(model).set_params(covariance="precomputed").fit(np.cov(x.T, bias=True))
    assert_allclose(pre.location_, 0.)
    assert_allclose(pre.precision_, model.precision_, atol=1e-8)


@pytest.mark.parametrize("grid", [[.03, .12, .2, .6], 4])
def test_cross_validation_likelihood_path(graph_rows, grid):
    params = dict(alphas=grid, n_refinements=2, cv=4, tol=1e-9, enet_tol=1e-10, max_iter=300)
    ref = covariance.GraphicalLassoCV(**params).fit(graph_rows)
    model = rust.GraphicalLassoCV(**params).fit(graph_rows)
    assert_allclose(model.alpha_, ref.alpha_)
    for key, expected in ref.cv_results_.items():
        assert_allclose(model.cv_results_[key], expected, atol=1e-8)
    assert_allclose(model.precision_, ref.precision_, atol=1e-8)


@pytest.mark.parametrize("amplitude,repeats", [(.5, 1), (.5, 8), (.75, 1), (.9375, 4)])
def test_finite_likelihoods_and_dispersion_survive_large_validation_scales(amplitude, repeats):
    # Isotropic training covariance s² I and held-out covariance (s r)² I.
    # Each log score is -r² plus a constant negligible at these scales.
    s = 2.**-128
    r = 2.**512 * amplitude
    train = s * np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    x = np.vstack([train, train * r, train * (r / 2)])
    splits = [(np.arange(4), np.arange(i, i + 4)) for i in (4, 8)] * repeats
    with np.errstate(over="raise", invalid="raise"):
        model = rust.GraphicalLassoCV(alphas=[.25, .5, .125], cv=splits).fit(x)
    results = model.cv_results_
    assert model.alpha_ == .125
    assert results["alphas"].tolist() == [.5, .25, .125, 0.]
    for i in range(len(splits)):
        assert_allclose(results[f"split{i}_test_score"], -r**2 / (4 if i % 2 else 1), rtol=2e-15)
    assert_allclose(results["mean_test_score"], -.625 * r**2, rtol=2e-15)
    assert_allclose(results["std_test_score"], .375 * r**2, rtol=2e-15)


def test_empirical_baseline_keeps_training_center_at_large_offsets():
    scale = .75 * 2.**512
    train = 2.**-128 * np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    test = np.full_like(train, scale * 2.**-128)
    split = [(np.arange(4), np.arange(4, 8))]
    # Extra rows keep the full-data refit well conditioned but are not in the fold.
    x = np.vstack([train, test, train * scale])
    model = rust.GraphicalLassoCV(alphas=[.25, .5], cv=split).fit(x)
    scores = model.cv_results_["mean_test_score"]
    assert scores[0] == scores[1] > 0.
    assert_allclose(scores[2], -scale**2, rtol=2e-15)
    assert model.alpha_ == .25


def test_empirical_baseline_is_never_selectable():
    x = np.array([[1., 1.5], [1., -.5], [-1., .5], [-1., -1.5]])
    for singular in (False, True):
        if singular:
            x[:, 1] = x[:, 0]
        model = rust.GraphicalLassoCV(alphas=[2., 3.], cv=2).fit(np.tile(x, (2, 1)))
        scores = model.cv_results_["mean_test_score"]
        assert model.alpha_ == 2.
        assert scores[0] == scores[1]
        if singular:
            assert scores[2] == -np.inf
            assert np.isnan(model.cv_results_["std_test_score"][2])
        else:
            assert scores[2] > scores[1]


@pytest.mark.parametrize("n,p,fraction,centered", [
    (90, 1, None, False), (165, 3, None, False), (140, 4, .72, True),
    (51, 3, 1., False), (640, 2, .61, False), (1531, 2, None, False),
])
def test_robust_support_and_reweighting(n, p, fraction, centered):
    rng = np.random.default_rng(811)
    x = rng.normal(size=(n, p))
    x[::10] += 12
    params = dict(support_fraction=fraction, random_state=42, assume_centered=centered,
                  store_precision=False)
    ref = covariance.MinCovDet(**params).fit(x)
    model = rust.MinCovDet(**params).fit(x)
    assert model.precision_ is None
    for key in ("raw_location_", "raw_covariance_", "raw_support_", "location_", "covariance_",
                "support_", "dist_"):
        assert_allclose(getattr(model, key), getattr(ref, key), atol=1e-10, err_msg=key)
    if p > 1:
        # A winner on a shuffled submatrix must name the original rows.
        # Rebuild the raw moments directly from the returned support mask.
        support = x[model.raw_support_]
        count = min(n, (n + p + 2) // 2) if fraction is None else int(fraction * n)
        assert len(support) == count
        location = np.zeros(p) if centered else support.mean(axis=0)
        residuals = support - location
        assert_allclose(model.raw_location_, location, atol=1e-12)
        assert_allclose(model.raw_covariance_, residuals.T @ residuals / count, atol=1e-12)
    assert_allclose(model.get_precision(), ref.get_precision(), atol=1e-11)


@pytest.mark.parametrize("x,fraction", [([0., 0., 1., 1., 2.], .284), (range(13), 5/12)])
def test_elliptic_cutoff_keeps_percentile_ties(x, fraction):
    x = np.asarray(x)[:, None]
    opts = dict(random_state=7, contamination=fraction)
    model = rust.EllipticEnvelope(**opts)
    labels = model.fit_predict(x)
    assert model.offset_ == np.percentile(-model.dist_, 100 * fraction)
    np.testing.assert_array_equal(labels, covariance.EllipticEnvelope(**opts).fit_predict(x))
    np.testing.assert_array_equal(model.predict(x), labels)


def test_elliptic_envelope_and_outlier_threshold(graph_rows):
    x = graph_rows.copy()
    x[::12] *= 9.
    params = dict(random_state=59, contamination=.13)
    ref = covariance.EllipticEnvelope(**params)
    model = rust.EllipticEnvelope(**params)
    assert_allclose(model.fit_predict(x), ref.fit_predict(x))
    assert_allclose(model.offset_, ref.offset_, atol=1e-10)
    q = graph_rows[::3] * 1.5
    assert_allclose(model.score_samples(q), ref.score_samples(q), atol=1e-10)
    assert_allclose(model.decision_function(q), ref.decision_function(q), atol=1e-10)
    assert_allclose(model.predict(q), ref.predict(q))
    labels = np.where(q[:, 1] > 0, 1, -1)
    weights = np.arange(len(q)) + 1
    assert_allclose(model.score(q, labels, weights), ref.score(q, labels, weights))
    with pytest.raises(ValueError):
        model.set_params(contamination=.6).fit(x)
