"""Weighted ranks, sparse storage and likelihood exponents against scikit-learn."""
import os

import joblib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import preprocessing as sk
from sklearn.base import clone

from sklearn_rust import PowerTransformer, QuantileTransformer


@pytest.mark.parametrize("output", ["normal", "uniform"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("count,subsample", [(5, None), (101, None), (17, 47), (1, 73)])
def test_quantile_weights_missing_values_and_seeded_sampling(output, weighted, count, subsample):
    rng = np.random.default_rng(825)
    x = rng.normal(size=(96, 5))
    x[:, 0] = np.round(x[:, 0])
    x[:, 1] = 7.
    x[::7, 3] = np.nan
    w = rng.integers(0, 6, size=len(x)) if weighted else None
    cfg = dict(output_distribution=output, n_quantiles=count, subsample=subsample, random_state=714)
    model, ref = clone(QuantileTransformer(**cfg)), sk.QuantileTransformer(**cfg)
    z = model.fit_transform(x, sample_weight=w)
    expected = ref.fit(x, sample_weight=w).transform(x)
    assert_allclose(model.references_, ref.references_)
    assert_allclose(model.quantiles_, ref.quantiles_, atol=1e-13)
    assert_allclose(z, expected, atol=1e-9)
    query = np.vstack((x[:10], x[:10, ::-1] * 20))
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-9)
    assert_allclose(model.inverse_transform(z), ref.inverse_transform(expected), atol=1e-8)
    assert list(model.get_feature_names_out()) == list(ref.get_feature_names_out())


@pytest.mark.parametrize("output", ["normal", "uniform"])
@pytest.mark.parametrize("ignore", [False, True])
@pytest.mark.parametrize("subsample", [None, 27])
def test_quantile_sparse_implicit_and_stored_zeros(output, ignore, subsample):
    rng = np.random.default_rng(85)
    x = sparse.csr_array(rng.poisson(.72, (250, 6)).astype(float))
    x.data[::6] = 0.
    if ignore:
        x.data[1::5] *= -1.
    cfg = dict(n_quantiles=17, output_distribution=output,
               ignore_implicit_zeros=ignore, subsample=subsample, random_state=98)
    model, ref = QuantileTransformer(**cfg), sk.QuantileTransformer(**cfg)
    z, expected = model.fit_transform(x), ref.fit_transform(x)
    assert z.nnz == x.nnz
    assert_allclose(model.quantiles_, ref.quantiles_)
    assert_allclose(z.toarray(), expected.toarray(), atol=1e-9)
    assert_allclose(model.inverse_transform(z).toarray(),
                    ref.inverse_transform(expected).toarray(), atol=1e-8)


@pytest.mark.parametrize("method", ["box-cox", "yeo-johnson"])
@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("seed", [3, 342, 644])
def test_power_marginals_held_out_and_inverse(method, standardize, seed):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0, .8, size=(239, 5))
    if method == "yeo-johnson":
        x[:, 1] = -x[:, 1]
        x[:, 2] -= 1.3
        x[:, 3] = 9.
        x[::5, 4] = 0.
    x[::31, 0] = np.nan
    cfg = dict(method=method, standardize=standardize)
    model, ref = clone(PowerTransformer(**cfg)), sk.PowerTransformer(**cfg)
    z, expected = model.fit_transform(x[:191]), ref.fit_transform(x[:191])
    assert_allclose(model.lambdas_, ref.lambdas_, atol=2e-7)
    assert_allclose(z, expected, atol=1e-6, rtol=2e-6)
    query = x[191:, ::-1]
    scores = model.transform(query)
    assert_allclose(scores, ref.transform(query), atol=1e-6, rtol=2e-6)
    assert_allclose(model.inverse_transform(scores), query, atol=1e-10)


def test_distribution_controls_and_copy_policy():
    x = np.arange(1., 61.).reshape(20, 3)
    for model in [PowerTransformer(copy=False), QuantileTransformer(copy=False)]:
        view = x.copy()
        assert model.fit_transform(view) is view
        assert not np.allclose(view, x)
    for model in [QuantileTransformer(n_quantiles=9, subsample=4),
                  QuantileTransformer(output_distribution="bad"),
                  PowerTransformer("unknown")]:
        with pytest.raises(ValueError):
            model.fit(x)
    with pytest.raises(ValueError):
        QuantileTransformer().fit(sparse.csr_array(x), sample_weight=np.ones(len(x)))
    with pytest.raises(ValueError):
        PowerTransformer("box-cox").fit(-x)


@pytest.mark.parametrize("cls,options,changed", [
    (QuantileTransformer, dict(n_quantiles=6), dict(n_quantiles=2, output_distribution="normal")),
    (QuantileTransformer, dict(n_quantiles=9, output_distribution="normal"), dict(output_distribution="uniform")),
    (PowerTransformer, dict(method="box-cox", standardize=False), dict(method="yeo-johnson", standardize=True)),
    (PowerTransformer, dict(method="yeo-johnson"), dict(method="box-cox", standardize=False)),
])
def test_marginal_restart_uses_fitted_settings_in_both_directions(restore, cls, options, changed):
    rng = np.random.default_rng(161)
    x = rng.integers(1, 11, (72, 4)).astype(float)
    query = rng.integers(1, 11, (17, 4)).astype(float)
    x[::6, 2] = np.nan
    query[:2] = [[1., 10., np.nan, 7.], [.25, 17., 5., 1.]]
    model = cls(**options).fit(x)
    ref = getattr(sk, cls.__name__)(**options).fit(x)
    before = model.transform(query)
    inverse = model.inverse_transform(before)
    # Independent power optimizers can stop at slightly different exponents.
    # Gaussian quantile inversion also involves two normal CDF implementations.
    expected = ref.transform(query)
    assert_allclose(before, expected, atol=1e-6 if cls is PowerTransformer else 1e-9, rtol=0)
    assert_allclose(inverse, ref.inverse_transform(expected), atol=1e-8, rtol=0)

    model.set_params(**changed)
    saved = restore(model)
    assert saved.get_params() == model.get_params()
    assert saved._model is not model._model
    assert_array_equal(saved.get_feature_names_out(), ref.get_feature_names_out())
    assert_array_equal(saved.transform(query), before)
    assert_array_equal(saved.inverse_transform(before), inverse)
    for name, values in model._model.attributes().items():
        assert_array_equal(getattr(saved, name), values)
        if isinstance(values, np.ndarray):
            assert not np.shares_memory(getattr(model, name), getattr(saved, name))
    saved.fit(x[:, :2])
    assert saved.n_features_in_ == 2
    assert_array_equal(model.transform(query), before)


def test_worker_keeps_implicit_zeros_and_the_negative_power_branch():
    x = sparse.csr_array([[-4., 1.], [0., 2.], [0., 3.], [7., 4.]])
    ranks = QuantileTransformer(n_quantiles=5, ignore_implicit_zeros=True).fit(x)
    ranks.set_params(ignore_implicit_zeros=False)
    powers = PowerTransformer().fit([[-10.], [-7.], [-3.], [-1.]])
    query = np.array([[1.], [-2.], [np.nan]])

    def apply(model, rows):
        z = model.transform(rows)
        return os.getpid(), z, model.inverse_transform(z)

    pairs = [(ranks, x), (powers, query)]
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        results = joblib.Parallel(n_jobs=2)(joblib.delayed(apply)(m, q) for m, q in pairs)
    for (model, rows), (pid, z, back) in zip(pairs, results, strict=True):
        assert pid != os.getpid()
        _, expected, original = apply(model, rows)
        for actual, wanted in [(z, expected), (back, original)]:
            if sparse.issparse(wanted):
                assert_array_equal(actual.indptr, wanted.indptr)
                assert_array_equal(actual.indices, wanted.indices)
                assert_array_equal(actual.data, wanted.data)
            else:
                assert_array_equal(actual, wanted)
