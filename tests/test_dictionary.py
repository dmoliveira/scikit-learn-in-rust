"""Compare learned atoms, sparse codes and projections with scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import csr_array
from sklearn import decomposition as sk
from sklearn.base import clone

from sklearn_rust import DictionaryLearning, MiniBatchDictionaryLearning, SparseCoder, SparsePCA


@pytest.mark.parametrize("n,batch", [(8, 4), (9, 4), (101, 1), (6, 20)])
@pytest.mark.parametrize("tol,patience", [(1e-3, None), (0, 0), (0, 2), (0, None)])
def test_minibatch_dictionary_stopping(n, batch, tol, patience):
    x = np.ones((n, 1))
    opts = dict(n_components=1, dict_init=np.ones((1, 1)), alpha=.5, batch_size=batch,
                shuffle=False, max_iter=5, fit_algorithm="cd", tol=tol,
                max_no_improvement=patience)
    model = clone(MiniBatchDictionaryLearning(**opts)).fit(x)
    ref = sk.MiniBatchDictionaryLearning(**opts).fit(x)
    assert (model.n_steps_, model.n_iter_) == (ref.n_steps_, ref.n_iter_)
    assert_allclose(model.components_, ref.components_)


def test_minibatch_stopping_rejects_invalid_refit_and_supports_old_instances():
    x = np.ones((6, 1))
    model = MiniBatchDictionaryLearning(1, max_iter=4, random_state=5, alpha=.5).fit(x)
    assert model.n_steps_ == 2
    for tol, patience in [(-1., None), (np.inf, None), (0., -1)]:
        with pytest.raises(ValueError):
            model.set_params(tol=tol, max_no_improvement=patience).fit(x)
        assert model.n_steps_ == 2
    del model.tol, model.max_no_improvement
    assert model.fit(x).n_steps_ == 4


@pytest.mark.parametrize("cls", [DictionaryLearning, MiniBatchDictionaryLearning])
def test_fitted_atom_precision_and_refit(cls):
    x = signals(32, 8).astype(np.float32)
    model = cls(3, max_iter=3, random_state=8, alpha=.25, transform_algorithm="threshold")
    assert model.fit_transform(x).dtype == model.components_.dtype == np.float32
    d = model.components_.astype(float)
    for dtype in (np.float32, np.float64):
        q = x[:7].astype(dtype)
        corr = q.astype(float) @ d.T
        expected = np.sign(corr) * np.maximum(abs(corr) - .25, 0.)
        actual = model.transform(q)
        assert actual.dtype == dtype
        assert_allclose(actual, expected, atol=1e-12)
        assert model.inverse_transform(actual).dtype == dtype
        assert_allclose(model.inverse_transform(actual), actual @ d, atol=1e-12)
    before = model.transform(x)
    with pytest.raises(ValueError):
        model.fit(np.full(x.shape, np.nan))
    np.testing.assert_array_equal(model.transform(x), before)
    model.fit(x.astype(float))
    assert model.components_.dtype == model.transform(x).dtype == np.float64


@pytest.mark.parametrize("algorithm", ["omp", "lars", "lasso_lars", "lasso_cd", "threshold"])
@pytest.mark.parametrize("split", [False, True])
def test_code_precision_by_algorithm(algorithm, split):
    opts = dict(transform_algorithm=algorithm, transform_alpha=.1, split_sign=split)
    for train in (np.float32, np.float64):
        d = np.eye(3, 6, dtype=train)
        model = SparseCoder(d, **opts)
        for query in (np.float32, np.float64):
            x = signals(12, 6).astype(query)
            actual = model.transform(x)
            # Mixed coordinate descent buffers require a common dtype in sklearn.
            common = np.result_type(train, query) if algorithm == "lasso_cd" else None
            ref = sk.SparseCoder(d.astype(common or train), **opts)
            expected = ref.transform(x.astype(common or query))
            assert actual.dtype == expected.dtype
            assert_allclose(actual, expected, atol=2e-6)
            assert model.inverse_transform(actual).dtype == ref.inverse_transform(expected).dtype


def signals(n, p):
    rng = np.random.default_rng(781)
    return rng.normal(size=(n, 3)) @ rng.normal(size=(3, p)) + rng.normal(0, .17, (n, p))


@pytest.mark.parametrize("algorithm", ["omp", "lars", "lasso_lars", "lasso_cd", "threshold"])
@pytest.mark.parametrize("split", [False, True])
def test_fixed_dictionary_and_split_reconstruction(algorithm, split):
    x = signals(52, 13)
    d = np.random.default_rng(7153).normal(size=(8, 13))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    options = dict(transform_algorithm=algorithm, transform_n_nonzero_coefs=3,
                   transform_alpha=.21, split_sign=split)
    model = clone(SparseCoder(d, **options))
    ref = sk.SparseCoder(d, **options)
    # Training is optional for fixed atoms.
    z = model.transform(x)
    expected = ref.transform(x)
    assert_allclose(z, expected, atol=2e-6)
    assert_allclose(model.inverse_transform(z), ref.inverse_transform(expected), atol=2e-6)
    assert_allclose(model.fit_transform(x), z)
    assert len(model.get_feature_names_out()) == z.shape[1]


@pytest.mark.parametrize("method", ["lars", "cd"])
@pytest.mark.parametrize("shape,k", [((38, 7), 4), ((17, 48), 3), ((7, 13), 10)])
@pytest.mark.parametrize("epochs", [0, 6])
def test_seeded_svd_and_atom_replacement(shape, k, epochs, method):
    x = signals(*shape)
    cfg = dict(n_components=k, alpha=.39, max_iter=epochs, fit_algorithm=method,
               transform_n_nonzero_coefs=2, random_state=89)
    model, ref = clone(DictionaryLearning(**cfg)), sk.DictionaryLearning(**cfg)
    z, expected = model.fit_transform(x), ref.fit_transform(x)
    assert model.n_iter_ == ref.n_iter_
    assert_allclose(model.error_, ref.error_, atol=1e-6)
    assert_allclose(model.components_, ref.components_, atol=1e-6)
    assert_allclose(z, expected, atol=4e-6)
    assert_allclose(model.inverse_transform(z), ref.inverse_transform(expected), atol=4e-6)
    if epochs:
        query = signals(9, shape[1])
        assert_allclose(model.transform(query), ref.transform(query), atol=1e-5)


@pytest.mark.parametrize("positive", [False, True])
def test_warm_start_and_positive_codes(positive):
    rng = np.random.default_rng(527)
    x = np.abs(signals(33, 17))
    z, d = rng.random((33, 4)), rng.random((4, 17))
    cfg = dict(n_components=4, fit_algorithm="cd", transform_algorithm="lasso_cd", alpha=.75,
               positive_dict=positive, positive_code=positive, max_iter=4, random_state=16,
               code_init=z, dict_init=d)
    model = DictionaryLearning(**cfg).fit(x)
    ref = sk.DictionaryLearning(**cfg).fit(x)
    assert_allclose(model.error_, ref.error_, rtol=1e-6)
    assert_allclose(model.components_, ref.components_, atol=1e-6)
    assert_allclose(model.transform(x[:5]), ref.transform(x[:5]), atol=1e-5)


@pytest.mark.parametrize("method", ["lars", "cd"])
@pytest.mark.parametrize("ridge", [0., .01, 3.])
@pytest.mark.parametrize("warm", [False, True])
def test_sparse_axes_scores_and_out_of_sample_reconstruction(method, ridge, warm):
    x = signals(64, 11) + np.arange(11)
    rng = np.random.default_rng(372)
    init = dict(U_init=rng.normal(size=(64, 3)), V_init=rng.normal(size=(3, 11))) if warm else {}
    cfg = dict(n_components=3, method=method, alpha=.7, ridge_alpha=ridge,
               max_iter=7, random_state=14, **init)
    model, ref = clone(SparsePCA(**cfg)), sk.SparsePCA(**cfg)
    assert_allclose(model.fit_transform(x), ref.fit_transform(x), atol=3e-6)
    assert model.n_iter_ == ref.n_iter_
    assert_allclose(model.error_, ref.error_, rtol=1e-7)
    assert_allclose(model.mean_, ref.mean_)
    assert_allclose(model.components_, ref.components_, atol=1e-6)
    query = x[:8, ::-1]
    z, expected = model.transform(csr_array(query)), ref.transform(query)
    assert_allclose(z, expected, atol=1e-5)
    assert_allclose(model.inverse_transform(z), ref.inverse_transform(expected), atol=1e-5)


def test_invalid_initializations_and_control_combinations():
    x = signals(12, 4)
    for model in [DictionaryLearning(positive_code=True), DictionaryLearning(dict_init=x),
                  SparsePCA(ridge_alpha=-.1), SparsePCA(method="bad"),
                  SparsePCA(3, U_init=x, V_init=x), SparseCoder(x, transform_algorithm="bad"),
                  SparseCoder(x, transform_n_nonzero_coefs=13)]:
        with pytest.raises(ValueError):
            model.fit_transform(x)
