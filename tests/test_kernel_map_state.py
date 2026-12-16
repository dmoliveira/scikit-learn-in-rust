"""A saved map has to produce the columns expected by the next pipeline step."""
import os

import joblib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix
from sklearn import kernel_approximation as maps

import sklearn_rust as rust


@pytest.fixture
def rows():
    rng = np.random.default_rng(161)
    x = rng.integers(0, 5, (72, 4)).astype(float)
    q = rng.integers(0, 5, (17, 4)).astype(float)
    q[0] = 0.
    return x, q


@pytest.mark.parametrize("name,params", [
    ("RBFSampler", {"gamma": "scale"}),
    ("SkewedChi2Sampler", {"skewedness": .35}),
    ("PolynomialCountSketch", {"degree": 3, "gamma": .8, "coef0": 1.5}),
])
def test_copy_keeps_fitted_columns_until_its_own_refit(rows, restore, name, params):
    x, q = rows
    opts = dict(n_components=11, random_state=17, **params)
    model = getattr(rust, name)(**opts).fit(csr_matrix(x))
    ref = getattr(maps, name)(**opts).fit(x)
    expected = model.transform(q)
    assert_allclose(expected, ref.transform(q), rtol=1e-12, atol=1e-10)
    model.set_params(n_components=5, random_state=42)
    saved = restore(model)
    assert saved._model is not model._model
    assert_array_equal(saved.get_feature_names_out(), ref.get_feature_names_out())
    assert_array_equal(saved.transform(q), expected)
    assert_array_equal(saved.transform(csr_matrix(q)), model.transform(csr_matrix(q)))
    attrs = ("indexHash_", "bitHash_") if name == "PolynomialCountSketch" else (
        "random_weights_", "random_offset_")
    for key in attrs:
        a, b = getattr(model, key), getattr(saved, key)
        assert_array_equal(a, b)
        assert not np.shares_memory(a, b)
    if name == "RBFSampler":
        assert saved._gamma == model._gamma
    with pytest.raises(ValueError):
        saved.transform(q[:, :-1])
    assert saved.fit(x[:, :3]).transform(q[:, :3]).shape == (17, 5)
    assert_array_equal(model.transform(q), expected)


def test_cross_kernel_uses_the_original_training_center(rows, restore):
    x, q = rows
    train, query = x @ x.T, q @ x.T
    model = rust.KernelCenterer().fit(train)
    saved = restore(model)
    assert saved.K_fit_all_ == model.K_fit_all_
    assert_array_equal(saved.K_fit_rows_, model.K_fit_rows_)
    assert_array_equal(saved.transform(query), model.transform(query))
    assert_allclose(saved.transform(query), (q - x.mean(0)) @ (x - x.mean(0)).T, atol=1e-13)
    with pytest.raises(ValueError):
        saved.transform(q @ q.T)


def test_worker_can_transform_an_unseen_sparse_row_and_a_cross_kernel(rows):
    def project(jobs):
        return os.getpid(), [m.transform(q) for m, q in jobs]

    x, q = rows
    jobs = [(rust.KernelCenterer().fit(x @ x.T), q @ x.T)]
    for sampler in (rust.RBFSampler, rust.SkewedChi2Sampler, rust.PolynomialCountSketch):
        jobs.append((sampler(n_components=11, random_state=17).fit(x), csr_matrix(q)))
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        (pid, outputs), = joblib.Parallel(n_jobs=2)([joblib.delayed(project)(jobs)])
    assert pid != os.getpid()
    for (model, query), actual in zip(jobs, outputs, strict=True):
        assert_array_equal(actual, model.transform(query))
