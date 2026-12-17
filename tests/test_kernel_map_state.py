"""A saved map has to produce the columns expected by the next pipeline step."""
import os
import warnings

import joblib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import coo_matrix, csr_matrix
from sklearn import kernel_approximation as maps

import sklearn_rust as rust


@pytest.mark.parametrize("cls,options", [
    (rust.RBFSampler, dict(gamma="scale", random_state=19)),
    (rust.SkewedChi2Sampler, dict(random_state=19)),
    (rust.PolynomialCountSketch, dict(random_state=19)),
    (rust.AdditiveChi2Sampler, {}),
    (rust.Nystroem, dict(n_components=2, random_state=19)),
    (rust.KernelCenterer, {}),
])
def test_training_map_and_projection_share_one_real_matrix(cls, options):
    class Provider:
        reads = 0

        def __array__(self, dtype=None, **kwargs):
            self.reads += 1
            return np.array([[2., 1.], [1., 3. * self.reads]], dtype=dtype)

    source = Provider()
    model = cls(**options)
    x = np.array([[2., 1.], [1., 3.]])
    expected = cls(**options).fit(x).transform(x)
    assert_array_equal(model.fit_transform(source), expected)
    assert source.reads == 1
    for bad in (x + 1j, (x + 1j).astype(object), csr_matrix(x + 1j)):
        with pytest.raises(ValueError, match="Complex"):
            model.fit(bad)
        with pytest.raises(ValueError, match="Complex"):
            model.transform(bad)
    assert_array_equal(model.transform(x), expected)


@pytest.mark.parametrize("cls,options", [
    (rust.RBFSampler, dict(gamma="scale", random_state=19)),
    (rust.SkewedChi2Sampler, dict(random_state=19)),
    (rust.PolynomialCountSketch, dict(random_state=19)),
    (rust.AdditiveChi2Sampler, {}),
    (rust.Nystroem, dict(n_components=2, random_state=19)),
])
def test_sparse_map_and_landmark_reports_use_logical_coordinates(cls, options):
    x = coo_matrix(([2.**60, 3., -2.**60, 1.], ([0, 0, 0, 1], [0, 0, 0, 1])), (2, 2))
    expected = csr_matrix([[3., 0.], [0., 1.]])
    model = cls(**options)
    actual = model.fit_transform(x)
    control = cls(**options).fit_transform(expected)
    if hasattr(control, "toarray"):
        actual, control = actual.toarray(), control.toarray()
    assert_array_equal(actual, control)
    if cls is rust.Nystroem:
        assert_array_equal(model.components_.toarray(), expected.toarray()[model.component_indices_])
    assert x.nnz == 4


def test_failed_log_projection_and_landmark_warning_preserve_the_last_basis():
    x = np.array([[1., 2.], [3., 1.], [0., 5.]])
    for model in (rust.SkewedChi2Sampler(n_components=3, random_state=3),
                  rust.Nystroem(n_components=3, random_state=3)):
        expected = model.fit_transform(x)
        names = model.get_feature_names_out()
        previous = model._model
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(UserWarning if isinstance(model, rust.Nystroem) else ValueError):
                model.set_params(n_components=5).fit_transform([[-1.]])
        assert model._model is previous
        assert_array_equal(model.get_feature_names_out(), names)
        assert_array_equal(model.transform(x), expected)


@pytest.mark.parametrize("cls,options", [
    (rust.RBFSampler, dict(gamma=-1)),
    (rust.SkewedChi2Sampler, dict(skewedness=np.inf)),
    (rust.PolynomialCountSketch, dict(coef0=-1)),
])
def test_invalid_training_input_and_map_parameters_do_not_draw_a_seed(cls, options):
    rng = np.random.RandomState(124)
    model = cls(random_state=rng)
    with pytest.raises(ValueError):
        model.fit([[np.nan]])
    with pytest.raises(ValueError):
        model.set_params(**options).fit([[1.]])
    assert_array_equal(rng.randint(2**32, size=6), np.random.RandomState(124).randint(2**32, size=6))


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
