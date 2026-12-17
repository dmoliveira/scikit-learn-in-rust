"""Robust scaling learns ranks from training rows, including implicit zeros."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.preprocessing import RobustScaler as Reference
from sklearn.utils import get_tags

from sklearn_rust import RobustScaler


@pytest.mark.parametrize("center,scale", [(True, True), (False, True), (True, False), (False, False)])
@pytest.mark.parametrize("bounds,unit", [((10., 70.), True), ((50., 50.), False), ((0., 100.), False)])
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
def test_fitted_options_and_missing_columns_across_restart(center, scale, bounds, unit, restore):
    x = np.array([[0., -8., np.nan, 3.], [np.nan, 0., np.nan, 3.], [5., 0., np.nan, 3.],
                  [1., 12., np.nan, 3.], [999., -3., np.nan, np.nan]])[::-1]
    q = np.array([[-1., 10., 9., 4.], [np.nan, 7., 1., -3.]])
    settings = dict(with_centering=center, with_scaling=scale, quantile_range=bounds, unit_variance=unit)
    model = restore(RobustScaler(**settings).fit(x))
    ref = Reference(**settings).fit(x)
    assert clone(model).get_params() == ref.get_params()
    assert get_tags(model).input_tags.sparse == (not center)
    for name in ("center_", "scale_"):
        expected = getattr(ref, name)
        if expected is None:
            assert getattr(model, name) is None
        else:
            assert_allclose(getattr(model, name), expected, rtol=1e-14)
    for method in ("transform", "inverse_transform"):
        assert_allclose(getattr(model, method)(q), getattr(ref, method)(q), rtol=1e-14, atol=1e-14)
    # New bounds affect the next fit. Either operation can be turned off now.
    for est in (model, ref):
        est.set_params(quantile_range=(25., 75.), with_centering=False)
    assert_allclose(model.transform(q), ref.transform(q), rtol=1e-14)
    model.set_params(with_scaling=False)
    assert_array_equal(model.transform(q), q)


@pytest.mark.parametrize("train", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("query", [np.float16, np.float32, np.float64])
def test_narrow_rank_differences_and_strided_copy(train, query):
    x = np.array([[0., 1.], [.001, 1.003], [.003, 1.005], [.011, 1.012]], train)
    model = RobustScaler(copy=False).fit(x)
    ref = Reference().fit(x)
    assert_array_equal(model.center_, ref.center_, strict=True)
    # Percentile interpolation uses a narrow difference and a wide fraction.
    assert_array_equal(model.scale_, ref.scale_, strict=True)
    q = np.array([[.005, 1.005], [.001, np.nan]], query)
    padded = np.full((2, 4), 7., dtype=query)
    view = padded[::-1, 1::2]
    view[:] = q
    expected = ref.transform(q)
    assert model.transform(view) is view
    assert_array_equal(view, expected, strict=True)
    assert model.inverse_transform(view) is view
    assert_array_equal(view, ref.inverse_transform(expected), strict=True)
    assert_array_equal(padded[:, ::2], 7.)
    q.flags.writeable = False
    out = model.transform(q)
    assert out.flags.writeable and not np.shares_memory(q, out)
    assert_array_equal(out, expected, strict=True)


@pytest.mark.parametrize("factory", [sparse.csr_matrix, sparse.csr_array, sparse.csc_matrix, sparse.csc_array])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
def test_sparse_percentile_crosses_a_zero_run(factory, dtype, restore):
    x = factory(np.array([[-8., -8., np.nan], [0., 0., np.nan], [0., np.nan, np.nan],
                          [0., 0., np.nan], [12., 12., np.nan]], dtype))
    opts = dict(with_centering=False, copy=False)
    model = restore(RobustScaler(**opts).fit(x))
    assert model.center_ is None
    assert_array_equal(model.scale_, [1., 5., np.nan])
    ref = Reference(with_centering=False).fit(x)
    q = factory(np.array([[10., 10., 1.], [0., 0., 0.], [0., -7., np.nan]], dtype))
    q.data[2] = -0.  # keep a stored zero as well as an empty row
    expected = ref.transform(q)
    assert model.transform(q) is q
    assert_array_equal(q.indptr, expected.indptr)
    assert_array_equal(q.indices, expected.indices)
    assert_array_equal(q.data, expected.data, strict=True)
    q.data.flags.writeable = False
    recovered = model.inverse_transform(q)
    assert type(recovered) is factory
    assert not np.shares_memory(q.data, recovered.data)
    assert_array_equal(recovered.data, ref.inverse_transform(expected).data, strict=True)


def test_tall_column_counts_implicit_zeros_without_allocating_one_per_row():
    n = 2**32 + 1
    x = sparse.csc_array(([-8., 12., np.nan], [0, n-1, n-1], [0, 2, 3]), shape=(n, 2))
    model = RobustScaler(with_centering=False, quantile_range=(0., 100.)).fit(x)
    assert_array_equal(model.scale_, [20., 1.])
    y = model.transform(x)
    assert y.shape == x.shape and y.nnz == 3 and y.format == "csc"
    assert_array_equal(y.indices, x.indices)
    assert_allclose(y.data, [-.4, .6, np.nan])


def test_merged_duplicates_and_sparse_queries_to_a_dense_fit():
    x = sparse.csr_array(([100, 100, 5, 8], [0, 0, 0, 0], [0, 2, 3, 4]), shape=(3, 1), dtype=np.int8)
    model = RobustScaler(with_centering=False, copy=False).fit(x)
    # Widen before combining duplicate readings. 200 must not wrap to -56.
    assert_array_equal(model.scale_, [97.5])
    out = model.transform(x)
    assert out.nnz == 3
    assert_allclose(out.data, np.array([200., 5., 8.]) / 97.5)
    assert_array_equal(x.data, [100, 100, 5, 8])
    q = sparse.csc_array([[4.], [0.]])
    for cls in (RobustScaler, Reference):
        centered = cls().fit([[2.], [6.]])
        assert_array_equal(centered.transform(q).toarray(), [[2.], [0.]])
        assert_array_equal(centered.transform(q.toarray()), [[0.], [-2.]])


def test_failed_refit_and_overflow_before_writeback_are_transactional():
    model = RobustScaler(with_centering=False, copy=False).fit([[0.], [1.]])
    before = model._model.__reduce__()[1]
    for options in (dict(quantile_range=[10, 90]), dict(quantile_range=(70, 20)),
                    dict(quantile_range=(0, 100), unit_variance=True),
                    dict(copy="no"), dict(with_centering=1), dict(with_scaling=None)):
        model.set_params(**RobustScaler().get_params()).set_params(**options)
        with pytest.raises(ValueError):
            model.fit([[3., 2.]])
        assert model._model.__reduce__()[1] == before
        assert model.n_features_in_ == 1
    model.set_params(**RobustScaler(copy=False).get_params())
    with pytest.raises(ValueError, match="with_centering"):
        model.fit(sparse.csr_array([[2., 1.]]))
    assert model._model.__reduce__()[1] == before
    model.set_params(with_centering=False)
    for dtype in (np.float32, np.float64):
        readings = np.array([[1.], [np.finfo(dtype).max]], dtype=dtype)
        for x in (readings.copy(), sparse.csr_array(readings)):
            with pytest.raises(ValueError, match="overflow"), np.errstate(over="ignore"):
                model.transform(x)
            assert_array_equal(x.toarray() if sparse.issparse(x) else x, readings)
