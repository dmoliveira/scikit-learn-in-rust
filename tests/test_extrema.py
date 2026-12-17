"""The fitted affine map survives a restart. Clipping is a query choice."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from sklearn import preprocessing
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("first,second", [
    (np.float64, np.float64), (np.float32, np.float32),
    (np.float32, np.float64), (np.float64, np.float32),
])
def test_new_bounds_clip_immediately_but_relearn_only_on_update(first, second, restore):
    train = np.array([[10., 4.], [14., 4.]], first)
    held = np.array([[16., 5.], [20., 4.5], [np.nan, 3.]], first)
    before = rust.MinMaxScaler((-1, 1)).partial_fit(train)
    model = restore(before)
    ref = preprocessing.MinMaxScaler((-1, 1)).fit(train)
    assert clone(model).get_params() == ref.get_params()
    assert_array_equal(model.transform(held)[:, 0], [2., 4., np.nan])
    for estimator in (model, ref):
        estimator.set_params(clip=True, feature_range=(-.7, .9))
    # Only clipping uses the new bounds at this point.
    assert_array_equal(model.transform(held), ref.transform(held), strict=True)
    assert_array_equal(model.inverse_transform(held), ref.inverse_transform(held), strict=True)
    for estimator in (model, ref):
        estimator.partial_fit(np.array([[18., 4.5]], second))
        assert estimator.n_samples_seen_ == 3
    model = restore(model)
    for key in ("data_min_", "data_max_", "data_range_", "scale_", "min_"):
        assert_array_equal(getattr(model, key), getattr(ref, key), strict=True)
    for dtype in (first, second):
        z = model.transform(held.astype(dtype))
        assert_array_equal(z, ref.transform(held.astype(dtype)), strict=True)
        assert_array_equal(model.inverse_transform(z), ref.inverse_transform(z), strict=True)
    assert before.n_samples_seen_ == 2
    assert_array_equal(before.transform(held)[:, 0], [2., 4., np.nan])
    assert model.fit(train[:1]).n_samples_seen_ == 1


@pytest.mark.parametrize("name", ["MinMaxScaler", "MaxAbsScaler"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_strided_writeback_respects_query_precision_and_the_tiny_span(name, dtype):
    eps = np.finfo(dtype).eps
    x = np.array([[0., 0., -7.], [9*eps, 10*eps, 2.]], dtype)
    opts = dict(clip=np.bool_(True), copy=False)
    ref = getattr(preprocessing, name)(**opts).fit(x)
    model = getattr(rust, name)(**opts).fit(x)
    assert_array_equal(model.scale_, ref.scale_, strict=True)
    for query in (dtype, np.float64):
        rows = np.array([[4*eps, 4*eps, .3], [3., -2., np.nan]], query)
        padded = np.full((2, 6), 19., dtype=query)
        view = padded[::-1, ::2]
        view[:] = rows
        expected = ref.transform(rows.copy())
        assert model.transform(view) is view
        assert_array_equal(view, expected, strict=True)
        assert model.inverse_transform(view) is view
        assert_array_equal(view, ref.inverse_transform(expected), strict=True)
        assert_array_equal(padded[:, 1::2], 19.)
        rows.flags.writeable = False
        out = model.transform(rows)
        assert out.flags.writeable and not np.shares_memory(rows, out)
        assert_array_equal(out, ref.transform(rows), strict=True)
    integers = np.array([[1, 2, -3]])
    assert_array_equal(model.transform(integers), ref.transform(integers), strict=True)
    assert_array_equal(integers, [[1, 2, -3]])


@pytest.mark.parametrize("factory", [sparse.csr_matrix, sparse.csr_array, sparse.csc_matrix, sparse.csc_array])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_clipping_touches_only_stored_values(factory, dtype):
    x = factory(np.array([[-3., 0., 2.], [0., 7., -4.]], dtype))
    q = factory(np.array([[-5., 4., np.nan], [0., 0., 0.], [2., -8., 12.]], dtype))
    q.data[1] = -0.
    model = rust.MaxAbsScaler(clip=True, copy=False).fit(x)
    ref = preprocessing.MaxAbsScaler(clip=True).fit(x)
    expected = ref.transform(q)
    assert model.transform(q) is q
    assert_array_equal(q.indptr, expected.indptr)
    assert_array_equal(q.indices, expected.indices)
    assert_array_equal(q.data, expected.data, strict=True)
    assert np.signbit(q.data[1])
    q.data.flags.writeable = False
    recovered = model.inverse_transform(q)
    assert not np.shares_memory(q.data, recovered.data)
    assert_array_equal(recovered.toarray(), ref.inverse_transform(expected).toarray(), strict=True)
    assert_array_equal(q.data, expected.data)


def test_duplicate_sparse_entries_are_combined_before_clipping():
    q = sparse.csr_matrix(([9., -7., 2.], [0, 0, 1], [0, 3]), shape=(1, 2))
    model = rust.MaxAbsScaler(copy=False, clip=True).fit([[-4., 1.]])
    out = model.transform(q)
    assert out is not q
    assert_array_equal(out.data, [.5, 1.])
    assert_array_equal(q.data, [9., -7., 2.])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_overflow_is_checked_after_clipping_and_before_writeback(dtype):
    model = rust.MaxAbsScaler(copy=False).fit(np.array([[0.5, 2.]], dtype))
    limit = np.finfo(np.float32).max
    q = sparse.csr_array(np.array([[limit, limit]], np.float32))
    for call in (model.transform, model.inverse_transform):
        with pytest.raises(ValueError, match="overflow"):
            call(q)
        assert_array_equal(q.data, [limit, limit])
    assert model.set_params(clip=True).transform(q) is q
    assert_array_equal(q.data, [1., 1.])


def test_duplicate_sum_overflow_leaves_the_previous_extrema_intact():
    model = rust.MaxAbsScaler().fit(np.array([[2.]], np.float32))
    values = np.full(2, np.finfo(np.float32).max)
    x = sparse.csr_array((values, [0, 0], [0, 2]), shape=(1, 1))
    for call in (model.partial_fit, model.fit):
        with pytest.raises(ValueError):
            call(x)
        assert model.n_samples_seen_ == 1
        assert_array_equal(model.max_abs_, [2.])
    model.partial_fit([[3.]])
    assert_array_equal(model.max_abs_, [3.])


def test_rejected_float16_readout_does_not_commit_the_double_precision_update():
    model = rust.MinMaxScaler().fit(np.array([[1.], [2.]], np.float16))
    for bounds in ((1., 1.0001), (-40000., 40000.)):
        model.set_params(feature_range=bounds)
        for call in (model.fit, model.partial_fit):
            with pytest.raises(ValueError):
                call(np.array([[4.], [5.]], np.float16))
            assert model.n_samples_seen_ == 2
            assert_array_equal(model.data_max_, [2.])
            assert_array_equal(model.transform([[3.]]), [[2.]])
    model.set_params(feature_range=(0., 1.)).partial_fit([[3.]])
    assert_array_equal(model.data_max_, [3.])


@pytest.mark.parametrize("name", ["MinMaxScaler", "MaxAbsScaler"])
def test_rejected_settings_and_readings_do_not_change_fitted_state_or_input(name):
    model = getattr(rust, name)(copy=False).fit([[10., 1.], [14., 2.]])
    saved = model._model.__reduce__()[1]
    params = model.get_params()
    bad = [{"clip": 1}, {"copy": "false"}]
    if name == "MinMaxScaler":
        bad += [dict(feature_range=v) for v in ([0, 1], (1,), (1, 1), (2, 1), (0, np.inf), (0, np.nan))]
    for options in bad:
        for call in (model.fit, model.partial_fit):
            with pytest.raises(ValueError):
                model.set_params(**options)
                call([[0., 8.]])
            model.set_params(**params)
    for call in (model.fit, model.partial_fit, model.transform, model.inverse_transform):
        invalid = np.array([[1., 0.], [0., np.inf]])
        with pytest.raises(ValueError):
            call(invalid)
        assert_array_equal(invalid, [[1., 0.], [0., np.inf]])
    assert model._model.__reduce__()[1] == saved
    assert model.n_samples_seen_ == 2
