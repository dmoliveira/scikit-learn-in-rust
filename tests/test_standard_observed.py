"""A missing reading and an unstored sparse zero give different moments."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.preprocessing import StandardScaler as Reference
from sklearn.utils import get_tags

import sklearn_rust as rust


def compare_moments(model, control):
    assert_array_equal(model.n_samples_seen_, control.n_samples_seen_, strict=True)
    for key in ("mean_", "var_", "scale_"):
        actual, expected = getattr(model, key), getattr(control, key)
        if expected is None:
            assert actual is None
        else:
            assert_allclose(actual, expected, rtol=2e-7, atol=1e-14)


@pytest.mark.parametrize("with_std", [True, False])
@pytest.mark.parametrize("with_mean", [True, False])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_counts_expand_and_collapse_across_strided_updates(with_mean, with_std, dtype):
    opts = dict(with_std=with_std, with_mean=with_mean, copy=False)
    model, control = rust.StandardScaler(**opts), Reference(**opts)
    for estimator in (model, control):
        tags = get_tags(estimator)
        assert tags.input_tags.allow_nan
        assert tags.input_tags.sparse == (not with_mean)
    x = np.array([[1., 4.], [5., 2.], [np.nan, 6.], [2., 3.], [4., np.nan], [5., 0.]], dtype)
    query = x[::-1].copy()
    for batch in np.split(x, 3):
        for estimator in (model, control):
            estimator.partial_fit(batch[::-1])
        compare_moments(model, control)
        view = query[::-1]
        expected = control.transform(view, copy=True)
        actual = model.transform(view)
        assert actual is view and actual.dtype == dtype
        assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
        assert_allclose(model.inverse_transform(view), control.inverse_transform(expected),
                        rtol=1e-14, atol=1e-14)
    assert model.n_samples_seen_ == 5


@pytest.mark.parametrize("factory", [sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array])
@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
@pytest.mark.parametrize("with_std", [True, False])
def test_zero_preserving_writeback_and_sparse_format(factory, dtype, with_std):
    opts = dict(with_mean=False, with_std=with_std, copy=False)
    x = factory(np.array([[1., 2., 0.], [3., 0., 4.], [0., 0., 5.]], dtype))
    if dtype != np.int32:
        x.data[1] = np.nan
    x.data[-1] = 0.  # deliberately stored
    original = x.copy()
    model, control = rust.StandardScaler(**opts).fit(x), Reference(**opts).fit(x)
    compare_moments(model, control)
    actual, expected = model.transform(x), control.transform(original, copy=True)
    assert type(actual) is type(expected)
    assert actual.dtype == expected.dtype
    assert (actual is x) == (x.format == "csr" and dtype != np.int32)
    assert_array_equal(actual.indptr, expected.indptr)
    assert_array_equal(actual.indices, expected.indices)
    assert_allclose(actual.data, expected.data, rtol=2e-7)
    assert actual.nnz == original.nnz and actual.data[-1] == 0.
    restored = model.inverse_transform(actual, copy=True)
    assert not np.shares_memory(restored.data, actual.data)
    assert_allclose(restored.data, original.tocsr().data, rtol=2e-7)
    assert_allclose(model.transform(original.toarray(), copy=True),
                    control.transform(original.toarray(), copy=True), rtol=2e-7)


@pytest.mark.parametrize("first", [np.asarray, sparse.csc_matrix])
@pytest.mark.parametrize("second", [np.asarray, sparse.csr_matrix])
def test_wholly_missing_batch_follows_incoming_representation(first, second, restore):
    # With a zero old count the dense reference can recover the next variance
    # while its mean remains NaN. A later zero batch has the reverse effect.
    a = first([[1., np.nan, 2.], [5., np.nan, 0.]])
    b = second([[np.nan, 2., 0.], [np.nan, 8., 3.]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        control = Reference(with_mean=False).fit(a)
        original = rust.StandardScaler(with_mean=False).fit(a)
        model = restore(original)
        compare_moments(model, control)
        for batch in [b, np.array([[4., 2., 5.]])]:
            model.partial_fit(batch)
            control.partial_fit(batch)
            compare_moments(model, control)
            assert_allclose(model.transform(a).toarray() if sparse.issparse(a) else model.transform(a),
                            control.transform(a).toarray() if sparse.issparse(a) else control.transform(a))
            model = restore(model)
        assert_array_equal(original.n_samples_seen_, [2, 0, 2])
        fresh = rust.StandardScaler(with_mean=False).fit([[np.nan, np.nan]])
        fresh.partial_fit(sparse.csr_matrix([[1., 3.], [5., 1.]]))
        assert_array_equal(fresh.mean_, [3., 2.])
        assert_array_equal(fresh.var_, [4., 1.])


def test_sparse_queries_preserve_missing_and_explicit_zero_without_touching_absent_zeros():
    model = rust.StandardScaler(with_mean=False, copy=False).fit([[np.nan, 0.], [np.nan, 4.]])
    x = sparse.csr_matrix(([0., 2., np.nan], [0, 1, 1], [0, 2, 3]), shape=(2, 2))
    x.data.flags.writeable = False
    out = model.transform(x)
    assert out is not x and out.nnz == x.nnz
    assert_array_equal(out.toarray(), [[np.nan, 1.], [0., np.nan]])
    assert_array_equal(x.data, [0., 2., np.nan])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_rounded_operations_use_the_fitted_moments_even_after_reports_change(dtype):
    model = rust.StandardScaler(copy=False).fit([[0., 4.], [2., 8.]])
    x = np.array([[2., 6.], [5., 10.]], dtype=dtype)
    z = model.transform(x, copy=True)
    model.mean_[:] = [-1., 0.]
    model.scale_[:] = [3., 5.]
    np.testing.assert_array_equal(model.inverse_transform(z, copy=True), x)
    np.testing.assert_array_equal(model.transform(x, copy=True), z)
    model.mean_ = model.scale_ = None
    assert model.transform(x) is x
    assert_array_equal(x, z)

    # Conversely, an array assigned after fit cannot enable a statistic.
    model.set_params(with_std=False).fit(x)
    model.scale_ = np.ones(2)
    model.set_params(with_std=True)
    with pytest.raises(ValueError, match="Refit"):
        model.transform(x)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_rejected_training_writeback_preserves_fit_and_source(dtype):
    # The moments fit in binary64; the first centered reading does not
    # fit in the original dtype. No other column may be overwritten.
    maximum = np.finfo(dtype).max
    x = np.array([[1., maximum], [2., -maximum], [3., -maximum]], dtype)
    source = x.copy()
    model = rust.StandardScaler(copy=False)
    with pytest.raises(ValueError, match="overflow"):
        model.fit_transform(x)
    assert not hasattr(model, "_model") and not hasattr(model, "mean_")
    model.fit([[2.], [8.]])
    with pytest.raises(ValueError, match="overflow"):
        model.fit_transform(x)
    assert_array_equal(x, source)
    assert_array_equal(model.mean_, [5.])
    assert_array_equal(model.transform([[2.]]), [[-1.]])
    clean = np.array([[1., 0.], [3., 4.]], dtype)
    assert model.fit_transform(clean) is clean
    assert_array_equal(clean, [[-1., -1.], [1., 1.]])
    assert_array_equal(model.mean_, [2., 2.])


def test_reject_before_promotion_or_copy_and_do_not_densify(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("unexpected dense materialization")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbid)
    x = sparse.csr_matrix([[1., 0.], [2., np.nan]])
    centered = rust.StandardScaler().fit([[1., 2.]])
    for call in (centered.fit, centered.partial_fit, centered.transform, centered.inverse_transform):
        with pytest.raises(ValueError, match="with_mean=False"):
            call(x)
    assert centered.n_samples_seen_ == 1
    model = rust.StandardScaler(with_mean=False, copy=False).fit([[1., 2.]])
    for batch in [x, np.array([[2., 4.]])]:
        before = model._model.__reduce__()[1]
        for bad in (sparse.csr_matrix([[1., np.inf]]), sparse.csc_matrix([[2.]]),
                    np.array([[1., np.inf]], np.float32), np.array([[np.nan, -np.inf]])):
            values = bad.data if sparse.issparse(bad) else bad
            saved = values.copy()
            calls = [model.partial_fit, model.transform, model.inverse_transform]
            if bad.shape[1] == model.n_features_in_:  # a fresh fit can change width
                calls.append(model.fit)
            for call in calls:
                with pytest.raises(ValueError):
                    call(bad)
                assert_array_equal(values, saved)
                assert model._model.__reduce__()[1] == before
        model.partial_fit(batch)
        assert model.transform(x, copy=True).nnz == x.nnz


@pytest.mark.parametrize("bad", [[[np.inf, np.nan]], [[np.nan, -np.inf]], [[1., np.inf]]])
def test_infinity_is_not_a_missing_value_on_either_dense_path(bad):
    model = rust.StandardScaler(copy=False).fit([[1., 2.], [3., 4.]])
    for observed in (False, True):
        if observed:
            model.partial_fit([[np.nan, 3.]])  # start with per-column counts
        before = model._model.__reduce__()[1]
        for call in (model.fit, model.partial_fit, model.transform, model.inverse_transform):
            values = np.asarray(bad)
            with pytest.raises(ValueError, match="inf"):
                call(values)
            assert_array_equal(values, bad)
            assert model._model.__reduce__()[1] == before


def test_v1_complete_record_still_loads_and_can_switch_to_sparse():
    # #335, before per-feature counts: [[1, 0], [2, 4]].
    raw = bytes.fromhex("a365636f756e7402646d65616ea36176016364696d8102646461746182f93e00"
                        "f94000626d32a36176016364696d8102646461746182f93800f94800")
    model = rust.StandardScaler(with_mean=False).fit([[1., 0.], [2., 4.]])
    restore, (version, cls, data) = model._model.__reduce__()
    assert version == 1 and data == raw
    model._model = restore(1, cls, raw)
    model.partial_fit(sparse.csr_matrix([[np.nan, 2.]]))
    assert_array_equal(model.n_samples_seen_, [2., 3.])
    assert_allclose(model.var_, [.25, 8. / 3.])
