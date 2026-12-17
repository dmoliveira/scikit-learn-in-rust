"""Max-absolute scaling: the absence of a CSR entry means zero, not missing."""
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import preprocessing
from sklearn.preprocessing import MaxAbsScaler

import sklearn_rust as rust


@pytest.mark.parametrize("step", [
    rust.StandardScaler(), rust.MinMaxScaler(), rust.MaxAbsScaler(), rust.RobustScaler(),
])
def test_scalers_apply_the_statistics_to_the_same_training_readings(step):
    class Readings:
        calls = 0

        def __array__(self, dtype=None, **kwargs):
            self.calls += 1
            return np.array([[0., 2.], [4., 8.]], dtype=dtype) + 10 * (self.calls - 1)

    x = Readings()
    z = step.fit_transform(x)
    assert_array_equal(z, step.transform([[0., 2.], [4., 8.]]))
    assert x.calls == 1


@pytest.mark.parametrize("step", [rust.MinMaxScaler(), rust.MaxAbsScaler(), rust.RobustScaler()])
def test_complex_readings_rejected_before_conversion_or_update(step):
    step.fit([[2., 4.]])
    before = step._model.__reduce__()[1]
    for layout in (np.asarray, sparse.coo_array):
        x = layout([[0., 3j]])
        for name in ("fit", "fit_transform", "partial_fit", "transform", "inverse_transform"):
            if hasattr(step, name):
                with pytest.raises(ValueError, match="Complex"):
                    getattr(step, name)(x)
    assert step._model.__reduce__()[1] == before


@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
@pytest.mark.parametrize("step", [rust.MaxAbsScaler(), rust.StandardScaler(with_mean=False, copy=False)])
def test_scalers_reduce_repeated_readings_before_learning_or_applying_units(step, layout):
    def repeated(values):
        n = len(values)
        if layout == "coo":
            return sparse.coo_array((values, ([0] * n, [0] * n)), shape=(2, 1))
        ptr = [0, n] if layout == "csc" else [0, n, n]
        return getattr(sparse, layout + "_array")((values, [0] * n, ptr), shape=(2, 1))

    big = 2**60
    for values, total in [([big + 6, -big], 6.), ([float(big), -6., -float(big)], -6.),
                          ([1e308, 1e308, -1e308, -1e308], 0.), ([3., np.nan, -2.], np.nan)]:
        x = repeated(values)
        actual = step.fit_transform(x)
        reference = type(step)(**step.get_params()).fit([[total], [0.]])
        assert_array_equal(step.scale_, reference.scale_)
        assert actual.nnz == 1
        assert_array_equal(actual.toarray(), reference.transform([[total], [0.]]))
        step.fit([[0.], [2.]])
        for op in (step.transform, step.inverse_transform):
            assert_array_equal(op(x).toarray(), op([[total], [0.]]))
        step.partial_fit(x)
        reference.fit([[0.], [2.]]).partial_fit(sparse.csr_matrix([[total], [0.]]))
        assert_array_equal(step.scale_, reference.scale_)
        assert_array_equal(x.data, values)

    before = step._model.__reduce__()[1]
    for bad in ([1e308, 1e308], [1., np.nan, -np.inf]):
        for op in (step.fit, step.fit_transform, step.partial_fit, step.transform, step.inverse_transform):
            with pytest.raises(ValueError):
                op(repeated(bad))
        assert step._model.__reduce__()[1] == before


@pytest.mark.parametrize("container", [sparse.csr_matrix, sparse.csr_array, sparse.csc_array])
def test_max_abs_matches_dense_fit_with_empty_rows_and_columns(container):
    # The first row stores 5 and -7 at the same coordinate. Its magnitude is
    # 2, not 7. The third column contains an explicit zero; the fourth is empty.
    x = sparse.csr_matrix(([0., 5., -7., -3.], [2, 0, 0, 1], [0, 3, 3, 4]), shape=(3, 4))
    ref = MaxAbsScaler().fit(x.toarray())
    model = rust.MaxAbsScaler().fit(x)
    assert_array_equal(model.max_abs_, ref.max_abs_)
    assert_array_equal(model.scale_, ref.scale_)
    assert_array_equal(x.data, [0., 5., -7., -3.])
    assert not x.has_canonical_format

    q = container(sparse.csr_matrix(([4., 0., -1., 7.], [0, 2, 1, 3], [0, 2, 2, 4]), shape=x.shape))
    z = model.transform(q)
    assert z.format == "csr" and z.nnz == q.nnz
    assert_allclose(z.toarray(), ref.transform(q.toarray()), rtol=1e-15)
    assert_array_equal(z.toarray(), model.transform(q.toarray()))
    restored = model.inverse_transform(z)
    assert restored.format == "csr" and restored.nnz == q.nnz
    assert_allclose(restored.toarray(), q.toarray(), rtol=1e-15)
    assert_array_equal(q.toarray(), [[4., 0., 0., 0.], [0.] * 4, [0., -1., 0., 7.]])


@pytest.mark.parametrize("sparse_first", [True, False])
def test_mixed_batches_resume_from_raw_maxima(restore, sparse_first):
    first = np.array([[0., -1., 4.], [0., 0., 0.]])
    second = np.array([[-.5, .5, -6.]])
    a, b = (sparse.csr_matrix(first), second) if sparse_first else (first, sparse.csr_matrix(second))
    model = rust.MaxAbsScaler().partial_fit(a)
    resumed = restore(model)
    query = sparse.csr_matrix([[.25, .25, 12.]])
    assert_array_equal(resumed.transform(query).toarray(), [[.25, .25, 3.]])
    resumed.partial_fit(b)
    ref = MaxAbsScaler().partial_fit(a).partial_fit(b)
    assert_array_equal(resumed.max_abs_, ref.max_abs_)
    assert_array_equal(resumed.transform(query).toarray(), ref.transform(query).toarray())
    assert_array_equal(model.transform(query).toarray(), [[.25, .25, 3.]])


def test_max_abs_rejects_infinite_values_and_wrong_width_before_updating():
    model = rust.MaxAbsScaler().fit([[1., 2.]])
    for bad in ([[8., -np.inf]], [[8., np.inf]], [[8.]]):
        for x in (bad, sparse.csr_matrix(bad)):
            for operation in (model.partial_fit, model.transform, model.inverse_transform):
                with pytest.raises(ValueError):
                    operation(x)
            if len(bad[0]) == 2:
                with pytest.raises(ValueError):
                    model.fit(x)
            assert_array_equal(model.transform([[1., 2.]]), [[1., 1.]])


@pytest.mark.parametrize("name", ["MaxAbsScaler", "MinMaxScaler", "RobustScaler"])
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
def test_missing_readings_survive_scaling_and_reload(name, restore):
    # All missing, constant, some missing, no missing. Reverse the view to
    # exercise a non-contiguous input without changing row order.
    x = np.array([[np.nan, 0., 1., 1.], [np.nan, np.nan, -2., 0.],
                  [np.nan, 0., np.nan, 6.]])[:, ::-1]
    q = np.array([[4., np.nan, -2., 9.], [np.nan, 3., np.nan, np.nan]])
    ref = getattr(preprocessing, name)().fit(x)
    model = restore(getattr(rust, name)().fit(x))
    for attr in ("scale_", "center_", "max_abs_", "min_", "data_min_", "data_max_"):
        if hasattr(ref, attr):
            assert_allclose(getattr(model, attr), getattr(ref, attr), rtol=1e-14)
    z = model.transform(q)
    assert_allclose(z, ref.transform(q), atol=1e-14)
    assert_allclose(model.inverse_transform(z), ref.inverse_transform(z), atol=1e-14)
    if name != "RobustScaler":
        # This batch is missing a different column. A single fit over all
        # rows would be finite, but two incremental extrema remain undefined.
        next_rows = np.array([[7., np.nan, 1., 8.]])
        model.partial_fit(next_rows)
        ref.partial_fit(next_rows)
        assert_allclose(model.scale_, ref.scale_)
        assert_array_equal(np.isnan(model.scale_), [False, True, False, True])
        assert_allclose(model.transform(q), ref.transform(q), atol=1e-14)
        assert np.isfinite(getattr(rust, name)().fit(np.vstack([x, next_rows])).scale_).all()
    with pytest.raises(ValueError):
        model.fit([[np.inf]])


@pytest.mark.parametrize("sparse_first", [False, True])
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
def test_missing_batch_and_undefined_divisor_distinguish_absent_from_stored(sparse_first, restore):
    x = np.array([[np.nan, 0., 1.], [np.nan, np.nan, -2.]])
    y = np.array([[4., np.nan, 3.]])
    a, b = (sparse.csc_array(x), y) if sparse_first else (x, sparse.csr_matrix(y))
    original = rust.MaxAbsScaler().fit(a)
    model = restore(original).partial_fit(b)
    ref = MaxAbsScaler().fit(a).partial_fit(b)
    assert_array_equal(original.max_abs_, [np.nan, 0., 2.])
    assert_array_equal(model.max_abs_, ref.max_abs_)
    assert_array_equal(model.scale_, [np.nan, np.nan, 3.])
    # The first row explicitly stores a zero in column 0; the second
    # leaves it absent. Only stored entries see the undefined divisor.
    q = sparse.csr_array(([0., -1., np.nan], [0, 1, 2], [0, 3, 3]), shape=(2, 3))
    for method in ("transform", "inverse_transform"):
        out = getattr(model, method)(q)
        expected = getattr(ref, method)(q)
        assert out.format == "csr" and out.nnz == 3
        assert_array_equal(out.toarray(), expected.toarray())
        assert_array_equal(out.toarray(), [[np.nan] * 3, [0.] * 3])
    assert_array_equal(q.data, [0., -1., np.nan])


def test_finite_v1_scaler_can_resume_with_missing_rows():
    # Saved by the wheel before NaN support, fitted on [[0,-1],[0,3]].
    from sklearn_rust import _native
    saved = bytes.fromhex("a1664d6178416273a1676d61785f616273a36176016364696d8102646461746182f90000f94200")
    model = _native._restore_fitted(1, _native.Scaler, saved)
    assert model.__reduce__()[1][2] == saved
    model.update(_native.MissingInput(np.array([[.5, np.nan]])))
    assert_array_equal(model.stats()[0], [.5, np.nan])
    with pytest.raises(ValueError):
        _native._restore_fitted(1, _native.Scaler, saved[:-2] + b"\x7c\x00")  # infinity


def test_sparse_capabilities_match_the_scaler():
    # Importing estimator_checks enables two experimental halving searches
    # in scikit-learn 1.10. Keep that out of all_estimators() in other tests.
    subprocess.run([sys.executable, __file__], check=True, timeout=60)


if __name__ == "__main__":
    from sklearn.utils.estimator_checks import (
        check_estimator_sparse_array,
        check_estimator_sparse_matrix,
        check_estimator_sparse_tag,
        check_estimators_pickle,
    )

    for scaler in (rust.MaxAbsScaler, rust.MinMaxScaler, rust.RobustScaler):
        for check in (check_estimator_sparse_tag, check_estimator_sparse_array,
                      check_estimator_sparse_matrix, check_estimators_pickle):
            check(scaler.__name__, scaler())
