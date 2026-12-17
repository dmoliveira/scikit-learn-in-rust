"""Strict row decisions and unit lengths, including implicit zeros."""
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import preprocessing
from sklearn.utils import get_tags

import sklearn_rust as rust


@pytest.mark.parametrize("step", [rust.Binarizer(), rust.Normalizer()])
def test_stateless_transform_checks_one_snapshot_before_replacing_width(step, restore):
    class Readings:
        calls = 0

        def __array__(self, dtype=None, **kwargs):
            self.calls += 1
            return np.array([[(-1) ** (self.calls - 1) * 3., 4.]], dtype=dtype)

    assert not get_tags(step).requires_fit
    expected = step.transform([[3., 4.]])
    source = Readings()
    assert_array_equal(step.fit_transform(source), expected)
    assert source.calls == 1
    step = restore(step)
    for call in (step.fit, step.fit_transform, step.transform):
        for bad in (np.array([[1j, 2.]]), np.array([[1j, 2.]], object), sparse.csr_array([[1j, 2.]])):
            with pytest.raises(ValueError, match="Complex"):
                call(bad)
        for bad in (np.array([[np.nan, 2.]]), sparse.coo_matrix([[np.inf, 1.]])):
            with pytest.raises(ValueError, match="finite"):
                call(bad)
    options = step.get_params()
    step.set_params(**({"threshold": np.nan} if isinstance(step, rust.Binarizer) else {"norm": "bad"}))
    for call in (step.fit, step.fit_transform):
        with pytest.raises(ValueError):
            call([[1., 2., 3.]])
    step.set_params(**options)
    assert_array_equal(step.get_feature_names_out(), ["x0", "x1"])
    assert_array_equal(step.transform([[3., 4.]]), expected)
    with pytest.raises(ValueError, match="2 features"):
        step.transform(sparse.csr_array([[1.]]))


@pytest.mark.parametrize("factory", [sparse.csr_array, sparse.csr_matrix, sparse.csc_array, sparse.csc_matrix])
@pytest.mark.parametrize("mode", ["l1", "l2", "max", "binary"])
def test_sparse_rows_match_reference_and_keep_empty_rows(factory, mode):
    x = factory([[0., 0., 0.], [-1., 2., 3.], [0., 0., 0.], [4., -1., 0.]])
    x.data[0] = -0.
    before = x.copy()

    def model(lib):
        return lib.Binarizer(threshold=2.) if mode == "binary" else lib.Normalizer(mode)

    step = model(rust)
    z = step.fit_transform(x)
    ref = model(preprocessing).fit_transform(before)
    assert type(z) is type(ref)
    assert_array_equal(z.indptr, ref.indptr)
    assert_array_equal(z.indices, ref.indices)
    assert_allclose(z.data, ref.data, rtol=1e-15, atol=0.)
    assert_array_equal(z.toarray(), step.transform(x.toarray()))
    assert_array_equal(x.data, before.data)
    assert np.signbit(x.data[0])


@pytest.mark.parametrize("dtype,center", [(np.int64, 2**60), (np.uint64, 2**63)])
def test_integer_decisions_use_original_values_and_thresholds(dtype, center):
    x = np.array([[center - 1, center, center + 1, center + 2]], dtype=dtype)
    for cut in [center, dtype(center + 1), Fraction(2 * center + 1, 2), 2**65]:
        step = rust.Binarizer(threshold=cut)
        expected = [[int(v) > cut for v in x[0].tolist()]]
        assert_array_equal(step.fit_transform(x), expected)
        for factory in (sparse.csr_array, sparse.csc_matrix, sparse.coo_array):
            assert_array_equal(step.transform(factory(x)).toarray(), expected)
    # This cutoff rounds *up* to the larger floating point reading.
    threshold = center - 1
    assert_array_equal(rust.Binarizer(threshold=threshold).transform([[float(center)]]), [[1.]])
    mixed = [[-1., center, dtype(center + 1)]]
    for values in (mixed, np.asarray(mixed, dtype=object)):
        assert_array_equal(rust.Binarizer(threshold=center).transform(values), [[0., 0., 1.]])


def test_binary_decision_uses_the_entire_sparse_coordinate_before_rounding():
    # The first total rounds down to 1. The second is exactly 1 even
    # though summing in storage order would lose the middle contribution.
    data = [1., 2.**-60, 2.**60, 1., -(2.**60), 2., -2.]
    x = sparse.csr_matrix((data, [0, 0, 1, 1, 1, 2, 2], [0, 0, 7]), shape=(2, 4))
    for values in (x, x.tocoo(), x.tocsc()):
        z = rust.Binarizer(threshold=1.).fit_transform(values)
        assert z.nnz == 1
        assert_array_equal(z.toarray(), [[0.] * 4, [1., 0., 0., 0.]])
    assert_array_equal(x.data, data)
    with pytest.raises(ValueError, match="nonnegative"):
        rust.Binarizer(threshold=-1.).fit_transform(x)
    assert_array_equal(rust.Binarizer(threshold=-1.).transform([[-1., 0.]]), [[0., 1.]])


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_sparse_norm_uses_logical_extremes_without_allocating_feature_width(norm):
    tiny = np.nextafter(0., 1.)
    large = np.finfo(float).max
    data = [large, 3., -large, 4., -0., tiny, -tiny, large, -large]
    width = 2**34
    cols = [0, 0, 0, width - 1, 3, 1, 3, 2, width - 1]
    x = sparse.csr_array((data, cols, [0, 0, 4, 5, 7, 9]), shape=(5, width))
    z = rust.Normalizer(norm).fit_transform(x)
    assert z.shape == x.shape
    assert_array_equal(z.indptr, [0, 0, 2, 3, 5, 7])
    assert_array_equal(z.indices, [0, width - 1, 3, 1, 3, 2, width - 1])
    divisor = {"l1": 7., "l2": 5., "max": 4.}[norm]
    unit = {"l1": .5, "l2": 1 / np.sqrt(2.), "max": 1.}[norm]
    assert_allclose(z.data, [3. / divisor, 4. / divisor, 0., unit, -unit, unit, -unit], rtol=1e-15)
    assert_array_equal(x.data, data)
