"""Strict row decisions and unit lengths, including implicit zeros."""
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import preprocessing
from sklearn.base import clone
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted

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


@pytest.mark.parametrize("name", ["Binarizer", "Normalizer"])
@pytest.mark.parametrize("dtype", [bool, np.int32, np.uint64, np.float16, np.float32, np.float64])
def test_copy_override_uses_the_checked_query_dtype_and_disjoint_views(name, dtype):
    step = getattr(rust, name)(copy=False)
    x = np.array([[0, 3, 4], [3, 0, 0]], dtype)
    expected = getattr(preprocessing, name)().fit_transform(x)
    padding = np.ones((2, 6), dtype)
    view = padding[::-1, ::2]
    view[:] = x
    result = step.fit_transform(view)
    assert (result is view) == (expected.dtype == x.dtype)
    assert_array_equal(result, expected, strict=True)
    assert_array_equal(padding[:, 1::2], 1)
    fresh = step.transform(x, copy=True)
    assert not np.shares_memory(fresh, x)
    assert_array_equal(fresh, expected, strict=True)
    x.flags.writeable = False
    assert_array_equal(step.transform(x), expected, strict=True)
    with pytest.raises(ValueError, match="copy"):
        step.transform(x, copy=42)


@pytest.mark.parametrize("name", ["Binarizer", "Normalizer"])
@pytest.mark.parametrize("factory", [sparse.csr_matrix, sparse.csc_array])
def test_sparse_writeback_retains_canonical_structure_and_leaves_shared_indices_valid(name, factory):
    x = factory(np.array([[3., 0., 4.], [0., -2., 0.], [0., 0., 0.]], np.float32))
    old = x.copy()
    indices, offsets = x.indices, x.indptr
    step = getattr(rust, name)()
    control = getattr(preprocessing, name)().fit_transform(x)
    z = step.transform(x, copy=False)
    assert (z is x) == (old.format == control.format)
    assert z.format == control.format and z.has_canonical_format
    assert_array_equal(z.toarray(), control.toarray(), strict=True)
    assert_array_equal(indices, old.indices)
    assert_array_equal(offsets, old.indptr)
    assert z.nnz == control.nnz
    old.data.flags.writeable = False
    assert step.transform(old, copy=False) is not old


def test_incompatible_writeback_does_not_change_input_or_partial_state():
    x = np.array([3., 4., 0.])
    rows = np.lib.stride_tricks.sliding_window_view(x, 2, writeable=True)
    step = rust.Normalizer(copy=False)
    assert_allclose(step.fit_transform(rows), [[.6, .8], [1., 0.]])
    assert_array_equal(x, [3., 4., 0.])
    repeated = sparse.csr_matrix(([3., 2., 2.], [0, 0, 1], [0, 3]), shape=(1, 2))
    assert step.transform(repeated) is not repeated
    assert_array_equal(repeated.data, [3., 2., 2.])
    invalid = np.array([[3., 4., 0.], [2., np.inf, 1.]])
    with pytest.raises(ValueError, match="finite"):
        step.fit_transform(invalid)
    assert step.n_features_in_ == 2
    assert_array_equal(invalid[0], [3., 4., 0.])


RULES = [("Normalizer", {"norm": norm}) for norm in ("l1", "l2", "max")]
RULES.append(("Binarizer", {"threshold": 3.}))


@pytest.mark.parametrize("name,params", RULES)
@pytest.mark.parametrize("container", [sparse.csr_array, sparse.csr_matrix,
                                       sparse.csc_array, sparse.csc_matrix, sparse.coo_array])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_sparse_row_maps_without_a_fit(name, params, container, dtype):
    x = container(sparse.csr_matrix((np.array([-3, 0, 4, 3, -2], dtype),
                                     [0, 1, 3, 1, 2], [0, 3, 3, 5, 5]), shape=(4, 5)))
    original = x.copy()
    rule = getattr(rust, name)(**params)
    check_is_fitted(rule)
    assert get_tags(rule).input_tags.sparse and not get_tags(rule).requires_fit
    ref = getattr(preprocessing, name)(**params)
    for copy in (True, False):
        expected_input = original.copy()
        expected = ref.transform(expected_input, copy=copy)
        out = rule.transform(x, copy=copy)
        assert (out is x) == (expected is expected_input)
        assert out.format == expected.format and out.dtype == expected.dtype
        assert isinstance(out, sparse.sparray) == isinstance(x, sparse.sparray)
        assert_array_equal(out.indptr, expected.indptr)
        assert_array_equal(out.indices, expected.indices)
        assert_allclose(out.data, expected.data, rtol=1e-6 if dtype == np.float32 else 1e-15)
        if out is not x:
            assert_array_equal(x.toarray(), original.toarray())


@pytest.mark.parametrize("name", ["Binarizer", "Normalizer"])
def test_fitted_width_and_copy_override_survive_reload(name, restore):
    rule = getattr(rust, name)(copy=False)
    x = sparse.csr_matrix([[-3., 0., 4.]])
    fitted = restore(rule.fit(x))
    assert clone(fitted).get_params() == getattr(preprocessing, name)(copy=False).get_params()
    assert_array_equal(fitted.get_feature_names_out(), ["x0", "x1", "x2"])
    assert fitted.transform(x, copy=True) is not x
    assert_array_equal(x.data, [-3., 4.])
    assert fitted.transform(x) is x
    assert_allclose(x.toarray(), [[0., 0., 1.]] if name == "Binarizer" else [[-.6, 0., .8]])
    with pytest.raises(ValueError):
        fitted.transform(sparse.csr_matrix([[1., 2.]]))
    for bad in (np.nan, np.inf):
        dirty = sparse.csr_array([[0., 1., bad]])
        for op in (fitted.transform, fitted.fit):
            with pytest.raises(ValueError):
                op(dirty)
            assert_array_equal(dirty.data, [1., bad])
    assert fitted.n_features_in_ == 3


@pytest.mark.parametrize("name,params", RULES)
def test_coalescing_duplicate_columns_is_private(name, params):
    # Two threes at column 2 add to six, which exceeds the threshold.
    x = sparse.csr_matrix(([3., -2., 3.], [2, 0, 2], [0, 3, 3]), shape=(2, 4))
    rule = getattr(rust, name)(copy=False, **params)
    expected = getattr(preprocessing, name)(**params).transform(x.toarray())
    out = rule.fit_transform(x)
    assert out is not x and out.has_canonical_format
    assert_allclose(out.toarray(), expected, rtol=1e-15)
    assert_array_equal(x.data, [3., -2., 3.])
    assert_array_equal(x.indices, [2, 0, 2])
    x = x.tocsr(copy=True)
    x.sum_duplicates()
    x.data.flags.writeable = False
    out = rule.transform(x)
    assert out is not x and out.data.flags.writeable
    assert_array_equal(x.data, [-2., 6.])
    assert_allclose(out.toarray(), expected, rtol=1e-15)


@pytest.mark.parametrize("name,params", RULES)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32])
def test_dense_writeback_never_writes_to_padding_or_truncates_a_norm(name, params, dtype):
    x = np.full((2, 6), 17, dtype)
    view = x[::-1, ::2]
    view[:] = [[3, 0, 4], [0, 0, 0]]
    ref = getattr(preprocessing, name)(**params).transform(view)
    rule = getattr(rust, name)(**params)
    out = rule.transform(view, copy=False)
    assert (out is view) == (view.dtype == ref.dtype)
    assert_array_equal(out, ref, strict=True)
    assert_array_equal(x[:, 1::2], 17)
    if out is not view:
        assert_array_equal(view[0], [3, 0, 4])
    view.flags.writeable = False
    assert rule.transform(view, copy=False) is not view


def test_negative_threshold_would_fill_every_absent_cell():
    x = sparse.csr_array([[0., 1., -2.]], dtype=np.float32)
    rule = rust.Binarizer(threshold=-1e-100, copy=False).fit(x)
    with pytest.raises(ValueError, match="threshold"):
        rule.transform(x)
    with pytest.raises(ValueError, match="threshold"):
        rule.fit_transform(x[:, :2])
    assert rule.n_features_in_ == 3
    assert_array_equal(x.data, [1., -2.])
    assert_array_equal(rule.set_params(threshold=-1).transform(x.toarray()), [[1., 1., 0.]])
    rule.set_params(threshold=-0.)
    assert rule.transform(x) is x
    assert_array_equal(x.indices, [1])


@pytest.mark.parametrize("threshold", [.1, np.float64(.1)])
def test_narrow_threshold_equality_before_promotion(threshold):
    dense = np.array([[.1, np.nextafter(np.float32(.1), np.float32(1))]], dtype=np.float32)
    for x in [dense, sparse.csc_array(dense)]:
        actual = rust.Binarizer(threshold=threshold).transform(x)
        expected = preprocessing.Binarizer(threshold=threshold).transform(x)
        if sparse.issparse(x):
            actual, expected = actual.toarray(), expected.toarray()
        assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("dtype,base", [(np.int64, 2**53), (np.uint64, 2**63)])
@pytest.mark.parametrize("container", [sparse.csr_array, sparse.csc_matrix])
def test_sparse_integer_comparison_retains_the_count_just_above_a_tie(dtype, base, container):
    values = np.array([[0, base - 1, base, base + 1, base + 2]], dtype=dtype)
    for threshold in (base - 1, base, base + 1, dtype(base), float(base)):
        ref = preprocessing.Binarizer(threshold=threshold)
        rule = rust.Binarizer(threshold=threshold, copy=False)
        x = container(values)
        # Compare against the exact integer grid even if a floating
        # threshold makes the reference round the neighboring count.
        cut = int(threshold) if isinstance(threshold, np.integer) else threshold
        expected = np.array([[int(v) > cut for v in values[0]]], dtype=dtype)
        assert rule.transform(x) is x
        assert_array_equal(x.toarray(), expected, strict=True)
        assert_array_equal(rule.transform(values.copy()), expected, strict=True)
        if isinstance(threshold, (int, np.integer)):
            assert_array_equal(ref.transform(container(values)).toarray(), expected, strict=True)
        # The dense reference compares rounded values instead.
        assert_array_equal(ref.transform(values), (values.astype(float) > float(cut)).astype(dtype), strict=True)


@pytest.mark.parametrize("threshold", [np.float16(2**11), np.float16(65504), np.float32(2**24)])
def test_numpy_scalar_sets_dense_integer_comparison_precision(threshold):
    x = np.array([[int(threshold), int(threshold) + 1, int(threshold) + 2, 3_000_000]])
    ref = preprocessing.Binarizer(threshold=threshold)
    with np.errstate(over="ignore"):
        expected = ref.transform(x)
    assert_array_equal(rust.Binarizer(threshold=threshold).transform(x), expected, strict=True)


@pytest.mark.parametrize("name", ["Binarizer", "Normalizer"])
def test_dense_nonfinite_refit_and_transform_are_transactional(name):
    rule = getattr(rust, name)(copy=False).fit([[3., 4.]])
    for bad in [np.nan, np.inf]:
        invalid = np.array([[3., bad]])
        for op in [rule.fit, rule.transform, rule.fit_transform]:
            with pytest.raises(ValueError, match="NaN|inf"):
                op(invalid)
            assert_array_equal(invalid, [[3., bad]])
        with pytest.raises(ValueError):
            rule.fit([[bad]])
        assert rule.n_features_in_ == 2


@pytest.mark.parametrize("name", ["Binarizer", "Normalizer"])
def test_fit_transform_replaces_prior_width_and_keeps_the_input_sparse(name):
    rule = getattr(rust, name)(copy=False).fit([[3., 4.]])
    x = sparse.csr_array(([-3., 4.], [0, 2**32], [0, 2, 2]), shape=(2, 2**32 + 1))
    assert rule.fit_transform(x) is x
    assert rule.n_features_in_ == 2**32 + 1
    assert x.indices[-1] == 2**32
    assert_array_equal(x.indptr, [0, x.nnz, x.nnz])
    assert_allclose(x.data, [1.] if name == "Binarizer" else [-.6, .8])


def test_tall_csc_checks_columns_without_converting_empty_rows():
    x = sparse.csc_array(([-3., 4.], [0, 2**32], [0, 2, 2]), shape=(2**32 + 1, 2))
    rule = rust.Binarizer(copy=False).fit(x)
    assert rule.n_features_in_ == 2
    assert rule.transform(x) is x
    assert_array_equal(x.indptr, [0, 1, 1])
    assert_array_equal(x.indices, [2**32])
    assert_array_equal(x.data, [1.])


@pytest.mark.parametrize("bad", [rust.Normalizer("unknown"), rust.Binarizer(threshold=np.inf),
                                 rust.Binarizer(threshold=10**400), rust.Binarizer(copy=1),
                                 rust.Normalizer(copy="no")])
def test_invalid_options_fail_before_storing_width_or_mutating_input(bad):
    x = sparse.csr_matrix([[-3., 4.]])
    with pytest.raises(ValueError):
        bad.fit(x)
    assert not hasattr(bad, "n_features_in_")
    with pytest.raises(ValueError):
        bad.transform(x)
    assert_array_equal(x.data, [-3., 4.])
