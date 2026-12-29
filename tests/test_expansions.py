"""Check fitted edges and knot vectors as well as out-of-sample designs."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import preprocessing as sk
from sklearn.base import clone

from sklearn_rust import KBinsDiscretizer, QuantileTransformer, SplineTransformer


def dense(x):
    return x.toarray() if sparse.issparse(x) else x


@pytest.mark.parametrize("method,n,bins", [("weibull", 5, 3), ("hazen", 9, 6)])
@pytest.mark.parametrize("encode", ["ordinal", "onehot", "onehot-dense"])
def test_bin_codes_at_and_immediately_beside_percentile_edges(method, n, bins, encode):
    x = np.arange(n, dtype=float)[:, None]
    opts = dict(quantile_method=method, n_bins=bins, encode=encode)
    model = KBinsDiscretizer(**opts).fit(x)
    ref = sk.KBinsDiscretizer(**opts).fit(x)
    edges = ref.bin_edges_[0][1:-1]
    assert_array_equal(model.bin_edges_[0], ref.bin_edges_[0])
    q = np.r_[x[:, 0], np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf)][:, None]
    assert_array_equal(dense(model.transform(q)), dense(ref.transform(q)))


@pytest.mark.parametrize("scale", [1., 1/12, 1/16, 2.**-52, np.nextafter(0., 1.)])
def test_weighted_landmarks_use_exact_jump_boundaries(scale):
    x = np.r_[0:6, 100:106].astype(float)[:, None]
    w = np.full(len(x), scale)
    model = QuantileTransformer(n_quantiles=3, subsample=None).fit(x, sample_weight=w)
    assert_array_equal(model.quantiles_[:, 0], [0., 52.5, 105.])
    bins = KBinsDiscretizer(n_bins=2, encode="ordinal", subsample=None).fit(x, sample_weight=w)
    assert_array_equal(bins.bin_edges_[0], [0., 52.5, 105.])
    assert bins.transform([[60.]]).item() == 1.
    spline = SplineTransformer(n_knots=3, knots="quantile", degree=1).fit(x, sample_weight=w)
    assert_array_equal(spline.knots_[0][1:-1], [0., 5., 105.])


@pytest.mark.parametrize("strategy", ["uniform", "quantile", "kmeans"])
@pytest.mark.parametrize("encode", ["onehot", "ordinal", "onehot-dense"])
@pytest.mark.parametrize("subsample", [None, 103])
def test_weighted_bins(strategy, encode, subsample):
    rng = np.random.default_rng(606)
    x = rng.normal(size=(217, 3))
    x[:, 2] = 4.
    w = rng.integers(0, 7, len(x))
    cfg = dict(n_bins=[4, 6, 5], strategy=strategy, encode=encode,
               subsample=subsample, random_state=19)
    model, ref = clone(KBinsDiscretizer(**cfg)), sk.KBinsDiscretizer(**cfg)
    z = model.fit_transform(x, sample_weight=w)
    expected = ref.fit(x, sample_weight=w).transform(x)
    assert_array_equal(model.n_bins_, ref.n_bins_)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    for a, b in zip(model.bin_edges_, ref.bin_edges_):
        assert_allclose(a, b, atol=1e-12)
    assert sparse.issparse(z) == (encode == "onehot")
    assert_array_equal(dense(z), dense(expected))
    assert_allclose(model.inverse_transform(z), ref.inverse_transform(expected), atol=1e-12)
    test = x[::5] * 12
    assert_array_equal(dense(model.transform(test)), dense(ref.transform(test)))


@pytest.mark.parametrize("method", [
    "inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf",
    "hazen", "weibull", "linear", "median_unbiased", "normal_unbiased",
])
def test_bin_quantile_methods_and_repeated_maximum(method):
    x = np.column_stack((np.arange(27.) ** 2, [0.] * 8 + [1.] * 4 + [3.] * 15))
    cfg = dict(n_bins=6, quantile_method=method, encode="ordinal")
    model, ref = KBinsDiscretizer(**cfg), sk.KBinsDiscretizer(**cfg)
    assert_array_equal(model.fit_transform(x), ref.fit_transform(x))
    for a, b in zip(model.bin_edges_, ref.bin_edges_):
        assert_allclose(a, b, atol=1e-12)
    assert_array_equal(model.bin_edges_[1][-2:], [3., 3.])


@pytest.mark.parametrize("extrapolation", ["constant", "linear", "continue", "periodic", "error"])
@pytest.mark.parametrize("degree", [1, 2, 3, 5])
@pytest.mark.parametrize("mode", ["uniform", "quantile", "explicit"])
def test_splines_extrapolation_knots_and_sparse_design(extrapolation, degree, mode):
    rng = np.random.default_rng(916)
    x = rng.normal(size=(145, 2))
    x[::13, 0] = np.nan
    w = rng.integers(0, 7, len(x))
    knots = np.sort(rng.normal(size=(7, 2)), axis=0) if mode == "explicit" else mode
    cfg = dict(n_knots=7, degree=degree, knots=knots, extrapolation=extrapolation,
               handle_missing="zeros", include_bias=degree % 2 == 1, sparse_output=degree > 1)
    model, ref = clone(SplineTransformer(**cfg)), sk.SplineTransformer(**cfg)
    model.fit(x, sample_weight=w)
    ref.fit(x, sample_weight=w)
    assert model.n_features_out_ == ref.n_features_out_
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    for t, bspline in zip(model.knots_, ref.bsplines_):
        assert_allclose(t, bspline.t, atol=1e-12)
    test = rng.normal(size=(59, 2)) * 3
    if extrapolation == "error":
        with pytest.raises(ValueError):
            model.transform(test)
        for j, spline in enumerate(ref.bsplines_):
            test[:, j] = rng.uniform(spline.t[degree], spline.t[-degree-1], len(test))
    test[::4, 0] = np.nan
    z = model.transform(test)
    assert sparse.issparse(z) == (degree > 1)
    if extrapolation == "linear" and degree == 1:
        # In sklearn 1.10 the linear extrapolator increments its local degree
        # inside the column loop. Compare with independent one-column fits.
        columns = []
        for j in range(x.shape[1]):
            opts = dict(cfg)
            if mode == "explicit":
                opts["knots"] = knots[:, j:j+1]
            single = sk.SplineTransformer(**opts).fit(x[:, j:j+1], sample_weight=w)
            columns.append(single.transform(test[:, j:j+1]))
        expected = np.hstack(columns)
    else:
        expected = dense(ref.transform(test))
    assert_allclose(dense(z), expected, atol=1e-10, rtol=1e-10)


def test_spline_zero_degree_constants_and_precision():
    x = np.array([[1., 7.], [2., 7.], [3., 7.], [4., 7.]], dtype=np.float32)
    cfg = dict(degree=0, n_knots=4, order="F")
    z = SplineTransformer(**cfg).fit_transform(x)
    assert z.flags.f_contiguous and z.dtype == x.dtype
    assert_array_equal(z, sk.SplineTransformer(**cfg).fit_transform(x))
    assert KBinsDiscretizer(dtype=np.float32).fit_transform(x).dtype == np.float32
