"""Weighted radial density, automatic bandwidths and fitted state."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.neighbors import KernelDensity as Reference

from sklearn_rust import KernelDensity


@pytest.mark.parametrize("kernel", ["gaussian", "exponential", "tophat", "epanechnikov",
                                    "linear", "cosine"])
@pytest.mark.parametrize("bandwidth", [0.5, "scott", "silverman"])
def test_weighted_shapes_with_named_bandwidths_match_reference(kernel, bandwidth, restore):
    x = np.array([[0., 7.], [0., 6.], [1., 5.], [1.25, 4.], [2., 3.]])[:, :1]
    q = np.array([[0.], [.1], [.9], [1.3], [1.95]])
    w = np.array([3., 1., 2., 4., .5])[::-1]
    expected = Reference(kernel=kernel, bandwidth=bandwidth).fit(x.copy(), sample_weight=w.copy())
    model = KernelDensity(bandwidth, kernel=kernel).fit(x, sample_weight=w)
    assert clone(model).get_params() == {"bandwidth": bandwidth, "kernel": kernel}
    model.set_params(bandwidth=3., kernel="linear")
    w.fill(0.)
    x.fill(10.)
    for fit in (model, restore(model)):
        assert_allclose(fit.bandwidth_, expected.bandwidth_, atol=1e-14)
        assert_allclose(fit.score_samples(q), expected.score_samples(q), atol=1e-12)
        assert_allclose(fit.score(q), expected.score(q), atol=1e-12)


def test_a_zero_weight_cannot_extend_the_support_or_remove_a_tiny_kernel(restore):
    tiny = np.nextafter(0., 1.)
    high = np.finfo(float).max
    x = [[0.], [1.], [2.]]
    fit = KernelDensity(kernel="tophat").fit(x, sample_weight=[tiny, 0., high])
    assert_allclose(restore(fit).score_samples(x),
                    [np.log(tiny) - np.log(high) - np.log(2.), -np.inf, -np.log(2.)])
    assert fit.score(x) == -np.inf


def test_cosine_integrates_over_the_disk():
    # Integral over radius and angle: 2π ∫₀¹ r cos(πr/2) dr.
    model = KernelDensity(kernel="cosine").fit([[0., 0.]])
    assert_allclose(model.score_samples([[0., 0.], [1., 0.]]),
                    [-np.log(4 - 8 / np.pi), -np.inf], atol=1e-14)


def test_bad_density_refits_do_not_replace_bandwidth_or_training_rows(restore):
    x = [[0.], [1.]]
    model = KernelDensity("scott").fit(x, sample_weight=2.)
    before = model.score_samples(x)
    h = model.bandwidth_
    assert_allclose(before, KernelDensity("scott").fit(x).score_samples(x))
    for value in (True, "unknown", 0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match="bandwidth"):
            model.set_params(bandwidth=value).fit(x)
    model.set_params(bandwidth=10.)
    for kernel in [None, "triangular"]:
        with pytest.raises(ValueError, match="kernel"):
            model.set_params(kernel=kernel).fit(x)
    model.set_params(kernel="exponential")
    for w in ([1.], [0., 0.], [1., -1.], [np.nan, 1.], [1j, 1.], [[1.], [1.]]):
        with pytest.raises(ValueError):
            model.fit(x, sample_weight=w)
    for bad in ([[1j]], sparse.csr_matrix(x), [[np.inf]], [0., 1.]):
        with pytest.raises(ValueError):
            model.fit(bad)
        with pytest.raises(ValueError):
            model.score_samples(bad)
    assert model.bandwidth_ == h
    assert_array_equal(restore(model).score_samples(x), before)
