"""Independent checks for weighted target aggregation and bias handling."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn import metrics

from sklearn_rust import metrics as rust


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128, object])
def test_regression_and_tweedie_reject_complex_inputs_before_casting(dtype):
    y = np.array([1., 2.])
    bad = np.array([1., 2. + 3j], dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for score in [rust.mean_squared_error, rust.r2_score,
                      rust.mean_tweedie_deviance, rust.d2_tweedie_score]:
            for a, b, w in [(bad, y, None), (y, bad, None), (y, y, bad)]:
                with pytest.raises(ValueError, match="Complex"):
                    score(a, b, sample_weight=w)
        for score in [rust.mean_squared_error, rust.r2_score]:
            with pytest.raises(ValueError, match="Complex"):
                score([y, y], [y, y], multioutput=bad)
    assert rust.mean_squared_error(y[:, None], y) == 0.
    assert rust.r2_score(y, y[:, None], force_finite=False) == 1.
    assert rust.mean_tweedie_deviance(y, y) == 0.


def test_low_weight_outlier_preserves_the_heavier_pair():
    big, w = 2.**56, 2.**-120
    y, p = np.array([big, 1., 2.]), np.array([big, 1., 1.])
    weights = np.array([w, 1., 1.])
    scatter = .5 + 2 * w / (2 + w) * (big - 1.5)**2
    for order in [[0, 1, 2], [2, 1, 0]]:
        for metric, loss in [(rust.r2_score, 1.), (rust.explained_variance_score, .5)]:
            value = metric(y[order], p[order], sample_weight=weights[order])
            assert_allclose(value, 1 - loss / scatter, rtol=0, atol=2e-13)


@pytest.mark.parametrize("bias", [2.**56, -2.**56])
def test_constant_prediction_has_zero_explained_variance(bias):
    assert rust.explained_variance_score([1., 2.], [bias, bias]) == 0.
    assert rust.explained_variance_score([1., 2.], [4., 5.]) == 1.


@pytest.mark.parametrize("w", [np.finfo(float).tiny, float(np.nextafter(0., 1.))])
def test_light_positive_weight_cancels_before_absolute_loss_normalization(w):
    y = np.finfo(float).eps
    for p, loss in [(y / 2, y / 8), (y * 1.5, 3 * y / 8)]:
        kw = dict(sample_weight=[w])
        assert rust.mean_absolute_error([y], [p], **kw) == y / 2
        assert rust.mean_pinball_loss([y], [p], alpha=.25, **kw) == loss
        assert rust.mean_absolute_percentage_error([y], [p], **kw) == .5


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("d", [1.5 * 2.**511, 2.**-537])
def test_uniform_output_mean_keeps_large_and_tiny_equal_scores(width, d):
    y, pred = np.zeros((1, width)), np.full((1, width), d)
    for mode in ["uniform_average", np.ones(width)]:
        assert rust.mean_squared_error(y, pred, multioutput=mode) == d * d


def test_reversed_tiny_targets_do_not_score_as_perfect():
    s = 2.**-600
    y = np.array([-s, s, -s, s])
    assert rust.root_mean_squared_error(y, -y) == 2 * s
    for score in (rust.r2_score, rust.explained_variance_score):
        assert_allclose(score(y, -y, force_finite=False), -3., rtol=2e-14)


@pytest.mark.parametrize("name", [
    "mean_absolute_error", "mean_squared_error", "root_mean_squared_error",
    "mean_absolute_percentage_error", "mean_pinball_loss", "r2_score", "explained_variance_score",
])
def test_weighted_output_aggregation(name):
    rng = np.random.default_rng(81)
    y = rng.normal(size=(105, 6))[:, ::2] * [1., 12., 60.]
    y[50, 0] = 0.
    y[:, 1] = 5.
    pred = y + rng.normal(size=y.shape) * [.7, 4., 1.]
    w = rng.integers(0, 6, size=len(y))
    modes = ["raw_values", "uniform_average", [1., 0., 3.]]
    if name.endswith("_score"):
        modes.append("variance_weighted")
    for mode in modes:
        kw = dict(multioutput=mode, sample_weight=w)
        if name == "mean_pinball_loss":
            kw["alpha"] = .89
        assert_allclose(getattr(rust, name)(y, pred, **kw),
                        getattr(metrics, name)(y, pred, **kw), atol=1e-13)


@pytest.mark.parametrize("name", ["r2_score", "explained_variance_score"])
def test_constant_outputs_and_nonfinite_option(name):
    y = np.ones((4, 2))
    pred = y.copy()
    pred[0, 1] = 3.
    with np.errstate(divide="ignore", invalid="ignore"):
        for mode in ["raw_values", "variance_weighted"]:
            for force in [False, True]:
                kw = dict(multioutput=mode, force_finite=force)
                assert_allclose(getattr(rust, name)(y, pred, **kw),
                                getattr(metrics, name)(y, pred, **kw))


def test_vector_column_and_invalid_shapes():
    assert rust.r2_score([0., 1.], [[0.], [1.]]) == 1.
    for kw in [dict(sample_weight=[0., 0.]), dict(sample_weight=[1.]),
               dict(multioutput=[.5]), dict(multioutput="variance_weighted")]:
        with pytest.raises(ValueError):
            rust.mean_squared_error([1., 2.], [1., 2.], **kw)


@pytest.mark.parametrize("rows", [8, 100_000])
def test_r2_float16_predictions_do_not_overflow(rows):
    # Mean zero: scatter = rows and squared error = rows / 4. At 100,000
    # rows only the scatter exceeds float16's 65,504 limit. Dividing by
    # infinite scatter gives a false perfect score (scikit-learn #35742).
    y = np.tile(np.array([-1., 1.]), rows // 2)
    pred16 = (y / 2).astype(np.float16)
    for metric, expected in [(rust.r2_score, .75), (rust.mean_squared_error, .25)]:
        with np.errstate(over="raise", invalid="raise"):
            mixed = metric(y, pred16)
        assert_allclose(mixed, expected, rtol=0, atol=1e-14)
        assert mixed == metric(y, pred16.astype(np.float64))
        with pytest.raises(ValueError):
            metric(y, pred16[:-1])
