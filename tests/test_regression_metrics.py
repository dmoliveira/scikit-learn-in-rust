"""Independent checks for weighted target aggregation and bias handling."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn import metrics

from sklearn_rust import metrics as rust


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
