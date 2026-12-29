"""Log and Brier loss do not require a one-hot copy of the observations."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn import metrics as ref

from sklearn_rust import metrics


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("width", [1, 2])
def test_binary_log_loss_clips_in_the_probability_dtype(dtype, width):
    y = ["a", "b", "b", "a"]
    p = np.array([1., 0., 1., .125], dtype=dtype)
    if width == 2:
        p = np.column_stack((1 - p, p))
    for normalize in (True, False):
        opts = dict(normalize=normalize, sample_weight=[3, 2, 1, .5])
        expected = ref.log_loss(y, p, **opts)
        assert_allclose(metrics.log_loss(y, p, **opts), expected, rtol=np.finfo(dtype).eps * 2)
    with pytest.warns(FutureWarning, match="y_pred"):
        assert metrics.log_loss(y, y_pred=p) == metrics.log_loss(y, p)


@pytest.mark.parametrize("precision", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("width", [1, 2])
def test_log_loss_clipping_depends_on_precision_in_either_byte_order(precision, width):
    eps = float(np.finfo(precision).eps)
    expected = -np.log([eps, eps, .25, .75]).sum()
    for order in ["=", "S"]:
        dtype = np.dtype(precision).newbyteorder(order)
        values = np.array([1., 0., .75, .75])
        if width == 2:
            values = np.column_stack([1 - values, values])
        p = np.repeat(values.astype(dtype), 2, axis=0)[::2]
        assert not p.flags.c_contiguous and p.dtype == dtype
        for normalize in [False, True]:
            actual = metrics.log_loss([0, 1, 0, 1], p, normalize=normalize)
            assert_allclose(actual, expected / (4 if normalize else 1), atol=1e-12, rtol=0.)
        for bad in [np.nan, np.inf, -1., 2.]:
            p[0] = bad
            with pytest.raises(ValueError):
                metrics.log_loss([0, 1, 0, 1], p)


@pytest.mark.parametrize("name", ["log_loss", "brier_score_loss"])
def test_explicit_class_vocabulary_keeps_unobserved_columns_and_wide_keys(name):
    loss = getattr(metrics, name)
    p = np.array([[.125, .375, .5], [.25, .25, .5], [0., .5, .5]])[::-1]
    opts = dict(labels=["a", "b", "c"], sample_weight=np.array([3., 1., 2.])[::-1])
    expected = getattr(ref, name)(["b", "b", "c"], p, **opts)
    assert loss(["b", "b", "c"], p, **opts) == pytest.approx(expected)
    b, c = 2**63, 2**63 + 1
    opts["labels"] = [-1, b, c]
    assert loss([b, b, c], p, **opts) == pytest.approx(expected)
    with pytest.warns(UserWarning, match="lexicographically"):
        assert loss([b, b, c], p, labels=[b, c, -1], sample_weight=opts["sample_weight"]) == pytest.approx(expected)
    with pytest.raises(ValueError):
        loss(["b", "b", "c"], p)
    with pytest.raises(ValueError):
        loss(["a", "b", "c"], p, labels=["a", "b", "d"])


@pytest.mark.parametrize("p", [.125, .875])
def test_brier_vector_pins_the_fitted_positive_label_on_one_class_folds(p):
    loss = metrics.brier_score_loss
    for negative, positive in [(2, 3), (0, 1), ("a", "b")]:
        labels = [negative, positive]
        assert loss([negative], [p], pos_label=positive) == p**2
        assert loss([negative], [[1 - p, p]], labels=labels) == p**2
    assert loss([2], [p], labels=[2, 3]) == (1 - p)**2
    assert loss([0], [p], labels=[0, 1]) == p**2
    with pytest.raises(ValueError, match="pos_label"):
        loss(["a"], [p], labels=["a", "b"])


@pytest.mark.parametrize("scale", ["auto", True, False])
def test_brier_binary_positive_label_and_multiclass_scaling(scale):
    p = np.array([.1, .6, .25, 1.])
    for y, pos in [([1, 2, 2, 1], 1), (["a", "z", "z", "a"], "a"), ([0] * 4, None),
                   ([-4, 9, 9, -4], None)]:
        opts = dict(pos_label=pos, sample_weight=[2., 4., 0., 1.], scale_by_half=scale)
        expected = ref.brier_score_loss(y, p, **opts)
        assert metrics.brier_score_loss(y, p[:, None], **opts) == pytest.approx(expected)
    y = [0, 2, 1, 2]
    matrix = np.column_stack([p, .25 * (1 - p), .75 * (1 - p)])
    assert metrics.brier_score_loss(y, matrix, scale_by_half=scale) == pytest.approx(
        ref.brier_score_loss(y, matrix, scale_by_half=scale))


@pytest.mark.parametrize("loss", [metrics.log_loss, metrics.brier_score_loss])
def test_off_simplex_warns_without_rescaling_and_invalid_rows_raise(loss):
    with pytest.warns(UserWarning, match="sum to one"):
        value = loss([0, 1], [[.5, .375], [.25, .25]])
    expected = -np.log([.5, .25]).mean() if loss is metrics.log_loss else (.25 + .375**2 + .25**2 + .75**2) / 4
    assert value == pytest.approx(expected)
    for p in ([.5], [1., np.inf], [.2, -.1], [.5, 1.01], [1j, .1], [[.1, .9], [np.nan, .2]]):
        with pytest.raises(ValueError):
            loss([0, 1], p, sample_weight=[1., 0.])
    for w in ([1.], [1., -1.], [1., np.nan], [0., 0.], [1j, 1.]):
        with pytest.raises(ValueError):
            loss([0, 1], [.1, .8], sample_weight=w)


def test_single_class_and_zero_mass_policies():
    assert metrics.log_loss([1], [.8], labels=[0, 1]) == pytest.approx(-np.log(.8))
    assert metrics.log_loss([0, 1], [.1, .8], normalize=False, sample_weight=[0., 0.]) == 0.
    with pytest.raises(ValueError):
        metrics.log_loss([1], [.8])
    with pytest.raises(ValueError, match="pos_label"):
        metrics.brier_score_loss(["a", "b"], [.5, .8])
    with pytest.raises(ValueError):
        metrics.brier_score_loss([0, 1], [.1, .9], scale_by_half="binary")
