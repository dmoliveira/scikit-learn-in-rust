"""Weighted single-label scores and undefined classes on either side."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import metrics
from sklearn.exceptions import UndefinedMetricWarning

from sklearn_rust import metrics as rust


@pytest.mark.parametrize("beta", [.125, .5, .9, 1., 1.5, 2., 8.])
def test_tiny_positive_support_keeps_fbeta_in_range(beta):
    for units in [1, 2, 3, 7, 31]:
        w = float(np.nextafter(0., 1.)) * units
        perfect = rust.fbeta_score([0, 1], [0, 1], beta=beta, sample_weight=[1., w])
        assert 0 <= perfect <= 1
        assert_allclose(perfect, 1., rtol=0, atol=2e-15)
        missed = rust.fbeta_score([0, 1, 1], [0, 1, 0], beta=beta, sample_weight=[1., w, w])
        assert_allclose(missed, (1 + beta**2) / (1 + 2 * beta**2), rtol=0, atol=2e-15)


@pytest.mark.parametrize("average", [None, "micro", "macro", "weighted"])
@pytest.mark.parametrize("zero_division", [0, 1, np.nan])
@pytest.mark.parametrize("beta", [0., .5, 1., 2., np.inf])
def test_selected_labels_include_absent_unsupported_and_omitted_classes(average, zero_division, beta):
    y = np.array(["low", "high", "mid", "low", "high", "mid", "other"])
    pred = ["mid", "high", "low", "other", "low", "new", "high"]
    w = np.array([1., 0., .25, 1., 2.5, .5, 1.])[::-1]
    opts = dict(average=average, beta=beta, labels=["new", "mid", "absent", "low", "high"],
                zero_division=zero_division, sample_weight=w)
    expected = metrics.precision_recall_fscore_support(y, pred, **opts)
    actual = rust.precision_recall_fscore_support(y[:, None], pred, **opts)
    assert_allclose(actual[:3], expected[:3], atol=1e-15)
    if average is None:
        assert_array_equal(actual[3], expected[3])
    else:
        assert actual[3] is None


def test_binary_label_identity_before_encoding_and_unweighted_support():
    a, b = 2**63, 2**63 + 1
    y = np.array([a, a, b, b, b], dtype=np.uint64)
    pred = [a, b, b, b, b]
    assert rust.precision_score(y, pred, pos_label=a) == 1.
    assert rust.recall_score(y, pred, pos_label=a) == .5
    assert rust.fbeta_score(y, pred, pos_label=a, beta=2.) == pytest.approx(5 / 9)
    with pytest.warns(FutureWarning, match="average"):
        p, r, f, support = rust.precision_recall_fscore_support(y, pred, labels=[b, a])
    assert_allclose([p, r, f], [[.75, 1.], [1., .5], [6 / 7, 2 / 3]])
    assert_array_equal(support, [3, 2])
    assert support.dtype.kind in "iu"
    with pytest.raises(ValueError, match="pos_label"):
        rust.f1_score(y, pred)


def test_matthews_handles_predicted_only_classes_and_strided_weights():
    y = np.array(["rare", "rare", "normal", "normal", "normal", "other"])
    pred = ["rare", "new", "normal", "rare", "normal", "normal"]
    w = np.array([0., .25, .5, 1., 2., 3.])[::-1]
    expected = metrics.matthews_corrcoef(y, pred, sample_weight=w)
    assert rust.matthews_corrcoef(y[:, None], pred, sample_weight=w) == pytest.approx(expected)
    assert rust.matthews_corrcoef(y, ["normal"] * len(y)) == 0.
    with pytest.warns(UserWarning, match="single label"):
        assert rust.matthews_corrcoef(["a"], ["a"]) == 0.


def test_matthews_preserves_wide_labels_and_rare_classes():
    y = np.array([2**63, 2**63 + 1], dtype=np.uint64)
    w = [np.finfo(float).max, np.nextafter(0., 1.)]
    assert rust.matthews_corrcoef(y, y[::-1], sample_weight=w) == -1.
    assert rust.matthews_corrcoef(y, y, sample_weight=w) == 1.
    for bad in ([1.], [-1., 2.], [0., 0.], [1., np.inf], [np.nan, 0.]):
        with pytest.raises(ValueError):
            rust.matthews_corrcoef(y, y, sample_weight=bad)


@pytest.mark.parametrize("mode", [None, "linear", "quadratic"])
@pytest.mark.parametrize("labels", [None, ["high", "spare", "low", "mid"], ["mid", "low"]])
def test_kappa_uses_label_positions_after_restricting_both_ratings(mode, labels):
    y = np.array(["low", "mid", "mid", "low", "high", "mid"])
    pred = np.array(["mid", "high", "low", "low", "high", "unknown"])
    w = np.array([2., 4., 1., .25, 0., 3.])[::-1]
    options = dict(labels=labels, weights=mode, sample_weight=w)
    expected = metrics.cohen_kappa_score(y, pred, **options)
    assert rust.cohen_kappa_score(y[:, None], pred, **options) == pytest.approx(expected)
    assert rust.cohen_kappa_score(pred, y, **options) == pytest.approx(expected)


def test_kappa_preserves_wide_labels_and_does_not_require_a_square_table():
    values = np.arange(100_003, dtype=np.uint64) + np.uint64(2**63)
    assert rust.cohen_kappa_score(values, values) == 1.
    assert rust.cohen_kappa_score(values, values[::-1], weights="quadratic") == pytest.approx(-1.)
    a, b, c = values[:3].tolist()
    w = [np.finfo(float).max, np.nextafter(0., 1.), np.nextafter(0., 1.)]
    assert rust.cohen_kappa_score([a, b, c], [a, c, b], sample_weight=w) == .5


def test_kappa_warns_for_undefined_agreement_and_rejects_invalid_options():
    kappa = rust.cohen_kappa_score
    with pytest.warns(UndefinedMetricWarning, match="undefined"):
        assert np.isnan(kappa([1, 2], [3, 3], labels=[1, 2]))
    with pytest.warns(UndefinedMetricWarning):
        assert kappa([0, 1], [0, 1], sample_weight=[0, 0], replace_undefined_by=-1) == -1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert kappa(["a"], ["a"], replace_undefined_by=.25) == .25
    assert [w.category for w in caught] == [UserWarning, UndefinedMetricWarning]
    for opts in (dict(labels=[]), dict(labels=[2]), dict(weights="square"),
                 dict(replace_undefined_by=1.1), dict(sample_weight=[-1, 2])):
        with pytest.raises(ValueError):
            kappa([0, 1], [2, 1], **opts)


def test_undefined_metrics_warn_only_for_the_requested_component():
    with pytest.warns(UndefinedMetricWarning, match="Precision") as caught:
        assert rust.precision_score([1, 0], [0, 0]) == 0.
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rust.f1_score([1, 0], [0, 0]) == 0.
        assert rust.recall_score([1, 0], [0, 0]) == 0.
        assert np.isnan(rust.f1_score([0], [0], zero_division=np.nan))
        assert rust.f1_score([0], [0], zero_division=1) == 1.
        assert rust.f1_score([1, 0], [1, 0], average="weighted", sample_weight=[0, 0],
                             zero_division=1) == 1.


@pytest.mark.parametrize("adjusted", [False, True])
def test_balanced_accuracy_adjusts_only_for_true_classes_with_mass(adjusted):
    opts = dict(sample_weight=[2., .5, 0., 3., 4.], adjusted=adjusted)
    y = [9, 9, 3, 7, 7]
    pred = [9, 3, 3, 7, 2]
    with pytest.warns(UserWarning, match="y_pred"):
        expected = metrics.balanced_accuracy_score(y, pred, **opts)
    with pytest.warns(UserWarning, match="y_pred"):
        assert rust.balanced_accuracy_score(y, pred, **opts) == pytest.approx(expected)


def test_invalid_labels_weights_and_options_are_rejected():
    for bad in ([], [0., .1], [1., np.inf], [0, 1j], [[1, 0], [0, 1]]):
        with pytest.raises(ValueError):
            rust.f1_score(bad, bad)
    for bad in ([1.], [1., -1.], [0., np.inf], [1j, 1], [[1., 1.]]):
        with pytest.raises(ValueError):
            rust.precision_score([1, 0], [1, 0], sample_weight=bad)
    for opts in (dict(average="samples"), dict(zero_division=.5), dict(beta=-1.),
                 dict(beta=np.nan), dict(labels=[[1]])):
        with pytest.raises(ValueError):
            rust.precision_recall_fscore_support([1, 0], [1, 0], **{"average": None, **opts})
    with pytest.raises(ValueError, match="multiclass"):
        rust.f1_score([1, 0, 2], [1, 1, 2])
