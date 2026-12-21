"""Exact shortlist membership, including the last spot on a tied boundary."""
import numpy as np
import pytest
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import top_k_accuracy_score as reference

from sklearn_rust.metrics import top_k_accuracy_score as score


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
def test_ordered_labels_with_a_missing_class_and_many_ties(normalize, weighted):
    labels = np.array(["elm", "fir", "oak", "pine", "yew"])
    rng = np.random.default_rng(17)
    scores = rng.integers(-2, 3, (103, 5)).astype(float)[::-1, ::-1]
    y = labels[rng.integers(1, 5, len(scores))]
    w = rng.uniform(size=len(y)) if weighted else None
    for k in (1, 2, 4):
        options = dict(k=k, normalize=normalize, sample_weight=w, labels=labels)
        expected = reference(y, scores, **options)
        assert score(y[:, None], scores, **options) == pytest.approx(expected)


def test_binary_threshold_depends_on_the_entire_batch():
    y = ["a", "b", "a", "b"]
    weights = [1, 1, 2, 0]
    for last, correct in [(.9, 3), (1.01, 4), (-.1, 4)]:
        values = np.array([0., .5, -0., last])
        options = dict(k=1, normalize=False, sample_weight=weights)
        assert score(y, values[:, None], **options) == reference(y, values, **options) == correct
    assert score(["b"], [.7], labels=["a", "b"], k=1) == 1


def test_wide_ids_and_scores_do_not_round_into_ties():
    n = 2**63
    values = [[n + 1, n, -1], [0, n, n + 1], [n, n, n]]
    assert score([-1, n, n + 1], values, k=1, normalize=False) == 2
    labels = np.arange(n, n + 3, dtype=np.uint64)
    scores = np.array([[n + 1, n, 0], [0, n + 1, n], [n, n, n]], dtype=np.uint64)
    assert score(labels, scores, k=1) == 1
    with pytest.raises(ValueError):
        score([n + 3], scores[:1], labels=labels, k=1)


def test_large_block_uses_global_weights_and_validates_the_last_row():
    rng = np.random.default_rng(18)
    values = rng.integers(-5, 6, (2053, 257))
    y = rng.integers(0, 257, len(values))
    weights = np.zeros(len(y))
    weights[-13:] = np.arange(1, 14)
    options = dict(labels=np.arange(257), k=50, sample_weight=weights)
    for normalize in (True, False):
        assert score(y, values, normalize=normalize, **options) == pytest.approx(
            reference(y, values, normalize=normalize, **options))
    values = values.astype(float)
    values[-1, -1] = np.nan
    weights[-1] = 0
    with pytest.raises(ValueError):
        score(y, values, **options)


def test_perfect_list_warns_and_returns_the_evaluation_mass():
    with pytest.warns(UndefinedMetricWarning, match="perfect score"):
        assert score([1, 0], [.1, .9], sample_weight=[2, 3], normalize=False) == 5
    with pytest.warns(UndefinedMetricWarning):
        assert score([0, 1, 2], np.eye(3), k=2**70) == 1
    assert score([1, 0], [.1, .9], sample_weight=[0, 0], normalize=False, k=1) == 0


@pytest.mark.parametrize("options", [
    dict(k=0), dict(k=1.5), dict(normalize=1), dict(labels=[0, 0, 2]),
    dict(labels=[2, 1, 0]), dict(labels=[0, 1, 3]), dict(labels=[0, 1]),
    dict(sample_weight=[1, 2]), dict(sample_weight=[-1, 1, 1]),
    dict(sample_weight=[0, 0, 0]), dict(sample_weight=[0, np.inf, 0]),
])
def test_rejects_invalid_options(options):
    with pytest.raises(ValueError):
        score([0, 1, 2], np.eye(3), **options)


@pytest.mark.parametrize("y,values", [
    ([0, 1], np.eye(2)), ([0, 1], np.ones((2, 3))), ([0, 1, 2], [1, 2, 3]),
    ([0, 1], [1]), ([0, 1], [1, np.nan]), ([0, 1], [1, 1j]),
    ([], []), ([1], [1]), ([.1, 1], [1, 2]), ([[1, 0], [0, 1]], [1, 2]),
])
def test_rejects_malformed_inputs(y, values):
    with pytest.raises(ValueError):
        score(y, values, k=1)
