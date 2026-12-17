"""Thresholds are in one positive class's units, including when fits swap columns."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust


class _Response:
    def __init__(self, reverse_fold=False, reverse_refit=False):
        self.reverse_fold = reverse_fold
        self.reverse_refit = reverse_refit

    def fit(self, x, y):
        self.reverse = self.reverse_fold if len(x) == 4 else self.reverse_refit
        self.classes_ = np.unique(y).astype(np.int64)
        if self.reverse:
            self.classes_ = self.classes_[::-1]
        return self

    def predict_proba(self, x):
        p = np.column_stack([1 - x[:, 0], x[:, 0]])
        return p[:, ::-1] if self.reverse else p

    def decision_function(self, x):
        return .5 - x[:, 0] if self.reverse else x[:, 0] - .5


X = np.tile([.125, .25, .5625, .875], 2)[:, None]
KEYS = np.array([2**53, 2**53 + 1], dtype=np.uint64)
Y = KEYS[[0, 0, 1, 1] * 2]
FOLDS = [(np.arange(4), np.arange(4, 8)), (np.arange(4, 8), np.arange(4))]


@pytest.mark.parametrize("method", ["predict_proba", "decision_function"])
@pytest.mark.parametrize("fold,refit", [(True, False), (False, True), (True, True), (True, None)])
@pytest.mark.parametrize("automatic", [False, True])
def test_threshold_uses_one_label_for_folds_and_prediction(method, fold, refit, automatic):
    offset = .5 if method == "decision_function" else 0.
    grid = np.linspace(.125, .875, 7) if automatic else np.array([.75, .3125, .5, .25, .5])
    scores = [np.mean((X[:, 0] >= t) == (Y == KEYS[1])) for t in grid]
    model = rust.TunedThresholdClassifierCV(
        _Response(fold, refit), scoring="accuracy", response_method=method,
        thresholds=7 if automatic else grid - offset, store_cv_results=True,
        cv=FOLDS[:1] if refit is None else FOLDS, refit=refit is not None,
    ).fit(X, Y)
    assert_array_equal(model.cv_results_["thresholds"], grid - offset)
    assert_array_equal(model.cv_results_["scores"], scores)
    cut = grid[np.argmax(scores)]
    assert model.best_threshold_ == cut - offset
    # The tied cutoffs agree on held-out rows but disagree on new ones.
    query = np.array([.25, .3125, .375, .5, .5625])[:, None]
    assert model.predict(query).tolist() == KEYS[(query[:, 0] >= cut).astype(int)].tolist()
    assert_array_equal(getattr(model, method)(query), getattr(model.estimator_, method)(query))


@pytest.mark.parametrize("method", ["predict_proba", "decision_function"])
def test_float32_response_uses_the_same_cutoff_at_validation_and_prediction(method):
    x = np.array([.5, .75], dtype=np.float32)[:, None]
    y = np.array([3, 7])
    base = _Response().fit(x, y)
    edge = .5 if method == "predict_proba" else 0.
    cutoff = float(np.nextafter(edge, 1.))
    tuned = rust.TunedThresholdClassifierCV(
        base, cv="prefit", refit=False, response_method=method, scoring="accuracy",
        thresholds=[cutoff, edge],
    ).fit(x, y)
    assert tuned.best_score_ == 1.
    assert tuned.best_threshold_ == cutoff
    assert_array_equal(tuned.predict(x), y)
    assert_array_equal(rust.FixedThresholdClassifier(base, threshold=cutoff, response_method=method).predict(x), y)


@pytest.mark.parametrize("when", ["fold", "refit"])
@pytest.mark.parametrize("invalid", [[2**53, 2**53], [2**53, 2**53 + 2]])
def test_threshold_rejects_changed_class_identity_before_publishing(when, invalid):
    class Wrong(_Response):
        def fit(self, x, y):
            super().fit(x, y)
            if (len(x) == 4) == (when == "fold"):
                self.classes_ = np.array(invalid)
            return self

    model = rust.TunedThresholdClassifierCV(_Response(), cv=FOLDS, thresholds=[.5, .875]).fit(X, Y)
    before = model.estimator_
    with pytest.raises(ValueError, match="classes"):
        model.set_params(estimator=Wrong()).fit(X, Y)
    assert model.estimator_ is before
    assert model.predict(X).tolist() == Y.tolist()


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_thresholds_reject_nonfinite_cutoffs_and_responses(invalid):
    base = _Response().fit(X, Y)
    with pytest.raises(ValueError, match="finite"):
        rust.FixedThresholdClassifier(base, threshold=invalid).predict(X)
    x = X.copy()
    x[2, 0] = invalid
    with pytest.raises(ValueError, match="finite"):
        rust.FixedThresholdClassifier(base).predict(x)
    with pytest.raises(ValueError, match="finite"):
        rust.TunedThresholdClassifierCV(base, thresholds=[.5, .875], cv="prefit", refit=False).fit(x, Y)


@pytest.mark.parametrize("method", ["predict_proba", "decision_function"])
def test_threshold_requires_one_binary_response_per_row(method):
    base = _Response().fit(X, Y)
    setattr(base, method, lambda x: np.zeros((len(x), 3)))
    with pytest.raises(ValueError, match="response"):
        rust.FixedThresholdClassifier(base, response_method=method).predict(X)
    with pytest.raises(ValueError, match="response"):
        rust.TunedThresholdClassifierCV(
            base, thresholds=[.5, .875], cv="prefit", refit=False, response_method=method,
        ).fit(X, Y)
