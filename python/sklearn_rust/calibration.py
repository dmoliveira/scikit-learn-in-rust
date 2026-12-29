"""Probability calibration with isotonic regression or Platt scaling."""
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _Classifier, _Estimator, _fresh_estimator, _label_array, _label_pair,
                    _not_fitted, _tags_of)
from ._members import _ordered_map, _workers
from ._row_types import _Rows
from .frozen import FrozenEstimator
from .linear_model import LogisticRegression
from .model_selection import _cv_splits, _row_indices

_Calibrated = TypeVar("_Calibrated", bound="CalibratedClassifierCV")


def _use_ensemble(option, base):
    if isinstance(option, (bool, np.bool_)):
        return bool(option)
    if not isinstance(option, str) or option != "auto":
        raise ValueError("ensemble must be True, False or 'auto'")
    if isinstance(base, _Estimator):
        return not isinstance(base, FrozenEstimator)
    try:
        from sklearn.frozen import FrozenEstimator as SklearnFrozen  # type: ignore[import-untyped]
    except ImportError:
        return True
    return not isinstance(base, SklearnFrozen)


def _class_order(model, classes):
    labels, classes = _label_pair(_label_array(model.classes_), classes)
    if np.array_equal(labels, classes):
        return None
    order = np.argsort(labels)
    if labels.ndim != 1 or not np.array_equal(labels[order], classes):
        raise ValueError("Expected the fitted classifier to expose every class")
    return order


def _responses(model, x, classes):
    # scikit-learn 1.10 prefers probabilities. The native calibration map
    # converts them to clipped log-odds only for sigmoid calibration.
    probabilities = hasattr(model, "predict_proba")
    scores = _array(model.predict_proba(x) if probabilities else model.decision_function(x))
    if scores.ndim == 1:
        scores = scores[:, None]
    if scores.ndim != 2 or len(scores) != x.shape[0]:
        raise ValueError("Expected one row of classifier responses per sample")
    order = _class_order(model, classes)
    if order is not None:
        if len(classes) == 2 and scores.shape[1] == 1:
            scores = 1. - scores if probabilities else -scores
        elif scores.shape[1] == len(classes):
            scores = scores[:, order]
    return scores, probabilities


def _holdout(train, test, n):
    train, test = (_row_indices(rows, n).view(np.intp) for rows in (train, test))
    rows = np.concatenate((train, test))
    if rows.min() < 0 or rows.max() >= n or np.bincount(rows).max() > 1:
        raise ValueError("Calibration needs disjoint, unique, in-range training and validation rows")
    return train, test


class CalibratedClassifierCV(_Classifier):
    """Fit probability curves on held-out classifier responses.

    Sigmoid calibration fits Platt's class-count-smoothed targets. Isotonic
    calibration fits a nondecreasing curve. The default base is logistic
    regression; a supplied classifier must expose probabilities or margins.

    ``ensemble=True`` averages one calibrated classifier per split. With
    ``False``, each row must be held out once. Fit one curve per binary
    task on the pooled scores, then refit the base on all rows. ``"auto"``
    uses pooling for a frozen classifier and averaging otherwise. Supply
    fresh calibration data disjoint from the frozen classifier's training
    set. ``n_jobs`` bounds concurrent fold fits (default serial).
    """
    classes_: NDArray[Any]
    calibrated_classifiers_: list[tuple[Any, Any]]
    n_jobs: int | np.integer[Any] | None = None
    ensemble: bool | np.bool_ | Literal["auto"] = "auto"
    _sparse_input = property(lambda self: _tags_of(self._base()).input_tags.sparse)

    def __init__(self, estimator: Any = None, *, method: str = "sigmoid", cv: Any = None,
                 n_jobs: int | np.integer[Any] | None = None,
                 ensemble: bool | np.bool_ | Literal["auto"] = "auto") -> None:
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.n_jobs = n_jobs
        self.ensemble = ensemble

    def _base(self) -> Any:
        return LogisticRegression() if self.estimator is None else self.estimator

    def fit(self: _Calibrated, X: _Rows, y: ArrayLike, *, groups: ArrayLike | None = None) -> _Calibrated:
        workers = _workers(self.n_jobs)
        base = self._base()
        ensemble = _use_ensemble(self.ensemble, base)
        x = self._numeric_rows(X)
        n = x.shape[0]
        y_arr = _label_array(y)
        classes, codes = self._labels(y_arr)
        if n != len(codes) or len(classes) < 2:
            raise ValueError("Expected aligned features and at least two classes")
        splits = _cv_splits(self.cv, x, y_arr, classifier=True, groups=groups)
        class_ids = list(range(len(classes)))
        folds = [_holdout(train, test, n) for train, test in splits]
        for train, _ in folds:
            if not np.bincount(codes[train].view(np.intp), minlength=len(classes)).all():
                raise ValueError("Each training fold must contain every class")

        def fit_fold(fold):
            train, test = fold
            model = _fresh_estimator(base).fit(x[train], y_arr[train])
            scores, probabilities = _responses(model, x[test], classes)
            if not ensemble:
                return scores, probabilities
            calibration = _native.CalibrationMap(scores, codes[test], class_ids, self.method, probabilities)
            return model, calibration

        if ensemble:
            calibrated = _ordered_map(fit_fold, folds, workers)
        else:
            # Check the complete partition before fitting any fold. _holdout
            # already rules out repeated indices within a single split.
            visits = np.zeros(n, dtype=np.intp)
            for _, test in folds:
                visits[test] += 1
            if np.any(visits != 1):
                raise ValueError("Pooled calibration requires each row to be held out exactly once")
            responses = _ordered_map(fit_fold, folds, workers)
            first, probabilities = responses[0]
            pooled = np.empty((n, first.shape[1]), dtype=np.float64)
            for (_, test), (scores, kind) in zip(folds, responses):
                if kind != probabilities or scores.shape[1] != pooled.shape[1]:
                    raise ValueError("Inconsistent classifier responses across calibration folds")
                pooled[test] = scores
            calibration = _native.CalibrationMap(pooled, codes, class_ids, self.method, probabilities)
            model = _fresh_estimator(base).fit(x, y_arr)
            _class_order(model, classes)
            if (hasattr(model, "predict_proba") != probabilities
                    or not probabilities and not hasattr(model, "decision_function")):
                raise ValueError("The refitted classifier changed its response method")
            calibrated = [(model, calibration)]
        self.classes_, self.calibrated_classifiers_ = classes, calibrated
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X: _Rows) -> NDArray[np.float64]:
        if not hasattr(self, "calibrated_classifiers_"):
            raise _not_fitted()
        x = self._numeric_rows(X, self.n_features_in_)
        probs = np.zeros((x.shape[0], len(self.classes_)), dtype=np.float64)
        for model, calibration in self.calibrated_classifiers_:
            scores, _ = _responses(model, x, self.classes_)
            probs += calibration.predict_proba(scores)
        probs /= len(self.calibrated_classifiers_)
        return probs

    def predict(self, X: _Rows) -> NDArray[Any]:
        best = self.predict_proba(X).argmax(axis=1)
        return self.classes_[best]
