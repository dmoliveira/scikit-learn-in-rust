"""Probability calibration with isotonic regression or Platt scaling."""
import numpy as np

from . import _native
from ._base import (_array, _class_positions, _Classifier, _Estimator, _fresh_estimator,
                    _label_array, _not_fitted, _pairwise_input_of)
from .linear_model import LogisticRegression
from .model_selection import _cv_splits, _pairwise_indices, _row_indices


def _response_method(model):
    # Keep the units used for the curve at prediction time too.
    for method in ("predict_proba", "decision_function"):
        if callable(getattr(model, method, None)):
            return method
    raise ValueError("Calibration needs predict_proba or decision_function")


def _responses(model, x, classes, response):
    positions = _class_positions(_label_array(model.classes_), classes)
    values = np.asarray(getattr(model, response)(x))
    if values.dtype.kind not in "biuf":
        raise ValueError("Expected real classifier responses")
    scores = _array(values)
    if scores.ndim == 1:
        scores = scores[:, None]
    if scores.ndim != 2 or len(scores) != len(x):
        raise ValueError("Expected one row of classifier responses per sample")
    if len(classes) == 2 and scores.shape[1] == 1:
        # A single response refers to the classifier's second label.
        if positions is not None:
            if response == "predict_proba":
                if not np.all((0. <= scores) & (scores <= 1.)):
                    raise ValueError("Expected probabilities in [0, 1]")
                scores = 1. - scores
            else:
                scores = -scores
    elif scores.shape[1] != len(classes):
        raise ValueError("Expected one response per class or one binary response")
    elif positions is not None:
        aligned = np.empty_like(scores)
        aligned[:, positions] = scores
        scores = aligned
    return scores


def _calibration_folds(cv, x, y, groups, codes, width):
    # A splitter can modify its arguments. Keep the training rows and encoded
    # curve targets in the same order even in that case.
    if hasattr(cv, "split"):
        x, y = x.copy(), y.copy()
    splits = _cv_splits(cv, x, y, classifier=True, groups=groups)
    checked = []
    for a, b in splits:
        train, test = (_row_indices(side, len(x)).view(np.intp) for side in (a, b))
        # _cv_splits has already checked the bounds and mask lengths.
        if np.bincount(np.concatenate((train, test))).max() > 1:
            raise ValueError("Calibration needs disjoint, unique training and validation rows")
        if not np.bincount(codes[train].view(np.intp), minlength=width).all():
            raise ValueError("Each training fold must contain every class")
        checked.append((train, test))
    return checked


class CalibratedClassifierCV(_Classifier, _Estimator):
    """Average classifiers calibrated on their own held-out responses.

    Sigmoid calibration fits Platt's class-count-smoothed targets. Isotonic
    calibration fits a nondecreasing curve. The default base is logistic
    regression; a supplied classifier must expose probabilities or margins.
    """
    _params = ("estimator", "method", "cv")
    _pairwise_input = property(lambda self: _pairwise_input_of(self.estimator))

    def __init__(self, estimator=None, *, method="sigmoid", cv=None):
        self.estimator = estimator
        self.method = method
        self.cv = cv

    def fit(self, X, y, *, groups=None):
        method, pairwise = self.method, self._pairwise_input
        if not isinstance(method, str) or method not in ("sigmoid", "isotonic"):
            raise ValueError("method must be 'sigmoid' or 'isotonic'")
        x = _array(X)
        y_arr = _label_array(y)
        classes, codes = self._labels(y_arr)
        if x.ndim != 2 or len(x) != len(codes) or len(classes) < 2:
            raise ValueError("Expected aligned features and at least two classes")
        base = LogisticRegression() if self.estimator is None else self.estimator
        splits = _calibration_folds(self.cv, x, y_arr, groups, codes, len(classes))
        calibrated, inputs = [], []
        class_ids = list(range(len(classes)))
        for train, test in splits:
            fit_idx, score_idx = _pairwise_indices(x, train, test) if pairwise else (train, test)
            model = _fresh_estimator(base).fit(x[fit_idx], y_arr[train])
            response = _response_method(model)
            scores = _responses(model, x[score_idx], classes, response)
            calibration = _native.CalibrationMap(scores, codes[test], class_ids, method,
                                                 response == "predict_proba")
            calibrated.append((model, calibration))
            inputs.append((response, train if pairwise else None))
        self.classes_, self.calibrated_classifiers_ = classes, calibrated
        self._response_inputs = inputs
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X):
        if not hasattr(self, "calibrated_classifiers_"):
            raise _not_fitted()
        x = _array(X)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Expected the training feature count")
        probs = np.zeros((len(x), len(self.classes_)), dtype=np.float64)
        for (model, calibration), (response, columns) in zip(self.calibrated_classifiers_, self._response_inputs):
            # Each fold gets its original training columns and a private batch.
            query = x.copy() if columns is None else x[:, columns]
            scores = _responses(model, query, self.classes_, response)
            probs += calibration.predict_proba(scores)
        probs /= len(self.calibrated_classifiers_)
        return probs

    def predict(self, X):
        best = self.predict_proba(X).argmax(axis=1)
        return self.classes_[best]
