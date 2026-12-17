"""Probability calibration with isotonic regression or Platt scaling."""
import numpy as np

from . import _native
from ._base import (_array, _class_positions, _Classifier, _Estimator, _fresh_estimator,
                    _label_array, _not_fitted)
from .frozen import _frozen
from .linear_model import LogisticRegression
from .model_selection import _cv_splits, _pairwise_indices, _row_indices, _StratifiedFolds
from .pipeline import _pairwise_input_of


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


def _calibration_folds(cv, x, y, groups, codes, width, ensemble):
    # A splitter can modify its arguments. Keep the training rows and encoded
    # curve targets in the same order even in that case.
    if hasattr(cv, "split"):
        x, y = x.copy(), y.copy()
    splits = _cv_splits(cv, x, y, class_codes=codes, groups=groups)
    if isinstance(splits, _StratifiedFolds):
        # The cyclic deal puts the first two occurrences of each class
        # in different folds. Only a singleton can disappear from training.
        if (np.bincount(codes.view(np.intp), minlength=width) < 2).any():
            raise ValueError("Each training fold must contain every class")
        return splits
    checked = []
    seen = None if ensemble else np.zeros(len(codes), dtype=bool)
    for a, b in splits:
        train, test = (_row_indices(side, len(codes)).view(np.intp) for side in (a, b))
        # _cv_splits has already checked the bounds and mask lengths.
        if np.bincount(np.concatenate((train, test))).max() > 1:
            raise ValueError("Calibration needs disjoint, unique training and validation rows")
        if not np.bincount(codes[train].view(np.intp), minlength=width).all():
            raise ValueError("Each training fold must contain every class")
        if seen is not None:
            if seen[test].any():
                raise ValueError("Pooled calibration requires a partition: repeated validation row")
            seen[test] = True
        checked.append((train, test))
    if seen is not None and not seen.all():
        raise ValueError("Pooled calibration requires a partition: missing validation row")
    return checked


def _pool_rows(pool, test, scores, response):
    # Capture each batch before the next callback can reuse its storage.
    # Keep both columns for native probability validation, even when some
    # binary folds report only the positive class. Only column 1 is fitted.
    if scores.shape[1] == 1:
        pool[test, 1] = scores[:, 0]
        pool[test, 0] = 1. - scores[:, 0] if response == "predict_proba" else -scores[:, 0]
    else:
        pool[test] = scores


class CalibratedClassifierCV(_Classifier, _Estimator):
    """Calibrate fold classifiers separately or pool their held-out responses.

    Sigmoid calibration fits Platt's class-count-smoothed targets. Isotonic
    calibration fits a nondecreasing curve. The default base is logistic
    regression; a supplied classifier must expose probabilities or margins.

    ``ensemble=True`` averages the calibrated fold predictions. With
    ``False``, validation rows must partition the data; one map is fitted
    and the base is refitted on all rows. ``"auto"`` pools frozen estimators
    and otherwise averages folds.
    """
    _params = ("estimator", "method", "cv", "ensemble")

    def __init__(self, estimator=None, *, method="sigmoid", cv=None, ensemble="auto"):
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.ensemble = ensemble

    @property
    def _pairwise_input(self):
        return _pairwise_input_of(self.estimator)

    def fit(self, X, y, *, groups=None):
        method, ensemble, cv = self.method, self.ensemble, self.cv
        base = LogisticRegression() if self.estimator is None else self.estimator
        if not isinstance(method, str) or method not in ("sigmoid", "isotonic"):
            raise ValueError("method must be 'sigmoid' or 'isotonic'")
        if isinstance(ensemble, str) and ensemble == "auto":
            ensemble = not _frozen(base)
        elif not isinstance(ensemble, (bool, np.bool_)):
            raise ValueError("ensemble must be boolean or 'auto'")
        pairwise = self._pairwise_input
        x = _array(X)
        y_arr = _label_array(y)
        classes, codes = self._labels(y_arr)
        if x.ndim != 2 or len(x) != len(codes) or len(classes) < 2:
            raise ValueError("Expected aligned features and at least two classes")
        splits = _calibration_folds(cv, x, y_arr, groups, codes, len(classes), ensemble)
        calibrated, inputs = [], []
        class_ids = list(range(len(classes)))
        pool = None if ensemble else np.empty((len(x), len(classes)), dtype=np.float64)
        pooled_response = None
        for f, (train, test) in enumerate(splits):
            fit_idx, score_idx = _pairwise_indices(x, train, test) if pairwise else (train, test)
            model = _fresh_estimator(base).fit(x[fit_idx], y_arr[train])
            response = _response_method(model)
            if pooled_response is not None and response != pooled_response:
                raise ValueError("Inconsistent calibration response methods across folds")
            scores = _responses(model, x[score_idx], classes, response)
            if pool is not None:
                pooled_response = response
                _pool_rows(pool, test, scores, response)
            else:
                calibration = _native.CalibrationMap(scores, codes[test], class_ids, method,
                                                     response == "predict_proba")
                calibrated.append((model, calibration))
                # Automatic training columns are always in row order.
                # Explicit splitters can supply a different order per fit.
                columns = train if pairwise else None
                if pairwise and isinstance(splits, _StratifiedFolds):
                    columns = (splits, f)
                inputs.append((response, columns))
        if pool is not None:
            calibration = _native.CalibrationMap(pool, codes, class_ids, method,
                                                 pooled_response == "predict_proba")
            model = _fresh_estimator(base).fit(x.copy(), y_arr.copy())
            _class_positions(_label_array(model.classes_), classes)
            if _response_method(model) != pooled_response:
                raise ValueError("Inconsistent calibration response method on refit")
            calibrated.append((model, calibration))
            inputs.append((pooled_response, None))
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
            if isinstance(columns, tuple):
                plan, fold = columns
                columns = plan.training_mask(fold)
            query = x.copy() if columns is None else x[:, columns]
            scores = _responses(model, query, self.classes_, response)
            probs += calibration.predict_proba(scores)
        probs /= len(self.calibrated_classifiers_)
        return probs

    def predict(self, X):
        best = self.predict_proba(X).argmax(axis=1)
        return self.classes_[best]
