"""Multioutput regression, classification, and chained predictions."""
from functools import wraps
from inspect import signature
from numbers import Integral
from time import perf_counter
from typing import Callable, ParamSpec, TypeVar
import warnings

import numpy as np

from ._base import (
    _array, _class_feature, _class_positions, _class_probabilities, _Classifier, _Estimator,
    _fresh_estimator, _integer, _label_array, _label_pair, _matrix, _member_response,
    _not_fitted, _Regressor, _seed, _tags_of,
)
from ._members import _ordered_map


def _training(X, Y, *, classifier):
    x = _matrix(X)
    targets = _label_array(Y) if classifier else _array(Y)
    if 0 in x.shape:
        raise ValueError("Expected a nonempty feature matrix")
    if targets.ndim != 2 or not targets.shape[1] or len(targets) != x.shape[0]:
        raise ValueError("Expected a target matrix with one row per sample and at least one column")
    if not classifier and not np.isfinite(targets).all():
        raise ValueError("Expected finite regression targets")
    return x, targets


def _column(model, x, classes=None):
    """Validate a single prediction column before assignment or feedback."""
    values = model.predict(x)
    pred = _array(values) if classes is None else _label_array(values)
    if pred.shape == (x.shape[0], 1):
        pred = pred[:, 0]
    if pred.shape != (x.shape[0],):
        raise ValueError("Expected one prediction per sample from each output model")
    if classes is not None:
        return _Classifier._known_labels(pred, classes)
    if not np.isfinite(pred).all():
        raise ValueError("Expected finite regression predictions")
    return pred


class _MultiOutput(_Estimator):
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = False
        return tags

    def _query(self, X):
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        x = _matrix(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Expected a matrix with the fitted feature count")
        return x


class _IndependentOutputs(_MultiOutput):
    _params = ("estimator", "n_jobs")
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)
    n_jobs = None  # Fits saved before parallel output support run serially.

    def __init__(self, estimator, *, n_jobs=None):
        self.estimator = estimator
        self.n_jobs = n_jobs

    def _fit_outputs(self, X, y, sample_weight, fit_params):
        classifier = self._estimator_type == "classifier"
        x, targets = _training(X, y, classifier=classifier)
        estimator = self.estimator
        if not callable(getattr(estimator, "fit", None)):
            raise ValueError("The base estimator must implement fit")
        if sample_weight is not None:
            if "sample_weight" not in signature(estimator.fit).parameters:
                raise ValueError("Underlying estimator does not support sample weights")
            fit_params["sample_weight"] = sample_weight

        def train(column):
            if classifier:
                keys, _ = _Classifier._labels(column)
            model = _fresh_estimator(estimator).fit(x, column, **fit_params)
            if classifier:
                _class_positions(_label_array(getattr(model, "classes_", None)), keys)
                return model, keys
            return model

        # Publish the output layout only after every fit succeeds.
        results = _ordered_map(train, targets.T, self.n_jobs)
        if classifier:
            estimators = [m for m, _ in results]
            self.classes_ = [keys for _, keys in results]
        else:
            estimators = results
        self.estimators_ = estimators
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = self._query(X)
        estimators = self.estimators_
        classes = getattr(self, "classes_", None)

        def predict_column(j):
            model = estimators[j]
            if classes is None:
                return _column(model, x).copy()
            # Gather from the input vocabularies before combining signed and
            # unsigned predictions, which could otherwise promote to float.
            keys = classes[j]
            return keys[_column(model, x, keys)]

        return np.column_stack(_ordered_map(predict_column, range(len(estimators)), self.n_jobs))


class MultiOutputRegressor(_IndependentOutputs, _Regressor):
    """Fit one regressor per output, forwarding weights and fit parameters to each."""

    def fit(self, X, y, sample_weight=None, **fit_params):
        return self._fit_outputs(X, y, sample_weight, fit_params)


def _subset_accuracy(pred, y, sample_weight=None):
    # Comparing first would broadcast a single label, row or column to cover
    # the missing targets, potentially reporting a perfect score.
    if y.shape != pred.shape or not y.size:
        raise ValueError("Expected nonempty label matrices with matching shapes")
    correct = np.all(np.equal(*_label_pair(pred, y)), axis=1)
    if sample_weight is None:
        return float(correct.mean())
    weights = np.asarray(sample_weight)
    if (weights.shape != correct.shape or weights.dtype.kind not in "biuf"
            or not np.isfinite(weights).all() or not weights.any()):
        raise ValueError("Expected one finite sample_weight per row and at least one nonzero weight")
    return float(np.average(correct, weights=weights))


class MultiOutputClassifier(_IndependentOutputs):
    """Fit one classifier per output, forwarding weights and fit parameters to each."""
    _estimator_type = "classifier"
    _requires_y = True

    def fit(self, X, Y, sample_weight=None, **fit_params):
        return self._fit_outputs(X, Y, sample_weight, fit_params)

    @_member_response("estimator")
    def predict_proba(self, X):
        x = self._query(X)
        return [_class_probabilities(m, x, keys).copy()
                for m, keys in zip(self.estimators_, self.classes_, strict=True)]

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), _label_array(y))


def _append_column(x, column):
    if hasattr(x, "tocsr"):
        from scipy.sparse import csr_matrix, hstack  # type: ignore[import-untyped]
        return hstack([x, csr_matrix(np.asarray(column)[:, None])], format="csr")
    return np.column_stack([x, column])


def _chain_response(model, x, method, classes, *, fold_y=None):
    """Return class indices, regression predictions or one score per sample."""
    if method == "predict":
        return _column(model, x, classes)
    if len(classes) != 2:
        raise ValueError("Expected two classes per target for binary responses")
    if method == "predict_proba":
        return _class_probabilities(model, x, classes, fold_y)[:, 1]

    labels = _label_array(model.classes_)
    positions = _class_positions(labels, classes, allow_missing=fold_y is not None)
    response = np.asarray(getattr(model, method)(x))
    if fold_y is not None and labels.size == 1:
        # Fold targets are encoded against the complete binary vocabulary.
        # A one-column log probability can describe either class.
        if (method == "decision_function" or response.shape != (x.shape[0], 1)
                or not np.array_equal(labels, np.unique(fold_y))):
            raise ValueError("Cannot align binary responses from a fold with missing classes")
        warnings.warn("Training fold is missing one of the two classes.", RuntimeWarning, stacklevel=3)
        if labels[0] == 1:
            return response[:, 0]
        return np.full(x.shape[0], np.finfo(response.dtype).min)
    # With two distinct classes the only nonidentity order is a reversal.
    if method == "predict_log_proba":
        if response.shape != (x.shape[0], 2):
            raise ValueError("Expected probabilities for two classes per target")
        return response[:, 1 if positions is None else 0]
    if response.shape != (x.shape[0],):
        raise ValueError(f"Expected one {method} value per row")
    return response if positions is None else -response.astype(float, copy=False)


def _chain_folds(cv, x, y, classifier):
    from .model_selection import _cv_splits

    splits = _cv_splits(cv, x, y, classifier=classifier)
    if isinstance(cv, Integral):
        return splits  # Built-in folds are partitions; keep plain folds lazy.
    # Custom folds must produce exactly one out-of-sample value per row.
    owner = np.full(len(y), -1, dtype=np.intp)
    count = 0
    for fold, (train, test) in enumerate(splits):
        owner[test] = fold
        if np.any(owner[train] == fold):
            raise ValueError("Expected disjoint training and validation rows")
        count += np.count_nonzero(test) if test.dtype == bool else len(test)
    if count != len(y) or np.any(owner < 0):
        raise ValueError("Expected validation folds to form a partition")
    return splits


def _held_out_feature(estimator, x, y, splits, method, classes):
    from .model_selection import _fold_indices

    if method != "predict":
        labels, y = np.unique(y, return_inverse=True)
        if len(labels) != 2:
            raise ValueError("Expected two classes per target for held-out binary responses")
        classes = np.arange(2)  # Fold classifiers see the codes, not the original labels.
    feature = np.empty(len(y), dtype=np.float64)
    for train, test in splits:
        fit_idx, query_idx = _fold_indices(estimator, x, train, test)
        fold_y = y[train]
        model = _fresh_estimator(estimator).fit(x[fit_idx], fold_y)
        pred = _chain_response(model, x[query_idx], method, classes, fold_y=fold_y)
        feature[test] = _class_feature(classes, pred) if classes is not None and method == "predict" else pred
    return feature


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _chain_keywords(method: Callable[_P, _T]) -> Callable[_P, _T]:
    """Accept the former keyword without cloning two estimator parameters."""
    @wraps(method)
    def translated(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        for key in tuple(kwargs):
            if key == "base_estimator" or key.startswith("base_estimator__"):
                current = key.removeprefix("base_")
                if current in kwargs:
                    raise TypeError(f"Specify only one of {current} and {key}")
                kwargs[current] = kwargs.pop(key)
        return method(*args, **kwargs)

    return translated


class _ChainBase(_MultiOutput):
    _params: tuple[str, ...] = ("estimator", "order", "cv", "random_state", "verbose")
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)
    set_params = _chain_keywords(_Estimator.set_params)

    @_chain_keywords
    def __init__(self, estimator, *, order=None, cv=None, random_state=None, verbose=False):
        self.estimator = estimator
        self.order = order
        self.cv = cv
        self.random_state = random_state
        self.verbose = verbose

    @property
    def base_estimator(self):
        """Compatibility alias for chains configured before the estimator rename."""
        return self.estimator

    @base_estimator.setter
    def base_estimator(self, value):
        self.estimator = value

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "base_estimator" in state:
            self.estimator = self.__dict__.pop("base_estimator")
            self.__dict__.setdefault("cv", None)
            self.__dict__.setdefault("verbose", False)
            if isinstance(self, ClassifierChain):
                self.__dict__.setdefault("chain_method", "predict")
                if "estimators_" in state and "chain_method_" not in state:
                    self.classes_ = [m.classes_ for m in self.estimators_]
                    self.chain_method_ = "predict"

    def _order(self, n_targets):
        if self.order is None:
            return np.arange(n_targets)
        if isinstance(self.order, str) and self.order == "random":
            rng = self.random_state
            if rng is None:
                rng = np.random
            elif not isinstance(rng, np.random.RandomState):
                rng = np.random.RandomState(_seed(rng))
            return rng.permutation(n_targets)

        # Preserve mixed types (e.g. [False, 1]) until every index is checked.
        order = np.asarray(self.order, dtype=object)
        if (
            order.shape != (n_targets,)
            or any(isinstance(j, bool) or not isinstance(j, (int, np.integer)) for j in order)
            or set(order) != set(range(n_targets))
        ):
            raise ValueError("invalid order: expected a permutation of output indices")
        return order.astype(np.intp)

    def fit(self, X, Y):
        classifier = isinstance(self, ClassifierChain)
        x, y_arr = _training(X, Y, classifier=classifier)
        estimator, cv, verbose = self.estimator, self.cv, self.verbose
        if not isinstance(verbose, (bool, np.bool_)):
            raise ValueError("verbose must be boolean")
        if isinstance(cv, Integral):
            _integer(cv, "cv", 2)
        order = self._order(y_arr.shape[1])
        method = self._chain_method() if classifier else "predict"
        estimators, classes = [], []
        splits = None
        aug = x
        for j in order:
            target = y_arr[:, j]
            keys = None
            if classifier:
                keys, codes = _Classifier._labels(target)
                classes.append(keys)
            if verbose:
                start = perf_counter()
            model = _fresh_estimator(estimator).fit(aug, target)
            if classifier:
                _class_positions(_label_array(getattr(model, "classes_", None)), keys)
            estimators.append(model)
            if verbose:
                print(f"[Chain] ({len(estimators)} of {len(order)}) Processing order {j}, "
                      f"total={perf_counter() - start:.3f}s")
            if len(estimators) < len(order):
                if cv is not None:
                    # Replay an iterable, but stratify each target separately and
                    # pass the current augmented features to a custom splitter.
                    if splits is None or hasattr(cv, "split") or (classifier and isinstance(cv, Integral)):
                        splits = _chain_folds(cv, aug, target, classifier)
                    feature = _held_out_feature(estimator, aug, target, splits, method, keys)
                else:
                    feature = _class_feature(keys, codes) if classifier else target
                aug = _append_column(aug, feature)
        # A fitted prefix cannot predict the remaining target columns.
        if classifier:
            self.classes_ = classes
            self.chain_method_ = method
        self.order_, self.estimators_, self.n_features_in_ = order, estimators, x.shape[1]
        return self

    def _responses(self, X, method):
        x = self._query(X)
        classifier = isinstance(self, ClassifierChain)
        dtype = self.classes_[0].dtype if classifier and method == "predict" else np.float64
        out = np.empty((x.shape[0], len(self.order_)), dtype=dtype)
        feature_method = getattr(self, "chain_method_", "predict")
        aug = x
        for step, (j, m) in enumerate(zip(self.order_, self.estimators_, strict=True)):
            keys = self.classes_[step] if classifier else None
            response = _chain_response(m, aug, method, keys)
            out[:, j] = keys[response] if classifier and method == "predict" else response
            if step + 1 < len(self.order_):
                # The requested output and the feature sent to the next link
                # need not be the same response.
                feature = response if method == feature_method else _chain_response(m, aug, feature_method, keys)
                if classifier and feature_method == "predict":
                    feature = _class_feature(keys, feature)
                aug = _append_column(aug, feature)
        return out

    def predict(self, X):
        return self._responses(X, "predict")


class ClassifierChain(_ChainBase):
    """A chain of binary classifiers, feeding earlier responses to later links.

    ``chain_method`` selects the feature appended at prediction time. A list
    or tuple selects the first supported method in order of preference. Fit on
    the previous labels by default, or on held-out responses when ``cv`` is set.
    """
    _params = ("estimator", "order", "cv", "chain_method", "random_state", "verbose")
    _estimator_type = "classifier"
    _requires_y = True

    @_chain_keywords
    def __init__(self, estimator, *, order=None, cv=None, chain_method="predict",
                 random_state=None, verbose=False):
        super().__init__(estimator, order=order, cv=cv, random_state=random_state, verbose=verbose)
        self.chain_method = chain_method

    def _chain_method(self):
        methods = self.chain_method
        if isinstance(methods, str):
            methods = (methods,)
        allowed = ("predict", "predict_proba", "predict_log_proba", "decision_function")
        if not isinstance(methods, (tuple, list)) or not methods or any(
            not isinstance(m, str) or m not in allowed for m in methods
        ):
            raise ValueError(f"Expected chain_method to be one or more of {allowed}")
        for method in methods:
            if callable(getattr(self.estimator, method, None)):
                return method
        raise AttributeError(f"Base estimator supports none of the requested methods: {methods}")

    @_member_response("estimator")
    def predict_proba(self, X):
        """Return each positive class probability in the original target order."""
        return self._responses(X, "predict_proba")

    def predict_log_proba(self, X):
        return np.log(self.predict_proba(X))

    @_member_response("estimator")
    def decision_function(self, X):
        """Return each signed margin in the original target order."""
        return self._responses(X, "decision_function")

    def score(self, X, y, sample_weight=None):
        """Weighted fraction of samples whose entire label set is correct."""
        pred = self.predict(X)
        targets = _label_array(y)
        if pred.shape[1] == 1 and targets.ndim == 1:
            targets = targets[:, None]
        return _subset_accuracy(pred, targets, sample_weight)


class RegressorChain(_ChainBase, _Regressor):
    """Chain regressors using previous targets or, with ``cv``, held-out predictions."""
