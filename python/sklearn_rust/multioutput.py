"""Multioutput regression, classification, and chained predictions."""
from functools import wraps
from inspect import signature
from numbers import Integral
from time import perf_counter
from typing import Callable, ParamSpec, TypeVar
import warnings

import numpy as np

from ._base import (
    _array, _Estimator, _fresh_estimator, _integer, _matrix, _member_response, _not_fitted, _Regressor,
    _seed, _tags_of,
)
from ._members import _ordered_map


def _training_rows(X, targets):
    x = _matrix(X)
    if 0 in x.shape:
        raise ValueError("Expected a nonempty feature matrix")
    if targets.ndim != 2 or not targets.shape[1] or len(targets) != x.shape[0]:
        raise ValueError("Expected a target matrix with one row per sample and at least one column")
    return x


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

    def _fit_outputs(self, X, targets, sample_weight, fit_params):
        x = _training_rows(X, targets)
        estimator = self.estimator
        if not callable(getattr(estimator, "fit", None)):
            raise ValueError("The base estimator must implement fit")
        if sample_weight is not None:
            if "sample_weight" not in signature(estimator.fit).parameters:
                raise ValueError("Underlying estimator does not support sample weights")
            fit_params["sample_weight"] = sample_weight

        def train(column):
            return _fresh_estimator(estimator).fit(x, column, **fit_params)

        # Publish the output layout only after every fit succeeds.
        estimators = _ordered_map(train, targets.T, self.n_jobs)
        if self._estimator_type == "classifier":
            self.classes_ = [m.classes_ for m in estimators]
        self.estimators_ = estimators
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = self._query(X)
        return np.column_stack(_ordered_map(lambda m: m.predict(x), self.estimators_, self.n_jobs))


class MultiOutputRegressor(_IndependentOutputs, _Regressor):
    """Fit one regressor per output, forwarding weights and fit parameters to each."""

    def fit(self, X, y, sample_weight=None, **fit_params):
        return self._fit_outputs(X, _array(y), sample_weight, fit_params)


def _subset_accuracy(pred, y, sample_weight=None):
    # Comparing first would broadcast a single label, row or column to cover
    # the missing targets, potentially reporting a perfect score.
    if y.shape != pred.shape or not y.size:
        raise ValueError("Expected one target per sample and output")
    correct = np.all(pred == y, axis=1)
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
        return self._fit_outputs(X, np.asarray(Y), sample_weight, fit_params)

    @_member_response("estimator")
    def predict_proba(self, X):
        x = self._query(X)
        return [m.predict_proba(x) for m in self.estimators_]

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), np.asarray(y))


def _append_column(x, column):
    if hasattr(x, "tocsr"):
        from scipy.sparse import csr_matrix, hstack  # type: ignore[import-untyped]
        return hstack([x, csr_matrix(np.asarray(column)[:, None])], format="csr")
    return np.column_stack([x, column])


def _chain_response(model, x, method, *, fold_y=None):
    """One numeric feature per link, using the positive class for probabilities."""
    response = np.asarray(getattr(model, method)(x))
    if fold_y is not None and method != "predict" and len(model.classes_) != 2:
        # Fold targets are encoded against the complete binary vocabulary.
        # A one-column probability block can describe either class.
        if (method == "decision_function" or response.shape != (x.shape[0], 1)
                or not np.array_equal(model.classes_, np.unique(fold_y))):
            raise ValueError("Cannot align binary responses from a fold with missing classes")
        warnings.warn("Training fold is missing one of the two classes.", RuntimeWarning, stacklevel=3)
        if model.classes_[0] == 1:
            return response[:, 0]
        fill = 0. if method == "predict_proba" else np.finfo(response.dtype).min
        return np.full(x.shape[0], fill)
    if method in ("predict_proba", "predict_log_proba"):
        if response.shape != (x.shape[0], 2):
            raise ValueError("Expected probabilities for two classes per target")
        return response[:, 1]
    if response.shape != (x.shape[0],):
        raise ValueError(f"Expected one {method} value per row")
    return response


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


def _held_out_feature(estimator, x, y, splits, method):
    from .model_selection import _fold_indices

    if method != "predict":
        labels, y = np.unique(y, return_inverse=True)
        if len(labels) != 2:
            raise ValueError("Expected two classes per target for held-out binary responses")
    feature = np.empty(len(y), dtype=np.float64)
    for train, test in splits:
        fit_idx, query_idx = _fold_indices(estimator, x, train, test)
        fold_y = y[train]
        model = _fresh_estimator(estimator).fit(x[fit_idx], fold_y)
        feature[test] = _chain_response(model, x[query_idx], method, fold_y=fold_y)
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
        y_arr = np.asarray(Y)
        x = _training_rows(X, y_arr)
        estimator, cv, verbose = self.estimator, self.cv, self.verbose
        if not isinstance(verbose, (bool, np.bool_)):
            raise ValueError("verbose must be boolean")
        if isinstance(cv, Integral):
            _integer(cv, "cv", 2)
        order = self._order(y_arr.shape[1])
        classifier = isinstance(self, ClassifierChain)
        method = self._chain_method() if classifier else "predict"
        estimators = []
        splits = None
        aug = x
        for j in order:
            target = y_arr[:, j]
            if verbose:
                start = perf_counter()
            estimators.append(_fresh_estimator(estimator).fit(aug, target))
            if verbose:
                print(f"[Chain] ({len(estimators)} of {len(order)}) Processing order {j}, "
                      f"total={perf_counter() - start:.3f}s")
            if len(estimators) < len(order):
                feature = target
                if cv is not None:
                    # Replay an iterable, but stratify each target separately and
                    # pass the current augmented features to a custom splitter.
                    if splits is None or hasattr(cv, "split") or (classifier and isinstance(cv, Integral)):
                        splits = _chain_folds(cv, aug, target, classifier)
                    feature = _held_out_feature(estimator, aug, target, splits, method)
                aug = _append_column(aug, feature)
        # A fitted prefix cannot predict the remaining target columns.
        if classifier:
            self.classes_ = [m.classes_ for m in estimators]
            self.chain_method_ = method
        self.order_, self.estimators_, self.n_features_in_ = order, estimators, x.shape[1]
        return self

    def _responses(self, X, method):
        x = self._query(X)
        out = np.zeros((x.shape[0], len(self.order_)), dtype=np.float64)
        feature_method = getattr(self, "chain_method_", "predict")
        aug = x
        for step, (j, m) in enumerate(zip(self.order_, self.estimators_, strict=True)):
            response = _chain_response(m, aug, method)
            out[:, j] = response
            if step + 1 < len(self.order_):
                # The requested output and the feature sent to the next link
                # need not be the same response.
                feature = response if method == feature_method else _chain_response(m, aug, feature_method)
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
        targets = np.asarray(y)
        if pred.shape[1] == 1 and targets.ndim == 1:
            targets = targets[:, None]
        return _subset_accuracy(pred, targets, sample_weight)


class RegressorChain(_ChainBase, _Regressor):
    """Chain regressors using previous targets or, with ``cv``, held-out predictions."""
