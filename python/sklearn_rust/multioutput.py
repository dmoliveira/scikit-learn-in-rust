"""Multioutput regression, classification, and chained predictions."""
from collections.abc import Sequence
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._base import (_array, _Estimator, _fresh_estimator, _label_array, _label_pair, _not_fitted, _Regressor,
                    _seed, _stack_blocks, _tags_of)
from ._members import _ordered_map, _workers
from ._row_types import _Rows

_Regression = TypeVar("_Regression", bound="MultiOutputRegressor")
_Classification = TypeVar("_Classification", bound="MultiOutputClassifier")
_Chain = TypeVar("_Chain", bound="_ChainBase")


class _Outputs(_Estimator):
    estimators_: list[Any]
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.single_output = False
        tags.target_tags.multi_output = True
        return tags

    def _query(self, X):
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        return self._numeric_rows(X, self.n_features_in_)


class _IndependentOutputs(_Outputs):
    n_jobs: int | np.integer[Any] | None = None  # Default for previously saved wrappers.

    def __init__(self, estimator: Any, *, n_jobs: int | np.integer[Any] | None = None) -> None:
        self.estimator = estimator
        self.n_jobs = n_jobs

    def _fit_outputs(self, x, targets):
        if targets.ndim != 2 or not targets.shape[1] or len(targets) != x.shape[0]:
            raise ValueError("Expected a target matrix with one row per sample and at least one column")

        def train(column):
            return _fresh_estimator(self.estimator).fit(x, column)

        return _ordered_map(train, targets.T, _workers(self.n_jobs))

    def predict(self, X: _Rows) -> NDArray[Any]:
        x = self._query(X)
        columns = _ordered_map(lambda m: m.predict(x), self.estimators_, _workers(self.n_jobs))
        return np.column_stack(columns)


class MultiOutputRegressor(_IndependentOutputs, _Regressor):
    """Regress each target separately. ``n_jobs`` bounds concurrent fits and
    predictions across outputs (default serial, -1 for all CPUs).
    """

    def fit(self: _Regression, X: _Rows, y: ArrayLike) -> _Regression:
        x = self._numeric_rows(X)
        self.estimators_ = self._fit_outputs(x, _array(y))
        self.n_features_in_ = x.shape[1]
        return self


def _subset_accuracy(pred, y):
    pred, targets = _label_pair(pred, _label_array(y))
    if targets.shape != pred.shape:
        raise ValueError(f"Expected one target per sample and output: {pred.shape}, got {targets.shape}")
    return float(np.mean(np.all(pred == targets, axis=1)))


class MultiOutputClassifier(_IndependentOutputs):
    """Classify each target separately. ``n_jobs`` bounds concurrent fits
    and label predictions across outputs (default serial, -1 for all CPUs).
    """
    _estimator_type = "classifier"
    _requires_y = True
    classes_: list[NDArray[Any]]

    def fit(self: _Classification, X: _Rows, Y: ArrayLike) -> _Classification:
        x = self._numeric_rows(X)
        estimators = self._fit_outputs(x, _label_array(Y))
        self.classes_ = [m.classes_ for m in estimators]
        self.estimators_ = estimators
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X: _Rows) -> list[NDArray[Any]]:
        x = self._query(X)
        return [m.predict_proba(x) for m in self.estimators_]

    def score(self, X: _Rows, y: ArrayLike) -> float:
        return _subset_accuracy(self.predict(X), y)


class _ChainBase(_Outputs):
    order_: NDArray[np.intp]
    _sparse_input = property(lambda self: _tags_of(self.base_estimator).input_tags.sparse)
    _params = ("base_estimator", "order", "random_state")

    def __init__(self, base_estimator: Any, *,
                 order: Sequence[int] | NDArray[np.integer[Any]] | Literal["random"] | None = None,
                 random_state: int | np.integer[Any] | np.random.RandomState | None = None) -> None:
        self.base_estimator = base_estimator
        self.order = order
        self.random_state = random_state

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

    def fit(self: _Chain, X: _Rows, Y: ArrayLike) -> _Chain:
        x = self._numeric_rows(X)
        y_arr = np.asarray(Y)
        if y_arr.ndim != 2 or not y_arr.shape[1] or len(y_arr) != x.shape[0]:
            raise ValueError("Y must be 2D with one row per sample and at least one target")
        order = self._order(y_arr.shape[1])
        estimators = []
        aug = x
        for j in order:
            target = y_arr[:, j]
            estimators.append(_fresh_estimator(self.base_estimator).fit(aug, target))
            if len(estimators) < len(order):
                aug = _stack_blocks([aug, target[:, None]], x.shape[0])
        # A fitted prefix cannot predict the remaining target columns.
        self.order_, self.estimators_, self.n_features_in_ = order, estimators, x.shape[1]
        return self

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        x = self._query(X)
        out = np.zeros((x.shape[0], len(self.order_)), dtype=np.float64)
        aug = x
        for step, (j, m) in enumerate(zip(self.order_, self.estimators_, strict=True)):
            pred = m.predict(aug)
            out[:, j] = pred
            if step + 1 < len(self.order_):
                aug = _stack_blocks([aug, out[:, j:j + 1]], x.shape[0])
        return out


class ClassifierChain(_ChainBase):
    """A multi-label model that arranges binary classifiers into a chain."""
    _estimator_type = "classifier"
    _requires_y = True

    def score(self, X: _Rows, y: ArrayLike) -> float:
        return _subset_accuracy(self.predict(X), y)


class RegressorChain(_ChainBase, _Regressor):
    """A multi-target model that arranges regressors into a chain."""
