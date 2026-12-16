"""Multioutput regression, classification, and chained predictions."""
import numpy as np

from ._base import _array, _Estimator, _fresh_estimator, _not_fitted, _Regressor, _seed


def _fit_outputs(estimator, x, targets):
    if x.ndim != 2 or not x.size:
        raise ValueError("Expected a nonempty feature matrix")
    if targets.ndim != 2 or not targets.shape[1] or len(targets) != len(x):
        raise ValueError("Expected a target matrix with one row per sample and at least one column")
    return [_fresh_estimator(estimator).fit(x, column) for column in targets.T]


class MultiOutputRegressor(_Regressor, _Estimator):
    """Multi target regression."""
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        x = _array(X)
        self.estimators_ = _fit_outputs(self.estimator, x, _array(y))
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _array(X)
        return np.column_stack([m.predict(x) for m in self.estimators_])


def _subset_accuracy(pred, y):
    return float(np.mean(np.all(pred == np.asarray(y), axis=1)))


class MultiOutputClassifier(_Estimator):
    """Multi target classification."""
    _estimator_type = "classifier"
    _requires_y = True
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, Y):
        x = _array(X)
        estimators = _fit_outputs(self.estimator, x, np.asarray(Y))
        self.classes_ = [m.classes_ for m in estimators]
        self.estimators_ = estimators
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _array(X)
        return np.column_stack([m.predict(x) for m in self.estimators_])

    def predict_proba(self, X):
        x = _array(X)
        return [m.predict_proba(x) for m in self.estimators_]

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), y)


class _ChainBase(_Estimator):
    _params = ("base_estimator", "order", "random_state")

    def __init__(self, base_estimator, *, order=None, random_state=None):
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

    def fit(self, X, Y):
        x = _array(X)
        y_arr = np.asarray(Y)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty feature matrix")
        if y_arr.ndim != 2 or not y_arr.shape[1] or len(y_arr) != len(x):
            raise ValueError("Y must be 2D with one row per sample and at least one target")
        order = self._order(y_arr.shape[1])
        estimators = []
        aug = x
        for j in order:
            target = y_arr[:, j]
            estimators.append(_fresh_estimator(self.base_estimator).fit(aug, target))
            if len(estimators) < len(order):
                aug = np.column_stack([aug, target])
        # A fitted prefix cannot predict the remaining target columns.
        self.order_, self.estimators_, self.n_features_in_ = order, estimators, x.shape[1]
        return self

    def predict(self, X):
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        x = _array(X)
        out = np.zeros((len(x), len(self.order_)), dtype=np.float64)
        aug = x
        for step, (j, m) in enumerate(zip(self.order_, self.estimators_, strict=True)):
            pred = m.predict(aug)
            out[:, j] = pred
            if step + 1 < len(self.order_):
                aug = np.column_stack([aug, pred])
        return out


class ClassifierChain(_ChainBase):
    """A multi-label model that arranges binary classifiers into a chain."""
    _estimator_type = "classifier"
    _requires_y = True

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), y)


class RegressorChain(_ChainBase, _Regressor):
    """A multi-target model that arranges regressors into a chain."""
