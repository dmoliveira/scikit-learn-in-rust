"""Multioutput regression, classification, and chained predictions."""
import numpy as np

from ._base import (
    _array, _Estimator, _fresh_estimator, _matrix, _member_response, _not_fitted, _Regressor,
    _seed, _tags_of,
)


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
    _params = ("estimator",)
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)

    def __init__(self, estimator):
        self.estimator = estimator

    def _fit_outputs(self, X, targets):
        x = _training_rows(X, targets)
        estimators = [_fresh_estimator(self.estimator).fit(x, column) for column in targets.T]
        if self._estimator_type == "classifier":
            self.classes_ = [m.classes_ for m in estimators]
        self.estimators_ = estimators
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = self._query(X)
        return np.column_stack([m.predict(x) for m in self.estimators_])


class MultiOutputRegressor(_IndependentOutputs, _Regressor):
    """Multi target regression."""

    def fit(self, X, y):
        return self._fit_outputs(X, _array(y))


def _subset_accuracy(pred, y):
    return float(np.mean(np.all(pred == np.asarray(y), axis=1)))


class MultiOutputClassifier(_IndependentOutputs):
    """Multi target classification."""
    _estimator_type = "classifier"
    _requires_y = True

    def fit(self, X, Y):
        return self._fit_outputs(X, np.asarray(Y))

    @_member_response("estimator")
    def predict_proba(self, X):
        x = self._query(X)
        return [m.predict_proba(x) for m in self.estimators_]

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), y)


def _append_column(x, column):
    if hasattr(x, "tocsr"):
        from scipy.sparse import csr_matrix, hstack  # type: ignore[import-untyped]
        return hstack([x, csr_matrix(np.asarray(column)[:, None])], format="csr")
    return np.column_stack([x, column])


class _ChainBase(_MultiOutput):
    _params = ("base_estimator", "order", "random_state")
    _sparse_input = property(lambda self: _tags_of(self.base_estimator).input_tags.sparse)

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
        y_arr = np.asarray(Y)
        x = _training_rows(X, y_arr)
        order = self._order(y_arr.shape[1])
        estimators = []
        aug = x
        for j in order:
            target = y_arr[:, j]
            estimators.append(_fresh_estimator(self.base_estimator).fit(aug, target))
            if len(estimators) < len(order):
                aug = _append_column(aug, target)
        # A fitted prefix cannot predict the remaining target columns.
        if self._estimator_type == "classifier":
            self.classes_ = [m.classes_ for m in estimators]
            self.chain_method_ = "predict"
        self.order_, self.estimators_, self.n_features_in_ = order, estimators, x.shape[1]
        return self

    def _responses(self, X, method):
        x = self._query(X)
        out = np.zeros((x.shape[0], len(self.order_)), dtype=np.float64)
        aug = x
        for step, (j, m) in enumerate(zip(self.order_, self.estimators_, strict=True)):
            response = np.asarray(getattr(m, method)(aug))
            if method == "predict_proba":
                if response.shape != (x.shape[0], 2):
                    raise ValueError("Expected probabilities for two classes per target")
                response = response[:, 1]
            out[:, j] = response
            if step + 1 < len(self.order_):
                # Later links were fitted on target labels, even when a caller
                # asks for the positive-class probability or margin.
                feature = response if method == "predict" else m.predict(aug)
                aug = _append_column(aug, feature)
        return out

    def predict(self, X):
        return self._responses(X, "predict")


class ClassifierChain(_ChainBase):
    """A multi-label model that arranges binary classifiers into a chain."""
    _estimator_type = "classifier"
    _requires_y = True

    @_member_response("base_estimator")
    def predict_proba(self, X):
        """Return each positive class probability in the original target order."""
        return self._responses(X, "predict_proba")

    def predict_log_proba(self, X):
        return np.log(self.predict_proba(X))

    @_member_response("base_estimator")
    def decision_function(self, X):
        """Return each signed margin in the original target order."""
        return self._responses(X, "decision_function")

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), y)


class RegressorChain(_ChainBase, _Regressor):
    """A multi-target model that arranges regressors into a chain."""
