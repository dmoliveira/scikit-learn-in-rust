"""Multioutput regression, classification, and chained predictions."""
import numpy as np

from ._base import (_array, _class_feature, _class_positions, _class_probabilities, _Classifier,
                    _Estimator, _fresh_estimator, _label_array, _label_pair, _not_fitted,
                    _Regressor, _seed)
from ._members import _fit_member


def _training(X, Y, *, classifier):
    x = _array(X)
    targets = _label_array(Y) if classifier else _array(Y)
    if x.ndim != 2 or not x.size:
        raise ValueError("Expected a nonempty feature matrix")
    if targets.ndim != 2 or not targets.shape[1] or len(targets) != len(x):
        raise ValueError("Expected a target matrix with one row per sample and at least one column")
    if not classifier and not np.isfinite(targets).all():
        raise ValueError("Expected finite regression targets")
    return x, targets


def _query(model, X):
    if not hasattr(model, "estimators_"):
        raise _not_fitted()
    x = _array(X)
    if x.ndim != 2 or x.shape[1] != model.n_features_in_:
        raise ValueError("Input width does not match the fitted model")
    return x


def _column(model, x, classes=None):
    """Validate a single prediction column before assignment or feedback."""
    values = model.predict(x)
    pred = _array(values) if classes is None else _label_array(values)
    if pred.shape == (len(x), 1):
        pred = pred[:, 0]
    if pred.shape != (len(x),):
        raise ValueError("Expected one prediction per sample from each output model")
    if classes is not None:
        return _Classifier._known_labels(pred, classes)
    if not np.isfinite(pred).all():
        raise ValueError("Expected finite regression predictions")
    return pred


class MultiOutputRegressor(_Regressor, _Estimator):
    """Multi target regression."""
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        x, targets = _training(X, y, classifier=False)
        self.estimators_ = [_fit_member(self.estimator, x, col) for col in targets.T]
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _query(self, X)
        out = np.empty((len(x), len(self.estimators_)))
        for j, model in enumerate(self.estimators_):
            out[:, j] = _column(model, x.copy(order="K"))
        return out


def _subset_accuracy(pred, y):
    actual = _label_array(y)
    if pred.shape != actual.shape or not pred.size:
        raise ValueError("Expected nonempty label matrices with matching shapes")
    return float(np.mean(np.all(np.equal(*_label_pair(pred, actual)), axis=1)))


class MultiOutputClassifier(_Estimator):
    """Multi target classification."""
    _estimator_type = "classifier"
    _requires_y = True
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, Y):
        x, targets = _training(X, Y, classifier=True)
        estimators, classes = [], []
        for col in targets.T:
            keys, _ = _Classifier._labels(col)
            model = _fit_member(self.estimator, x, col)
            _class_positions(_label_array(getattr(model, "classes_", None)), keys)
            estimators.append(model)
            classes.append(keys)
        self.estimators_, self.classes_ = estimators, classes
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _query(self, X)
        # Gather from the input vocabularies. Stacking mixed signed and
        # unsigned member predictions directly could round both columns.
        out = np.empty((len(x), len(self.estimators_)), dtype=self.classes_[0].dtype)
        for j, (model, keys) in enumerate(zip(self.estimators_, self.classes_, strict=True)):
            out[:, j] = keys[_column(model, x.copy(order="K"), keys)]
        return out

    def predict_proba(self, X):
        x = _query(self, X)
        # Each output owns its block even if a predictor reuses a scratch buffer.
        return [_class_probabilities(m, x.copy(order="K"), keys).copy()
                for m, keys in zip(self.estimators_, self.classes_, strict=True)]

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), y)


def _chain_inputs(x, order):
    # A step can center its design in place. Build the next one from the
    # original columns and only the numeric feedback saved so far.
    history = np.empty_like(x, shape=(len(x), len(order) - 1))
    for step, j in enumerate(order):
        design = np.column_stack((x, history[:, :step])) if step else x.copy(order="K")
        yield j, design, history[:, step] if step < history.shape[1] else None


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
        classifier = self._estimator_type == "classifier"
        x, targets = _training(X, Y, classifier=classifier)
        order = self._order(targets.shape[1])
        estimators, classes = [], []
        for j, design, feedback in _chain_inputs(x, order):
            target = targets[:, j]
            if classifier:
                keys, codes = _Classifier._labels(target)
                classes.append(keys)
            estimators.append(_fresh_estimator(self.base_estimator).fit(design, target.copy()))
            if feedback is not None:
                feedback[:] = _class_feature(keys, codes) if classifier else target
        # A fitted prefix cannot predict the remaining target columns.
        self.order_, self.estimators_, self.n_features_in_ = order, estimators, x.shape[1]
        if classifier:
            self.classes_ = classes
        return self

    def predict(self, X):
        x = _query(self, X)
        classifier = self._estimator_type == "classifier"
        dtype = self.classes_[0].dtype if classifier else np.float64
        out = np.empty((len(x), len(self.order_)), dtype=dtype)
        inputs = _chain_inputs(x, self.order_)
        for step, ((j, design, feedback), m) in enumerate(zip(inputs, self.estimators_, strict=True)):
            keys = self.classes_[step] if classifier else None
            pred = _column(m, design, keys)
            out[:, j] = keys[pred] if classifier else pred
            if feedback is not None:
                feedback[:] = _class_feature(keys, pred) if classifier else pred
        return out


class ClassifierChain(_ChainBase):
    """A multi-label model that arranges binary classifiers into a chain."""
    _estimator_type = "classifier"
    _requires_y = True

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), y)


class RegressorChain(_ChainBase, _Regressor):
    """A multi-target model that arranges regressors into a chain."""
