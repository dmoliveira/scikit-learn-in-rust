"""Multiclass meta-estimators: OneVsRest, OneVsOne, and OutputCode."""
import itertools
import numbers
import numpy as np

from . import _native
from ._base import _array, _Classifier, _Estimator, _fresh_estimator, _not_fitted, _seed


def _binary_response(model, x):
    """Prefer signed margins; a probability is already in the [0, 1] space."""
    try:
        scores = _array(model.decision_function(x))
    except (AttributeError, NotImplementedError):
        scores = _array(model.predict_proba(x))[:, 1]
    if scores.shape == (len(x), 1):
        scores = scores[:, 0]
    if scores.shape != (len(x),):
        raise ValueError("Expected one binary score per sample")
    return scores


class OneVsRestClassifier(_Classifier, _Estimator):
    """One-vs-the-rest (OvR) multiclass strategy."""
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        x = _array(X)
        classes, codes = self._labels(y)
        if x.ndim != 2 or not x.size or len(codes) != len(x):
            raise ValueError("Expected a nonempty feature matrix and one label per row")
        estimators = [
            _fresh_estimator(self.estimator).fit(x, (codes == k).astype(np.intp))
            for k in range(len(classes))
        ]
        self.classes_, self.estimators_ = classes, estimators
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X):
        x = _array(X)
        probs = np.column_stack([m.predict_proba(x)[:, 1] for m in self.estimators_])
        denom = probs.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        return probs / denom

    def predict(self, X):
        x = _array(X)
        if hasattr(self.estimators_[0], "predict_proba"):
            scores = np.column_stack([m.predict_proba(x)[:, 1] for m in self.estimators_])
        elif hasattr(self.estimators_[0], "decision_function"):
            scores = np.column_stack([m.decision_function(x) for m in self.estimators_])
        else:
            scores = np.column_stack([m.predict(x) for m in self.estimators_])
        return self.classes_[scores.argmax(axis=1)]


class OneVsOneClassifier(_Classifier, _Estimator):
    """Vote in sorted pair order, with class 1 denoting the larger label.

    Each margin (or positive probability) adds confidence to the larger
    class and subtracts it from the smaller. A bounded correction breaks
    vote ties without overturning a strict lead.
    """
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        x = _array(X)
        classes, codes = self._labels(y)
        if x.ndim != 2 or len(codes) != len(x):
            raise ValueError("Expected a feature matrix and one label per row")
        if len(classes) < 2:
            raise ValueError("OneVsOneClassifier requires at least two classes")
        estimators = []
        for i, j in itertools.combinations(range(len(classes)), 2):
            mask = (codes == i) | (codes == j)
            yb = (codes[mask] == j).astype(np.intp)
            estimators.append(_fresh_estimator(self.estimator).fit(x[mask], yb))
        self.classes_, self.estimators_ = classes, estimators
        self.n_features_in_ = x.shape[1]
        return self

    def decision_function(self, X):
        """Adjusted votes per class, or just the larger class for binary data."""
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        x = _array(X)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Expected a matrix with the fitted feature count")

        def responses():
            for model in self.estimators_:
                labels = np.asarray(model.predict(x))
                if labels.shape != (len(x),) or (labels.dtype.kind not in "biu"
                                                and not np.all((labels == 0) | (labels == 1))):
                    raise ValueError("Expected one binary prediction per sample")
                yield labels.astype(np.uintp, copy=False), _binary_response(model, x)

        scores = _native.pairwise_decisions(len(x), len(self.classes_), responses())
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        indices = (scores > .5).astype(np.intp) if scores.ndim == 1 else scores.argmax(axis=1)
        return self.classes_[indices]


class _ConstantBit:
    """A column shared by every code word needs no binary fit."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value, dtype=np.intp)

    def decision_function(self, X):
        return np.broadcast_to(self.value, (len(X),))

    def predict_proba(self, X):
        positive = float(self.value == 1.)
        return np.broadcast_to([1. - positive, positive], (len(X), 2))


class OutputCodeClassifier(_Classifier, _Estimator):
    """Choose the nearest code word to the continuous binary responses.

    Signed margins use {-1, 1} words; probabilities use {0, 1}. The
    number of bits is floor(code_size * number of classes).
    """
    _params = ("estimator", "code_size", "random_state")

    def __init__(self, estimator, *, code_size=1.5, random_state=None):
        self.estimator = estimator
        self.code_size = code_size
        self.random_state = random_state

    def _book(self, count):
        signed = hasattr(self.estimator, "decision_function")
        if not signed and not hasattr(self.estimator, "predict_proba"):
            raise ValueError("Expected an estimator with decision_function or predict_proba")
        if not isinstance(self.code_size, numbers.Real):
            raise ValueError("Expected a numeric code_size")
        size = float(self.code_size)
        rng = self.random_state
        if rng is not None and not isinstance(rng, np.random.RandomState):
            return _native.output_code_book(count, size, signed, _seed(rng))
        # Draw directly from a shared stream, advancing by exactly one book.
        width = count * size
        if not np.isfinite(width) or not 1 <= width <= np.iinfo(np.intp).max // 8 // count:
            raise ValueError("code_size must yield a positive representable bit count")
        draws = (np.random if rng is None else rng).uniform(size=(count, int(width)))
        return np.where(draws > .5, 1., -1. if signed else 0.)

    def fit(self, X, y):
        x = _array(X)
        classes, codes = self._labels(y)
        if x.ndim != 2 or not x.size or len(codes) != len(x):
            raise ValueError("Expected a nonempty feature matrix and one label per row")
        book = self._book(len(classes))
        estimators = []
        for bit in book.T:
            if np.all(bit == bit[0]):
                estimators.append(_ConstantBit(bit[0]))
            else:
                target = bit[codes].astype(np.intp)
                estimators.append(_fresh_estimator(self.estimator).fit(x, target))
        self.classes_, self.code_book_, self.estimators_ = classes, book, estimators
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        x = _array(X)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Expected a matrix with the fitted feature count")
        responses = (_binary_response(model, x) for model in self.estimators_)
        return self.classes_[_native.decode_output_codes(len(x), self.code_book_, responses)]
