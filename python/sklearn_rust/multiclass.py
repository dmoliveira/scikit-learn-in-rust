"""Multiclass meta-estimators: OneVsRest, OneVsOne, and OutputCode."""
import itertools
import numbers
import sys
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (
    _array, _Classifier, _csr_rows, _fresh_estimator, _label_array, _not_fitted, _pairwise_input_of,
    _seed, _tags_of,
)
from ._members import _ordered_map, _workers
from ._row_types import _DenseOrCSR, _Rows

_Rest = TypeVar("_Rest", bound="OneVsRestClassifier")
_Pairs = TypeVar("_Pairs", bound="OneVsOneClassifier")
_Codes = TypeVar("_Codes", bound="OutputCodeClassifier")


def _binary_response(model, x):
    """Prefer signed margins; a probability is already in the [0, 1] space."""
    try:
        return _binary_scores(model.decision_function(x), x.shape[0])
    except (AttributeError, NotImplementedError):
        return _binary_scores(_array(model.predict_proba(x))[:, 1], x.shape[0])


def _binary_scores(values, rows):
    scores = _array(values)
    if scores.shape == (rows, 1):
        scores = scores[:, 0]
    if scores.shape != (rows,):
        raise ValueError("Expected one binary score per sample")
    return scores


class _Multiclass(_Classifier):
    classes_: NDArray[Any]
    estimators_: list[Any]
    n_jobs: int | np.integer[Any] | None = None  # Default for previously saved wrappers.
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)

    def _query(self, X):
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        return self._numeric_rows(X, self.n_features_in_)


def _rest_targets(y: Any) -> Any:
    """Return a label vector, dense indicators, or canonical CSC indicators."""
    sparse = hasattr(y, "tocsr")
    if sparse:
        if y.ndim != 2 or y.shape[1] < 2:
            raise ValueError("Expected at least two sparse indicator columns")
        target = _csr_rows(y).tocsc(copy=True)
        target.sum_duplicates()
        target.eliminate_zeros()
        values = target.data
    else:
        target = _label_array(y)
        if target.ndim == 1:
            return target
        if target.ndim != 2 or target.shape[1] == 0:
            raise ValueError("Expected a vector or a nonempty indicator matrix")
        if target.shape[1] == 1:
            return target[:, 0]
        values = target
    if values.dtype.kind not in "biuf" or not np.all((values == 0) | (values == 1)):
        raise ValueError("Expected binary indicators")
    return target


class OneVsRestClassifier(_Multiclass):
    """Fit a binary model for the larger label, or one per class for multiclass.

    ``n_jobs`` bounds concurrent fits; -1 uses all CPUs. Positive ``verbose``
    reports each fitted class on stderr, or stdout from level 50.
    Margins and probabilities are available when the fitted members provide
    them. A binary tie at margin zero or probability 0.5 favors the smaller label.
    With two or more binary indicator columns, fit each label independently.
    Sparse indicators give CSR predictions. Probabilities are marginal.
    """
    verbose: int | np.integer[Any] | np.bool_ = 0
    _target_multi_output = True
    _pairwise_input = property(lambda self: _pairwise_input_of(self.estimator))

    def __init__(self, estimator: Any, *, n_jobs: int | np.integer[Any] | None = None,
                 verbose: int | np.integer[Any] | np.bool_ = 0) -> None:
        self.estimator = estimator
        self.n_jobs = n_jobs
        self.verbose = verbose

    @property
    def multilabel_(self) -> bool:
        if not hasattr(self, "estimators_"):
            raise AttributeError("OneVsRestClassifier has not been fitted")
        return getattr(self, "_multilabel", False)  # Older fits stored class labels only.

    @property
    def n_classes_(self) -> int:
        return len(self.classes_)

    def fit(self: _Rest, X: _Rows, y: _Rows) -> _Rest:
        x = self._numeric_rows(X)
        target = _rest_targets(y)
        multilabel = target.ndim == 2
        sparse = hasattr(target, "tocsc")
        if target.shape[0] != x.shape[0]:
            raise ValueError("Expected a nonempty feature matrix and one label per row")
        if not isinstance(self.verbose, (numbers.Integral, np.bool_)) or self.verbose < 0:
            raise ValueError("verbose must be a nonnegative integer or boolean")

        if multilabel:
            classes = np.arange(target.shape[1], dtype=np.intp)
        else:
            classes, codes = self._labels(target)
        # Two indicators need two models. Two class IDs need only the larger ID.
        start = int(not multilabel and len(classes) == 2)
        indices = range(start, len(classes))

        def fit_column(k):
            if sparse:
                lo, hi = target.indptr[k:k+2]
                if hi - lo in (0, x.shape[0]):
                    return _ConstantBit(int(hi > lo))
                column = np.zeros(x.shape[0], dtype=np.intp)
                column[target.indices[lo:hi]] = 1
            elif multilabel:
                column = target[:, k].astype(np.intp)
                if np.all(column == column[0]):
                    return _ConstantBit(int(column[0]))
            elif len(classes) == 1:
                return _ConstantBit(1)
            else:
                column = (codes == k).astype(np.intp)
            return _fresh_estimator(self.estimator).fit(x, column)

        def train(k):
            model = fit_column(k)
            if self.verbose:
                print(f"[OneVsRestClassifier] fitted class {k + 1 - start} of {len(indices)}",
                      file=sys.stderr if self.verbose < 50 else sys.stdout)
            return model

        estimators = _ordered_map(train, indices, _workers(self.n_jobs))
        self.classes_, self.estimators_ = classes, estimators
        self._multilabel, self._sparse_output = multilabel, sparse
        self.n_features_in_ = x.shape[1]
        return self

    def _supports(self, method):
        members = getattr(self, "estimators_", (self.estimator,))
        return all(callable(getattr(m, method, None)) for m in members)

    @property
    def decision_function(self) -> Callable[[_Rows], NDArray[np.float64]]:
        if not self._supports("decision_function"):
            raise AttributeError("The estimator does not provide decision_function")
        return self._decision_function

    @_Classifier._response_name("decision_function")
    def _decision_function(self, X: _Rows) -> NDArray[np.float64]:
        x = self._query(X)

        def margin(model):
            return _binary_scores(model.decision_function(x), x.shape[0])

        if not self.multilabel_ and len(self.classes_) == 2:
            # Older fitted wrappers also have a member for the smaller label.
            return margin(self.estimators_[-1])
        return np.column_stack([margin(m) for m in self.estimators_])

    @property
    def predict_proba(self) -> Callable[[_Rows], NDArray[Any]]:
        if not self._supports("predict_proba"):
            raise AttributeError("The estimator does not provide predict_proba")
        return self._predict_proba

    @_Classifier._response_name("predict_proba")
    def _predict_proba(self, X: _Rows) -> NDArray[Any]:
        x = self._query(X)
        if not self.multilabel_ and len(self.classes_) == 2:
            p = self.estimators_[-1].predict_proba(x)[:, 1]
            return np.column_stack((1. - p, p))
        probs = np.column_stack([m.predict_proba(x)[:, 1] for m in self.estimators_])
        if self.multilabel_:
            return probs
        denom = probs.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        return probs / denom

    def _memberships(self, x: Any) -> _DenseOrCSR:
        def positive(model):
            if callable(getattr(model, "decision_function", None)):
                return _binary_scores(model.decision_function(x), x.shape[0]) > 0.
            if callable(getattr(model, "predict_proba", None)):
                return _binary_scores(_array(model.predict_proba(x))[:, 1], x.shape[0]) > .5
            return _binary_scores(model.predict(x), x.shape[0]) > .5

        if not self._sparse_output:
            return np.column_stack([positive(m) for m in self.estimators_]).astype(np.intp)
        from scipy.sparse import csc_matrix  # type: ignore[import-untyped]
        rows: list[np.intp] = []
        offsets = [0]
        for model in self.estimators_:
            if not isinstance(model, _ConstantBit) or model.value:
                rows.extend(np.flatnonzero(positive(model)))
            offsets.append(len(rows))
        return csc_matrix((np.ones(len(rows), dtype=np.intp), rows, offsets),
                          shape=(x.shape[0], len(self.estimators_))).tocsr()

    def predict(self, X: _Rows) -> _DenseOrCSR:  # type: ignore[override]
        if getattr(self, "_multilabel", False):
            return self._memberships(self._query(X))
        if self._supports("decision_function"):
            scores = self._decision_function(X)
            if scores.ndim == 1:
                return self.classes_[(scores > 0.).astype(np.intp)]
        else:
            x = self._query(X)
            if self._supports("predict_proba"):
                scores = np.column_stack([m.predict_proba(x)[:, 1] for m in self.estimators_])
            else:
                scores = np.column_stack([m.predict(x) for m in self.estimators_])
            if len(self.classes_) == 2:
                return self.classes_[(scores[:, -1] > .5).astype(np.intp)]
        return self.classes_[scores.argmax(axis=1)]

    def score(self, X: _Rows, y: _Rows, sample_weight: ArrayLike | None = None) -> float:
        """Count a multilabel sample only when its entire label set matches."""
        from .metrics import accuracy_score
        actual = self.predict(X)
        target = _rest_targets(y)
        if target.shape != actual.shape:
            raise ValueError("Expected matching target shapes")
        if not self.multilabel_:
            return accuracy_score(target, actual, sample_weight=sample_weight)
        if hasattr(target, "tocsr") or self._sparse_output:
            from scipy.sparse import csr_matrix
            differences = csr_matrix(target) != csr_matrix(actual)
            matches = np.diff(differences.indptr) == 0
        else:
            matches = np.all(target == actual, axis=1)
        return accuracy_score(np.ones_like(matches), matches, sample_weight=sample_weight)


class OneVsOneClassifier(_Multiclass):
    """Vote in sorted pair order, with class 1 denoting the larger label.

    Each margin (or positive probability) adds confidence to the larger
    class and subtracts it from the smaller. A bounded correction breaks
    vote ties without overturning a strict lead. ``n_jobs`` bounds concurrent
    pair fits (default serial, -1 for all CPUs). For a precomputed kernel,
    ``pairwise_indices_`` records the training columns used by each pair.
    """
    _pairwise_input = property(lambda self: _pairwise_input_of(self.estimator))
    pairwise_indices_: list[NDArray[np.intp]] | None

    def __init__(self, estimator: Any, *, n_jobs: int | np.integer[Any] | None = None) -> None:
        self.estimator = estimator
        self.n_jobs = n_jobs

    def fit(self: _Pairs, X: _Rows, y: ArrayLike) -> _Pairs:
        x = self._numeric_rows(X)
        classes, codes = self._labels(y)
        if len(codes) != x.shape[0]:
            raise ValueError("Expected a feature matrix and one label per row")
        if len(classes) < 2:
            raise ValueError("OneVsOneClassifier requires at least two classes")
        pairwise = self._pairwise_input
        if pairwise and x.shape[1] != x.shape[0]:
            raise ValueError("Expected a square pairwise matrix")

        def train(pair):
            i, j = pair
            mask = (codes == i) | (codes == j)
            yb = (codes[mask] == j).astype(np.intp)
            model = _fresh_estimator(self.estimator)
            if pairwise:
                ids = np.flatnonzero(mask)
                return model.fit(x[np.ix_(ids, ids)], yb), ids
            return model.fit(x[mask], yb)

        n = len(classes)
        pairs = itertools.combinations(range(n), 2)
        estimators = _ordered_map(train, pairs, _workers(self.n_jobs), count=n * (n - 1) // 2)
        indices = None
        if pairwise:
            indices = [ids for _, ids in estimators]
            estimators = [m for m, _ in estimators]
        self.pairwise_indices_ = indices
        self.classes_, self.estimators_ = classes, estimators
        self.n_features_in_ = x.shape[1]
        return self

    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        """Adjusted votes per class, or just the larger class for binary data."""
        x = self._query(X)

        def responses():
            indices = getattr(self, "pairwise_indices_", None)
            for k, model in enumerate(self.estimators_):
                query = x if indices is None else x[:, indices[k]]
                labels = np.asarray(model.predict(query))
                if labels.shape != (x.shape[0],) or (labels.dtype.kind not in "biu"
                                                and not np.all((labels == 0) | (labels == 1))):
                    raise ValueError("Expected one binary prediction per sample")
                yield labels.astype(np.uintp, copy=False), _binary_response(model, query)

        scores = _native.pairwise_decisions(x.shape[0], len(self.classes_), responses())
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X: _Rows) -> NDArray[Any]:
        scores = self.decision_function(X)
        indices = (scores > .5).astype(np.intp) if scores.ndim == 1 else scores.argmax(axis=1)
        return self.classes_[indices]


class _ConstantBit:
    """A column shared by every code word needs no binary fit."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(np.shape(X)[0], self.value, dtype=np.intp)

    def decision_function(self, X):
        return np.broadcast_to(self.value, (np.shape(X)[0],))

    def predict_proba(self, X):
        positive = float(self.value == 1.)
        return np.broadcast_to([1. - positive, positive], (np.shape(X)[0], 2))


class OutputCodeClassifier(_Multiclass):
    """Choose the nearest code word to the continuous binary responses.

    Signed margins use {-1, 1} words; probabilities use {0, 1}. The
    number of bits is floor(code_size * number of classes). ``n_jobs``
    bounds concurrent bit fits (default serial, -1 for all CPUs).
    """

    code_book_: NDArray[np.float64]

    def __init__(self, estimator: Any, *, code_size: float = 1.5,
                 random_state: int | np.integer[Any] | np.random.RandomState | None = None,
                 n_jobs: int | np.integer[Any] | None = None) -> None:
        self.estimator = estimator
        self.code_size = code_size
        self.random_state = random_state
        self.n_jobs = n_jobs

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

    def fit(self: _Codes, X: _Rows, y: ArrayLike) -> _Codes:
        x = self._numeric_rows(X)
        classes, codes = self._labels(y)
        if len(codes) != x.shape[0]:
            raise ValueError("Expected a nonempty feature matrix and one label per row")
        workers = _workers(self.n_jobs)
        book = self._book(len(classes))

        def train(bit):
            if np.all(bit == bit[0]):
                return _ConstantBit(bit[0])
            return _fresh_estimator(self.estimator).fit(x, bit[codes].astype(np.intp))

        estimators = _ordered_map(train, book.T, workers)
        self.classes_, self.code_book_, self.estimators_ = classes, book, estimators
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X: _Rows) -> NDArray[Any]:
        x = self._query(X)
        responses = (_binary_response(model, x) for model in self.estimators_)
        return self.classes_[_native.decode_output_codes(x.shape[0], self.code_book_, responses)]
