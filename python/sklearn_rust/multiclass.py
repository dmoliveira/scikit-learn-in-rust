"""Multiclass meta-estimators: OneVsRest, OneVsOne, and OutputCode."""
import itertools
from math import comb
import numbers
import sys
from time import perf_counter
import warnings

import numpy as np

from . import _native
from ._base import (
    _array, _Classifier, _estimator_type_of, _matrix, _member_response,
    _not_fitted, _seed, _tags_of,
)
from ._members import _fresh_member, _member_jobs, _ordered_map
from .pipeline import _pairwise_input_of
from .preprocessing import LabelBinarizer, _binarizer_input


def _binary_scores(values, rows):
    scores = np.asarray(values)
    if scores.shape not in ((rows,), (rows, 1)):
        raise ValueError("Expected one binary score per sample")
    return scores


def _response_input(model, x):
    # A pipeline can scale in place even on its way to raising an unavailable
    # margin. Each callback needs the original batch. Constants read only shape.
    return x if isinstance(model, _ConstantBit) else x.copy()


def _positive_probability(model, x):
    probabilities = np.asarray(model.predict_proba(_response_input(model, x)))
    if probabilities.shape != (x.shape[0], 2):
        raise ValueError("Expected two probabilities per sample from a binary classifier")
    return probabilities[:, 1]


def _binary_response(model, x):
    """Return scores and the cutoff for the response that actually succeeded."""
    try:
        scores = model.decision_function(_response_input(model, x))
    except (AttributeError, NotImplementedError):
        return _array(_positive_probability(model, x)), .5
    return _array(_binary_scores(scores, x.shape[0])).reshape(-1), 0.


class _Multiclass(_Classifier):
    _params: tuple[str, ...] = ("estimator", "n_jobs")
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)
    n_jobs = None  # Older checkpoints were serial.

    def __init__(self, estimator, *, n_jobs=None):
        self.estimator = estimator
        self.n_jobs = n_jobs

    def _training_data(self, X, y):
        x = _matrix(X)
        classes, codes = self._labels(y)
        if 0 in x.shape or len(codes) != x.shape[0]:
            raise ValueError("Expected a nonempty feature matrix and one label per row")
        return x, classes, codes

    def _query(self, X):
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        x = _matrix(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Expected a matrix with the fitted feature count")
        return x


class _OneVs(_Multiclass):
    _pairwise_input = property(lambda self: _pairwise_input_of(self.estimator))

    @property
    def n_classes_(self):
        return len(self.classes_)


def _fit_indicator(estimator, x, targets, k):
    """Build at most one dense target vector per active worker."""
    n = x.shape[0]
    if hasattr(targets, "tocsc"):
        start, end = targets.indptr[k:k + 2]
        rows = targets.indices[start:end]
        count = len(rows)
    else:
        count = np.count_nonzero(targets[:, k])
    if count in (0, n):
        label = str(k) if count else f"not {k}"
        warnings.warn(f"Label {label} is present in all training examples.", stacklevel=2)
        return _ConstantBit(int(count != 0))
    if hasattr(targets, "tocsc"):
        column = np.zeros(n, dtype=np.intp)
        column[rows] = 1
    else:
        column = targets[:, k].astype(np.intp, copy=True)
    return _fresh_member(estimator).fit(x.copy(), column)


def _ovr_scores(model, x):
    """Choose the threshold from this response, independent of other labels."""
    kind = _estimator_type_of(model)
    if kind == "regressor" or not (hasattr(model, "decision_function") or hasattr(model, "predict_proba")):
        return _binary_scores(model.predict(x.copy()), x.shape[0]).reshape(-1), .5
    scores, threshold = _binary_response(model, x)
    return scores, threshold if kind == "classifier" else .5


def _predict_indicators(models, x, sparse):
    shape = x.shape[0], len(models)
    if sparse:
        parts, indptr = [], [0]
    else:
        output = np.empty(shape, dtype=np.intp)
    for k, model in enumerate(models):
        scores, threshold = _ovr_scores(model, x)
        if sparse:
            rows = np.flatnonzero(scores > threshold)
            parts.append(rows)
            indptr.append(indptr[-1] + len(rows))
        else:
            output[:, k] = scores > threshold
    if sparse:
        from scipy.sparse import csc_matrix  # type: ignore[import-untyped]
        data = np.ones(indptr[-1], dtype=np.intp)
        return csc_matrix((data, np.concatenate(parts), indptr), shape=shape).tocsr()
    return output


class OneVsRestClassifier(_OneVs):
    """Use one positive-class model for two labels, or one per class for more.

    A zero/one indicator matrix fits one independent model per label, even
    for two columns. Sparse training targets yield CSR predictions.
    Positive ``verbose`` reports fit time. Levels 10 and above also report
    each trained class, and levels 50 and above use stdout instead of stderr.
    """
    _params = ("estimator", "n_jobs", "verbose")
    verbose = 0  # Older checkpoints are quiet.

    def __init__(self, estimator, *, n_jobs=None, verbose=0):
        super().__init__(estimator, n_jobs=n_jobs)
        self.verbose = verbose

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags

    def fit(self, X, y):
        verbose = self.verbose
        if not isinstance(verbose, (numbers.Integral, np.bool_)) or verbose < 0:
            raise ValueError("verbose must be a nonnegative integer")
        if verbose:
            start = perf_counter()
            stream = sys.stdout if verbose >= 50 else sys.stderr
        estimator = self.estimator
        jobs = _member_jobs(self.n_jobs)
        y = _binarizer_input(y)
        binarizer = LabelBinarizer(sparse_output=True)
        multilabel = hasattr(y, "tocsr") or getattr(y, "ndim", None) == 2
        if multilabel:
            x = _matrix(X)
            if 0 in x.shape or y.ndim != 2 or y.shape[0] != x.shape[0]:
                raise ValueError("Expected one indicator row per sample")
            if hasattr(y, "tocsr"):
                y = binarizer.fit_transform(y).tocsc()
            else:
                binarizer.fit(y)
            classes = binarizer.classes_
        else:
            x, classes, codes = self._training_data(X, y)
            binarizer.fit(classes)
        if len(classes) == 1:
            warnings.warn(f"Label not {classes[0]} is present in all training examples.", stacklevel=2)
            estimators = [_ConstantBit(0)]
        else:
            # Workers build only their own target, not an n_samples × n_classes array.
            columns = (1,) if len(classes) == 2 and not multilabel else range(len(classes))

            def train(k):
                if multilabel:
                    model = _fit_indicator(estimator, x, y, k)
                else:
                    model = _fresh_member(estimator).fit(x.copy(), (codes == k).astype(np.intp))
                if verbose >= 10:
                    stream.write(f"[OneVsRestClassifier] Fitted class index {k}\n")
                return model

            estimators = _ordered_map(train, columns, jobs)
        if verbose:
            stream.write(f"[OneVsRestClassifier] Done {len(estimators)} of {len(estimators)} "
                         f"in {perf_counter() - start:.3f}s\n")
        self.label_binarizer_ = binarizer
        self.classes_, self.estimators_ = classes, estimators
        self.n_features_in_ = x.shape[1]
        return self

    @property
    def multilabel_(self):
        if hasattr(self, "estimators_") and not hasattr(self, "label_binarizer_"):
            return False  # Older fitted wrappers only accepted label vectors.
        return self.label_binarizer_.y_type_.startswith("multilabel")

    @_member_response("estimator")
    def predict_proba(self, X):
        """Return class probabilities, or independent probabilities for multilabel targets."""
        x = self._query(X)
        # A later callback can reuse the same scratch matrix. Keep only
        # the positive column before asking the next member for its scores.
        probs = np.column_stack([_positive_probability(m, x).copy() for m in self.estimators_])
        if self.multilabel_:
            return probs
        if probs.shape[1] == 1:
            return np.hstack((1. - probs, probs))
        denom = probs.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        return probs / denom

    @_member_response("estimator")
    def decision_function(self, X):
        """Return one signed margin for two classes, or a column per class."""
        x = self._query(X)
        columns = [_binary_scores(m.decision_function(_response_input(m, x)), x.shape[0]).copy()
                   for m in self.estimators_]
        return columns[0] if len(columns) == 1 else np.column_stack(columns)

    def predict(self, X):
        x = self._query(X)
        if self.multilabel_:
            return _predict_indicators(self.estimators_, x, self.label_binarizer_.sparse_input_)
        if len(self.classes_) == 1:
            return np.repeat(self.classes_, _ConstantBit._rows(x))
        if len(self.estimators_) == 1:
            scores, threshold = _ovr_scores(self.estimators_[0], x)
            return self.classes_[(scores > threshold).astype(np.intp)]
        # Strict improvement keeps the first maximum without storing every column.
        best = np.full(x.shape[0], -np.inf)
        winners = np.zeros(x.shape[0], dtype=np.intp)
        for i, model in enumerate(self.estimators_):
            scores, _ = _ovr_scores(model, x)
            winners[scores > best] = i
            np.maximum(best, scores, out=best)
        return self.classes_[winners]


class OneVsOneClassifier(_OneVs):
    """Vote in sorted pair order, with class 1 denoting the larger label.

    Each margin (or positive probability) adds confidence to the larger
    class and subtracts it from the smaller. A bounded correction breaks
    vote ties without overturning a strict lead. For a precomputed kernel
    or distance matrix, supply one query column per original training row.
    Frozen estimators keep all columns of their external reference set.
    """

    def fit(self, X, y):
        x, classes, codes = self._training_data(X, y)
        if len(classes) < 2:
            raise ValueError("OneVsOneClassifier requires at least two classes")
        estimator = self.estimator
        pairwise = _pairwise_input_of(estimator)
        if pairwise and x.shape[0] != x.shape[1]:
            raise ValueError("Expected a square pairwise matrix")

        def train(pair):
            i, j = pair
            rows = np.flatnonzero((codes == i) | (codes == j))
            yb = (codes[rows] == j).astype(np.intp)
            # A pairwise column identifies a training row, not a feature.
            subset = np.ix_(rows, rows) if pairwise else rows
            model = _fresh_member(estimator).fit(x[subset], yb)
            return (model, rows) if pairwise else model

        pairs = itertools.combinations(range(len(classes)), 2)
        estimators = _ordered_map(train, pairs, self.n_jobs, count=comb(len(classes), 2))
        indices = None
        if pairwise:
            indices = tuple(rows for _, rows in estimators)
            estimators = [model for model, _ in estimators]
        self.classes_, self.estimators_ = classes, estimators
        self.pairwise_indices_ = indices
        self.n_features_in_ = x.shape[1]
        return self

    def decision_function(self, X):
        """Adjusted votes per class, or just the larger class for binary data."""
        x = self._query(X)
        n = x.shape[0]
        indices = getattr(self, "pairwise_indices_", None)  # Older fits used all columns.

        def responses():
            for k, model in enumerate(self.estimators_):
                block = x if indices is None else x[:, indices[k]]
                # Even a precomputed slice is shared by the vote and its confidence.
                labels = np.asarray(model.predict(block.copy()))
                if labels.shape != (n,) or (labels.dtype.kind not in "biu"
                                            and not np.all((labels == 0) | (labels == 1))):
                    raise ValueError("Expected one binary prediction per sample")
                # The score callback may overwrite the model's prediction
                # buffer, even when its labels already have the native dtype.
                votes = labels.astype(np.uintp, copy=True)
                scores, _ = _binary_response(model, block)
                yield votes, scores

        scores = _native.pairwise_decisions(n, len(self.classes_), responses())
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        indices = (scores > .5).astype(np.intp) if scores.ndim == 1 else scores.argmax(axis=1)
        return self.classes_[indices]


class _ConstantBit:
    """A column shared by every code word needs no binary fit."""

    def __init__(self, value):
        self.value = value

    @staticmethod
    def _rows(X):
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        if not rows:
            raise ValueError("Constant predictions require at least one sample")
        return rows

    def predict(self, X):
        return np.full(self._rows(X), self.value, dtype=np.intp)

    def decision_function(self, X):
        return np.broadcast_to(self.value, (self._rows(X),))

    def predict_proba(self, X):
        positive = float(self.value == 1.)
        return np.broadcast_to([1. - positive, positive], (self._rows(X), 2))


class OutputCodeClassifier(_Multiclass):
    """Choose the nearest code word to the continuous binary responses.

    Signed margins use {-1, 1} words; probabilities use {0, 1}. The
    number of bits is floor(code_size * number of classes).
    """
    _params = ("estimator", "code_size", "random_state", "n_jobs")

    def __init__(self, estimator, *, code_size=1.5, random_state=None, n_jobs=None):
        super().__init__(estimator, n_jobs=n_jobs)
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
        x, classes, codes = self._training_data(X, y)
        estimator = self.estimator
        # Validate the limit before advancing a shared random stream.
        jobs = _member_jobs(self.n_jobs)
        book = self._book(len(classes))

        def train(bit):
            if np.all(bit == bit[0]):
                return _ConstantBit(bit[0])
            return _fresh_member(estimator).fit(x.copy(), bit[codes].astype(np.intp))

        estimators = _ordered_map(train, book.T, jobs)
        self.classes_, self.code_book_, self.estimators_ = classes, book, estimators
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = self._query(X)
        responses = (_binary_response(model, x)[0] for model in self.estimators_)
        return self.classes_[_native.decode_output_codes(x.shape[0], self.code_book_, responses)]
