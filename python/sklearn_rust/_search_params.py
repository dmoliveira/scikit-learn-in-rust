"""Route GridSearchCV and RandomizedSearchCV arguments by row, independently of kernel columns."""
import warnings
from collections.abc import Mapping
from inspect import signature

import numpy as np

from ._base import _csr_rows


def _row_count(value):
    # DOK sparse matrices also implement Mapping, but have a row axis.
    shape = getattr(value, "shape", None)
    if shape is not None:
        return shape[0] if len(shape) else None
    if isinstance(value, (str, bytes, Mapping)):
        return None
    if hasattr(value, "__len__") and hasattr(value, "__getitem__"):
        return len(value)
    return None


def _take_rows(value, rows):
    """Select positions, not index labels. A pairwise block also selects columns."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value[rows]
    if hasattr(value, "iloc"):
        if isinstance(rows, tuple):
            # np.ix_ produces two broadcastable arrays; iloc wants two vectors.
            rows = tuple(axis.ravel() for axis in rows)
        return value.iloc[rows]
    if hasattr(value, "shape"):
        return value[rows]
    if isinstance(rows, tuple):
        indices, columns = (axis.ravel() for axis in rows)
        return [[value[i][j] for j in columns] for i in indices]
    # Keep ragged sequences and mixed-type labels intact.
    indices = np.flatnonzero(rows) if rows.dtype.kind == "b" else rows
    return [value[i] for i in indices]


class _SearchParams:
    """Plan once per search; gather only the current fit or score's arguments."""

    def __init__(self, estimator, params, n):
        self.full = params.copy()
        self._rows = set()
        for key, value in params.items():
            name = key.rsplit("__", 1)[-1]
            # A separate validation set can happen to have n rows too.
            if name in ("X_val", "y_val", "sample_weight_val") or callable(value):
                continue
            if hasattr(value, "__array__") and not hasattr(value, "__getitem__"):
                value = np.asarray(value)
            size = _row_count(value)
            if size != n:
                if name == "sample_weight" and size is not None:
                    raise ValueError(f"Expected {n} rows for {key}, got {size}")
                continue
            self.full[key] = _csr_rows(value) if hasattr(value, "tocsr") else value
            self._rows.add(key)

        # A named step's weight is private to that step. Only an unprefixed
        # weight can also affect the estimator's default validation score.
        self._weighted = params.get("sample_weight") is not None
        if self._weighted and "sample_weight" not in signature(estimator.score).parameters:
            warnings.warn("The estimator's score does not support sample_weight; "
                          "validation scores will be unweighted.", UserWarning, stacklevel=4)
            self._weighted = False

    def _take(self, key, rows):
        value = self.full[key]
        return _take_rows(value, rows) if key in self._rows else value

    def fit(self, train):
        if not self._rows:
            return self.full
        return {key: self._take(key, train) for key in self.full}

    def score(self, test):
        return {"sample_weight": self._take("sample_weight", test)} if self._weighted else {}
