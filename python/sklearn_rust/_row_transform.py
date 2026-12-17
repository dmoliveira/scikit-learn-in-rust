"""Stateless feature transforms with optional fitted width checks."""
from copy import copy
from fractions import Fraction
import math
from numbers import Integral, Real

import numpy as np

from . import _native
from ._base import _array, _features, _unpack
from ._sparse import combine_duplicates, numeric_entries
from .preprocessing import _OneToOne


class _Stateless(_OneToOne):
    _requires_fit = False
    _sparse_input = True

    def _run(self, X, *, learn, apply):
        width = None if learn else getattr(self, "n_features_in_", None)
        values, mode, cut = self._prepare(X, width)
        result = self
        if hasattr(values, "tocsr"):
            batch = _features(values)
            if apply:
                from scipy.sparse import csr_array, sparray

                result = _unpack(_native.sparse_row_transform(batch, mode, cut))
                if isinstance(X, sparray):
                    result = csr_array(result)
                if mode == "binary" and X.format == "csc":
                    result = result.tocsc()
        else:
            batch = _array(values)
            if apply:
                result = _native.row_transform(batch, mode, cut)
            elif not np.isfinite(batch).all():
                raise ValueError("Expected a finite feature matrix")
        if learn:
            self._store(True, batch)
        return result

    def fit(self, X, y=None):
        return self._run(X, learn=True, apply=False)

    def fit_transform(self, X, y=None):
        return self._run(X, learn=True, apply=True)

    def transform(self, X):
        return self._run(X, learn=False, apply=True)


def _number(value):
    # NumPy scalars can promote the other operand before comparing,
    # including Python integers just above the consecutive double range.
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, np.floating):
        if value.dtype.itemsize > 8 and np.isfinite(value):
            return Fraction(*value.as_integer_ratio())
        return float(value)
    return value if isinstance(value, Real) else float(value)


def _threshold(value):
    if not isinstance(value, Real):
        raise ValueError("threshold must be a finite number")
    value = _number(value)
    try:
        cut = float(value)
    except OverflowError as exc:
        raise ValueError("threshold must be finite") from exc
    if not math.isfinite(cut):
        raise ValueError("threshold must be finite")
    # For binary64 readings the greatest representable cutoff <= the
    # requested threshold gives the same strict comparison on every tie.
    if cut > value:
        cut = math.nextafter(cut, -math.inf)
    return value, cut


def _bits(values, threshold, cut):
    if values.dtype.kind in "iu":
        limit = math.floor(threshold)
        bounds = np.iinfo(values.dtype)
        if limit < bounds.min or limit >= bounds.max:
            return np.full(values.shape, float(limit < bounds.min))
        return (values > values.dtype.type(limit)).astype(float)
    if values.dtype.kind == "O" or values.dtype.itemsize > 8:
        def bit(v):
            v = _number(v)
            if not math.isfinite(v):
                raise ValueError("Expected finite readings")
            return v > threshold

        return np.fromiter(map(bit, values.flat), dtype=float, count=values.size).reshape(values.shape)
    return (_array(values) > cut).astype(float)


class Binarizer(_Stateless):
    """Return one for readings strictly above the threshold. Sparse thresholds must be nonnegative."""

    def __init__(self, *, threshold=0.0):
        self.threshold = threshold

    def _prepare(self, X, width):
        threshold, cut = _threshold(self.threshold)
        large_cut = abs(threshold) >= 2**53
        if large_cut and isinstance(X, (list, tuple)):
            # A signed/unsigned join can round away the deciding bit
            # even before the call to the native binary64 kernel.
            X = np.asarray(X, dtype=object)
        x = self._checked_matrix(X, width)
        wide = ((x.dtype.kind in "iu" and x.dtype.itemsize == 8 and large_cut)
                or (x.dtype.kind == "f" and x.dtype.itemsize > 8))
        if hasattr(x, "tocsr"):
            if threshold < 0:
                raise ValueError("Sparse binarization requires a nonnegative threshold")
            if x.format not in ("csr", "csc", "coo"):
                x = x.tocoo()
            if not x.has_canonical_format:
                # Decide on the exact sum, not a rounded value which may
                # land back on the threshold. CSR then removes zero bits.
                x = combine_duplicates(x, lambda total: total > threshold,
                                       singles=lambda v: _bits(v, threshold, cut))
                return x, "binary", 0.
            if wide:
                x = copy(x)
                x.data = _bits(x.data, threshold, cut)
                return x, "binary", 0.
        elif wide or x.dtype.kind == "O":
            return _bits(x, threshold, cut), "binary", 0.
        return x, "binary", cut


class Normalizer(_Stateless):
    """Normalize dense or sparse rows independently; leave zero rows unchanged."""

    def __init__(self, norm="l2"):
        self.norm = norm

    def _prepare(self, X, width):
        norm = self.norm
        if not isinstance(norm, str) or norm not in ("l1", "l2", "max"):
            raise ValueError("norm must be 'l1', 'l2' or 'max'")
        return numeric_entries(self._checked_matrix(X, width)), norm, 0.
