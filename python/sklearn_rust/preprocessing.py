"""Feature-wise transforms with Rust fitting and inference."""
import numbers
import sys
import warnings
from collections.abc import Iterable, Mapping, Set
from copy import copy, deepcopy

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _array, _csr_rows, _features, _input_names, _integer, _seed, _Transformer, _unpack


def _names(model: _Transformer, input_features: ArrayLike | None) -> NDArray[np.object_]:
    model._fitted()
    fitted = getattr(model, "feature_names_in_", None)
    if fitted is not None:
        if input_features is not None and not np.array_equal(input_features, fitted):
            raise ValueError("input_features does not match feature_names_in_")
        return fitted.copy()
    return _input_names(model.n_features_in_, input_features)


class _OneToOne(_Transformer):
    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Return one name per fitted column, using x0, x1, … by default."""
        return _names(self, input_features)


def _float_dtype(x):
    return x.dtype if x.dtype in (np.float16, np.float32) else np.dtype(np.float64)


class _Stateless(_OneToOne):
    _sparse_input = True
    _requires_fit = False
    copy = True  # wrappers saved before the copy option

    def fit(self, X, y=None):
        x = self._checked_matrix(X)
        if not isinstance(self.copy, (bool, np.bool_)):
            raise ValueError("copy must be boolean")
        self._settings(x)
        if hasattr(x, "tocsr"):
            # Validate CSC columns directly. Switching a tall matrix to
            # row storage would allocate an offset for each empty row.
            _features(x.T if x.format == "csc" else x)
        elif not np.isfinite(_array(x)).all():
            raise ValueError("X must be finite (no NaN or infinity)")
        return self._store(True, x)

    def transform(self, X, copy=None):
        x = self._checked_matrix(X, getattr(self, "n_features_in_", None))
        return self._transform(x, self.copy if copy is None else copy)

    def fit_transform(self, X, y=None):
        # No statistics to learn. Validate and convert the input once,
        # committing its width only after the transformation succeeds.
        x = self._checked_matrix(X)
        out = self._transform(x, self.copy)
        self._store(True, x)
        return out

    def _transform(self, x, copy):
        if not isinstance(copy, (bool, np.bool_)):
            raise ValueError("copy must be boolean")
        mode, threshold = self._settings(x)
        binary = mode == "binary"
        dtype = x.dtype if binary and x.dtype.kind in "biuf" else _float_dtype(x)
        if not hasattr(x, "tocsr"):
            # A NumPy floating scalar can select a narrower comparison
            # dtype. Even a finite integer can round to infinity there.
            values = x
            if binary and x.dtype.kind in "biu" and isinstance(self.threshold, (np.float16, np.float32)):
                with np.errstate(over="ignore"):
                    values = x.astype(self.threshold.dtype) > self.threshold
                threshold = 0.
            out = _native.row_transform(_array(values), mode, threshold).astype(dtype, copy=False)
            if not copy and x.dtype == out.dtype and x.flags.writeable:
                x[...] = out
                return x
            return out

        from scipy.sparse import csr_array, sparray  # type: ignore[import-untyped]

        # Thresholding is pointwise, so CSC can use its own compressed
        # columns as rows. Normalization must always see actual rows.
        transpose = binary and x.format == "csc"
        rows = x.T if transpose else x
        if (binary and x.dtype.kind in "iu" and x.dtype.itemsize == 8
                and threshold >= 2**53 and isinstance(self.threshold, numbers.Integral)):
            # Sparse integer comparisons use NumPy's original promotion
            # rules. At 2**53 even the next count can round to a tie in
            # float64. Pass the exact mask to Rust for checked compaction.
            rows = _csr_rows(rows)
            rows = csr_array((rows.data > self.threshold, rows.indices, rows.indptr), shape=rows.shape)
            threshold = 0.
        out = _unpack(_native.row_transform(_features(rows), mode, threshold))
        out.data = out.data.astype(dtype, copy=False)
        if isinstance(x, sparray):
            out = csr_array(out)
        if transpose:
            out = out.T
        if (not copy and x.format == out.format and x.has_canonical_format
                and x.dtype == out.dtype and x.data.flags.writeable):
            if x.nnz == out.nnz:
                x.data[...] = out.data
                return x
            # Only the binarizer can drop entries. Commit the complete
            # validated result together, including its new row boundaries.
            if x.indices.flags.writeable and x.indptr.flags.writeable:
                x.data, x.indices, x.indptr = out.data, out.indices, out.indptr
                return x
        return out


class Binarizer(_Stateless):
    """Strictly threshold values. Sparse inputs require a nonnegative threshold."""

    def __init__(self, *, threshold=0.0, copy=True):
        self.threshold = threshold
        self.copy = copy

    def _settings(self, x):
        if not isinstance(self.threshold, numbers.Real):
            raise ValueError("threshold must be a finite number")
        try:
            threshold = float(self.threshold)
        except OverflowError as exc:
            raise ValueError("threshold must be a finite number") from exc
        if not np.isfinite(threshold):
            raise ValueError("threshold must be a finite number")
        # A Python scalar compares in the array's floating precision. Keep
        # the sign of negative thresholds for the sparse rejection below.
        if x.dtype in (np.float16, np.float32) and not (threshold < 0 and hasattr(x, "tocsr")):
            dtype = np.result_type(x.dtype, self.threshold)
            if abs(threshold) <= np.finfo(dtype).max:
                threshold = float(dtype.type(threshold))
        return "binary", threshold


class Normalizer(_Stateless):
    """Scale each dense or sparse row independently, leaving zero rows unchanged."""

    def __init__(self, norm="l2", *, copy=True):
        self.norm = norm
        self.copy = copy

    def _settings(self, x):
        if self.norm not in ("l1", "l2", "max"):
            raise ValueError("norm must be 'l1', 'l2' or 'max'")
        return self.norm, 0.0


class _Extrema(_OneToOne):
    _allow_nan = True
    _narrow = False
    # Pickles before these constructor keys used a fresh, unclipped output.
    copy = True
    clip = False

    def _bounds(self):
        return (-1., 1.)

    def _learn(self, X, update):
        for key in ("clip", "copy"):
            if not isinstance(getattr(self, key), (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
        bounds = self._bounds()
        x = self._checked_matrix(X, self.n_features_in_ if update else None)
        batch = _features(x, allow_nan=True)
        batch_dtype = _float_dtype(x)
        dtype = np.result_type(self.scale_.dtype, batch_dtype) if update else batch_dtype
        if update:
            # A finite double-precision fit may be unrepresentable after
            # rounding to the batch dtype. Stage those updates privately.
            model = self._model
            # Combining duplicate sparse entries can also exceed the
            # original dtype even if every stored value was finite.
            if ((self._kind == "range" and batch_dtype != np.float64)
                    or (dtype != np.float64 and hasattr(x, "tocsr")
                        and not getattr(x, "has_canonical_format", False))):
                model = deepcopy(model)
            model.update(batch, bounds)
        else:
            model = _native.Scaler(batch, self._kind, bounds)
        try:
            with np.errstate(over="raise", invalid="raise"):
                self._stats(model.stats(), dtype, batch_dtype, bounds)
        except FloatingPointError as exc:
            raise ValueError("Unrepresentable feature scale or offset") from exc
        if not update:
            self.n_samples_seen_ = x.shape[0]
        elif hasattr(self, "n_samples_seen_"):  # legacy pickles have no count
            self.n_samples_seen_ += x.shape[0]
        return self._store(model, batch)

    def fit(self, X, y=None):
        return self._learn(X, False)

    def partial_fit(self, X, y=None):
        return self._learn(X, hasattr(self, "_model"))

    def _apply(self, X, inverse):
        model = self._fitted()
        x = self._checked_matrix(X, self.n_features_in_)
        clip = not inverse and bool(self.clip)
        bounds = self._bounds() if clip else (0., 1.)
        if hasattr(x, "tocsr"):
            if not self._sparse_input:
                raise ValueError("MinMaxScaler does not accept sparse input")
            return self._sparse(x, inverse, clip)
        dtype = _float_dtype(x)
        if dtype == np.float64 and not self._narrow:
            out = model.transform(_features(x, allow_nan=True), inverse, clip, bounds)
        else:
            # NumPy rounds *each* in-place operation to the query dtype.
            # Casting the final double alone loses e.g. a small offset.
            out = np.array(x, dtype=dtype, copy=True, order="K")
            if np.isinf(out).any():
                raise ValueError("X must not contain infinity")
            self._apply_typed(out, inverse)
            if clip:
                np.clip(out, *np.asarray(bounds, dtype=dtype), out=out)
        if not self.copy and x.dtype == out.dtype and x.flags.writeable:
            x[...] = out
            return x
        return out

    def transform(self, X):
        return self._apply(X, False)

    def inverse_transform(self, X):
        return self._apply(X, True)


class MinMaxScaler(_Extrema):
    """Map training extrema to ``feature_range``. Clipping loses outlier distances."""
    _kind = "range"
    feature_range = (0, 1)

    def __init__(self, feature_range=(0, 1), *, copy=True, clip=False):
        self.feature_range = feature_range
        self.copy = copy
        self.clip = clip

    def _bounds(self):
        bounds = self.feature_range
        if (not isinstance(bounds, tuple) or len(bounds) != 2
                or not all(isinstance(v, numbers.Real) for v in bounds)):
            raise ValueError("feature_range must be a pair of numbers in a tuple")
        try:
            lo, hi = map(float, bounds)
        except OverflowError as exc:
            raise ValueError("feature_range bounds must be finite") from exc
        if not lo < hi or not np.isfinite(hi - lo):
            raise ValueError("feature_range must have increasing bounds and finite width")
        return lo, hi

    def _stats(self, stats, dtype, batch_dtype, bounds):
        lo, hi, scale, offset = stats
        lo, hi = np.asarray(lo, dtype=dtype), np.asarray(hi, dtype=dtype)
        span = hi - lo
        if batch_dtype != np.float64:
            # Bounds are rounded in the incoming batch's dtype, before
            # earlier batches can promote the raw extrema to a wider type.
            low, high = np.asarray(bounds, dtype=batch_dtype)
            divisor = span.copy()
            divisor[divisor < 10 * np.finfo(dtype).eps] = 1
            scale = (high - low) / divisor
            if not low < high or np.any(scale == 0):
                raise ValueError("feature_range collapses at the input precision")
            offset = low - lo * scale
        self._narrow = batch_dtype != np.float64
        self.data_min_, self.data_max_, self.data_range_ = lo, hi, span
        self.scale_, self.min_ = np.asarray(scale), np.asarray(offset)

    def _apply_typed(self, out, inverse):
        if inverse:
            out -= self.min_
            out /= self.scale_
        else:
            out *= self.scale_
            out += self.min_


class MaxAbsScaler(_Extrema):
    """Preserve zero and optionally clip scaled readings to [−1, 1]."""
    _kind = "max_abs"
    _sparse_input = True

    def __init__(self, *, copy=True, clip=False):
        self.copy = copy
        self.clip = clip

    def _stats(self, stats, dtype, batch_dtype, bounds):
        maximum, scale = stats
        maximum, scale = np.asarray(maximum, dtype=dtype), np.asarray(scale, dtype=dtype)
        self._narrow = dtype != np.float64
        if self._narrow:
            scale[maximum < 10 * np.finfo(dtype).eps] = 1
        self.max_abs_, self.scale_ = maximum, scale

    def _apply_typed(self, out, inverse):
        if inverse:
            out *= self.scale_
        else:
            out /= self.scale_

    def _sparse(self, x, inverse, clip):
        from scipy.sparse import csr_array, sparray

        if self._narrow:
            out = x.astype(_float_dtype(x), copy=True).tocsr()
            out.sum_duplicates()
            if np.isinf(out.data).any():
                raise ValueError("X must not contain infinity")
            factors = self.scale_ if inverse else 1. / self.scale_
            with np.errstate(over="ignore"):
                out.data *= factors[out.indices]
            if clip:
                np.clip(out.data, -1., 1., out=out.data)
        else:
            out = _unpack(self._model.transform(_features(x, allow_nan=True), inverse, clip))
            if x.dtype == np.float32:
                with np.errstate(over="ignore"):
                    out.data = out.data.astype(np.float32)
        # Clipping can bring an overflowing intermediate back into range.
        # Reject a remaining infinity before committing to the input buffer.
        if (self._narrow or x.dtype == np.float32) and np.isinf(out.data).any():
            raise ValueError("max-abs scaling overflow")
        # Coalescing duplicates changes both positions and count. Only
        # write back when each value has exactly one original destination.
        if (not self.copy and x.format in ("csr", "csc") and x.has_canonical_format
                and x.dtype == out.dtype and x.data.flags.writeable):
            x.data[...] = out.asformat(x.format).data
            return x
        return csr_array(out) if isinstance(x, sparray) else out


class RobustScaler(_OneToOne):
    """Scale observed percentiles. Sparse training requires ``with_centering=False``."""
    _allow_nan = True
    # A legacy wrapper has the two fitted vectors but no constructor keys.
    with_centering = with_scaling = copy = True
    quantile_range = (25., 75.)
    unit_variance = False

    def __init__(self, *, with_centering=True, with_scaling=True,
                 quantile_range=(25., 75.), copy=True, unit_variance=False):
        self.with_centering = with_centering
        self.with_scaling = with_scaling
        self.quantile_range = quantile_range
        self.copy = copy
        self.unit_variance = unit_variance

    @property
    def _sparse_input(self):
        return not self.with_centering

    def fit(self, X, y=None):
        for key in ("with_centering", "with_scaling", "copy", "unit_variance"):
            if not isinstance(getattr(self, key), (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
        bounds = self.quantile_range
        if (not isinstance(bounds, tuple) or len(bounds) != 2
                or not all(isinstance(v, numbers.Real) and 0 <= v <= 100 for v in bounds)):
            raise ValueError("quantile_range must be a pair of percentages in a tuple")
        x = self._checked_matrix(X)
        sparse = hasattr(x, "tocsr")
        if sparse and self.with_centering:
            raise ValueError("Cannot center sparse matrices: use with_centering=False instead")
        # CSR of the transpose groups stored observations by feature.
        batch = _features(x.T if sparse else x, allow_nan=True)
        model = _native.Scaler.robust(batch, bool(self.with_centering), bool(self.with_scaling),
                                      bounds, bool(self.unit_variance), _float_dtype(x).itemsize)
        center, scale = model.stats()
        self.center_ = np.asarray(center, dtype=_float_dtype(x)) if self.with_centering else None
        self.scale_ = np.asarray(scale) if self.with_scaling else None
        return self._store(model, x)

    def _sparse(self, x, inverse):
        from scipy.sparse import csr_array, sparray

        # Sparse queries never subtract a median, even after a dense fit.
        columns = x.format == "csc"
        rows = x.T if columns else x
        if self.with_scaling:
            out = _unpack(self._model.transform(_features(rows, allow_nan=True), inverse, columns=columns))
            with np.errstate(over="ignore"):
                out.data = out.data.astype(_float_dtype(x), copy=False)
        else:
            out = rows.astype(_float_dtype(x), copy=True).tocsr()
            out.sum_duplicates()
        if np.isinf(out.data).any():
            raise ValueError("robust scaling overflow or infinite input")
        if (not self.copy and x.format in ("csr", "csc") and x.has_canonical_format
                and x.dtype == out.dtype and x.data.flags.writeable):
            x.data[...] = out.data
            return x
        if isinstance(x, sparray):
            out = csr_array(out)
        return out.T if columns else out

    def _apply(self, X, inverse):
        model = self._fitted()
        x = self._checked_matrix(X, self.n_features_in_)
        if self.with_scaling and self.scale_ is None:
            raise ValueError("Refit RobustScaler to enable scaling")
        if hasattr(x, "tocsr"):
            return self._sparse(x, inverse)
        if self.with_centering and self.center_ is None:
            raise ValueError("Refit RobustScaler to enable centering")
        if (_float_dtype(x) == np.float64 and self.with_scaling == (self.scale_ is not None)
                and self.with_centering == (self.center_ is not None)
                and (self.center_ is None or self.center_.dtype == np.float64)):
            out = model.transform(_features(x, allow_nan=True), inverse)
        else:
            # Preserve the fitted median's precision and round after each
            # operation on a narrow query. A final cast alone is different.
            out = np.array(x, dtype=_float_dtype(x), order="K", copy=True)
            if np.isinf(out).any():
                raise ValueError("X must not contain infinity")
            if inverse and self.with_scaling:
                out *= self.scale_
            if self.with_centering:
                op = np.add if inverse else np.subtract
                op(out, self.center_, out=out)
            if not inverse and self.with_scaling:
                out /= self.scale_
        if not self.copy and x.dtype == out.dtype and x.flags.writeable:
            if np.isinf(out).any():
                raise ValueError("robust scaling overflow")
            x[...] = out
            return x
        return out

    def transform(self, X):
        return self._apply(X, False)

    def inverse_transform(self, X):
        return self._apply(X, True)


class _Marginals(_OneToOne):
    def _finish(self, x, model):
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def _apply(self, X, inverse):
        out = _unpack(self._fitted().transform(_features(X), inverse))
        if not self.copy and isinstance(X, np.ndarray) and X.dtype.kind == "f" and X.flags.writeable:
            X[...] = out
            return X
        return out

    def transform(self, X):
        return self._apply(X, False)

    def inverse_transform(self, X):
        return self._apply(X, True)


class QuantileTransformer(_Marginals):
    """Learn empirical ranks and map them to a uniform or Gaussian marginal."""
    _sparse_input = True
    _allow_nan = True
    _params = ("n_quantiles", "output_distribution", "ignore_implicit_zeros",
               "subsample", "random_state", "copy")

    def __init__(self, *, n_quantiles=1000, output_distribution="uniform",
                 ignore_implicit_zeros=False, subsample=10_000, random_state=None, copy=True):
        self.n_quantiles, self.output_distribution = n_quantiles, output_distribution
        self.ignore_implicit_zeros, self.subsample = ignore_implicit_zeros, subsample
        self.random_state, self.copy = random_state, copy

    def fit(self, X, y=None, sample_weight=None):
        x = _features(X)
        size = None if self.subsample is None else _integer(self.subsample, "subsample", 1)
        settings = (_integer(self.n_quantiles, "n_quantiles", 1), self.output_distribution,
                    self.ignore_implicit_zeros, size, _seed(self.random_state))
        weight = None if sample_weight is None else _array(sample_weight)
        return self._finish(x, _native.Marginals.quantile(x, settings, weight))

    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, y, sample_weight).transform(X)


class PowerTransformer(_Marginals):
    """Fit Yeo-Johnson or Box-Cox exponents by profile likelihood."""
    _allow_nan = True
    _params = ("method", "standardize", "copy")

    def __init__(self, method="yeo-johnson", *, standardize=True, copy=True):
        self.method, self.standardize, self.copy = method, standardize, copy

    def fit(self, X, y=None):
        x = _features(X)
        return self._finish(x, _native.Marginals.power(x, self.method, self.standardize))


def _dtype(x, dtype=None):
    if dtype is None:
        return np.float32 if getattr(x, "dtype", None) == np.float32 else np.float64
    if dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32 or float64")
    return dtype


class _Expansion(_Transformer):
    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, y, sample_weight).transform(X)


class KBinsDiscretizer(_Expansion):
    """Discretize each column, returning sparse indicators by default."""
    _params = ("n_bins", "encode", "strategy", "quantile_method", "dtype",
               "subsample", "random_state")

    def __init__(self, n_bins=5, *, encode="onehot", strategy="quantile",
                 quantile_method="averaged_inverted_cdf", dtype=None,
                 subsample=200_000, random_state=None):
        self.n_bins, self.encode, self.strategy = n_bins, encode, strategy
        self.quantile_method, self.dtype = quantile_method, dtype
        self.subsample, self.random_state = subsample, random_state

    def fit(self, X, y=None, sample_weight=None):
        if self.encode not in ("ordinal", "onehot", "onehot-dense"):
            raise ValueError("Unknown bin encoding")
        _dtype(X, self.dtype)
        x = _features(X)
        counts = [self.n_bins] * x.shape[1] if np.isscalar(self.n_bins) else self.n_bins
        counts = [_integer(k, "n_bins", 2) for k in counts]
        size = None if self.subsample is None else _integer(self.subsample, "subsample", 1)
        settings = (self.strategy, self.quantile_method, self.encode == "ordinal",
                    size, _seed(self.random_state))
        weight = None if sample_weight is None else _array(sample_weight)
        model = _native.Expansion.bins(x, counts, settings, weight)
        edges = model.grids()
        self.bin_edges_ = np.empty(len(edges), dtype=object)
        self.bin_edges_[:] = edges
        self.n_bins_ = np.asarray([len(e) - 1 for e in edges])
        return self._store(model, x)

    def transform(self, X):
        z = _unpack(self._fitted().transform(_features(X), self.encode == "onehot"))
        return z.astype(_dtype(X, self.dtype), copy=False)

    def inverse_transform(self, X):
        return self._fitted().inverse(_features(X)).astype(_dtype(X), copy=False)

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        if self.encode == "ordinal":
            return names
        return np.asarray([f"{name}_{j}.0" for name, k in zip(names, self.n_bins_)
                           for j in range(k)], dtype=object)


class SplineTransformer(_Expansion):
    """Local B-spline features. ``knots_`` contains the extended knot vectors."""
    _params = ("n_knots", "degree", "knots", "extrapolation", "include_bias",
               "order", "handle_missing", "sparse_output")

    def __init__(self, n_knots=5, degree=3, *, knots="uniform", extrapolation="constant",
                 include_bias=True, order="C", handle_missing="error", sparse_output=False):
        self.n_knots, self.degree, self.knots = n_knots, degree, knots
        self.extrapolation, self.include_bias = extrapolation, include_bias
        self.order, self.handle_missing, self.sparse_output = order, handle_missing, sparse_output

    def fit(self, X, y=None, sample_weight=None):
        if self.order not in ("C", "F") or self.handle_missing not in ("error", "zeros"):
            raise ValueError("Invalid spline output order or missing-value policy")
        x = _features(X)
        knots = None if isinstance(self.knots, str) else _array(self.knots)
        settings = (_integer(self.n_knots, "n_knots", 2), _integer(self.degree, "degree", 0),
                    self.knots if knots is None else "explicit", self.extrapolation,
                    self.include_bias, self.handle_missing == "zeros")
        weight = None if sample_weight is None else _array(sample_weight)
        model = _native.Expansion.splines(x, settings, knots, weight)
        self.knots_, self.n_features_out_ = model.grids(), model.width()
        return self._store(model, x)

    def transform(self, X):
        z = _unpack(self._fitted().transform(_features(X), self.sparse_output))
        if self.sparse_output:
            return z.astype(_dtype(X), copy=False)
        return np.asarray(z, dtype=_dtype(X), order=self.order)

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        width = self.n_features_out_ // len(names)
        return np.asarray([f"{name}_sp_{j}" for name in names for j in range(width)], dtype=object)


def _category_key(value):
    return np.nan if isinstance(value, (float, np.floating)) and np.isnan(value) else value


def _wide_ids(values):
    # Include the endpoints: a query of 2**53 + 1 must not match a learned
    # 2**53 just because both round to the same double.
    return (values.dtype.kind in "iu" and values.itemsize >= 8 and values.size > 0
            and (int(values.max()) >= 2**53 or int(values.min()) <= -(2**53)))


def _category_codes(x, lookups):
    if x.ndim != 2 or x.shape[1] != len(lookups):
        raise ValueError("Expected one column per vocabulary")
    out = np.empty(x.shape, dtype=np.float64)
    for j, table in enumerate(lookups):
        out[:, j] = [table.get(_category_key(v), -1) for v in x[:, j]]
    return out


def _vocabulary(x, categories):
    """Map Python objects to numeric category IDs for the Rust encoder."""
    if x.ndim != 2:
        raise ValueError("Expected a two-dimensional array")
    if isinstance(categories, str):
        if categories != "auto":
            raise ValueError("Expected 'auto' or one vocabulary per feature")
        categories = []
        for column in x.T:
            values = {_category_key(v) for v in column}
            keys = sorted(v for v in values if v is not None and v is not np.nan)
            categories.append(keys + [v for v in (None, np.nan) if v in values])
    vocab = [np.asarray(col, dtype=object) for col in categories]
    tables = [{_category_key(v): i for i, v in enumerate(col)} for col in vocab]
    if any(len(table) != len(col) for table, col in zip(tables, vocab)):
        raise ValueError("Duplicate category")
    return vocab, tables


def _fold_assignments(splits, n):
    """Convert complementary validation splits to one fold ID per row."""
    ids = np.full(n, -1, dtype=np.intp)
    rows = np.arange(n)
    for f, (train, test) in enumerate(splits):
        train, test = rows[train], rows[test]
        if (not len(test) or (ids[test] != -1).any()
                or not np.array_equal(np.sort(np.r_[train, test]), rows)):
            raise ValueError("Expected complementary splits with disjoint validation rows")
        ids[test] = f
    if (ids < 0).any():
        raise ValueError("Validation folds must cover every row")
    return ids.astype(np.uintp)


class TargetEncoder(_Transformer):
    """Use cross-fitted category averages for training, full-data averages for prediction."""
    _allow_nan = True
    _requires_y = True
    _params = ("categories", "target_type", "smooth", "cv", "shuffle", "random_state")

    def __init__(self, categories="auto", target_type="auto", smooth="auto", cv=5,
                 shuffle="deprecated", random_state="deprecated"):
        self.categories, self.target_type, self.smooth = categories, target_type, smooth
        self.cv, self.shuffle, self.random_state = cv, shuffle, random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.categorical = True
        return tags

    def _fit(self, X, y, training, groups=None):
        raw = np.asarray(X) if hasattr(X, "dtype") else np.asarray(X, dtype=object)
        vocab = tables = categories = None
        # Send compact codes, not rounded identifiers, through the f64
        # binding. Keep the ordinary numeric path for small integer IDs.
        explicit = not isinstance(self.categories, str)
        wide = _wide_ids(raw) or (explicit and raw.dtype.kind in "iu"
                                  and any(_wide_ids(np.asarray(v)) for v in self.categories))
        if raw.dtype.kind in "biuf" and not wide:
            x = _array(raw)
            if np.isinf(x).any():
                raise ValueError("Infinite category")
            if explicit:
                categories = [_array(v).tolist() for v in self.categories]
            elif self.categories != "auto":
                raise ValueError("Unknown vocabulary option")
        else:
            objects = np.asarray(raw, dtype=object)
            vocab, tables = _vocabulary(objects, self.categories)
            if wide:
                if any(np.any(v[:-1] >= v[1:]) for v in vocab):
                    raise ValueError("Expected a sorted, distinct vocabulary per feature")
                if not explicit:
                    vocab = [v.astype(raw.dtype) for v in vocab]
            x = _category_codes(objects, tables)
            categories = [list(range(len(v))) for v in vocab]
        labels = np.asarray(y)
        if labels.ndim != 1:
            raise ValueError("Expected one target per row")
        classes = None
        # A Python list crossing i64::MAX can infer float64 before we ever
        # see a uint64 array. Recover integer keys from the original list.
        if (self.target_type != "continuous" and not hasattr(y, "dtype")
                and labels.dtype.kind == "f" and labels.size and labels.max() >= 2**63
                and all(isinstance(v, numbers.Integral) for v in y)):
            labels = np.asarray(y, dtype=object)
        if self.target_type != "continuous" and (labels.dtype.kind not in "biuf" or _wide_ids(labels)):
            classes, labels = np.unique(labels, return_inverse=True)
        shuffle = True if self.shuffle == "deprecated" else self.shuffle
        seed = None if self.random_state == "deprecated" else self.random_state
        smooth = None if self.smooth == "auto" else float(self.smooth)
        folds = None
        cv = 5 if self.cv is None else self.cv
        if isinstance(cv, numbers.Integral) and groups is None:
            cv = _integer(cv, "cv", 2)
        else:
            from .model_selection import _cv_splits
            if training:
                folds = _fold_assignments(_cv_splits(cv, raw, y, groups=groups), len(raw))
            cv = 2
        settings = (self.target_type, smooth, cv, shuffle, _seed(seed), training)
        model, z = _native.TargetMeans.fit(x, _array(labels), settings, categories, folds)
        self.__dict__.update(model.attributes())
        self._lookups = tables
        if vocab is not None:
            self.categories_ = vocab
        if classes is not None:
            self.classes_ = classes
        elif self.classes_ is not None:
            self.classes_ = self.classes_.astype(labels.dtype, copy=False)
        self._store(model, x)
        return z

    def fit(self, X, y):
        self._fit(X, y, False)
        return self

    def fit_transform(self, X, y, *, groups=None):
        return self._fit(X, y, True, groups)

    def transform(self, X):
        model = self._fitted()
        if self._lookups is not None:
            return model.transform(_category_codes(np.asarray(X, dtype=object), self._lookups))
        # Preserve text, None and nonrepresentable integers until the Rust
        # binding can distinguish unseen keys from numbers and learned NaNs.
        if isinstance(X, np.ndarray) and X.dtype.kind in "biuf" and not _wide_ids(X):
            return model.transform(_array(X))
        return model.transform(_to_table_list(X))

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        if self.target_type_ != "multiclass":
            return names
        return np.asarray([f"{name}_{c}" for name in names for c in self.classes_], dtype=object)


class PolynomialFeatures(_Transformer):
    """Expand monomials into a NumPy array, or CSR for sparse inputs.

    Fitting, transforming and naming use a compact plan. Read ``powers_``
    only if the dense table of exponents fits in memory.
    """
    _sparse_input = True
    _params = ("degree", "interaction_only", "include_bias", "order")

    def __init__(self, degree=2, *, interaction_only=False, include_bias=True, order="C"):
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias
        self.order = order

    def fit(self, X, y=None):
        if self.order not in ("C", "F"):
            raise ValueError("order must be 'C' or 'F'")
        x = _features(X)
        if isinstance(self.degree, tuple):
            min_deg, max_deg = int(self.degree[0]), int(self.degree[1])
        else:
            min_deg, max_deg = 0, int(self.degree)
        model = _native.Poly(x, max_deg, min_deg, bool(self.interaction_only), bool(self.include_bias))
        self.n_output_features_ = model.n_features_out()
        return self._store(model, x)

    @property
    def powers_(self):
        """Fresh exponents, one row per output and one column per input."""
        # Degrees fit in intp. Match NumPy's signed counts without a second copy.
        return self._fitted().powers().view(np.intp)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Return one name per fitted term without building ``powers_``."""
        names = None if input_features is None else _names(self, input_features).tolist()
        return np.asarray(self._fitted().feature_names(names), dtype=object)

    def transform(self, X):
        result = _unpack(self._fitted().transform(_features(X)))
        if self.order == "F" and isinstance(result, np.ndarray):
            return np.asfortranarray(result)
        return result


def _wide_id(value):
    return isinstance(value, numbers.Integral) and abs(int(value)) > 2**53


def _to_seq_list(y):
    arr = np.asarray(y)
    # NumPy wraps a generator in a scalar object array. Consume only such
    # sources, leaving arrays and objects with an array protocol intact.
    if (arr.ndim == 0 and arr.dtype.kind == "O" and arr.item() is y
            and isinstance(y, Iterable) and not isinstance(y, (Mapping, Set))):
        y = list(y)
        arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError("Expected 1D array")
    # NumPy may promote a sequence of signed and unsigned integers to f64.
    # Recover from the original values before adjacent large IDs can alias.
    if arr.dtype.kind == "f" and isinstance(y, (list, tuple)) and len(y):
        if all(isinstance(v, numbers.Integral) for v in y):
            arr = np.asarray(y, dtype=object if arr.min() < 0 else np.uint64)
        elif ((np.fmax.reduce(arr) >= 2**53 or np.fmin.reduce(arr) <= -(2**53))
              and any(map(_wide_id, y))):
            arr = np.asarray(y, dtype=object)
    return arr.tolist(), arr.dtype


def _check_table_shape(X):
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got {X.ndim}D array instead")


def _require_dense_categories(X):
    # Iterating a sparse matrix can turn an entire row into one category;
    # iterating a sparse array can instead expand every implicit zero.
    if hasattr(X, "tocsr"):
        raise TypeError("Sparse data was passed, but dense data is required. "
                        "Sparse input is supported only for inverse one-hot indicators.")


def _to_table_list(X):
    _require_dense_categories(X)
    if hasattr(X, "iloc"):
        if X.ndim != 2:
            raise ValueError(f"Expected a 2-dimensional container but got {type(X)} instead.")
        # Iterating a frame yields its column names. Convert directly to
        # objects so an adjacent float column cannot round integer IDs.
        X = X.to_numpy(dtype=object)
    if isinstance(X, np.ndarray):
        _check_table_shape(X)
        if X.dtype.kind == "c":
            raise ValueError("Complex data not supported")
        return X.tolist()
    rows = []
    for row in X:
        if (not isinstance(row, (list, tuple)) and
                (isinstance(row, (str, bytes)) or not isinstance(row, Iterable))):
            raise ValueError("Expected 2D array, got 1D array instead. Wrap each sample in a row.")
        rows.append(list(row))
    if not rows or not rows[0]:
        raise ValueError("Expected non-empty 2D array")
    return rows


class _LabelTransformer(_Transformer):
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.target_tags.one_d_labels = True
        return tags


class LabelEncoder(_LabelTransformer):
    """Encode one-dimensional targets, including single-pass iterators."""

    def _fit(self, y, transform):
        seq, dtype = _to_seq_list(y)
        model, codes = _native.LabelEnc.fit(seq, transform)
        self.classes_ = np.asarray(model.classes(), dtype=dtype)
        self._dtype = dtype
        self._model = model
        return None if codes is None else codes.view(np.intp)

    def fit(self, y):
        self._fit(y, False)
        return self

    def transform(self, y):
        seq, _ = _to_seq_list(y)
        return self._fitted().transform(seq).view(np.intp)

    def fit_transform(self, y):
        return self._fit(y, True)

    def inverse_transform(self, y):
        codes = np.asarray(y, dtype=np.uintp)
        out = self._fitted().inverse(codes)
        return np.asarray(out, dtype=self.classes_.dtype)


class LabelBinarizer(_LabelTransformer):
    """Binarize one-dimensional targets, including single-pass iterators."""
    _params = ("neg_label", "pos_label", "sparse_output")

    def __init__(self, *, neg_label=0, pos_label=1, sparse_output=False):
        self.neg_label = neg_label
        self.pos_label = pos_label
        self.sparse_output = sparse_output

    def _fit(self, y, sparse):
        seq, dtype = _to_seq_list(y)
        model, output = _native.LabelBin.fit(seq, float(self.neg_label), float(self.pos_label), sparse)
        z = _unpack(output)
        self.classes_ = np.asarray(model.classes(), dtype=dtype)
        self.y_type_ = "binary" if len(self.classes_) <= 2 else "multiclass"
        self.sparse_input_ = False
        self._model = model
        return z

    def fit(self, y):
        self._fit(y, None)
        return self

    def transform(self, y):
        seq, _ = _to_seq_list(y)
        return _unpack(self._fitted().transform(seq, bool(self.sparse_output)))

    def fit_transform(self, y):
        return self._fit(y, bool(self.sparse_output))

    def inverse_transform(self, Y, threshold=None):
        """Decode dense or sparse scores, counting absent entries as zero."""
        if not hasattr(Y, "tocsr"):
            Y = _array(Y)
            if Y.ndim == 1:
                Y = Y[:, None]
        out = self._fitted().inverse(_features(Y), None if threshold is None else float(threshold))
        return np.asarray(out, dtype=self.classes_.dtype)


class MultiLabelBinarizer(_Transformer):
    """Encode each set of labels in learned or explicitly declared column order.

    With ``classes`` set, ``fit`` leaves the input iterable untouched.
    Unknown labels are ignored with one warning per transform.
    """
    classes = None  # wrappers saved before the classes option

    def __init__(self, *, classes=None, sparse_output=False):
        self.classes = classes
        self.sparse_output = sparse_output

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.target_tags.two_d_labels = True
        return tags

    @staticmethod
    def _named_items(val):
        # A pair such as ("station", 7) is a label, not a pipeline step.
        return None

    @staticmethod
    def _transform(model, y, sparse):
        output, unknown = model.transform(y, sparse)
        if unknown:
            warnings.warn(f"unknown class(es) {sorted(unknown, key=str)} will be ignored",
                          stacklevel=3)
        return _unpack(output)

    def _fit(self, y, sparse):
        if not isinstance(self.sparse_output, (bool, np.bool_)):
            raise ValueError("sparse_output must be a boolean")
        if self.classes is None:
            model, output = _native.MultiLabelBin.fit(y, sparse)
            z = _unpack(output)
        else:
            if (isinstance(self.classes, (str, bytes, Mapping, Set))
                    or not hasattr(self.classes, "__len__")):
                raise ValueError("classes must be an ordered sequence or None")
            model = _native.MultiLabelBin.from_classes(self.classes)
            z = None if sparse is None else self._transform(model, y, sparse)
        # Construct a vector explicitly: a list of equal-length tuples must
        # not become a matrix, nor may a mixed vocabulary round large IDs.
        values = model.classes()
        limits = np.iinfo(np.intp)
        integers = all(isinstance(v, int) and limits.min <= v <= limits.max for v in values)
        classes = np.empty(len(values), dtype=int if integers else object)
        classes[:] = values
        self.classes_ = classes
        self._model = model
        return z

    def fit(self, y):
        self._fit(y, None)
        return self

    def transform(self, y):
        return self._transform(self._fitted(), y, bool(self.sparse_output))

    def fit_transform(self, y):
        return self._fit(y, bool(self.sparse_output))

    def inverse_transform(self, yt):
        model = self._fitted()
        if hasattr(yt, "tocsr") and yt.ndim == 2 and 0 in yt.shape and not yt.nnz:
            # The native CSR type requires two nonempty dimensions.
            yt = np.empty(yt.shape)
        return [tuple(r) for r in model.inverse(_features(yt))]


def _ordinal_table(X, *, numeric=True):
    # A typed matrix can cross the boundary without a Python object per
    # entry. Keep 64-bit integers on the exact mixed-category path.
    if numeric and isinstance(X, np.ndarray) and (
        X.dtype.kind == "f" and X.itemsize <= 8 or X.dtype.kind in "biu" and X.itemsize <= 4
    ):
        _check_table_shape(X)
        return _array(X)
    return _to_table_list(X)


def _category_dtype(X, values):
    # Keep object columns heterogeneous and typed arrays at their input precision.
    if isinstance(X, np.ndarray):
        return X.dtype
    inferred = np.result_type(*(np.asarray(c).dtype for c in values))
    if inferred.kind in "biuS":
        return inferred
    # A float promotion must not merge distinct integer keys in the public vocabulary.
    if inferred.kind == "f" and not any(_wide_id(v) for col in values for v in col):
        return inferred
    return np.dtype(object)


def _frame_names(X):
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    strings = [isinstance(name, str) for name in columns]
    if all(strings):
        return np.array(columns, dtype=object, copy=True)
    if any(strings):
        raise TypeError("Feature names must all be strings or all be non-strings")
    return None


class _Categorical(_Transformer):
    categories = "auto"  # wrappers saved before explicit vocabularies
    min_frequency = max_categories = None
    _frequency_enabled = False
    _allow_nan = True

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.categorical = True
        return tags

    @staticmethod
    def _named_items(val):
        # A vocabulary such as ("west", "east") is not a named estimator.
        return None

    def set_output(self, *, transform=None):
        """Choose ``"default"`` arrays or dense ``"pandas"`` frames. None keeps the setting."""
        if transform is not None:
            if transform not in ("default", "pandas"):
                raise ValueError("transform must be 'default', 'pandas' or None")
            # Also copied by sklearn.base.clone, independently of fitted state.
            self._sklearn_output_config = {"transform": transform}
        return self

    def _pandas_output(self):
        mode = getattr(self, "_sklearn_output_config", {}).get("transform")
        if mode is None:
            # Respect a caller's active config_context without making
            # scikit-learn a dependency of a NumPy-only wheel.
            get_config = getattr(sys.modules.get("sklearn"), "get_config", None)
            if get_config is not None:
                mode = get_config().get("transform_output")
        if mode in (None, "default"):
            return False
        if mode != "pandas":
            raise ValueError("Categorical encoders support 'default' and 'pandas' output")
        if getattr(self, "sparse_output", False):
            raise ValueError("Pandas output does not support sparse data. Set sparse_output=False "
                             "to output pandas dataframes or disable Pandas output with "
                             "set_output(transform='default').")
        return True

    def _as_frame(self, X, values):
        try:
            import pandas as pd  # type: ignore[import-not-found,import-untyped]
        except ImportError as exc:
            raise ImportError("Install pandas to use set_output(transform='pandas')") from exc
        index = X.index if hasattr(X, "iloc") else None
        return pd.DataFrame(values, index=index, columns=self.get_feature_names_out(), copy=False)

    def _fit_output(self, X, transform):
        names = _frame_names(X)
        frame = transform and self._pandas_output()
        # Naming a new one-hot layout can run a user callable. Publish the
        # new fit only after both the names and the frame are valid.
        fitted = copy(self) if frame else self
        result = fitted._fit(X, transform, names)
        if names is None:
            fitted.__dict__.pop("feature_names_in_", None)
        else:
            fitted.feature_names_in_ = names
        if frame:
            result = fitted._as_frame(X, result)
            self.__dict__ = fitted.__dict__
        return result

    def fit(self, X, y=None):
        self._fit_output(X, False)
        return self

    def fit_transform(self, X, y=None):
        return self._fit_output(X, True)

    def transform(self, X):
        model = self._fitted()
        frame = self._pandas_output()
        names = _frame_names(X)
        fitted = getattr(self, "feature_names_in_", None)
        if fitted is not None and names is not None:
            if not np.array_equal(names, fitted):
                raise ValueError("The feature names should match those that were passed during fit "
                                 "in the same order")
        elif fitted is not None:
            warnings.warn(f"X does not have valid feature names, but {type(self).__name__} "
                          "was fitted with feature names", stacklevel=2)
        elif names is not None:
            warnings.warn(f"X has feature names, but {type(self).__name__} "
                          "was fitted without feature names", stacklevel=2)
        values = self._encode(model, X)
        return self._as_frame(X, values) if frame else values

    def _frequency(self):
        if self.min_frequency is None and self.max_categories is None:
            return None
        count = fraction = limit = None
        if self.min_frequency is not None:
            if isinstance(self.min_frequency, numbers.Integral):
                count = _integer(self.min_frequency, "min_frequency", 1)
            elif isinstance(self.min_frequency, numbers.Real) and 0 < self.min_frequency < 1:
                fraction = float(self.min_frequency)
            else:
                raise ValueError("min_frequency must be a positive count or a fraction in (0, 1)")
        if self.max_categories is not None:
            limit = _integer(self.max_categories, "max_categories", 1)
        return count, fraction, limit

    @property
    def infrequent_categories_(self):
        """Labels sharing the last code per field, or None for an ungrouped field."""
        if not self._frequency_enabled:
            raise AttributeError("Frequency grouping was not enabled at fit")
        return [None if ids is None else levels[ids]
                for levels, ids in zip(self.categories_, self._model.infrequent_indices())]

    def _declared(self, X, table):
        if isinstance(self.categories, str) and self.categories == "auto":
            return None
        if not isinstance(self.categories, list):
            raise ValueError("categories must be 'auto' or a list of vocabularies")
        if not len(table) or len(self.categories) != len(table[0]):
            raise ValueError("Shape mismatch: if categories is an array,"
                             " it has to be of shape (n_features,).")

        infer = not isinstance(X, np.ndarray) and not hasattr(X, "iloc")
        if hasattr(X, "iloc") and getattr(X, "ndim", 0) == 2:
            dtypes = [np.asarray(X.iloc[:, i]).dtype for i in range(X.shape[1])]
        else:
            dtype = X.dtype if isinstance(X, np.ndarray) else np.asarray(table).dtype
            if (dtype.kind == "f" and infer
                    and any(_wide_id(v) for row in table for v in row)):
                dtype = np.dtype(object)
            dtypes = [dtype] * len(self.categories)

        levels = []
        for i, (column, dtype) in enumerate(zip(self.categories, dtypes)):
            # A training string can be shorter than an unobserved label.
            # Likewise a list of small numbers need not contain the widest
            # declared integer. Never round it through a float or int64.
            target = object if dtype.kind == "U" else dtype
            if infer and dtype.kind == "f" and any(map(_wide_id, column)):
                target = object
            try:
                values = np.array(column, dtype=target, copy=True)
            except OverflowError:
                if not infer or dtype.kind not in "iu":
                    raise
                values = np.array(column, dtype=object)
            if values.ndim != 1 or not values.size:
                raise ValueError(f"Expected nonempty 1D categories in column {i}")
            if values.dtype.kind == "O" and isinstance(values[0], bytes):
                first = X[0, i] if isinstance(X, np.ndarray) else table[0][i]
                raise ValueError(f"In column {i}, the predefined categories have type 'bytes'"
                                 f" which is incompatible with values of type '{type(first).__name__}'.")
            if dtype.kind in "biuf":
                if values.dtype.kind == "f" and np.isnan(values[:-1]).any():
                    raise ValueError("Nan should be the last element in user provided categories")
                if np.any(values[1:] < values[:-1]):
                    raise ValueError("Unsorted categories are not supported for numerical categories")
            levels.append(values)
        return levels

    @staticmethod
    def _levels(X, model, declared):
        if declared is not None:
            return declared
        values = model.categories()
        if hasattr(X, "iloc"):
            return [np.asarray(c, dtype=np.asarray(X.iloc[:, i]).dtype)
                    for i, c in enumerate(values)]
        dtype = _category_dtype(X, values)
        return [np.asarray(c, dtype=dtype) for c in values]


class OrdinalEncoder(_Categorical, _OneToOne):
    """Encode columns by learned order or positions in ``categories``.

    A final NaN reserves the missing code even if no training row uses it.
    An undeclared NaN follows the unknown-category policy.
    A learned None is an ordinary category, distinct from NaN.
    ``min_frequency`` and ``max_categories`` pool rare ordinary labels
    into one final code. Missing and unknown codes are separate.
    Every code must be exactly representable in the output dtype.
    """

    def __init__(self, *, categories="auto", dtype=np.float64, handle_unknown="error", unknown_value=None,
                 encoded_missing_value=np.nan, min_frequency=None, max_categories=None):
        self.categories = categories
        self.dtype = dtype
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.encoded_missing_value = encoded_missing_value
        self.min_frequency = min_frequency
        self.max_categories = max_categories

    @staticmethod
    def _code(value, name, output, wide):
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            value = int(value)
            if output.kind in "iu":
                bounds = np.iinfo(output)
                if not bounds.min <= value <= bounds.max:
                    raise OverflowError(f"{name} {value} is out of bounds for {output}")
                if abs(value) > 2**53:
                    # The native matrix is float64. Reserve an exact marker
                    # outside every integer dtype, then substitute the fitted
                    # integer only after allocating the destination array.
                    return wide.setdefault(value, -(2.**(65 + len(wide))))
            else:
                with np.errstate(over="ignore"):
                    code = output.type(value)
                if not np.isfinite(code) or int(code) != value or int(float(value)) != value:
                    raise OverflowError(f"{name} {value} cannot be represented exactly in {output}")
            return float(value)
        if isinstance(value, (float, np.floating)) and np.isnan(value):
            return np.nan
        raise ValueError(f"{name} must be an integer or np.nan")

    @staticmethod
    def _cast_codes(z, output, wide):
        if not wide:
            return z.astype(output, copy=False)
        masks = [(value, z == marker) for value, marker in wide.items()]
        for _, mask in masks:
            z[mask] = 0.
        result = z.astype(output)
        for value, mask in masks:
            result[mask] = value
        return result

    def _fit(self, X, transform, names):
        if self.handle_unknown not in ("error", "use_encoded_value"):
            raise ValueError("handle_unknown must be 'error' or 'use_encoded_value'")
        output = np.dtype(self.dtype)
        if output.kind not in "iuf":
            raise ValueError("Expected a numeric output dtype")
        wide = {}
        missing = self._code(self.encoded_missing_value, "encoded_missing_value", output, wide)
        if self.handle_unknown == "use_encoded_value":
            unk = self._code(self.unknown_value, "unknown_value", output, wide)
            if np.isnan(unk) and output.kind != "f":
                raise ValueError("The dtype parameter should be a float dtype when unknown_value=np.nan")
        else:
            if self.unknown_value is not None:
                raise ValueError("unknown_value should be None when handle_unknown='error'")
            unk = None
        frequency = self._frequency()
        table = _ordinal_table(X)
        categories = self._declared(X, table)
        model = _native.OrdinalEnc(table, unk, missing,
                                   None if categories is None else [c.tolist() for c in categories],
                                   frequency, names.tolist() if missing >= 0 and names is not None else None)
        limit = np.iinfo(output).max if output.kind in "iu" else 2**(np.finfo(output).nmant + 1)
        if model.max_code_count() - 1 > limit:
            raise OverflowError(f"Ordinary category codes cannot all be represented in {output}")
        if output.kind != "f" and np.isnan(missing) and model.has_missing():
            raise ValueError(f"There are missing values in features {model.missing_indices()}. "
                             f"For OrdinalEncoder to encode missing values with dtype: {self.dtype}, "
                             "set encoded_missing_value to an integer or use a floating dtype")
        categories = self._levels(X, model, categories)
        dtype = categories[0].dtype
        if frequency is not None and model.has_infrequent():
            dtype = np.dtype(object)
        elif any(c.dtype != dtype for c in categories):
            dtype = _category_dtype(None, categories)
        out = self._cast_codes(model.transform(table), output, wide) if transform else None
        self.categories_, self.n_features_in_ = categories, len(categories)
        self._code_dtype, self._wide_codes = output, wide
        self._numeric = isinstance(table, np.ndarray)
        self._allow_unknown = unk is not None
        self._frequency_enabled = frequency is not None
        self._dtype, self._model = dtype, model
        return out

    def _encode(self, model, X):
        table = _ordinal_table(X, numeric=self._numeric)
        return self._cast_codes(model.transform(table), getattr(self, "_code_dtype", self.dtype),
                                getattr(self, "_wide_codes", None))

    def inverse_transform(self, X):
        model = self._fitted()
        _require_dense_categories(X)
        wide = getattr(self, "_wide_codes", None)
        if wide:
            # Compare as Python integers before any float conversion, even
            # for lists containing a mix of signed and unsigned codes.
            from ._base import _label_array
            raw = _label_array(X).astype(object, copy=False)
            z = _array(raw)
            if np.any(np.abs(z) > 2.**64):
                raise ValueError("Invalid ordinal code")
            for value, marker in wide.items():
                z[raw == value] = marker
        else:
            z = _array(X)
        if z.ndim != 2 or z.shape[1] != self.n_features_in_:
            raise ValueError(f"Shape of the passed X data is not correct. Expected {self.n_features_in_} columns.")
        out = model.inverse(z)
        allow_unknown = getattr(self, "_allow_unknown", self.handle_unknown == "use_encoded_value")
        return np.asarray(out, dtype=object if allow_unknown else self._dtype)


class OneHotEncoder(_Categorical):
    """Encode categorical features as a one-hot numeric array.

    ``categories`` sets each block's order before dropping a baseline.
    Numeric arrays require increasing categories. ``dtype`` controls
    the indicators, not the fitted category labels.
    Grouping with ``min_frequency`` or ``max_categories`` happens before
    dropping. ``drop`` can also name one frequent baseline per field.
    ``feature_name_combiner`` can be a function of the input name and category.
    """
    dtype = np.float64
    feature_name_combiner = "concat"

    def __init__(self, *, categories="auto", drop=None, sparse_output=True, dtype=np.float64, handle_unknown="error",
                 min_frequency=None, max_categories=None, feature_name_combiner="concat"):
        self.categories = categories
        self.drop = drop
        self.sparse_output = sparse_output
        self.dtype = dtype
        self.handle_unknown = handle_unknown
        self.min_frequency = min_frequency
        self.max_categories = max_categories
        self.feature_name_combiner = feature_name_combiner

    @property
    def drop_idx_(self):
        """Read fitted baselines, including on wrappers saved before this attribute existed."""
        dropped = self._model.drop_indices()
        return None if dropped is None else np.asarray(dropped, dtype=object)

    def _name_combiner(self):
        if callable(self.feature_name_combiner):
            return self.feature_name_combiner
        if isinstance(self.feature_name_combiner, str) and self.feature_name_combiner == "concat":
            return lambda name, value: name + "_" + str(value)
        raise ValueError("feature_name_combiner must be 'concat' or a callable")

    def _fit(self, X, transform, names):
        self._name_combiner()
        frequency = self._frequency()
        if self.handle_unknown not in ("error", "ignore", "infrequent_if_exist", "warn"):
            raise ValueError("Invalid handle_unknown policy for OneHotEncoder")
        ignore = self.handle_unknown != "error"
        route = self.handle_unknown in ("warn", "infrequent_if_exist")
        warn = self.handle_unknown == "warn" or self.drop is not None
        drop = self.drop
        if drop is not None and not isinstance(drop, str):
            if isinstance(drop, (bytes, Set, Mapping)) or np.ndim(drop) != 1:
                raise ValueError("drop must specify one category per feature")
            drop = list(drop)
        table = _to_table_list(X)
        categories = self._declared(X, table)
        model = _native.OneHotEnc(table, drop, ignore,
                                  None if categories is None else [c.tolist() for c in categories],
                                  frequency, route)
        categories = self._levels(X, model, categories)
        out = self._transform(model, table, warn) if transform else None
        self.categories_ = categories
        self._model = model
        self._warn_unknown = warn
        self._frequency_enabled = frequency is not None
        self.n_features_in_ = len(self.categories_)
        return out

    def _output_categories(self):
        dropped = self.drop_idx_
        groups = self._model.infrequent_indices() if self._frequency_enabled else None
        for i, categories in enumerate(self.categories_):
            index = None if dropped is None else dropped[i]
            rare = None if groups is None else groups[i]
            if rare is None:
                yield categories if index is None else np.delete(categories, index)
            elif index is not None and len(rare) == len(categories):
                # All labels share one code and that code was dropped.
                yield categories[:0]
            else:
                keep = np.ones(len(categories), dtype=bool)
                keep[rare] = False
                if index is not None:
                    keep[index] = False
                yield np.concatenate((categories[keep], np.array(["infrequent_sklearn"], dtype=object)))

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Return one name per output column, excluding categories dropped at fit."""
        names = _names(self, input_features)
        combine = self._name_combiner()
        if not isinstance(combine("feature", "category"), str):
            raise TypeError("When `feature_name_combiner` is a callable, it should return a Python string.")
        return np.asarray([combine(name, value)
                           for name, levels in zip(names, self._output_categories())
                           for value in levels], dtype=object)

    def _encode(self, model, X):
        return self._transform(model, _to_table_list(X), getattr(self, "_warn_unknown", False))

    def _transform(self, model, table, warn):
        dtype = np.dtype(self.dtype)
        if dtype.kind not in "biufc" or dtype == np.float16:
            raise ValueError("Expected a numeric dtype supported by CSR indicators")
        sparse = bool(self.sparse_output) and model.n_features_out() != 0
        result, unknown, pooled = model.transform(table, sparse, warn)
        if unknown:
            msg = f"Found unknown categories in columns {unknown} during transform. "
            if not pooled:
                msg += "These unknown categories will be encoded as all zeros"
            elif len(pooled) == len(unknown):
                msg += "These unknown categories will be encoded as the infrequent category."
            else:
                zeros = sorted(set(unknown).difference(pooled))
                msg += (f"The unknown categories in columns {pooled} will be encoded as the "
                        f"infrequent category. Those in columns {zeros} will be encoded as "
                        "all zeros, because these columns have no infrequent category.")
            warnings.warn(msg, stacklevel=4)
        if self.sparse_output and not sparse:
            # Native CSR requires positive width. The zero-column dense path
            # allocates no data and still checks width and unknown values.
            from scipy.sparse import csr_matrix
            return csr_matrix(result, dtype=dtype)
        return _unpack(result).astype(dtype, copy=False)

    def inverse_transform(self, X):
        model = self._fitted()
        shape = X.shape if hasattr(X, "shape") else np.shape(X)
        if len(shape) != 2 or shape[1] != model.n_features_out():
            raise ValueError(f"Shape of the passed X data is not correct. Expected {model.n_features_out()} columns.")
        if hasattr(X, "tocsr") and X.ndim == 2 and not X.shape[1] and not X.nnz:
            X = np.empty(X.shape)
        return np.asarray(model.inverse(_features(X)), dtype=object)


class FunctionTransformer(_Transformer):
    """Apply a callable, optionally naming its output columns.

    ``feature_names_out="one-to-one"`` passes input names through. A naming
    callable receives this transformer and the input names in column order.
    """
    _requires_fit = False
    accept_sparse = False
    check_inverse = True
    feature_names_out = kw_args = inv_kw_args = None
    _params = ("func", "inverse_func", "validate", "accept_sparse", "check_inverse",
               "feature_names_out", "kw_args", "inv_kw_args")

    def __init__(self, func=None, inverse_func=None, *, validate=False, accept_sparse=False,
                 check_inverse=True, feature_names_out=None, kw_args=None, inv_kw_args=None):
        self.func = func
        self.inverse_func = inverse_func
        self.validate = validate
        self.accept_sparse = accept_sparse
        self.check_inverse = check_inverse
        self.feature_names_out = feature_names_out
        self.kw_args = kw_args
        self.inv_kw_args = inv_kw_args

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.no_validation = not self.validate
        tags.input_tags.sparse = not self.validate or self.accept_sparse
        return tags

    def _checked(self, X):
        if not self.validate:
            return X
        if hasattr(X, "tocsr"):
            if not self.accept_sparse:
                raise TypeError("Sparse input requires accept_sparse=True")
            x = X
            values = x.tocsr().data
        else:
            x = np.asarray(X)
            if x.dtype.kind == "O":
                x = _array(x)
            if x.dtype.kind not in "biuf":
                raise ValueError("Expected numeric features")
            values = x
        if x.ndim != 2 or not all(x.shape) or not np.isfinite(values).all():
            raise ValueError("Expected a nonempty, finite feature matrix")
        return x

    def _check_round_trip(self, x):
        if not hasattr(x, "shape"):
            x = np.asarray(x)
        if hasattr(x, "tocsr"):
            x = x.tocsr()
        sample = x[::max(1, x.shape[0] // 100)]
        dtype = sample.dtype if hasattr(sample, "dtype") else np.asarray(sample).dtype
        if not np.issubdtype(dtype, np.number):
            raise ValueError("check_inverse requires numeric data")
        result = self.inverse_transform(self._apply(sample))
        if hasattr(sample, "tocsr") and hasattr(result, "tocsr"):
            a, b = sample.tocsr(copy=True), result.tocsr(copy=True)
            for matrix in (a, b):
                matrix.sum_duplicates()
                matrix.eliminate_zeros()
            same = (a.shape == b.shape and np.array_equal(a.indptr, b.indptr)
                    and np.array_equal(a.indices, b.indices) and np.allclose(a.data, b.data))
        elif hasattr(sample, "tocsr") or hasattr(result, "tocsr"):
            same = False
        else:
            same = np.allclose(sample, result)
        if not same:
            warnings.warn("The provided functions are not strictly inverse of each other.", stacklevel=3)

    def fit(self, X, y=None):
        policy = self.feature_names_out
        if policy is not None and policy != "one-to-one" and not callable(policy):
            raise ValueError("Expected feature_names_out=None, 'one-to-one' or a callable")
        x = self._checked(X)
        if self.check_inverse and self.func is not None and self.inverse_func is not None:
            self._check_round_trip(x)
        if getattr(x, "ndim", None) == 2:
            self.n_features_in_ = x.shape[1]
        elif isinstance(x, (list, tuple)) and x and isinstance(x[0], (list, tuple, np.ndarray)):
            self.n_features_in_ = len(x[0])
        else:
            self.__dict__.pop("n_features_in_", None)
        columns = getattr(X, "columns", None)
        if columns is not None and all(isinstance(name, str) for name in columns):
            self.feature_names_in_ = np.asarray(columns, dtype=object)
        else:
            self.__dict__.pop("feature_names_in_", None)
        return self

    def _apply(self, x):
        return x if self.func is None else self.func(x, **(self.kw_args or {}))

    def transform(self, X):
        x = self._checked(X)
        if self.validate and hasattr(self, "n_features_in_") and x.shape[1] != self.n_features_in_:
            raise ValueError("Input width does not match the fitted transformer")
        return self._apply(x)

    def inverse_transform(self, X):
        x = self._checked(X)
        return x if self.inverse_func is None else self.inverse_func(x, **(self.inv_kw_args or {}))

    @property
    def get_feature_names_out(self):
        if self.feature_names_out is None:
            raise AttributeError("Set feature_names_out to name the transformed columns")
        return self._output_names

    def _output_names(self, input_features=None):
        if hasattr(self, "n_features_in_"):
            if hasattr(self, "feature_names_in_"):
                if input_features is not None and not np.array_equal(input_features, self.feature_names_in_):
                    raise ValueError("input_features does not match feature_names_in_")
                input_features = self.feature_names_in_
            input_features = _input_names(self.n_features_in_, input_features)
        elif input_features is not None:
            input_features = np.asarray(input_features, dtype=object)
        if callable(self.feature_names_out):
            return np.asarray(self.feature_names_out(self, input_features), dtype=object)
        if self.feature_names_out != "one-to-one":
            raise ValueError("Expected feature_names_out='one-to-one' or a callable")
        return np.asarray(input_features, dtype=object)
