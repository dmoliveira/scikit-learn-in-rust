"""Feature-wise transforms with Rust fitting and inference."""
import numbers
import sys
import warnings
from collections.abc import Iterable, Mapping, Set
from copy import copy, deepcopy

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _check_real, _class_indices, _features, _input_names, _integer, _label_array,
                    _names, _OneToOne as _OneToOne, _seed, _Transformer, _unpack,
                    _valid_label_numbers, _wide_id)
from ._row_transform import Binarizer as Binarizer, Normalizer as Normalizer
from ._sparse import combine_duplicates, logical_entries, numeric_entries


def _float_dtype(x):
    return x.dtype if x.dtype in (np.float16, np.float32) else np.dtype(np.float64)


class _Extrema(_OneToOne):
    _allow_nan = True
    _narrow = False
    # Pickles before these constructor keys used a fresh, unclipped output.
    copy = True
    clip = False

    def _bounds(self):
        return (-1., 1.)

    def _undefined_scales(self):
        return self._fitted().undefined()

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_model" in state and "_units" not in state:
            # Early double-precision checkpoints have editable reports.
            # Later narrow checkpoints kept their typed units only there.
            if self._narrow:
                units = [self.scale_, self.min_] if self._kind == "range" else [self.scale_]
            else:
                units = self._model.stats()[-2 if self._kind == "range" else -1:]
            self._units = tuple(np.array(v) for v in units)

    def _input(self, X, width=None):
        x = self._checked_matrix(X, width)
        if not hasattr(x, "tocsr"):
            return x if _float_dtype(x) != np.float64 else _array(x)
        if not self._sparse_input:
            raise ValueError("MinMaxScaler does not accept sparse input")
        if getattr(x, "has_canonical_format", True):
            return x
        # Coalesce in full precision before learning, clipping or casting.
        # The result has no one-to-one writeback to the original entries.
        data = numeric_entries(x, allow_nan=True).tocsr(copy=True)
        data.sum_duplicates()
        with np.errstate(over="ignore"):
            return data.astype(_float_dtype(x), copy=False)

    def _learn(self, X, update, *, transform=False):
        for key in ("clip", "copy"):
            if not isinstance(getattr(self, key), (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
        bounds = self._bounds()
        x = self._input(X, self.n_features_in_ if update else None)
        batch = _features(x, allow_nan=True)
        batch_dtype = _float_dtype(x)
        dtype = np.result_type(self._units[0].dtype, batch_dtype) if update else batch_dtype
        if update:
            # A finite double-precision fit may be unrepresentable after
            # rounding to the batch dtype. Stage those updates privately.
            model = self._model
            if self._kind == "range" and batch_dtype != np.float64:
                model = deepcopy(model)
            model.update(batch, bounds)
        else:
            model = _native.Scaler(batch, self._kind, bounds)
        # A failed transform must leave the previous fit usable.
        target = copy(self) if transform else self
        try:
            with np.errstate(over="raise", invalid="raise"):
                target._stats(model.stats(), dtype, batch_dtype, bounds)
        except FloatingPointError as exc:
            raise ValueError("Unrepresentable feature scale or offset") from exc
        if not update:
            target.n_samples_seen_ = x.shape[0]
        elif hasattr(self, "n_samples_seen_"):  # legacy pickles have no count
            self.n_samples_seen_ += x.shape[0]
        target._store(model, batch)
        if transform:
            output = target._apply(x, False, batch)
            self.__dict__.update(target.__dict__)
            return output
        return self

    def fit(self, X, y=None):
        return self._learn(X, False)

    def fit_transform(self, X, y=None):
        return self._learn(X, False, transform=True)

    def partial_fit(self, X, y=None):
        return self._learn(X, hasattr(self, "_model"))

    def _apply(self, X, inverse, batch=None):
        model = self._fitted()
        x = self._input(X, self.n_features_in_) if batch is None else X
        clip = not inverse and bool(self.clip)
        bounds = self._bounds() if clip else (0., 1.)
        if hasattr(x, "tocsr"):
            return self._sparse(x, inverse, clip, batch)
        dtype = _float_dtype(x)
        if dtype == np.float64 and not self._narrow:
            if batch is None:
                batch = _features(x, allow_nan=True)
            out = model.transform(batch, inverse, clip, bounds)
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
        self._units = self.scale_.copy(), self.min_.copy()

    def _apply_typed(self, out, inverse):
        scale, offset = self._units
        if inverse:
            out -= offset
            out /= scale
        else:
            out *= scale
            out += offset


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
        self._units = (scale.copy(),)

    def _apply_typed(self, out, inverse):
        if inverse:
            out *= self._units[0]
        else:
            out /= self._units[0]

    def _sparse(self, x, inverse, clip, batch):
        from scipy.sparse import csr_array, sparray  # type: ignore[import-untyped]

        if self._narrow:
            out = x.astype(_float_dtype(x), copy=True).tocsr()
            out.sum_duplicates()
            if np.isinf(out.data).any():
                raise ValueError("X must not contain infinity")
            scale, = self._units
            factors = scale if inverse else 1. / scale
            with np.errstate(over="ignore"):
                out.data *= factors[out.indices]
            if clip:
                np.clip(out.data, -1., 1., out=out.data)
        else:
            if batch is None:
                batch = _features(x, allow_nan=True)
            out = _unpack(self._model.transform(batch, inverse, clip))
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

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_model" in state and "_units" not in state:
            # Original records always used both double-precision statistics.
            # Configurable records also report which units were fitted and
            # the precision in which to round the median.
            center, scale = self._model.stats()
            if "with_centering" not in state:
                self._units = np.asarray(center), np.asarray(scale)
            else:
                self._units = (None if self.center_ is None else np.asarray(center, dtype=self.center_.dtype),
                               None if self.scale_ is None else np.asarray(scale))

    def _undefined_scales(self):
        # Column recovery only needs the operations still enabled at query time.
        center, scale = self._units
        if self.with_centering and self.with_scaling:
            return self._fitted().undefined()
        if self.with_centering and center is not None:
            return np.isnan(center)
        if self.with_scaling and scale is not None:
            return np.isnan(scale)
        return np.zeros(self.n_features_in_, dtype=bool)

    def _learn(self, X, *, transform):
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
        batch = _features(numeric_entries(x.T, allow_nan=True) if sparse else x, allow_nan=True)
        model = _native.Scaler.robust(batch, bool(self.with_centering), bool(self.with_scaling),
                                      bounds, bool(self.unit_variance), _float_dtype(x).itemsize)
        center, scale = model.stats()
        center = np.asarray(center, dtype=_float_dtype(x)) if self.with_centering else None
        scale = np.asarray(scale) if self.with_scaling else None
        target = copy(self) if transform else self
        target._units = center, scale
        target.center_ = None if center is None else center.copy()
        target.scale_ = None if scale is None else scale.copy()
        target._store(model, x)
        if transform:
            result = target._apply(x, False)
            self.__dict__.update(target.__dict__)
            return result
        return self

    def fit(self, X, y=None):
        return self._learn(X, transform=False)

    def fit_transform(self, X, y=None):
        return self._learn(X, transform=True)

    def _sparse(self, x, inverse):
        from scipy.sparse import csr_array, sparray

        # Sparse queries never subtract a median, even after a dense fit.
        columns = x.format == "csc"
        rows = numeric_entries(x.T if columns else x, allow_nan=True)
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
        center, scale = self._units
        if self.with_scaling and scale is None:
            raise ValueError("Refit RobustScaler to enable scaling")
        if hasattr(x, "tocsr"):
            return self._sparse(x, inverse)
        if self.with_centering and center is None:
            raise ValueError("Refit RobustScaler to enable centering")
        if (_float_dtype(x) == np.float64 and self.with_scaling == (scale is not None)
                and self.with_centering == (center is not None)
                and (center is None or center.dtype == np.float64)):
            out = model.transform(_features(x, allow_nan=True), inverse)
        else:
            # Preserve the fitted median's precision and round after each
            # operation on a narrow query. A final cast alone is different.
            out = np.array(x, dtype=_float_dtype(x), order="K", copy=True)
            if np.isinf(out).any():
                raise ValueError("X must not contain infinity")
            if inverse and self.with_scaling:
                out *= scale
            if self.with_centering:
                op = np.add if inverse else np.subtract
                op(out, center, out=out)
            if not inverse and self.with_scaling:
                out /= scale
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
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    return np.nan if isinstance(value, (float, np.floating)) and np.isnan(value) else value


def _target_features(X):
    if hasattr(X, "iloc") and getattr(X, "ndim", 0) == 2:
        # np.asarray(frame, dtype=object) can first create a float matrix.
        return X.to_numpy(dtype=object)
    return np.asarray(X) if hasattr(X, "dtype") else np.asarray(X, dtype=object)


def _wide_ids(values):
    # Include the endpoints: a query of 2**53 + 1 must not match a learned
    # 2**53 just because both round to the same double.
    return (values.dtype.kind in "iu" and values.itemsize >= 8 and values.size > 0
            and (int(values.max()) >= 2**53 or int(values.min()) <= -(2**53)))


def _numeric_target_keys(raw, levels):
    """Can the numeric binding distinguish every hit from an unseen neighbor?"""
    if raw.dtype.kind not in "biuf":
        return False
    if raw.dtype.kind == "f":
        # A learned float can be the rounded image of an unseen integer.
        # Ignore NaNs in the extrema: they have their own category.
        lo = np.fmin.reduce(raw, axis=None, initial=0).item()
        hi = np.fmax.reduce(raw, axis=None, initial=0).item()
        if np.isinf(lo) or np.isinf(hi):
            raise ValueError("Infinite category")
        if raw.itemsize > 8 or lo <= -(2**53) or hi >= 2**53:
            return False
    elif _wide_ids(raw):
        return False
    return levels is None or all(c.dtype.kind != "O" and not _wide_ids(c) for c in levels)


def _target_query_key(value):
    # The numeric path only learns finite keys strictly inside ±2**53
    # and NaN. Infinity therefore always reads the full-data prior, even
    # if the declaration contains an unused row for it.
    key = _category_key(value)
    if isinstance(key, float):
        return key
    if isinstance(key, int):
        return key if abs(key) < 2**53 else np.inf
    if not isinstance(key, (numbers.Number, np.bool_)):
        return np.inf  # Don't parse text or turn None into a learned NaN.
    if isinstance(key, (complex, np.complexfloating)):
        if key.imag:
            return np.inf
        key = key.real
    try:
        proposed = float(key)
    except OverflowError:
        return np.inf
    return proposed if key == proposed else np.inf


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
    """Reduce checked, nonempty pairs to one validation ID per row."""
    def size(side):
        return np.count_nonzero(side) if side.dtype == bool else len(side)

    # n is outside the fold ID range: each successful fold claims at
    # least one previously unassigned validation row.
    ids = np.full(n, n, dtype=np.uintp)
    seen = np.empty(n, dtype=bool)
    for f, (train, test) in enumerate(splits):
        # Exactly n writes covering n rows rule out duplicates within
        # either side as well as overlap. Discard the pair after marking.
        seen.fill(False)
        seen[train] = True
        seen[test] = True
        if size(train) + size(test) != n or not seen.all() or (ids[test] != n).any():
            raise ValueError("Expected complementary splits with disjoint validation rows")
        ids[test] = f
    if (ids == n).any():
        raise ValueError("Validation folds must cover every row")
    return ids


def _plain_binary_folds(labels):
    """Match check_cv's decision on the response before binary coding."""
    if labels.dtype.kind == "O":
        # Object strings are recognized class labels. Boxed numbers are
        # not, even when the encoder can map them exactly to zero and one.
        return labels.size > 0 and not isinstance(labels[0], str)
    if labels.dtype.kind == "f":
        # The reference tests an int64 round trip in the source precision.
        # Only use that cast for routing, never for the actual class keys.
        with np.errstate(invalid="ignore", over="ignore"):
            return not np.array_equal(labels, labels.astype(np.int64).astype(labels.dtype))
    return False


def _target_folds(y, k, kind, shuffle, state, *, plain_binary):
    """Use the caller's stream directly, leaving integer-seeded folds to Rust."""
    n = len(y)
    if k > n:
        raise ValueError("Number of folds exceeds the number of samples")
    if not shuffle and state is not None:
        raise ValueError("Setting a random_state has no effect since shuffle is False")
    shared = state is None or isinstance(state, np.random.RandomState)
    if not plain_binary and not (shuffle and shared):
        return None
    if kind not in ("auto", "continuous", "binary", "multiclass"):
        raise ValueError("unknown target type")
    if not np.isfinite(y).all():
        raise ValueError("expected finite targets")
    if kind == "binary" and ((y != y.min()) & (y != y.max())).any():
        raise ValueError("expected binary targets")

    rng = np.random if state is None else state
    if not shared:
        rng = np.random.RandomState(state)
    continuous = kind == "continuous" or (kind == "auto" and not _valid_label_numbers(y, discrete=True))
    if not (continuous or plain_binary):
        from .model_selection import _stratified_test_folds
        return _stratified_test_folds(y, k, rng=rng).view(np.uintp)

    sizes = np.full(k, n // k, dtype=np.intp)
    sizes[:n % k] += 1
    blocks = np.arange(k, dtype=np.uintp).repeat(sizes)
    if not shuffle:
        return blocks
    # A custom RandomState may return duplicate positions. Leave a gap
    # visible to the native ID check rather than reading an unwritten cell.
    ids = np.full(n, n, dtype=np.uintp)
    ids[rng.permutation(n)] = blocks
    return ids


class TargetEncoder(_Transformer):
    """Use cross-fitted category averages for training, full-data averages for prediction.

    With ``smooth="auto"``, each class has its own smoothing weight.
    The columns for one multiclass feature can sum to less than one.
    """
    _allow_nan = True
    _requires_y = True
    _params = ("categories", "target_type", "smooth", "cv", "shuffle", "random_state")

    def __init__(self, categories="auto", target_type="auto", smooth="auto", cv=5,
                 shuffle="deprecated", random_state="deprecated"):
        self.categories, self.target_type, self.smooth = categories, target_type, smooth
        self.cv, self.shuffle, self.random_state = cv, shuffle, random_state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if state.get("_lookups") is not None:
            # Pickle creates a new float for NaN. Restore the canonical
            # dictionary key without trusting the editable categories_.
            self._lookups = [{_category_key(k): i for k, i in table.items()}
                             for table in state["_lookups"]]

    def _fit(self, X, y, training, groups=None):
        raw = _target_features(X)
        if raw.ndim != 2:
            raise ValueError("Expected a two-dimensional array")
        source = self.categories if isinstance(self.categories, str) else list(self.categories)
        levels = _declared_levels(source, X, raw)
        vocab = tables = categories = None
        # Send compact codes, not rounded identifiers, through the f64
        # binding. Keep the ordinary numeric path for small integer IDs.
        if _numeric_target_keys(raw, levels):
            x = _array(raw)
            if levels is not None:
                if any((v[1:] == v[:-1]).any() for v in levels):
                    raise ValueError("Expected a distinct vocabulary per feature")
                categories = [v.tolist() for v in levels]
        else:
            objects = np.asarray(raw, dtype=object)
            vocab, tables = _vocabulary(objects, "auto" if levels is None else levels)
            if levels is None and raw.dtype.kind in "iuf":
                vocab = [v.astype(raw.dtype) for v in vocab]
            x = _category_codes(objects, tables)
            categories = [list(range(len(v))) for v in vocab]
        kind = self.target_type
        labels = np.asarray(y) if kind == "continuous" else _label_array(y)
        if labels.ndim != 1:
            raise ValueError("Expected one target per row")
        # Validate before a float cast drops an imaginary part or np.unique
        # replaces a boxed nonfinite label with a finite class position.
        _check_real(labels)
        if labels.dtype.kind == "O" and not _valid_label_numbers(labels, discrete=False):
            raise ValueError("expected finite targets")
        cv = 5 if self.cv is None else self.cv
        automatic = isinstance(cv, numbers.Integral) and groups is None
        plain_binary = training and automatic and kind == "binary" and _plain_binary_folds(labels)
        classes = None
        # Preserve the native continuous-target decision for fractional
        # responses boxed with an integer too wide for float64.
        if (labels.dtype.kind == "O" and kind == "auto"
                and not _valid_label_numbers(labels, discrete=True)):
            labels = _array(labels)
        if kind != "continuous" and (labels.dtype.kind not in "biuf" or _wide_ids(labels)):
            classes, labels = np.unique(labels, return_inverse=True)
        shuffle = True if self.shuffle == "deprecated" else self.shuffle
        if not isinstance(shuffle, (bool, np.bool_)):
            raise ValueError("Expected a boolean shuffle option")
        state = None if self.random_state == "deprecated" else self.random_state
        seed = 0 if state is None or isinstance(state, np.random.RandomState) else _seed(state)
        smooth = None if self.smooth == "auto" else float(self.smooth)
        label_dtype = labels.dtype
        values = _array(labels)
        folds = None
        custom_rng = isinstance(state, np.random.RandomState) and type(state) is not np.random.RandomState
        if training and (not automatic or custom_rng):
            # Splitters, iterators and overridden shuffle methods can
            # rewrite the caller's arrays. Converted buffers already own
            # their cells; snapshot only the still-borrowed inputs.
            if np.may_share_memory(x, raw):
                x = x.copy(order="K")
            if np.may_share_memory(values, labels):
                values = values.copy()
        if automatic:
            cv = _integer(cv, "cv", 2)
            if training:
                if not x.size or len(values) != len(x) or (
                        smooth is not None and (not np.isfinite(smooth) or smooth < 0)):
                    raise ValueError("expected one target per row and nonnegative finite smoothing")
                folds = _target_folds(values, cv, kind, shuffle, state, plain_binary=plain_binary)
        else:
            if training:
                from ._members import _member_input
                from .model_selection import _checked_pairs
                if hasattr(cv, "split"):
                    raw, y, groups = raw.copy(order="K"), _member_input(y), _member_input(groups)
                folds = _fold_assignments(_checked_pairs(cv, raw, y, groups), len(x))
            cv = 2
        settings = (kind, smooth, cv, shuffle, seed, training)
        model, z = _native.TargetMeans.fit(x, values, settings, categories, folds)
        attrs = model.attributes()
        if vocab is not None:
            attrs["categories_"] = vocab
        if classes is not None:
            attrs["classes_"] = classes
        elif attrs["classes_"] is not None:
            attrs["classes_"] = attrs["classes_"].astype(label_dtype, copy=False)
        # The native class positions can stand for arbitrary Python labels.
        # Keep that axis with the fit, independently of the public reports.
        axis = attrs["classes_"].copy() if attrs["target_type_"] == "multiclass" else None
        self.__dict__.update(attrs, _model=model, _lookups=tables, n_features_in_=x.shape[1],
                             _target_axis=(x.shape[1], axis))
        return z

    def fit(self, X, y):
        self._fit(X, y, False)
        return self

    def fit_transform(self, X, y, *, groups=None):
        return self._fit(X, y, True, groups)

    def transform(self, X):
        model = self._fitted()
        raw = _target_features(X)
        if self._lookups is not None:
            return model.transform(_category_codes(raw, self._lookups))
        # Rounding a 64-bit integer can only reach another unobserved
        # key. Mixed cells need an identity check *before* conversion.
        if raw.dtype.kind in "biuf" and raw.itemsize <= 8:
            return model.transform(_array(raw))
        keys = np.fromiter(map(_target_query_key, raw.flat), dtype=np.float64, count=raw.size)
        return model.transform(keys.reshape(raw.shape))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        width, axis = self._target_axis
        names = _input_names(width, input_features)
        if axis is None:
            return names
        return np.asarray([f"{name}_{c}" for name in names for c in axis], dtype=object)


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


def _to_seq_list(y):
    arr = _label_array(y)
    # NumPy wraps a generator in a scalar object array. Consume only such
    # sources, leaving arrays and objects with an array protocol intact.
    if (arr.ndim == 0 and arr.dtype.kind == "O" and arr.item() is y
            and isinstance(y, Iterable) and not isinstance(y, (Mapping, Set))):
        arr = _label_array(list(y))
    if arr.ndim != 1:
        raise ValueError("Expected 1D array")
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


class LabelEncoder(_Transformer):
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
        model = self._fitted()
        codes = _label_array(y)
        if codes.ndim != 1:
            raise ValueError("Expected a vector of class indices")
        # Boolean codes here mean 0 and 1, never a row mask. [] infers float.
        if not codes.size or codes.dtype.kind == "b":
            codes = codes.astype(np.intp)
        out = model.inverse(_class_indices(codes, len(self.classes_)).view(np.uintp))
        return np.asarray(out, dtype=self.classes_.dtype)


class LabelBinarizer(_Transformer):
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


def _indicator_bit(value):
    # Even correctly rounding the final sum could turn 1 + a tiny tail into 1.
    if value not in (0, 1):
        raise ValueError("Expected zero or one per indicator")
    return int(value)


def _object_indicators(x):
    """Check before narrowing exact numbers or parsing a mixed text stack."""
    from decimal import Decimal, InvalidOperation

    def bit(value):
        if isinstance(value, bytes):
            value = value.decode("ascii")
        if isinstance(value, str):
            # NumPy can promote a whole stack to strings when another
            # branch passes through a column of text.
            if value in ("False", "0j"):
                return 0.
            if value in ("True", "(1+0j)"):
                return 1.
            try:
                value = Decimal(value)
            except InvalidOperation as exc:
                raise ValueError("Expected a numeric indicator") from exc
        if isinstance(value, (complex, np.complexfloating)) and value.imag:
            raise ValueError("Expected real indicators")
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError("Expected finite indicators")
        if isinstance(value, (numbers.Number, np.bool_)):
            if value == 0:
                return 0.
            if value == 1:
                return 1.
        raise ValueError("Expected zero or one per indicator")

    return np.fromiter(map(bit, x.flat), dtype=np.float64, count=x.size).reshape(x.shape)


def _indicator_input(X):
    """Only real 0 and 1 can denote indicators, even in complex storage."""
    sparse = hasattr(X, "tocsr")
    x = X if sparse else np.asarray(X)
    if sparse:
        if x.ndim != 2:
            raise ValueError("Expected a two-dimensional sparse input")
        if not hasattr(x, "has_canonical_format"):
            x = x.tocsr()
        # A sum of ordinary bits can only be 0, 1 or too large. No
        # cancellation is possible, so use the normal CSR path for those.
        if not x.has_canonical_format and np.any((x.data != 0) & (x.data != 1)):
            x = combine_duplicates(x, _indicator_bit)
    elif x.dtype.kind in "OUS":
        x = _object_indicators(x)
    if x.dtype.kind == "c":
        if np.any((x.data if sparse else x).imag):
            raise ValueError("Expected real indicators")
        x = x.real
    if x.dtype.kind == "f" and x.dtype.itemsize > 8:
        values = x.data if sparse else x
        if np.any((values != 0) & (values != 1)):
            raise ValueError("Expected zero or one per indicator")
    return _features(x)


class MultiLabelBinarizer(_Transformer):
    """Encode sets of labels in sorted or explicitly declared class order.

    With ``classes`` supplied, fit leaves the row stream untouched. Repeated
    labels count once, unknown labels are ignored with one warning per
    transform, and empty rows are kept.
    """
    _params = ("classes", "sparse_output")
    classes = None  # Earlier fitted objects always learned a sorted axis.

    def __init__(self, *, classes=None, sparse_output=False):
        self.classes = classes
        self.sparse_output = sparse_output

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.target_tags.two_d_labels = True
        return tags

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
                    or not isinstance(self.classes, Iterable) or not hasattr(self.classes, "__len__")
                    or getattr(self.classes, "ndim", 1) != 1):
                raise ValueError("Expected a one-dimensional sequence of classes")
            try:
                model = _native.MultiLabelBin.from_classes(self.classes)
            except TypeError as exc:
                raise ValueError("Expected scalar or tuple classes") from exc
            z = None if sparse is None else self._transform(model, y, sparse)
        # Construct a vector explicitly: a list of equal-length tuples must
        # not become a matrix, nor may a mixed vocabulary round large IDs.
        values = model.classes()
        limits = np.iinfo(np.intp)
        # bool compares like int but must decode to the fitted representative.
        integers = all(type(v) is int and limits.min <= v <= limits.max for v in values)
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
        return [tuple(r) for r in model.inverse(_indicator_input(yt))]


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
    columns = [_label_array(c).dtype for c in values]
    inferred = np.result_type(*columns)
    # Separate byte and numeric fields can each be lossless but have a
    # common byte dtype that would stringify the numeric categories.
    if inferred.kind == "S" and any(c.kind != "S" for c in columns):
        return np.dtype(object)
    # Booleans compare like 0 and 1, but the fitted representatives must
    # still appear as False and True in names, vocabularies and inverses.
    if inferred.kind in "iuf" and any(isinstance(v, (bool, np.bool_)) for col in values for v in col):
        return np.dtype(object)
    if inferred.kind in "biuS":
        return inferred
    # A float promotion must not merge distinct integer keys in the public vocabulary.
    if inferred.kind == "f" and not any(_wide_id(v) for col in values for v in col):
        return inferred
    return np.dtype(object)


def _declared_column(column, dtype, i):
    """Use training storage only when it can also hold the absent categories."""
    if isinstance(column, np.ndarray) and column.dtype == dtype and dtype.kind in "biufS":
        values = column.copy()
    else:
        # Do not let NumPy infer a common type for the proposed keys first.
        values = np.array(column, dtype=object, copy=True)
    if values.ndim != 1 or not values.size:
        raise ValueError(f"Expected nonempty 1D categories in column {i}")
    if values.dtype.kind != "O":
        return values
    # NumPy comparisons can promote an integer to a rounded float even
    # inside an object array. Compare the original Python scalars instead.
    kinds = set(map(type, values))
    if any(issubclass(t, np.generic) for t in kinds):
        values[:] = [v.item() if isinstance(v, np.generic) else v for v in values]
        kinds = set(map(type, values))
    if dtype.kind == "S":
        # A text declaration for a bytes array names the encoded bytes.
        for j, v in enumerate(values):
            if isinstance(v, str):
                values[j] = v.encode("ascii")
        if all(isinstance(v, bytes) and len(v) <= dtype.itemsize and not v.endswith(b"\0")
               for v in values):
            return values.astype(dtype)
    elif dtype.kind == "b" and kinds == {bool}:
        return values.astype(dtype)
    elif dtype.kind in "iu" and kinds == {int}:
        info = np.iinfo(dtype)
        if info.min <= values.min() and values.max() <= info.max:
            return values.astype(dtype)
    elif dtype.kind == "f" and kinds <= {float, int, bool, type(None)}:
        # Float declarations follow the column precision. Integer IDs must
        # survive that conversion exactly, including above 2**53.
        with np.errstate(over="ignore"):
            try:
                proposed = values.astype(dtype)
            except OverflowError:
                # Python integers can exceed even float64. Only floating
                # cells need a proposed value in the object fallback below.
                proposed = np.array([v if type(v) is float else np.nan for v in values], dtype=dtype)
        if kinds == {float} and not np.isinf(proposed).any():
            return proposed
        if kinds <= {float, int} and all(v == w or (type(v) is float and not np.isinf(w))
                                         for v, w in zip(values, proposed.tolist())):
            return proposed
        # Keep literal booleans, None and wide IDs in object storage,
        # but still compare floats at the training column's precision.
        values[:] = [w if type(v) is float and not np.isinf(w) else v
                     for v, w in zip(values, proposed.tolist())]
    return values


def _training_dtypes(X, table):
    if hasattr(X, "iloc") and getattr(X, "ndim", 0) == 2:
        return [np.asarray(X.iloc[:, i]).dtype for i in range(X.shape[1])]
    dtype = X.dtype if isinstance(X, np.ndarray) else _label_array(table).dtype
    return [dtype] * len(table[0])


def _declared_levels(categories, X, table):
    if isinstance(categories, str) and categories == "auto":
        return None
    if not isinstance(categories, list):
        raise ValueError("categories must be 'auto' or a list of vocabularies")
    if not len(table) or len(categories) != len(table[0]):
        raise ValueError("Shape mismatch: if categories is an array,"
                         " it has to be of shape (n_features,).")

    levels = []
    for i, (column, dtype) in enumerate(zip(categories, _training_dtypes(X, table))):
        values = _declared_column(column, dtype, i)
        if dtype.kind == "U" and isinstance(values[0], bytes):
            first = X[0, i] if isinstance(X, np.ndarray) else table[0][i]
            raise ValueError(f"In column {i}, the predefined categories have type 'bytes'"
                             f" which is incompatible with values of type '{type(first).__name__}'.")
        if dtype.kind in "biuf":
            if values.dtype.kind == "O":
                numeric = [v for v in values if v is not None]
                if any(not isinstance(v, (int, float)) for v in numeric):
                    raise TypeError(f"Expected numeric categories in column {i}")
                misplaced = any(v != v for v in values[:-1])
                unsorted = any(a > b for a, b in zip(numeric, numeric[1:]))
            else:
                misplaced = values.dtype.kind == "f" and np.isnan(values[:-1]).any()
                unsorted = np.any(values[1:] < values[:-1])
            if misplaced:
                raise ValueError("Nan should be the last element in user provided categories")
            if unsorted:
                raise ValueError("Unsorted categories are not supported for numerical categories")
        levels.append(values)
    return levels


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

    def _fitted_levels(self, model):
        # Rebuild typed keys from the same fitted model as the drop and
        # grouping positions, without keeping a second copy of the keys.
        dtypes = getattr(self, "_category_dtypes", None)
        if dtypes is None:  # Older wrappers stored precision only on the report.
            dtypes = tuple(c.dtype for c in self.categories_)
        for values, dtype in zip(model.categories(), dtypes):
            yield np.asarray(values, dtype=dtype)

    @property
    def infrequent_categories_(self):
        """Labels sharing the last code per field, or None for an ungrouped field."""
        if not self._frequency_enabled:
            raise AttributeError("Frequency grouping was not enabled at fit")
        model = self._fitted()
        return [None if ids is None else levels[ids]
                for levels, ids in zip(self._fitted_levels(model), model.infrequent_indices())]

    @staticmethod
    def _levels(X, model, declared):
        if declared is not None:
            return declared
        values = model.categories()
        if hasattr(X, "iloc") and hasattr(X, "dtypes"):
            # The object table protects each field from its neighbors.
            # Restore native numeric scalar types independently for reports
            # and naming callbacks; extension dtypes need object storage.
            return [np.asarray(c, dtype=d if isinstance(d, np.dtype) and d.kind in "biuf" else object)
                    for c, d in zip(values, X.dtypes, strict=True)]
        dtype = _category_dtype(X, values)
        return [np.asarray(c, dtype=dtype) for c in values]


class OrdinalEncoder(_Categorical, _OneToOne):
    """Encode columns by learned order or positions in ``categories``.

    A final NaN reserves the missing code even if no training row uses it.
    An undeclared NaN follows the unknown-category policy.
    A learned None is an ordinary category, distinct from NaN.
    ``min_frequency`` and ``max_categories`` pool rare ordinary labels
    into one final code. Missing and unknown codes are separate.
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
    def _code(value, name):
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            key = int(value)
            try:
                code = float(key)
            except OverflowError as exc:
                raise ValueError(f"{name} exceeds the native code range") from exc
            if code != key:
                raise ValueError(f"{name} must be exactly representable as a native float64 code")
            return code
        if isinstance(value, (float, np.floating)) and np.isnan(value):
            return np.nan
        raise ValueError(f"{name} must be an integer or np.nan")

    def _output_dtype(self, model):
        output = np.dtype(self.dtype)
        if output.kind not in "iuf":
            raise ValueError("Expected a numeric output dtype")
        if output.kind == "f" and output.itemsize >= 8:
            return output  # Every native code is already a float64.
        count, unknown, missing = model.code_domain()
        # Consecutive integers stop at 2**precision, inclusive. Larger
        # isolated integers can still be exact as reserved codes.
        floating = output.kind == "f"
        info = np.finfo(output) if floating else np.iinfo(output)
        limit = 1 << (info.nmant + 1) if floating else info.max
        if count - 1 > limit:
            raise ValueError(f"Ordinal positions cannot all be represented by dtype {output}")
        for name, value in (("unknown_value", unknown), ("encoded_missing_value", missing)):
            if value is None:
                continue
            if not floating and np.isnan(value):
                if name == "unknown_value":
                    raise ValueError("The dtype parameter should be a float dtype when unknown_value=np.nan")
                raise ValueError(f"There are missing values in features {model.missing_indices()}. "
                                 f"For OrdinalEncoder to encode missing values with dtype: {self.dtype}, "
                                 "set encoded_missing_value to an integer or use a floating dtype")
            if floating:
                fits = np.isnan(value) or (abs(value) <= float(info.max)
                                           and float(output.type(value)) == value)
            else:
                fits = info.min <= value <= info.max
            if not fits:
                raise ValueError(f"{name} cannot be represented exactly by dtype {output}")
        return output

    def _fit(self, X, transform, names):
        if self.handle_unknown not in ("error", "use_encoded_value"):
            raise ValueError("handle_unknown must be 'error' or 'use_encoded_value'")
        missing = self._code(self.encoded_missing_value, "encoded_missing_value")
        if self.handle_unknown == "use_encoded_value":
            unk = self._code(self.unknown_value, "unknown_value")
        else:
            if self.unknown_value is not None:
                raise ValueError("unknown_value should be None when handle_unknown='error'")
            unk = None
        frequency = self._frequency()
        table = _ordinal_table(X)
        categories = _declared_levels(self.categories, X, table)
        if (isinstance(table, np.ndarray) and categories is not None
                and any(c.dtype.kind == "O" for c in categories)):
            # Numeric native models also store the declaration as float64.
            # Use the exact mixed lookup for the whole table in this case.
            if np.isinf(table).any():
                raise ValueError("expected finite categories or NaN")
            table = table.tolist()
        model = _native.OrdinalEnc(table, unk, missing,
                                   None if categories is None else [c.tolist() for c in categories],
                                   frequency, names.tolist() if missing >= 0 and names is not None else None)
        output = self._output_dtype(model)
        categories = self._levels(X, model, categories)
        dtype = categories[0].dtype
        if any(c.dtype != dtype for c in categories):
            dtype = _category_dtype(None, categories)
        # Reuse the materialized rows: X or its rows may be single-pass.
        out = model.transform(table).astype(output, copy=False) if transform else None
        self.categories_, self.n_features_in_ = categories, len(categories)
        self._category_dtypes = tuple(c.dtype for c in categories)
        self._numeric = isinstance(table, np.ndarray)
        self._frequency_enabled = frequency is not None
        self._dtype, self._model = dtype, model
        return out

    def _encode(self, model, X):
        output = self._output_dtype(model)
        table = _ordinal_table(X, numeric=self._numeric)
        return model.transform(table).astype(output, copy=False)

    def inverse_transform(self, X):
        model = self._fitted()
        _require_dense_categories(X)
        codes = _label_array(X)
        dtypes = getattr(self, "_category_dtypes", None)
        width = self.n_features_in_ if dtypes is None else len(dtypes)
        if codes.ndim != 2 or codes.shape[1] != width:
            raise ValueError(f"Shape of the passed X data is not correct. Expected {width} columns.")
        if codes.dtype.kind == "c":
            raise ValueError("Expected real ordinal codes")
        # A neighboring wide integer must not become a fitted reserved
        # code just because the two integers round to the same float.
        wide = codes.dtype.kind in "iu" and codes.itemsize >= 8 and codes.size > 0
        if codes.dtype.kind == "O" or (wide and (_wide_id(codes.min()) or _wide_id(codes.max()))):
            for value in codes.flat:
                if isinstance(value, (complex, np.complexfloating)):
                    raise ValueError("Expected real ordinal codes")
                if _wide_id(value):
                    self._code(value, "ordinal code")
        out = model.inverse(_array(codes))
        # Only the fitted code table knows whether an inverse can return
        # None or a pool marker, including after set_params or a reload.
        if not model.has_unknown_code() and not model.has_infrequent():
            return np.asarray(out, dtype=self._dtype)
        if self._numeric and self._dtype.kind in "biu":
            cast = bool if self._dtype.kind == "b" else int
            out = [[cast(v) if isinstance(v, float) else v for v in row] for row in out]
        return np.asarray(out, dtype=object)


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
            if isinstance(drop, (bytes, Set, Mapping)) or np.asarray(drop, dtype=object).ndim != 1:
                raise ValueError("drop must specify one category per feature")
            drop = list(drop)
        table = _to_table_list(X)
        categories = _declared_levels(self.categories, X, table)
        if isinstance(drop, list) and table and any(isinstance(v, (float, np.floating)) for v in drop):
            # A floating baseline follows the training precision, even
            # when another declaration forced the level array to object.
            # Never round an integer onto a different baseline.
            for i, (value, dtype) in enumerate(zip(drop, _training_dtypes(X, table))):
                if dtype.kind == "f" and isinstance(value, (float, np.floating)):
                    drop[i] = _declared_column([value], dtype, i).item()
        model = _native.OneHotEnc(table, drop, ignore,
                                  None if categories is None else [c.tolist() for c in categories],
                                  frequency, route)
        categories = self._levels(X, model, categories)
        dtypes = tuple(c.dtype for c in categories)
        out = self._transform(model, table, warn) if transform else None
        self.categories_ = categories
        self._category_dtypes = dtypes
        self._model = model
        self._warn_unknown = warn
        self._frequency_enabled = frequency is not None
        self.n_features_in_ = len(self.categories_)
        return out

    def _output_categories(self):
        model = self._fitted()
        dropped = model.drop_indices()
        groups = model.infrequent_indices() if self._frequency_enabled else None
        for i, categories in enumerate(self._fitted_levels(model)):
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
                # Preserve scalar types for custom naming callbacks.
                yield [*categories[keep], "infrequent_sklearn"]

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Return one name per output column, excluding categories dropped at fit."""
        # The callback can edit the supplied names or even refit this wrapper.
        blocks = list(self._output_categories())
        names = _names(self, input_features, width=len(blocks)).copy()
        combine = self._name_combiner()

        def checked(name, value):
            result = combine(name, value)
            if not isinstance(result, str):
                raise TypeError("When `feature_name_combiner` is a callable, it should return a Python string.")
            return result

        checked("feature", "category")
        return np.asarray([checked(name, v) for name, levels in zip(names, blocks) for v in levels],
                          dtype=object)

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
        if hasattr(X, "tocsr") and X.ndim == 2 and X.shape[1] == 0 and X.nnz == 0:
            # Mirror the all-dropped transform. No cells to copy, and the
            # native dense inverse still checks the row count and fitted width.
            X = np.empty(X.shape)
        return np.asarray(model.inverse(_indicator_input(X)), dtype=object)

    def _inverse_partial(self, block):
        values, missing = self._fitted().recover(_indicator_input(block))
        return np.asarray(values, dtype=object), missing


def _same_readings(sample, result):
    """Compare equal shapes, never a broadcast expansion of the inverse."""
    if hasattr(sample, "tocsr") != hasattr(result, "tocsr"):
        return False
    if hasattr(sample, "tocsr"):
        if sample.shape != result.shape:
            return False
        a, b = sample.tocsr(copy=True), logical_entries(result).tocsr(copy=True)
        for matrix in (a, b):
            matrix.sum_duplicates()
            matrix.eliminate_zeros()
        if not (np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)):
            return False
        sample, result = a.data, b.data
    else:
        sample, result = np.asarray(sample), np.asarray(result)
    return sample.shape == result.shape and np.allclose(sample, result, rtol=1e-7, atol=1e-9)


class FunctionTransformer(_Transformer):
    """Apply a callable, optionally naming its output columns.

    ``feature_names_out="one-to-one"`` passes input names through. A naming
    callable receives this transformer and the input names in column order.
    Inverse checks probe a private sample. The stride is the larger of
    one and ``n_samples // 100``; unprobed rows can still fail.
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
        if hasattr(X, "tocsr") and not self.accept_sparse:
            raise TypeError("Sparse input requires accept_sparse=True")
        x = self._checked_matrix(X)
        if hasattr(x, "tocsr"):
            x = logical_entries(x)
            values = x.tocsr().data
        else:
            if x.dtype.kind == "O":
                x = _array(x)
            values = x
        if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
            raise ValueError("Expected finite numeric features")
        return x

    def _check_round_trip(self, x):
        if not hasattr(x, "shape"):
            x = np.asarray(x)
        if hasattr(x, "tocsr"):
            x = logical_entries(x).tocsr()
        if not x.shape:
            raise ValueError("check_inverse requires a sample axis")
        sample = x[::max(1, x.shape[0] // 100)].copy()
        expected = sample.copy() if hasattr(sample, "tocsr") else np.array(sample, copy=True)
        if not np.issubdtype(expected.dtype, np.number):
            raise ValueError("check_inverse requires numeric data")
        result = self.inverse_transform(self._apply(sample))
        if not _same_readings(expected, result):
            warnings.warn("The provided functions are not strictly inverse of each other.", stacklevel=4)

    def _plan(self):
        # Bind the functions, flags and keyword mappings for the entire
        # operation before the probe can call back into this estimator.
        plan = copy(self)
        for key in ("validate", "accept_sparse", "check_inverse"):
            if not isinstance(getattr(plan, key), (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
        for key in ("func", "inverse_func"):
            value = getattr(plan, key)
            if value is not None and not callable(value):
                raise ValueError(f"{key} must be callable or None")
        for key in ("kw_args", "inv_kw_args"):
            values = getattr(plan, key)
            if values is not None:
                if not isinstance(values, dict):
                    raise ValueError(f"{key} must be a dictionary or None")
                setattr(plan, key, dict(values))
        policy = plan.feature_names_out
        if (policy is not None and not callable(policy)
                and not (isinstance(policy, str) and policy == "one-to-one")):
            raise ValueError("Expected feature_names_out=None, 'one-to-one' or a callable")
        return plan

    def _learn(self, X, *, transform):
        plan = self._plan()
        x = plan._checked(X)
        width = None
        if getattr(x, "ndim", None) == 2:
            width = x.shape[1]
        elif isinstance(x, (list, tuple)) and x and isinstance(x[0], (list, tuple, np.ndarray)):
            width = len(x[0])
        columns = getattr(X, "columns", None)
        names = None
        if columns is not None and width is not None:
            columns = list(columns)
            if all(isinstance(name, str) for name in columns):
                names = _input_names(width, columns)
        if plan.validate and transform and plan.func is not None:
            x = x.copy()
        if plan.check_inverse and plan.func is not None and plan.inverse_func is not None:
            plan._check_round_trip(x)
        result = plan._apply(x) if transform else self
        # Both the probe and the full transform may raise. Publish the
        # complete input schema only after the last successful callback.
        for key, value in (("n_features_in_", width), ("feature_names_in_", names)):
            if value is None:
                self.__dict__.pop(key, None)
            else:
                setattr(self, key, value)
        return result

    def fit(self, X, y=None):
        return self._learn(X, transform=False)

    def fit_transform(self, X, y=None):
        return self._learn(X, transform=True)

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
        if input_features is not None:
            input_features = np.array(input_features, dtype=object, copy=True)
        if hasattr(self, "n_features_in_"):
            if hasattr(self, "feature_names_in_"):
                if input_features is not None and not np.array_equal(input_features, self.feature_names_in_):
                    raise ValueError("input_features does not match feature_names_in_")
                input_features = self.feature_names_in_.copy()
            input_features = _input_names(self.n_features_in_, input_features)
        if callable(self.feature_names_out):
            names = np.array(self.feature_names_out(self, input_features), dtype=object, copy=True)
            if names.ndim != 1:
                raise ValueError("Expected a vector of output feature names")
            return names
        if self.feature_names_out != "one-to-one":
            raise ValueError("Expected feature_names_out='one-to-one' or a callable")
        return np.asarray(input_features, dtype=object)
