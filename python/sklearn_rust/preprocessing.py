"""Feature-wise transforms with Rust fitting and inference."""
import math
import numbers
import warnings
from collections.abc import Iterable, Mapping, Set

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _class_indices, _features, _input_names, _integer, _label_array,
                    _seed, _Transformer, _unpack, _valid_label_numbers, _wide_id)


def _names(model: _Transformer, input_features: ArrayLike | None) -> NDArray[np.object_]:
    model._fitted()
    return _input_names(model.n_features_in_, input_features)


class _OneToOne(_Transformer):
    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Return one name per fitted column, using x0, x1, … by default."""
        return _names(self, input_features)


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
        labels = np.asarray(y) if self.target_type == "continuous" else _label_array(y)
        if labels.ndim != 1:
            raise ValueError("Expected one target per row")
        classes = None
        # Preserve the native continuous-target decision for fractional
        # responses boxed with an integer too wide for float64.
        if (labels.dtype.kind == "O" and self.target_type == "auto"
                and not _valid_label_numbers(labels, discrete=True)):
            labels = _array(labels)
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
        return model.transform(_array(X))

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


def _to_table_list(X):
    if isinstance(X, np.ndarray):
        if X.ndim != 2:
            raise ValueError("Expected 2D array")
        return X.tolist()
    rows = [list(r) for r in X]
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


def _binarizer_input(y):
    """Recognize matrices before a sparse row can be treated as a scalar label."""
    if hasattr(y, "tocsr"):
        return y
    # Shape discovery must preserve the keys and read array providers only
    # once. Leave boxed iterators for _to_seq_list to consume as vectors.
    values = _label_array(y)
    if values.ndim == 0 and values.item() is y:
        return y
    if values.ndim == 2 and values.shape[1] == 1:
        return [row[0] for row in y] if isinstance(y, (list, tuple)) else values[:, 0]
    return values


def _indicator_matrix(y, width=None, *, scores=False):
    """Check a label per column; duplicate coordinates represent a single sum."""
    sparse = hasattr(y, "tocsr")
    if not sparse:
        y = np.asarray(y)
    if (y.ndim != 2 or y.shape[1] < 2 or (width is not None and y.shape[1] != width)
            or (not scores and not y.shape[0]) or y.dtype.kind not in "biuf"):
        raise ValueError("Expected a numeric multilabel indicator matrix with the fitted width")
    if scores:
        if sparse:
            # The decoder replaces the stored scores with decisions. Keep
            # duplicate entries separate until their exact sum is compared.
            if y.format in ("csr", "csc") and y.has_canonical_format:
                y = y.copy()
            else:
                y = y.tocoo(copy=True)
        if not np.isfinite(y.data if sparse else y).all():
            raise ValueError("Expected finite multilabel scores")
        return y
    dtype = y.dtype
    if sparse:
        y = _sparse_indicators(y)
        # Two true entries count twice. Widen before the CSR reduction
        # can turn them into one bit or wrap a narrow integer count.
        if dtype.kind in "biu" and dtype.itemsize < 8 and not getattr(y, "has_canonical_format", False):
            y = y.astype(np.int64).tocsr()
        else:
            y = y.tocsr(copy=True)
        y.sum_duplicates()
        y.eliminate_zeros()
    data = y.data if sparse else y
    if not ((data == 0) | (data == 1)).all():
        raise ValueError("Expected zero or one in each multilabel indicator column")
    elif y.dtype != dtype:
        y = y.astype(dtype)
    return y


def _as_csr(values, dtype=None):
    from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
    return csr_matrix(values, dtype=dtype)


def _encode_indicators(y, labels, sparse):
    negative, positive = labels
    if sparse:
        if negative != 0:
            raise ValueError("CSR requires zero negative label")
        out = _as_csr(y, dtype=np.intp)
        out.data.fill(positive)
        return out
    if hasattr(y, "toarray"):
        y = y.toarray()
    dtype = y.dtype if y.dtype.kind == "i" else np.dtype(np.intp)
    if negative < np.iinfo(dtype).min or positive > np.iinfo(dtype).max:
        dtype = np.dtype(np.intp)
    return np.where(y, dtype.type(positive), dtype.type(negative))


def _decode_indicators(scores, labels, threshold, sparse):
    from fractions import Fraction

    if threshold is None:
        cutoff = Fraction(sum(labels), 2)
    elif isinstance(threshold, numbers.Integral):
        cutoff = int(threshold)
    else:
        cutoff = float(threshold)
        if not math.isfinite(cutoff):
            raise ValueError("Expected a finite threshold")

    stored = hasattr(scores, "tocsr")
    values = scores.data if stored else scores
    dtype = values.dtype if values.dtype.kind == "i" else np.intp
    if values.dtype.kind in "iu":
        # Never promote wide integer scores to floats for the comparison.
        hits = values > math.floor(cutoff)
    else:
        # A strict comparison needs the greatest representable cutoff
        # at or below the exact one. Do not narrow it to float32.
        limit = float(cutoff)
        if limit > cutoff:
            limit = math.nextafter(limit, -math.inf)
        hits = values > np.float64(limit)
    if stored:
        # Store exceptions to the implicit zero's decision. Each repeated
        # coordinate contributes at most one exception, even for a tie.
        default = cutoff < 0
        if not scores.has_canonical_format:
            for group, value in _indicator_sums(scores):
                hits[group] = default
                hits[group[0]] = value > cutoff
        scores.data = ~hits if default else hits
        hits = scores.tocsr()
        hits.eliminate_zeros()
        if not sparse:
            hits = hits.toarray()
        if default:
            hits = hits == 0
    return _as_csr(hits, dtype=dtype) if sparse else hits.astype(dtype)


class LabelBinarizer(_Transformer):
    """Binarize label sequences or dense and sparse zero/one indicator matrices."""
    _params = ("neg_label", "pos_label", "sparse_output")

    def __init__(self, *, neg_label=0, pos_label=1, sparse_output=False):
        self.neg_label = neg_label
        self.pos_label = pos_label
        self.sparse_output = sparse_output

    def _fit(self, y, sparse):
        y = _binarizer_input(y)
        if hasattr(y, "tocsr") or getattr(y, "ndim", None) == 2:
            indicators = _indicator_matrix(y)
            if not all(isinstance(v, numbers.Integral) for v in (self.neg_label, self.pos_label)):
                raise ValueError("Expected integer indicator labels")
            labels = int(self.neg_label), int(self.pos_label)
            bounds = np.iinfo(np.intp)
            if not bounds.min <= labels[0] < labels[1] <= bounds.max:
                raise ValueError("Expected integer negative label < positive label")
            if self.sparse_output and labels[0] != 0:
                raise ValueError("CSR requires zero negative label")
            z = None if sparse is None else _encode_indicators(indicators, labels, sparse)
            self.classes_ = np.arange(indicators.shape[1])
            self.y_type_ = "multilabel-indicator"
            self.sparse_input_ = hasattr(y, "tocsr")
            self._model = labels
            return z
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
        model = self._fitted()
        if self.y_type_ == "multilabel-indicator":
            indicators = _indicator_matrix(y, len(self.classes_))
            return _encode_indicators(indicators, model, self.sparse_output)
        y = _binarizer_input(y)
        if hasattr(y, "tocsr"):
            raise ValueError("Expected a label vector, not a sparse indicator matrix")
        seq, _ = _to_seq_list(y)
        return _unpack(model.transform(seq, bool(self.sparse_output)))

    def fit_transform(self, y):
        return self._fit(y, bool(self.sparse_output))

    def inverse_transform(self, Y, threshold=None):
        """Decode dense or sparse scores, counting absent entries as zero."""
        model = self._fitted()
        if self.y_type_ == "multilabel-indicator":
            scores = _indicator_matrix(Y, len(self.classes_), scores=True)
            return _decode_indicators(scores, model, threshold, self.sparse_input_)
        if not hasattr(Y, "tocsr"):
            Y = _array(Y)
            if Y.ndim == 1:
                Y = Y[:, None]
        out = model.inverse(_features(Y), None if threshold is None else float(threshold))
        return np.asarray(out, dtype=self.classes_.dtype)


def _indicator_sums(x):
    """Yield positions and exact sums of repeated COO coordinates."""
    from fractions import Fraction

    def total(values):
        if values.dtype.kind in "biu":
            return sum(map(int, values))
        return sum(Fraction(*v.as_integer_ratio()) for v in values)

    # Keep arbitrary-precision arithmetic local to duplicate runs. Even
    # correctly rounding the final sum could turn 1 + a tiny tail into 1.
    order = np.lexsort((x.col, x.row))
    rows, cols = x.row[order], x.col[order]
    different = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    edges = np.flatnonzero(np.r_[True, different, True])
    for i in np.flatnonzero(np.diff(edges) > 1):
        group = order[edges[i]:edges[i + 1]]
        values = x.data[group]
        if np.iscomplexobj(values) and total(values.imag):
            raise ValueError("Expected real indicators")
        yield group, total(values.real)


def _combine_indicators(x):
    """Combine repeated coordinates before conversion or a SciPy reduction."""
    x = x.tocoo(copy=True)
    if not np.isfinite(x.data).all():
        raise ValueError("Expected finite indicators")
    for group, value in _indicator_sums(x):
        if value not in (0, 1):
            raise ValueError("Expected zero or one per indicator")
        x.data[group] = 0
        x.data[group[0]] = int(value)
    return x


def _sparse_indicators(x):
    if not hasattr(x, "has_canonical_format"):
        x = x.tocsr()
    # Ordinary bits can be counted in a widened dtype. Other values
    # may cancel, so combine them exactly before converting to CSR.
    if not x.has_canonical_format and np.any((x.data != 0) & (x.data != 1)):
        return _combine_indicators(x)
    return x


def _indicator_input(X):
    """Only real 0 and 1 can denote indicators, even in complex storage."""
    sparse = hasattr(X, "tocsr")
    x = X if sparse else np.asarray(X)
    if sparse:
        if x.ndim != 2:
            raise ValueError("Expected a two-dimensional sparse input")
        x = _sparse_indicators(x)
    elif x.dtype.kind == "O" and any(
            isinstance(v, (complex, np.complexfloating)) for v in x.flat):
        x = x.astype(np.complex128)
    if x.dtype.kind == "c":
        if np.any((x.data if sparse else x).imag):
            raise ValueError("Expected real indicators")
        x = x.real
    return _features(x)


class MultiLabelBinarizer(_Transformer):
    """Transform between iterable of iterables and a multilabel format."""
    _params = ("sparse_output",)

    def __init__(self, *, sparse_output=False):
        self.sparse_output = sparse_output

    def _fit(self, y, sparse):
        model, output = _native.MultiLabelBin.fit(y, sparse)
        z = _unpack(output)
        values = model.classes()
        self.classes_ = np.asarray(values, dtype=_category_dtype(None, [values]))
        self._model = model
        return z

    def fit(self, y):
        self._fit(y, None)
        return self

    def transform(self, y):
        return _unpack(self._fitted().transform(y, bool(self.sparse_output)))

    def fit_transform(self, y):
        return self._fit(y, bool(self.sparse_output))

    def inverse_transform(self, yt):
        return [tuple(r) for r in self._fitted().inverse(_indicator_input(yt))]


def _ordinal_table(X, *, numeric=True):
    # A typed matrix can cross the boundary without a Python object per
    # entry. Keep 64-bit integers on the exact mixed-category path.
    if numeric and isinstance(X, np.ndarray) and (
        X.dtype.kind == "f" and X.itemsize <= 8 or X.dtype.kind in "biu" and X.itemsize <= 4
    ):
        if X.ndim != 2:
            raise ValueError("Expected 2D array")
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
    if inferred.kind in "iuf" and any(isinstance(v, bool) for col in values for v in col):
        return np.dtype(object)
    if inferred.kind in "biuS":
        return inferred
    # A float promotion must not merge distinct integer keys in the public vocabulary.
    if inferred.kind == "f" and not any(_wide_id(v) for col in values for v in col):
        return inferred
    return np.dtype(object)


class OrdinalEncoder(_OneToOne):
    """Encode each column separately, preserving observed NaNs by default.

    A NaN first seen at transform time follows the unknown-category policy.
    A learned None is an ordinary category, distinct from NaN.
    """
    _allow_nan = True
    _params = ("dtype", "handle_unknown", "unknown_value", "encoded_missing_value")

    def __init__(self, *, dtype=np.float64, handle_unknown="error", unknown_value=None,
                 encoded_missing_value=np.nan):
        self.dtype = dtype
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.encoded_missing_value = encoded_missing_value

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
            if floating:
                fits = np.isnan(value) or (abs(value) <= float(info.max)
                                           and float(output.type(value)) == value)
            else:
                fits = info.min <= value <= info.max
            if not fits:
                raise ValueError(f"{name} cannot be represented exactly by dtype {output}")
        return output

    def _fit(self, X, transform):
        if self.handle_unknown not in ("error", "use_encoded_value"):
            raise ValueError("handle_unknown must be 'error' or 'use_encoded_value'")
        missing = self._code(self.encoded_missing_value, "encoded_missing_value")
        if self.handle_unknown == "use_encoded_value":
            unk = self._code(self.unknown_value, "unknown_value")
        else:
            if self.unknown_value is not None:
                raise ValueError("unknown_value should be None when handle_unknown='error'")
            unk = None
        table = _ordinal_table(X)
        model = _native.OrdinalEnc(table, unk, missing)
        output = self._output_dtype(model)
        values = model.categories()
        dtype = _category_dtype(X, values)
        categories = [np.asarray(c, dtype=dtype) for c in values]
        # Reuse the materialized rows: X or its rows may be single-pass.
        result = model.transform(table).astype(output, copy=False) if transform else None
        self.categories_, self.n_features_in_ = categories, len(categories)
        self._numeric = isinstance(table, np.ndarray)
        self._dtype, self._model = dtype, model
        return result

    def fit(self, X, y=None):
        self._fit(X, False)
        return self

    def fit_transform(self, X, y=None):
        return self._fit(X, True)

    def transform(self, X):
        model = self._fitted()
        output = self._output_dtype(model)
        table = _ordinal_table(X, numeric=self._numeric)
        return model.transform(table).astype(output, copy=False)

    def inverse_transform(self, X):
        model = self._fitted()
        codes = _label_array(X)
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
        # None for an unknown, including after set_params or a reload.
        if not model.has_unknown_code():
            return np.asarray(out, dtype=self._dtype)
        if self._numeric and self._dtype.kind in "biu":
            cast = bool if self._dtype.kind == "b" else int
            out = [[None if v is None else cast(v) for v in row] for row in out]
        return np.asarray(out, dtype=object)


class OneHotEncoder(_Transformer):
    """Encode categorical features as a one-hot numeric array.

    ``dtype`` controls the indicators, not the fitted category labels.
    ``feature_name_combiner`` can be a function of the input name and category.
    """
    _allow_nan = True
    _params = ("drop", "sparse_output", "dtype", "handle_unknown", "feature_name_combiner")
    dtype = np.float64
    feature_name_combiner = "concat"

    def __init__(self, *, drop=None, sparse_output=True, dtype=np.float64, handle_unknown="error",
                 feature_name_combiner="concat"):
        self.drop = drop
        self.sparse_output = sparse_output
        self.dtype = dtype
        self.handle_unknown = handle_unknown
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

    def _fit(self, X, transform):
        self._name_combiner()
        table = _to_table_list(X)
        ignore = self.handle_unknown == "ignore"
        if self.handle_unknown not in ("error", "ignore"):
            raise ValueError("handle_unknown must be 'error' or 'ignore'")
        model = _native.OneHotEnc(table, self.drop, ignore)
        values = model.categories()
        dtype = _category_dtype(X, values)
        # Finish the requested conversion before publishing a replacement fit.
        result = self._transform(model, table) if transform else None
        self.categories_ = [np.asarray(c, dtype=dtype) for c in values]
        self._model = model
        self.n_features_in_ = len(self.categories_)
        return result

    def fit(self, X, y=None):
        self._fit(X, False)
        return self

    def fit_transform(self, X, y=None):
        return self._fit(X, True)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Return one name per output column, excluding categories dropped at fit."""
        names = _names(self, input_features)
        combine = self._name_combiner()
        if not isinstance(combine("feature", "category"), str):
            raise TypeError("feature_name_combiner must return a Python string")
        dropped = self.drop_idx_
        output: list[str] = []
        for i, categories in enumerate(self.categories_):
            drop = None if dropped is None else dropped[i]
            output.extend(combine(names[i], value) for j, value in enumerate(categories) if j != drop)
        return np.asarray(output, dtype=object)

    def transform(self, X):
        return self._transform(self._fitted(), _to_table_list(X))

    def _transform(self, model, table):
        dtype = np.dtype(self.dtype)
        if dtype.kind not in "biufc" or dtype == np.float16:
            raise ValueError("Expected a numeric dtype supported by CSR indicators")
        if self.sparse_output and model.n_features_out() == 0:
            # Native CSR requires positive width. The zero-column dense path
            # allocates no data and still checks width and unknown values.
            return _as_csr(model.transform(table, False), dtype=dtype)
        out = _unpack(model.transform(table, bool(self.sparse_output)))
        return out.astype(dtype, copy=False)

    def inverse_transform(self, X):
        model = self._fitted()
        if hasattr(X, "tocsr") and X.ndim == 2 and X.shape[1] == 0 and X.nnz == 0:
            # Mirror the all-dropped transform. No cells to copy, and the
            # native dense inverse still checks the row count and fitted width.
            X = np.empty(X.shape)
        return np.asarray(model.inverse(_indicator_input(X)), dtype=object)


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
