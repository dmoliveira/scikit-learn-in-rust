"""Rust imputers and indicators for missing observations."""
from numbers import Real
from typing import TYPE_CHECKING, Any, Generic, Literal, NamedTuple, Protocol, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _array, _csr_rows, _features, _integer, _seed, _Transformer, _unpack
from ._row_types import _Rows, _SparseRows
from .linear_model import LinearRegression
from .preprocessing import _category_key, _names


_Input = TypeVar("_Input", bound=_Rows)
_Dense = TypeVar("_Dense", np.bool_, np.float64)
_Fitted = TypeVar("_Fitted", bound="_ImputationNames[Any, Any, Any]")
_Chain = TypeVar("_Chain", bound="IterativeImputer")
_Scalar = TypeVar("_Scalar", bound=np.generic, covariant=True)
_Count = int | np.integer[Any]
_NumericMarker = _Count | float | np.floating[Any]
_Marker = _NumericMarker | str | None
_Strategy = Literal["mean", "median", "most_frequent", "constant"]
_Layout = Literal["auto"] | bool | np.bool_
if TYPE_CHECKING:
    from typing_extensions import TypeVar as _TypeVar
    _Mode = _TypeVar("_Mode", bound=_Layout, default=Literal["auto"])
else:
    _Mode = TypeVar("_Mode")


class _CSC(_SparseRows, Protocol[_Scalar]):
    """Common output of CSC matrices and arrays, including without SciPy stubs."""
    @property
    def format(self) -> Literal["csc"]: ...

    @property
    def dtype(self) -> np.dtype[_Scalar]: ...

    @property
    def data(self) -> NDArray[_Scalar]: ...

    @property
    def nnz(self) -> int: ...

    def toarray(self) -> NDArray[_Scalar]: ...


def _observations(x):
    # Merging duplicate coordinates can hide an infinity behind a NaN.
    # Canonical input is checked by the native constructor.
    if (hasattr(x, "tocsr") and not getattr(x, "has_canonical_format", True)
            and np.isinf(x.data).any()):
        raise ValueError("Sparse input must not contain infinity")
    return _features(x, allow_nan=True)


class _ImputationNames(_Transformer, Generic[_Input, _Dense, _Scalar]):
    _removes_nan = True

    if TYPE_CHECKING:
        def _fit(self: _Fitted, x: Any) -> _Fitted: ...
        def _input(self, X: Any, width: int | None = None) -> Any: ...

    def fit(self: _Fitted, X: _Input, y: object = None) -> _Fitted:
        return self._fit(self._input(X))

    # Only the simple fill and flag selector accept sparse rows. The input
    # to this call determines the result, even if fit used another layout.
    @overload  # type: ignore[override]
    def fit_transform(self: "_ImputationNames[_Rows, _Dense, _Scalar]", X: _SparseRows,
                      y: object = None) -> _CSC[_Scalar]: ...

    @overload
    def fit_transform(self, X: ArrayLike, y: object = None) -> NDArray[_Dense]: ...

    def fit_transform(self, X: _Rows, y: object = None) -> NDArray[_Dense] | _CSC[_Scalar]:
        # Reuse the owned training matrix, especially for CSC -> CSR conversion.
        x = self._input(X)
        self._fit(x)
        return self._output(X, self._model.transform(x))

    def _output(self, X, result):
        return _unpack(result).tocsc() if isinstance(result, tuple) else result

    @overload  # type: ignore[override]
    def transform(self: "_ImputationNames[_Rows, _Dense, _Scalar]", X: _SparseRows) -> _CSC[_Scalar]: ...

    @overload
    def transform(self, X: ArrayLike) -> NDArray[_Dense]: ...

    def transform(self, X: _Rows) -> NDArray[_Dense] | _CSC[_Scalar]:
        return self._output(X, self._fitted().transform(self._input(X, self.n_features_in_)))

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Name retained values followed by missingness flags in fitted column order."""
        values, flags = self._fitted().output_columns()
        # A dropped column can still contribute an indicator. Both index the original input.
        if input_features is None:
            output = [f"x{i}" for i in values]
            output.extend(f"missingindicator_x{i}" for i in flags)
        else:
            names = _names(self, input_features)
            output = names[values].tolist()
            output.extend(f"missingindicator_{name}" for name in names[flags])
        return np.asarray(output, dtype=object)


def _numeric_marker(marker):
    # Object keys are encoded as missing/observed before crossing into Rust.
    if marker is None or isinstance(marker, str):
        return np.nan
    if not isinstance(marker, Real):
        raise ValueError("missing_values must be a finite number, NaN, a string or None")
    try:
        value = float(marker)
    except OverflowError as exc:
        raise ValueError("missing_values is outside the supported numeric range") from exc
    if np.isinf(value):
        raise ValueError("missing_values must be finite or NaN")
    return value


def _check_mode_integers(values, marker):
    # Rounding two distinct integers to the same double can make a third,
    # accurately representable value lose a frequency vote.
    if any(v != marker and int(v) != float(v) for v in values):
        raise ValueError("most_frequent requires integer observations representable as doubles")


def _integer_readings(x, marker, value, *, impute, mode):
    """Accumulate noncanonical 64-bit coordinates before testing equality."""
    from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
    entries = x.tocoo()
    totals = {}
    for row, col, item in zip(entries.row, entries.col, entries.data):
        key = row, col
        totals[key] = totals.get(key, 0) + int(item)
    if mode:
        _check_mode_integers(totals.values(), marker)
    # Indicators need only the matching coordinates. An imputer also
    # needs every observed value to compute its training statistics.
    selected = [(i, j, value if total == marker else total)
                for (i, j), total in totals.items() if impute or total == marker]
    rows, cols, data = zip(*selected) if selected else ([], [], [])
    return coo_matrix((np.asarray(data, dtype=np.float64), (rows, cols)), shape=x.shape)


def _indicator_input(x, marker):
    """Keep numeric observations native and preserve equality across dtype conversion."""
    value = _numeric_marker(marker)
    if x.dtype.kind == "O":
        key = _category_key(marker)

        def encode(item):
            item = _category_key(item)
            if item is np.nan and key is not np.nan:
                raise ValueError("Input contains NaN with a different missing_values marker")
            if isinstance(item, (float, np.floating)) and np.isinf(item):
                raise ValueError("Input contains infinity")
            if item is key or item == key:
                return value
            return 1. if value == 0 else 0.

        data = np.fromiter((encode(v) for v in x.flat), dtype=np.float64, count=x.size)
        return _observations(data.reshape(x.shape))
    if x.dtype.kind not in "iuf" or not isinstance(marker, Real):
        raise ValueError("Expected numeric observations and marker, or an object array")
    return _observations(_numeric_readings(x, marker, value, impute=False))


def _numeric_readings(x, marker, value, *, impute, mode=False):
    # A float32 can equal a Python scalar before widening. Conversely,
    # adjacent 64-bit integers can become equal only after conversion.
    narrow = x.dtype.kind == "f" and x.dtype.itemsize != 8
    wide = abs(value) >= 2**53 and (impute or x.dtype.kind in "iu")
    # For wide markers no finite f64 sentinel can distinguish all integers.
    # Use NaN internally, after rejecting unrelated NaNs in the raw input.
    encoded_marker = np.nan if impute and wide else value
    key = int(marker) if wide and x.dtype.kind in "iu" else marker
    if x.dtype.kind in "iu" and x.dtype.itemsize >= 8:
        sparse = hasattr(x, "tocsr")
        if (sparse and not getattr(x, "has_canonical_format", False)
                and (mode or not np.isnan(value)) and value != 0):
            return _integer_readings(x, key, encoded_marker, impute=impute, mode=mode)
        if mode:
            values = x.data if sparse else x
            if values.size and (values.max() > 2**53 or values.min() < -(2**53)):
                _check_mode_integers(values.flat, key)
    if not np.isnan(value) and (narrow or wide):
        sparse = hasattr(x, "tocsr")
        dtype = x.dtype
        if sparse:
            x = _csr_rows(x).copy()
            x.sum_duplicates()
        values = x.data if sparse else x
        if not np.isfinite(values).all():
            raise ValueError("Expected finite input for a finite missing_values marker")
        matches = values.astype(dtype, copy=False) == key if narrow else values == key
        observed = values.astype(np.float64, copy=False) if impute else (1. if value == 0 else 0.)
        encoded = np.where(matches, encoded_marker, observed)
        if sparse:
            x.data = encoded
        else:
            x = encoded
    return x


class MissingIndicator(_ImputationNames[_Rows, np.bool_, np.bool_], Generic[_Mode]):
    """Boolean flags for all columns or those with training gaps.

    ``missing_values`` can be NaN or a finite number, including zero for
    dense input. Object arrays also accept strings and None. ``sparse``
    selects CSC (True), dense (False) or the query's layout ("auto").
    """
    features_: NDArray[np.intp]
    _sparse_input = True
    _allow_nan = True
    _precomputed = False
    _params = ("missing_values", "features", "sparse", "error_on_new")
    # Defaults for previously saved models.
    missing_values: _Marker = np.nan
    sparse: _Layout = "auto"
    _fit_marker: _Marker = np.nan
    _fit_sparse: _Layout = "auto"

    def __init__(self, *, missing_values: _Marker = np.nan,
                 features: Literal["missing-only", "all"] = "missing-only",
                 sparse: _Mode = "auto",  # type: ignore[assignment]
                 error_on_new: bool | np.bool_ = True) -> None:
        self.missing_values = missing_values
        self.features = features
        self.sparse = sparse
        self.error_on_new = error_on_new

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        # Both the native and the precomputed paths emit Boolean flags.
        tags.transformer_tags.preserves_dtype = []
        return tags

    def _input(self, X, width=None):
        x = self._checked_matrix(X, width)
        return _indicator_input(x, self.missing_values if width is None else self._fit_marker)

    def _fit(self, x):
        if self.features not in ("all", "missing-only"):
            raise ValueError("features must be 'all' or 'missing-only'")
        if not isinstance(self.sparse, (bool, np.bool_)) and not (
                isinstance(self.sparse, str) and self.sparse == "auto"):
            raise ValueError("sparse must be 'auto', True or False")
        if not isinstance(self.error_on_new, (bool, np.bool_)):
            raise ValueError("error_on_new must be a Boolean")
        model = _native.Indicator(x, self.features == "all", bool(self.error_on_new),
                                  _numeric_marker(self.missing_values))
        return self._finish(model, x)

    def _finish(self, model, x, *, precomputed=False):
        self.features_ = np.asarray(model.features(), dtype=np.intp)
        self._precomputed = precomputed
        self._fit_marker, self._fit_sparse = self.missing_values, self.sparse
        return self._store(model, x)

    def _output(self, X, result):
        if self._fit_sparse == "auto":
            return super()._output(X, result)
        if self._fit_sparse:
            from scipy.sparse import csc_matrix  # type: ignore[import-untyped]
            return csc_matrix(_unpack(result))
        return _unpack(result).toarray() if isinstance(result, tuple) else result

    @overload  # type: ignore[override]
    def fit_transform(self: "MissingIndicator[Literal['auto']]", X: _SparseRows,
                      y: object = None) -> _CSC[np.bool_]: ...

    @overload
    def fit_transform(self: "MissingIndicator[Literal['auto']]", X: ArrayLike,
                      y: object = None) -> NDArray[np.bool_]: ...

    @overload
    def fit_transform(self, X: _Rows, y: object = None) -> NDArray[np.bool_] | _CSC[np.bool_]: ...

    def fit_transform(self, X: _Rows, y: object = None) -> NDArray[np.bool_] | _CSC[np.bool_]:
        return super().fit_transform(X, y)

    @overload  # type: ignore[override]
    def transform(self: "MissingIndicator[Literal['auto']]", X: _SparseRows) -> _CSC[np.bool_]: ...

    @overload
    def transform(self: "MissingIndicator[Literal['auto']]", X: ArrayLike) -> NDArray[np.bool_]: ...

    @overload
    def transform(self, X: _Rows) -> NDArray[np.bool_] | _CSC[np.bool_]: ...

    def transform(self, X: Any) -> NDArray[np.bool_] | _CSC[np.bool_]:
        """Select flags from a Boolean mask when fitted as an imputer's indicator_."""
        if not self._precomputed:
            return super().transform(X)
        sparse = hasattr(X, "tocsc")
        if not (sparse or isinstance(X, np.ndarray)) or X.dtype != np.bool_:
            raise ValueError("Expected a Boolean missing-value mask")
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Expected one mask column per input feature")
        if sparse:
            mask = X.tocsc(copy=True)
            mask.sum_duplicates()
            mask.eliminate_zeros()
            return mask[:, self.features_]
        return X[:, self.features_]


class _Imputer(_ImputationNames[_Input, np.float64, np.float32 | np.float64]):
    indicator_: MissingIndicator | None
    # NaN is the convention in snapshots predating explicit markers.
    missing_values: _NumericMarker = np.nan
    _fit_marker: _NumericMarker = np.nan

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        marker = self.missing_values
        tags.input_tags.allow_nan = isinstance(marker, Real) and bool(marker != marker)
        return tags

    def _input(self, X, width=None):
        if not self._sparse_input and hasattr(X, "tocsr"):
            raise ValueError(f"{type(self).__name__} requires dense input; sparse matrices are unsupported")
        x = self._checked_matrix(X, width)
        marker = self.missing_values if width is None else self._fit_marker
        if not isinstance(marker, Real):
            raise ValueError(f"{type(self).__name__} requires a numeric missing_values marker")
        value = _numeric_marker(marker)
        mode = width is None and isinstance(self, SimpleImputer) and self.strategy == "most_frequent"
        if not np.isnan(value) or mode:
            if x.dtype.kind not in "iuf":
                x = x.astype(np.float64)
            x = _numeric_readings(x, marker, value, impute=True, mode=mode)
        # SimpleImputer also accepts compressed rows. The two dense models
        # take a float array directly and own the training copy in Rust.
        return _observations(x) if self._sparse_input else _array(x)

    def _native_marker(self) -> float:
        value = _numeric_marker(self.missing_values)
        return np.nan if abs(value) >= 2**53 else value

    def __setstate__(self, state):
        # Older SimpleImputer snapshots have no flag settings. Attached
        # indicators on older KNN and iterative fits lack the mask marker.
        self.__dict__.update(state)
        if "add_indicator" not in state:
            self.add_indicator = False
            if "_model" in state:
                self.indicator_ = None
        indicator = state.get("indicator_")
        if indicator is not None and "_precomputed" not in vars(indicator):
            indicator._precomputed = True

    def _store(self, model, x):
        flags = model.indicator()
        self.indicator_ = None if flags is None else MissingIndicator(
            missing_values=self.missing_values, error_on_new=False
        )._finish(flags, x, precomputed=True)
        self._fit_marker = self.missing_values
        return super()._store(model, x)


def _fill_value(strategy, fill):
    if strategy != "constant" or fill is None:
        return 0.
    if not isinstance(fill, Real):
        raise ValueError("fill_value must be a finite number or None")
    try:
        value = float(fill)
    except OverflowError as exc:
        raise ValueError("fill_value is outside the supported numeric range") from exc
    if not np.isfinite(value) or (isinstance(fill, (int, np.integer)) and int(fill) != value):
        raise ValueError("fill_value must be representable as a finite double")
    return value


class SimpleImputer(_Imputer[_Rows]):
    """Fill numeric gaps with the mean, median, most frequent value or a constant.

    Sparse input gives CSC output and requires a nonzero marker or NaN.
    Implicit zeros are observations. Finite markers require finite inputs.
    Ties for ``most_frequent`` use the smallest value. Observed integers
    must convert exactly to double precision for this strategy. ``constant`` uses
    ``fill_value`` (default zero) even for retained empty columns.
    With ``add_indicator=True``, append a flag for each feature that was
    missing in at least one training row, even if the value column was dropped.
    """
    statistics_: NDArray[np.float64]
    _sparse_input = True
    _params = ("missing_values", "strategy", "fill_value", "add_indicator", "keep_empty_features")
    fill_value: _NumericMarker | None = None  # Also the default for earlier pickles.

    def __init__(self, *, missing_values: _NumericMarker = np.nan,
                 strategy: _Strategy = "mean", fill_value: _NumericMarker | None = None,
                 add_indicator: bool = False,
                 keep_empty_features: bool = False) -> None:
        self.missing_values = missing_values
        self.strategy = strategy
        self.fill_value = fill_value
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features

    def _checked_matrix(self, X, width=None):
        x = super()._checked_matrix(X, width)
        # Check the original integer type before converting the matrix to doubles.
        if (width is None and self.strategy == "constant" and self.fill_value is not None
                and x.dtype.kind in "iu"):
            bounds = np.iinfo(x.dtype)
            if (not isinstance(self.fill_value, (int, np.integer))
                    or not np.can_cast(np.asarray(self.fill_value).dtype, x.dtype, casting="same_kind")
                    or not bounds.min <= int(self.fill_value) <= bounds.max):
                raise ValueError(f"fill_value cannot be cast to {x.dtype}")
        return x

    def _fit(self, x):
        model = _native.Impute(x, self.strategy, self.keep_empty_features, self.add_indicator,
                               self._native_marker(), _fill_value(self.strategy, self.fill_value))
        self.statistics_ = np.asarray(model.statistics())
        return self._store(model, x)

    def _output(self, X, result):
        if not isinstance(result, tuple):
            return result
        from scipy.sparse import csc_array, sparray

        out = _unpack(result)
        if X.dtype == np.float32:
            try:
                with np.errstate(over="raise"):
                    out.data = out.data.astype(np.float32)
            except FloatingPointError as exc:
                raise ValueError("imputation overflow") from exc
        # Appending indicator columns yields a matrix even for sparse arrays.
        if self.indicator_ is None and isinstance(X, sparray):
            return csc_array(out)
        return out.tocsc()


class KNNImputer(_Imputer[ArrayLike]):
    """Fill dense NaNs or a finite marker using neighbors that observed each feature."""
    _params = ("missing_values", "n_neighbors", "weights", "keep_empty_features", "add_indicator")

    def __init__(self, *, missing_values: _NumericMarker = np.nan, n_neighbors: _Count = 5,
                 weights: Literal["uniform", "distance"] = "uniform", keep_empty_features: bool = False,
                 add_indicator: bool = False) -> None:
        self.missing_values = missing_values
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.keep_empty_features = keep_empty_features
        self.add_indicator = add_indicator

    def _fit(self, x):
        k = _integer(self.n_neighbors, "n_neighbors", 1)
        model = _native.NeighborFill(x, k, self.weights, self.keep_empty_features, self.add_indicator,
                                     self._native_marker())
        return self._store(model, x)


class _Step(NamedTuple):
    feat_idx: int
    neighbor_feat_idx: NDArray[np.intp]
    estimator: LinearRegression


class IterativeImputer(_Imputer[ArrayLike]):
    """Initialize dense gaps with a numeric strategy, then replay Bayesian ridge predictions.

    With ``initial_strategy="constant"``, ``fill_value`` defaults to zero.
    """
    n_iter_: int
    converged_: bool
    n_features_with_missing_: int
    initial_statistics_: NDArray[np.float64]
    fill_value: _NumericMarker | None = None
    _params = ("missing_values", "max_iter", "tol", "n_nearest_features", "initial_strategy", "fill_value", "imputation_order",
               "skip_complete", "min_value", "max_value", "random_state", "add_indicator",
               "keep_empty_features")

    def __init__(self, *, missing_values: _NumericMarker = np.nan, max_iter: _Count = 10,
                 tol: float = 1e-3, n_nearest_features: _Count | None = None,
                 initial_strategy: _Strategy = "mean", fill_value: _NumericMarker | None = None,
                 imputation_order: Literal["ascending", "descending", "roman", "arabic", "random"] = "ascending",
                 skip_complete: bool = False, min_value: float = -np.inf, max_value: float = np.inf,
                 random_state: _Count | np.random.RandomState | None = None, add_indicator: bool = False,
                 keep_empty_features: bool = False) -> None:
        self.missing_values = missing_values
        self.max_iter, self.tol = max_iter, tol
        self.n_nearest_features, self.initial_strategy = n_nearest_features, initial_strategy
        self.fill_value = fill_value
        self.imputation_order, self.skip_complete = imputation_order, skip_complete
        self.min_value, self.max_value = min_value, max_value
        self.random_state = random_state
        self.add_indicator, self.keep_empty_features = add_indicator, keep_empty_features

    def fit_transform(self, X: ArrayLike, y: object = None) -> NDArray[np.float64]:  # type: ignore[override]
        x = self._input(X)
        k = self.n_nearest_features
        if k is not None:
            k = _integer(k, "n_nearest_features", 1)
        seed = _seed(self.random_state)
        settings = (_integer(self.max_iter, "max_iter", 0), self.tol, k, seed)
        flags = (self.skip_complete, self.keep_empty_features, self.add_indicator)
        model, z = _native.Chain.fit(x, self.initial_strategy, self.imputation_order,
                                     settings, (self.min_value, self.max_value), flags, self._native_marker(),
                                     _fill_value(self.initial_strategy, self.fill_value))
        self.n_iter_, self.converged_, count, stats = model.diagnostics()
        self.n_features_with_missing_ = count // max(self.n_iter_, 1)
        self.initial_statistics_ = np.asarray(stats)
        self._store(model, x)
        return z

    def fit(self: _Chain, X: ArrayLike, y: object = None) -> _Chain:
        self.fit_transform(X)
        return self

    @property
    def imputation_sequence_(self) -> list[_Step]:
        """Expose the linear mean predictors without retaining intermediate covariances."""
        if not hasattr(self, "_model"):
            raise AttributeError("Call fit before inspecting the sequence")
        steps = []
        for target, ids, model in self._model.steps():
            predictor = LinearRegression()._linear(model, np.empty((0, len(ids))))
            steps.append(_Step(target, np.asarray(ids, dtype=np.intp), predictor))
        return steps
