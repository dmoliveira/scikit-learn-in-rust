"""Rust imputers for numeric inputs where NaN denotes a missing value."""
from copy import copy
from typing import TYPE_CHECKING, Any, Generic, Literal, NamedTuple, Protocol, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _features, _integer, _seed, _Transformer, _unpack
from ._row_types import _Rows, _SparseRows
from .linear_model import LinearRegression
from .preprocessing import _names


_Input = TypeVar("_Input", bound=_Rows)
_Dense = TypeVar("_Dense", np.bool_, np.float64)
_Fitted = TypeVar("_Fitted", bound="_ImputationNames[Any, Any, Any]")
_Chain = TypeVar("_Chain", bound="IterativeImputer")
_Scalar = TypeVar("_Scalar", bound=np.generic, covariant=True)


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

    def _input(self, X, width=None):
        return self._checked_dense(X, width)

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
        # _fit replaces the fitted attributes. Stage them on a shallow copy:
        # donor distances and sparse output casts can still fail after fit.
        candidate = copy(self)._fit(x)
        result = candidate._output(X, candidate._model.transform(x))
        self.__dict__.update(vars(candidate))
        return result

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


class MissingIndicator(_ImputationNames[_Rows, np.bool_, np.bool_]):
    """Flag all columns or just those missing values at fit time.

    On dense object arrays, test for NaN before any numeric conversion.
    In particular, ``None`` and the string ``"nan"`` are observed values.
    """
    features_: NDArray[np.intp]
    _sparse_input = True
    _allow_nan = True
    _precomputed = False
    _params = ("features", "error_on_new")

    def __init__(self, *, features="missing-only", error_on_new=True):
        self.features = features
        self.error_on_new = error_on_new

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Both the native and the precomputed paths emit Boolean flags.
        tags.transformer_tags.preserves_dtype = []
        return tags

    def _input(self, X, width=None):
        x = self._checked_matrix(X, width)
        if x.dtype.kind == "O" and isinstance(x, np.ndarray):
            # Only the gap pattern crosses the native boundary. Parsing
            # observed objects as floats can invent NaNs or overflow.
            if np.equal(x, np.inf).any() or np.equal(x, -np.inf).any():
                raise ValueError("Expected observations without infinity")
            x = np.where(np.not_equal(x, x), np.nan, 0.)
        elif x.dtype.kind not in "iuf":
            raise ValueError("Expected numeric observations or object categories; "
                             "Boolean masks are for indicator_")
        return _observations(x)

    def _fit(self, x):
        if self.features not in ("all", "missing-only"):
            raise ValueError("features must be 'all' or 'missing-only'")
        model = _native.Indicator(x, self.features == "all", self.error_on_new)
        return self._finish(model, x)

    def _finish(self, model, x, *, precomputed=False):
        self.features_ = np.asarray(model.features(), dtype=np.intp)
        self._precomputed = precomputed
        return self._store(model, x)

    @overload  # type: ignore[override]
    def transform(self, X: _SparseRows) -> _CSC[np.bool_]: ...

    @overload
    def transform(self, X: ArrayLike) -> NDArray[np.bool_]: ...

    def transform(self, X: Any) -> NDArray[np.bool_] | _CSC[np.bool_]:
        """Select flags from a Boolean mask when fitted as an imputer's indicator_."""
        if not self._precomputed:
            return super().transform(X)
        sparse = hasattr(X, "tocsc")
        if not (sparse or isinstance(X, np.ndarray)) or X.dtype != np.bool_:
            raise ValueError("Expected a Boolean missing-value mask")
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Expected one mask column per input feature")
        # Use the same fitted positions as names and the parent imputer.
        # features_ is a public report that callers can edit in place.
        _, columns = self._fitted().output_columns()
        if sparse:
            mask = X.tocsc(copy=True)
            mask.sum_duplicates()
            mask.eliminate_zeros()
            return mask[:, columns]
        return X[:, columns]


class _Imputer(_ImputationNames[_Input, np.float64, np.float32 | np.float64]):
    indicator_: MissingIndicator | None
    _allow_nan = True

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
        self.indicator_ = None if flags is None else MissingIndicator(error_on_new=False)._finish(
            flags, x, precomputed=True
        )
        return super()._store(model, x)


class SimpleImputer(_Imputer[_Rows]):
    """Fill numeric NaNs with training means or medians.

    Sparse input gives CSC output. Implicit zeros are observations.
    With ``add_indicator=True``, append a flag for each feature that was
    missing in at least one training row, even if the value column was dropped.
    """
    statistics_: NDArray[np.float64]
    _sparse_input = True
    _params = ("strategy", "add_indicator", "keep_empty_features")

    def __init__(self, *, strategy="mean", add_indicator=False, keep_empty_features=False):
        self.strategy = strategy
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features

    def _input(self, X, width=None):
        return _observations(self._checked_matrix(X, width))

    def _fit(self, x):
        model = _native.Impute(x, self.strategy, self.keep_empty_features, self.add_indicator)
        self.statistics_ = np.asarray(model.statistics())
        return self._store(model, x)

    def _output(self, X, result):
        if not isinstance(result, tuple):
            return result
        from scipy.sparse import csc_array, sparray  # type: ignore[import-untyped]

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
    """Impute each feature from neighbors with a known value for that feature."""
    _params = ("n_neighbors", "weights", "keep_empty_features", "add_indicator")

    def __init__(self, *, n_neighbors=5, weights="uniform", keep_empty_features=False,
                 add_indicator=False):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.keep_empty_features = keep_empty_features
        self.add_indicator = add_indicator

    def _fit(self, x):
        k = _integer(self.n_neighbors, "n_neighbors", 1)
        model = _native.NeighborFill(x, k, self.weights, self.keep_empty_features, self.add_indicator)
        return self._store(model, x)


class _Step(NamedTuple):
    feat_idx: int
    neighbor_feat_idx: NDArray[np.intp]
    estimator: LinearRegression


class IterativeImputer(_Imputer[ArrayLike]):
    """Chained Bayesian ridge means with a reproducible order and predictor sampling."""
    n_iter_: int
    converged_: bool
    n_features_with_missing_: int
    initial_statistics_: NDArray[np.float64]
    _params = ("max_iter", "tol", "n_nearest_features", "initial_strategy", "imputation_order",
               "skip_complete", "min_value", "max_value", "random_state", "add_indicator",
               "keep_empty_features")

    def __init__(self, *, max_iter=10, tol=1e-3, n_nearest_features=None, initial_strategy="mean",
                 imputation_order="ascending", skip_complete=False, min_value=-np.inf,
                 max_value=np.inf, random_state=None, add_indicator=False, keep_empty_features=False):
        self.max_iter, self.tol = max_iter, tol
        self.n_nearest_features, self.initial_strategy = n_nearest_features, initial_strategy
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
                                     settings, (self.min_value, self.max_value), flags)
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
