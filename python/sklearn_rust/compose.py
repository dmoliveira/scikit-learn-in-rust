"""Meta-estimators for column-wise transformations and target transformations."""
import numbers
import warnings
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._base import (_csr_rows, _Estimator, _feature_block, _fit_transform, _fresh_estimator, _input_names,
                    _label_array, _not_fitted, _Regressor, _responses, _stack_blocks, _stack_names, _tags_of,
                    _transform_names)
from ._members import _ordered_map, _workers
from ._row_types import _DenseOrCSR, _Rows
from .preprocessing import FunctionTransformer
from ._column_inverse import (ColumnLineage as ColumnLineage, PartialColumns as PartialColumns,
                              _ColumnInverse)


_ColumnT = TypeVar("_ColumnT", bound="ColumnTransformer")
_TargetT = TypeVar("_TargetT", bound="TransformedTargetRegressor")


def _check_precision(name, block, dtype):
    # Joining e.g. integer IDs to indicators can promote both to float.
    # A rounded ID cannot be diagnosed later from the output alone.
    if dtype.kind not in "fc" or block.dtype.kind not in "iu":
        return
    bits = np.finfo(dtype).nmant + 1
    values = block.data if hasattr(block, "tocsr") else block
    if values.dtype.itemsize * 8 <= bits or not values.size:
        return
    if int(values.max()) > 2**bits or int(values.min()) < -(2**bits):
        # Comparing arrays directly would promote both sides again.
        if not np.array_equal(values.astype(object), values.astype(dtype).astype(object)):
            raise ValueError(f"Branch {name!r} would lose integer precision in {dtype}")


def _stack_columns(blocks, rows, sparse, active):
    result = _stack_blocks(blocks, rows, sparse=sparse)
    for (name, trans, _), block in zip(active, blocks):
        if trans == "passthrough":
            _check_precision(name, block, result.dtype)
    return result


class ColumnTransformer(_ColumnInverse, _Estimator):
    """Fit each column branch independently, even when templates are shared.

    Inspect ``transformers_`` for the fitted branches, including any
    ``remainder`` applied to unselected columns in their original order.
    ``lineage_`` maps their input columns to fitted output slices.
    Supervised encoders may return cross-fitted training values that differ
    from ``transform(X)``.
    With a sparse branch, training density strictly below ``sparse_threshold``
    selects CSR for training and later queries. Dense branches count as full.
    ``n_jobs`` bounds independent branch fits and transformations. Apply a
    numeric multiplier to a branch by name with ``transformer_weights``.
    """
    n_jobs: int | np.integer[Any] | None = None
    transformer_weights: dict[str, float] | None = None
    sparse_output_: bool
    verbose = False
    verbose_feature_names_out: bool | str | Callable[[str, str], str] = True

    def __init__(self, transformers: list[tuple[str, Any, Any]], *, remainder: Any = "drop",
                 sparse_threshold: float = 0.3, n_jobs: int | np.integer[Any] | None = None,
                 transformer_weights: dict[str, float] | None = None, verbose: bool = False,
                 verbose_feature_names_out: bool | str | Callable[[str, str], str] = True) -> None:
        self.transformers = transformers
        self.remainder = remainder
        self.sparse_threshold = sparse_threshold
        self.n_jobs = n_jobs
        self.transformer_weights = transformer_weights
        self.verbose = verbose
        self.verbose_feature_names_out = verbose_feature_names_out

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        try:
            branches = [step for _, step, _ in self.transformers] + [self.remainder]
            tags.input_tags.sparse = all(step in ("drop", "passthrough") or _tags_of(step).input_tags.sparse
                                         for step in branches)
        except (AttributeError, TypeError, ValueError):
            tags.input_tags.sparse = False
        return tags

    def _weight_block(self, name, trans, block):
        weight = self._branch_weight(name)
        if weight is None:
            return block
        result = block * weight
        if trans == "passthrough" and weight and block.dtype.kind in "iu":
            _check_precision(name, block, result.dtype)
            if result.dtype.kind in "iu" and block.size:
                values = block.data if hasattr(block, "tocsr") else block
                info = np.iinfo(result.dtype)
                for bound in (values.min(), values.max()):
                    if not info.min <= int(bound) * int(weight) <= info.max:
                        raise ValueError(f"Branch {name!r} would overflow in {result.dtype}")
        return result

    @staticmethod
    def _col_indices(arr, cols):
        n_cols = arr.shape[1]

        def _norm(c):
            if not isinstance(c, numbers.Integral) or isinstance(c, (bool, np.bool_)):
                raise ValueError("Column positions must be integers or a Boolean mask")
            idx = int(c)
            if idx < 0:
                idx += n_cols
            if not 0 <= idx < n_cols:
                raise IndexError(f"Column index {c} out of range for {n_cols} features")
            return idx

        if callable(cols):
            cols = cols(arr)
        if isinstance(cols, slice):
            return list(range(n_cols))[cols]
        if isinstance(cols, numbers.Integral):
            return [_norm(cols)]
        # Preserve bools in mixed sequences until we know this is a mask.
        seq = cols if isinstance(cols, np.ndarray) else np.asarray(cols, dtype=object)
        if seq.ndim != 1:
            raise ValueError("Expected a one-dimensional column selection")
        if seq.dtype == bool or (seq.size and all(isinstance(c, (bool, np.bool_)) for c in seq)):
            if seq.shape != (n_cols,):
                raise ValueError("Boolean mask length must match n_features_in_")
            return np.flatnonzero(seq).tolist()
        return [_norm(c) for c in seq.tolist()]

    def _branches(self, arr):
        remainder = self.remainder
        if isinstance(remainder, str):
            valid = remainder in ("drop", "passthrough")
        else:
            valid = hasattr(remainder, "transform") and (
                hasattr(remainder, "fit") or hasattr(remainder, "fit_transform")
            )
        if not valid:
            raise ValueError("remainder must be 'drop', 'passthrough' or a transformer")
        used = set()
        names = set()
        for name, trans, cols in self.transformers:
            if not isinstance(name, str) or not name or "__" in name or name in names or name in self._params:
                raise ValueError(f"Duplicate or invalid transformer name: {name!r}")
            names.add(name)
            idx = self._col_indices(arr, cols)
            used.update(idx)
            yield name, trans, idx
        remaining = [j for j in range(arr.shape[1]) if j not in used]
        if remaining:
            yield "remainder", remainder, remaining

    def fit(self: _ColumnT, X: _Rows, y: Any = None) -> _ColumnT:
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: _Rows, y: Any = None) -> _DenseOrCSR:
        workers = _workers(self.n_jobs)
        if not isinstance(self.verbose, (bool, np.bool_)):
            raise ValueError("verbose must be a Boolean")
        if not isinstance(self.sparse_threshold, numbers.Real) or not 0 <= self.sparse_threshold <= 1:
            raise ValueError("sparse_threshold must be between 0 and 1")
        verbose = self.verbose_feature_names_out
        if not isinstance(verbose, (bool, np.bool_, str)) and not callable(verbose):
            raise ValueError("verbose_feature_names_out must be a Boolean, format string or callable")
        # The dtype of an unrelated (even dropped) feature must not round
        # integer keys before a categorical branch sees its selected columns.
        arr = _csr_rows(X) if hasattr(X, "tocsr") else _label_array(X)
        if arr.ndim != 2:
            raise ValueError("Expected a feature matrix")
        fitted = list(self._branches(arr))
        indices = [i for i, (_, trans, idx) in enumerate(fitted) if idx and trans != "drop"]

        def train(i):
            name, trans, idx = fitted[i]
            start = perf_counter()
            block = arr[:, idx]
            if trans != "passthrough":
                trans = _fresh_estimator(trans)
                block = _feature_block(_fit_transform(trans, block, y))
            block = self._weight_block(name, trans, block)
            if self.verbose:
                print(f"[ColumnTransformer] Processing {name}, total={perf_counter() - start:.3f}s")
            return (name, trans, idx), block

        blocks = []
        for i, (branch, block) in zip(indices, _ordered_map(train, indices, workers)):
            fitted[i] = branch
            blocks.append(block)
        sparse = False
        if any(hasattr(b, "tocsr") for b in blocks):
            stored = sum(b.nnz if hasattr(b, "tocsr") else b.size for b in blocks)
            total = sum(b.shape[0] * b.shape[1] for b in blocks)
            sparse = total > 0 and stored / total < self.sparse_threshold
        result = _stack_columns(blocks, arr.shape[0], sparse, (fitted[i] for i in indices))
        self.lineage_ = self._column_lineage(fitted, blocks)
        self.sparse_output_ = sparse
        self.transformers_ = fitted
        self.n_features_in_ = arr.shape[1]
        return result

    def _active_branches(self):
        if not hasattr(self, "transformers_"):
            raise _not_fitted()
        return ((i, name, trans, idx) for i, (name, trans, idx) in enumerate(self.transformers_)
                if idx and trans != "drop")

    def _check_width(self, i, name, width):
        # Older pickles have fitted branches but no recorded output slices.
        if hasattr(self, "lineage_"):
            span = self.lineage_[i].output
            if width != span.stop - span.start:
                raise ValueError(f"Branch {name!r} does not match the fitted output width")

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Name each fitted branch using its original input positions."""
        branches = self._active_branches()
        names = _input_names(self.n_features_in_, input_features)
        blocks = []
        for i, name, trans, idx in branches:
            selected = names[idx]
            out = selected if trans == "passthrough" else _transform_names(name, trans, selected)
            self._check_width(i, name, len(out) if np.ndim(out) == 1 else None)
            blocks.append((name, out))
        return _stack_names(blocks, self.verbose_feature_names_out)

    def transform(self, X: _Rows) -> _DenseOrCSR:
        branches = list(self._active_branches())
        arr = _csr_rows(X) if hasattr(X, "tocsr") else _label_array(X)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError("Expected a matrix with matching feature count")

        def apply(branch):
            i, name, trans, idx = branch
            sub = arr[:, idx]
            block = sub if trans == "passthrough" else _feature_block(trans.transform(sub))
            self._check_width(i, name, block.shape[1])
            return self._weight_block(name, trans, block)

        blocks = _ordered_map(apply, branches, _workers(self.n_jobs))
        return _stack_columns(blocks, arr.shape[0], self.sparse_output_, (b[1:] for b in branches))


class TransformedTargetRegressor(_Regressor, _Estimator):
    """Fit a regression in transformed units and predict in the original units.

    A new transformer and regressor replace the fitted pair only after both
    succeed. Pass a fitted estimator as a template to reuse its configuration.
    """
    _params = ("regressor", "transformer", "func", "inverse_func", "check_inverse")

    def __init__(self, regressor: Any = None, *, transformer: Any = None,
                 func: Callable[[NDArray[np.float64]], Any] | None = None,
                 inverse_func: Callable[[NDArray[np.float64]], Any] | None = None,
                 check_inverse: bool | np.bool_ = True) -> None:
        self.regressor = regressor
        self.transformer = transformer
        self.func = func
        self.inverse_func = inverse_func
        self.check_inverse = check_inverse

    def _regressor(self):
        if self.regressor is not None:
            return self.regressor
        from .linear_model import LinearRegression
        return LinearRegression()

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        base = _tags_of(self._regressor())
        tags.input_tags.sparse = base.input_tags.sparse
        tags.target_tags.multi_output = base.target_tags.multi_output
        tags.regressor_tags.poor_score = True
        return tags

    def fit(self: _TargetT, X: _Rows, y: ArrayLike) -> _TargetT:
        if not isinstance(self.check_inverse, (bool, np.bool_)):
            raise ValueError("check_inverse must be a Boolean")
        targets, vector = _responses(y)
        if self.transformer is None:
            if (self.func is None) != (self.inverse_func is None):
                raise ValueError("Provide both func and inverse_func, or neither")
            # Keep the inverse paired with this fit even after set_params.
            transformer = FunctionTransformer(self.func, self.inverse_func, validate=True,
                                              check_inverse=self.check_inverse)
        else:
            if self.func is not None or self.inverse_func is not None:
                raise ValueError("Use either transformer or func and inverse_func")
            transformer = _fresh_estimator(self.transformer)
        # Use the fitted mapping, not a training-only fit_transform shortcut.
        transformer.fit(targets)
        if self.check_inverse:
            sample = targets[::max(1, targets.shape[0] // 10)]
            if not np.allclose(sample, transformer.inverse_transform(transformer.transform(sample))):
                warnings.warn("The provided functions or transformer are not strictly inverse of each other. "
                              "If you are sure you want to proceed regardless, set 'check_inverse=False'",
                              UserWarning, stacklevel=2)
        yt = transformer.transform(targets)
        if vector and yt.ndim == 2 and yt.shape[1] == 1:
            yt = yt[:, 0]
        regressor = _fresh_estimator(self._regressor()).fit(X, yt)
        width = X.shape[1] if hasattr(X, "shape") else np.shape(X)[1]
        self.transformer_, self.regressor_ = transformer, regressor
        self._vector_target, self.n_features_in_ = vector, width
        return self

    def predict(self, X: _Rows) -> NDArray[Any]:
        if not hasattr(self, "regressor_"):
            raise _not_fitted()
        pred, _ = _responses(self.regressor_.predict(X))
        out = self.transformer_.inverse_transform(pred)
        return out[:, 0] if self._vector_target and out.ndim == 2 and out.shape[1] == 1 else out

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...
