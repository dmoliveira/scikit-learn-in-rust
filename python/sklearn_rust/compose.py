"""Meta-estimators for column-wise transformations and target transformations."""
import numbers
from typing import Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._base import (_Estimator, _feature_block, _fit_transform, _fresh_estimator, _input_names,
                    _not_fitted, _Regressor, _responses, _sparse_branch, _stack_blocks,
                    _stack_names, _tags_of, _Transformer, _transform_names)
from .preprocessing import FunctionTransformer
from ._column_inverse import (ColumnLineage as ColumnLineage, PartialColumns as PartialColumns,
                              _ColumnInverse)


_ColumnT = TypeVar("_ColumnT", bound="ColumnTransformer")


def _column_input(X):
    if not hasattr(X, "tocsr"):
        return np.asarray(X)
    # Column indexing needs a subscriptable format. Combine duplicates in
    # the original dtype before any branch can promote a split integer key.
    arr = X if X.format in ("csr", "csc") else X.tocsr()
    if not arr.has_canonical_format:
        arr = arr.copy()
        arr.sum_duplicates()
    return arr


def _stack_columns(blocks, rows, sparse, passthrough):
    result = _stack_blocks(blocks, rows, sparse=sparse)
    # Joining e.g. integer IDs to indicators can promote both to float.
    # A rounded ID cannot be diagnosed later from the output alone.
    if result.dtype.kind in "fc":
        bits = np.finfo(result.dtype).nmant + 1
        for name, block in passthrough:
            if block.dtype.kind not in "iu" or block.dtype.itemsize * 8 <= bits:
                continue
            if hasattr(block, "tocsr"):
                block = block.data  # Implicit zeros are exact in every output dtype.
            if block.size and (int(block.max()) > 2**bits or int(block.min()) < -(2**bits)):
                # Comparing arrays directly would promote both sides again.
                original = block.astype(object)
                promoted = block.astype(result.dtype).astype(object)
                if not np.array_equal(original, promoted):
                    raise ValueError(f"Branch {name!r} would lose integer precision in {result.dtype}")
    return result


class ColumnTransformer(_ColumnInverse, _Transformer):
    """Fit each column branch independently, even when templates are shared.

    Inspect ``transformers_`` for the fitted branches, including any
    ``remainder`` applied to unselected columns in their original order.
    ``lineage_`` maps their input columns to fitted output slices.
    Supervised encoders may return cross-fitted training values that differ
    from ``transform(X)``.
    Sparse inputs stay sparse when selecting columns. Use compatible branches
    such as ``StandardScaler(with_mean=False)`` for the selected columns.
    With a sparse branch, training density strictly below ``sparse_threshold``
    selects CSR for training and later queries. Dense branches count as full.
    """
    _params = ("transformers", "remainder", "sparse_threshold", "verbose_feature_names_out")
    verbose_feature_names_out = True

    def __init__(self, transformers, *, remainder="drop", sparse_threshold=0.3,
                 verbose_feature_names_out=True):
        self.transformers = transformers
        self.remainder = remainder
        self.sparse_threshold = sparse_threshold
        self.verbose_feature_names_out = verbose_feature_names_out

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = (_sparse_branch(self.remainder) and
                                  all(_sparse_branch(step) for _, step, _ in self.transformers))
        return tags

    @staticmethod
    def _col_indices(arr, cols):
        n_cols = arr.shape[1]
        def _norm(c):
            idx = int(c)
            if idx < 0:
                idx += n_cols
            if not 0 <= idx < n_cols:
                raise IndexError(f"Column index {c} out of range for {n_cols} features")
            return idx

        if callable(cols):
            cols = cols(arr.copy())
        if isinstance(cols, slice):
            return list(range(n_cols)[cols])
        if isinstance(cols, (int, np.integer)) and not isinstance(cols, bool):
            return [_norm(cols)]
        seq = np.asarray(cols)
        if seq.dtype == bool:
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
        for name, trans, cols in self.transformers:
            idx = self._col_indices(arr, cols)
            used.update(idx)
            yield name, trans, idx
        remaining = [j for j in range(arr.shape[1]) if j not in used]
        if remaining:
            yield "remainder", remainder, remaining

    # Column branches do not accept arbitrary fit keywords from the generic estimator.
    def fit(self: _ColumnT, X: Any, y: Any = None) -> _ColumnT:  # type: ignore[override]
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        if not isinstance(self.sparse_threshold, numbers.Real) or not 0 <= self.sparse_threshold <= 1:
            raise ValueError("sparse_threshold must be between 0 and 1")
        verbose = self.verbose_feature_names_out
        if not isinstance(verbose, (bool, np.bool_, str)) and not callable(verbose):
            raise ValueError("verbose_feature_names_out must be a Boolean, format string or callable")
        arr = _column_input(X)
        if arr.ndim != 2:
            raise ValueError("Expected a feature matrix")
        blocks = []
        fitted = []
        passthrough = []
        for name, trans, idx in self._branches(arr):
            if idx and trans != "drop":
                sub = arr[:, idx]
                if trans == "passthrough":
                    passthrough.append((name, sub))
                else:
                    trans = _fresh_estimator(trans)
                    sub = _feature_block(_fit_transform(trans, sub, y))
                blocks.append(sub)
            fitted.append((name, trans, idx))
        sparse = False
        if any(hasattr(b, "tocsr") for b in blocks):
            stored = sum(b.nnz if hasattr(b, "tocsr") else b.size for b in blocks)
            total = sum(b.shape[0] * b.shape[1] for b in blocks)
            sparse = total > 0 and stored / total < self.sparse_threshold
        result = _stack_columns(blocks, arr.shape[0], sparse, passthrough)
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

    def transform(self, X):
        branches = self._active_branches()
        arr = _column_input(X)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError("Expected a matrix with matching feature count")
        blocks = []
        passthrough = []
        for i, name, trans, idx in branches:
            sub = arr[:, idx]
            if trans == "passthrough":
                block = sub
                passthrough.append((name, block))
            else:
                block = _feature_block(trans.transform(sub))
            self._check_width(i, name, block.shape[1])
            blocks.append(block)
        return _stack_columns(blocks, arr.shape[0], self.sparse_output_, passthrough)


class TransformedTargetRegressor(_Regressor, _Estimator):
    """Fit a regression in transformed units and predict in the original units.

    A new transformer and regressor replace the fitted pair only after both
    succeed. Pass a fitted estimator as a template to reuse its configuration.
    """
    _params = ("regressor", "transformer", "func", "inverse_func")

    def __init__(self, regressor=None, *, transformer=None, func=None, inverse_func=None):
        self.regressor = regressor
        self.transformer = transformer
        self.func = func
        self.inverse_func = inverse_func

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

    def fit(self, X, y):
        targets, vector = _responses(y)
        if self.transformer is None:
            if (self.func is None) != (self.inverse_func is None):
                raise ValueError("Provide both func and inverse_func, or neither")
            # Keep the inverse paired with this fit even after set_params.
            transformer = FunctionTransformer(self.func, self.inverse_func, validate=True)
        else:
            if self.func is not None or self.inverse_func is not None:
                raise ValueError("Use either transformer or func and inverse_func")
            transformer = _fresh_estimator(self.transformer)
        # Use the fitted mapping, not a training-only fit_transform shortcut.
        transformer.fit(targets)
        yt = transformer.transform(targets)
        if vector and yt.ndim == 2 and yt.shape[1] == 1:
            yt = yt[:, 0]
        regressor = _fresh_estimator(self._regressor()).fit(X, yt)
        width = X.shape[1] if hasattr(X, "shape") else np.shape(X)[1]
        self.transformer_, self.regressor_ = transformer, regressor
        self._vector_target, self.n_features_in_ = vector, width
        return self

    def predict(self, X):
        if not hasattr(self, "regressor_"):
            raise _not_fitted()
        pred, _ = _responses(self.regressor_.predict(X))
        out = self.transformer_.inverse_transform(pred)
        return out[:, 0] if self._vector_target and out.ndim == 2 and out.shape[1] == 1 else out
