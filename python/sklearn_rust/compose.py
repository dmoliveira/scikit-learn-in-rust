"""Meta-estimators for column-wise transformations and target transformations."""
import numbers
from typing import Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._base import (_checked_steps, _compact_block, _dense_block, _Estimator, _feature_block,
                    _fit_transform, _input_names, _not_fitted, _Regressor, _responses,
                    _stack_blocks, _stack_names, _tags_of, _Transformer, _transform_names)
from ._members import _fit_member, _fresh_member, _member_input
from .frozen import _frozen
from .preprocessing import FunctionTransformer
from ._column_inverse import (ColumnLineage as ColumnLineage, PartialColumns as PartialColumns,
                              _ColumnFit, _ColumnInverse)


_ColumnT = TypeVar("_ColumnT", bound="ColumnTransformer")


def _sparse_output(blocks, threshold):
    if not any(hasattr(b, "tocsr") for _, b in blocks):
        return False
    stored = sum(int(b.nnz) if hasattr(b, "tocsr") else b.size for _, b in blocks)
    total = sum(int(b.shape[0]) * int(b.shape[1]) for _, b in blocks)
    return total > 0 and stored / total < threshold


def _column_input(X):
    # Capture the entire table before a selector or a branch can edit it.
    # A heterogeneous sequence may still have homogeneous numeric branches.
    # Respect an explicitly supplied object array, including its key order.
    arr = _dense_block(X, snapshot=True)
    infer = (arr.dtype.kind == "O" and isinstance(X, (list, tuple))
             and not (X and isinstance(X[0], np.ndarray) and X[0].dtype.kind == "O"))
    dtypes = None
    if arr.dtype.kind == "O" and arr.ndim == 2 and hasattr(X, "iloc"):
        dtypes = tuple(X.dtypes)

    def select(idx, trans):
        block = arr[:, idx]
        if infer:
            typed = _compact_block(block)
        elif dtypes is not None:
            dtype = dtypes[idx[0]]
            if not isinstance(dtype, np.dtype) or any(dtypes[j] != dtype for j in idx):
                return block
            typed = block.astype(dtype, copy=False)
        else:
            return block
        # Rejoining a string branch from a mixed table would stringify
        # unrelated passthrough values and indicators.
        return block if trans == "passthrough" and typed.dtype.kind in "SU" else typed

    return arr, select


class ColumnTransformer(_ColumnInverse, _Transformer):
    """Fit each column branch independently, even when templates are shared.

    Inspect ``transformers_`` for the fitted branches, including any
    ``remainder`` applied to unselected columns in their original order.
    ``output_indices_`` maps each branch name to its fitted column slice.
    ``lineage_`` maps their input columns to fitted output slices.
    Supervised encoders may return cross-fitted training values that differ
    from ``transform(X)``.
    With a sparse branch, training density strictly below ``sparse_threshold``
    selects CSR for training and later queries. Dense branches count as full.
    """
    _params = ("transformers", "remainder", "sparse_threshold", "verbose_feature_names_out")
    _named_collection = "transformers"
    verbose_feature_names_out = True

    def __init__(self, transformers, *, remainder="drop", sparse_threshold=0.3,
                 verbose_feature_names_out=True):
        self.transformers = transformers
        self.remainder = remainder
        self.sparse_threshold = sparse_threshold
        self.verbose_feature_names_out = verbose_feature_names_out

    @staticmethod
    def _col_indices(arr, cols):
        n_cols = arr.shape[1]
        def _norm(c):
            if not isinstance(c, numbers.Integral) or isinstance(c, (bool, np.bool_)):
                raise ValueError("Expected integer column indices or a Boolean mask")
            idx = int(c)
            if idx < 0:
                idx += n_cols
            if not 0 <= idx < n_cols:
                raise IndexError(f"Column index {c} out of range for {n_cols} features")
            return idx

        if isinstance(cols, slice):
            return list(range(n_cols))[cols]
        if isinstance(cols, (int, np.integer)) and not isinstance(cols, bool):
            return [_norm(cols)]
        # Inferring a common dtype for a list can turn [True, 0] into
        # two indices, or promote mixed signed/unsigned integers to floats.
        seq = cols if isinstance(cols, np.ndarray) else np.asarray(cols, dtype=object)
        if seq.ndim != 1:
            raise ValueError("Expected a one-dimensional column selection")
        if seq.dtype == bool or (seq.dtype == object and seq.size and
                                 all(isinstance(c, (bool, np.bool_)) for c in seq)):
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
        # Freeze explicit positions before a callable can change a later
        # selector. Each callback gets its own matrix, as fitted branches do.
        steps = _checked_steps(self.transformers, self._params)
        plan = [(name, trans, cols if callable(cols) else self._col_indices(arr, cols))
                for name, trans, cols in steps]
        branches = []
        used = set()
        for name, trans, idx in plan:
            if callable(idx):
                idx = self._col_indices(arr, idx(arr.copy()))
            used.update(idx)
            branches.append((name, trans, idx))
        remaining = [j for j in range(arr.shape[1]) if j not in used]
        if remaining:
            branches.append(("remainder", remainder, remaining))
        return branches

    # Column branches do not accept arbitrary fit keywords from the generic estimator.
    def fit(self: _ColumnT, X: Any, y: Any = None) -> _ColumnT:  # type: ignore[override]
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        threshold = self.sparse_threshold
        if not isinstance(threshold, numbers.Real) or not 0 <= threshold <= 1:
            raise ValueError("sparse_threshold must be between 0 and 1")
        verbose = self.verbose_feature_names_out
        if not isinstance(verbose, (bool, np.bool_, str)) and not callable(verbose):
            raise ValueError("verbose_feature_names_out must be a Boolean, format string or callable")
        arr, select = _column_input(X)
        if arr.ndim != 2:
            raise ValueError("Expected a feature matrix")
        y = _member_input(y)
        blocks = []
        fitted = []
        # Resolve selectors and the remainder before any branch fits. A
        # callback can mutate the caller's list or a later selector in place.
        for name, trans, idx in self._branches(arr):
            if idx and trans != "drop":
                sub = select(idx, trans)
                if trans != "passthrough":
                    trans = _fresh_member(trans)
                    out = _fit_transform(trans, sub, _member_input(y))
                    sub = _feature_block(out, name, len(arr)).copy()
                blocks.append((name, sub))
            fitted.append((name, trans, idx))
        sparse = _sparse_output(blocks, threshold)
        result = _stack_blocks(blocks, len(arr), sparse=sparse)
        layout = self._column_lineage(fitted, blocks)
        # Only skipped branches use the conventional 0:0 slice. Active
        # zero-width outputs retain their position in the fitted layout.
        positions = {b.name: b.output if b.inputs and b.capability != "drop" else slice(0, 0)
                     for b in layout}
        positions.setdefault("remainder", slice(0, 0))
        # Share the fitted steps, but keep order, selectors, widths and
        # storage together even if the caller rearranges the reports.
        steps = tuple((b.name, step, b.inputs) for b, (_, step, _) in zip(layout, fitted))
        self._column_fit = _ColumnFit(arr.shape[1], bool(sparse), steps, layout)
        self.lineage_ = layout
        self.sparse_output_ = sparse
        self.transformers_ = fitted
        self.output_indices_ = positions
        self.n_features_in_ = arr.shape[1]
        return result

    def _active_branches(self, state):
        active = []
        for i, (name, trans, idx) in enumerate(state.steps):
            if idx and trans != "drop":
                span = (state.layout[i].output if state.layout is not None
                        else getattr(self, "output_indices_", {}).get(name))
                width = span.stop - span.start if span is not None else None
                active.append((name, trans, list(idx), width))
        return active

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Name each fitted branch using its original input positions."""
        state = self._column_state()
        branches = self._active_branches(state)
        names = _input_names(state.width, input_features).copy()
        verbose = self.verbose_feature_names_out
        blocks = []
        for name, trans, idx, width in branches:
            selected = names[idx]
            out = selected if trans == "passthrough" else _transform_names(name, trans, selected, width)
            blocks.append((name, out))
        return _stack_names(blocks, verbose)

    def transform(self, X):
        state = self._column_state()
        branches = self._active_branches(state)
        arr, select = _column_input(X)
        if arr.ndim != 2 or arr.shape[1] != state.width:
            raise ValueError("Expected a matrix with matching feature count")
        blocks = []
        for name, trans, idx, width in branches:
            sub = select(idx, trans)
            if trans != "passthrough":
                sub = _feature_block(trans.transform(sub), name, len(arr), width).copy()
            blocks.append((name, sub))
        return _stack_blocks(blocks, len(arr), sparse=state.sparse)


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
            transformer = _fresh_member(self.transformer)
        # A target can be a view of X. Fit and apply the mapping on
        # separate copies so neither callback can change the design.
        if _frozen(transformer):
            transformer.fit(_member_input(targets), None)  # sklearn requires y
        else:
            transformer.fit(_member_input(targets))
        yt = transformer.transform(_member_input(targets))
        if vector and yt.ndim == 2 and yt.shape[1] == 1:
            yt = yt[:, 0]
        regressor = _fit_member(self._regressor(), X, yt)
        width = X.shape[1] if hasattr(X, "shape") else np.shape(X)[1]
        self.transformer_, self.regressor_ = transformer, regressor
        self._vector_target, self.n_features_in_ = vector, width
        return self

    def predict(self, X):
        if not hasattr(self, "regressor_"):
            raise _not_fitted()
        pred, _ = _responses(self.regressor_.predict(_member_input(X)))
        # An in-place inverse must not rescale a predictor's cached values.
        out = self.transformer_.inverse_transform(_member_input(pred))
        return out[:, 0] if self._vector_target and out.ndim == 2 and out.shape[1] == 1 else out
