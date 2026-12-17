"""Describe fitted column order and invert branches with known loss semantics."""
from typing import Any, Literal, NamedTuple, overload

import numpy as np
from numpy.typing import NDArray

from ._base import _dense_block, _not_fitted
from ._sparse import numeric_entries
from .preprocessing import MaxAbsScaler, MinMaxScaler, OneHotEncoder


class ColumnLineage(NamedTuple):
    name: str
    inputs: tuple[int, ...]
    output: slice
    capability: str


class _ColumnFit(NamedTuple):
    width: int
    sparse: bool
    steps: tuple[tuple[str, Any, tuple[int, ...]], ...]
    layout: tuple[ColumnLineage, ...] | None


class PartialColumns(NamedTuple):
    values: NDArray[np.object_]
    missing: NDArray[np.bool_]
    reasons: dict[int, str]


def _capability(branch):
    # Imported lazily because the public scalers live in the package initializer.
    from . import RobustScaler, StandardScaler
    if isinstance(branch, str):
        return branch
    if type(branch) in (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler):
        return "scale"
    if type(branch) is OneHotEncoder:
        return "onehot"
    return "unsupported"


def _inverse_rows(x):
    """Keep repeated coordinates separate until their branch validates them."""
    if x.format != "coo" or x.has_canonical_format:
        return x.tocsr()
    # COO.tocsr() sums duplicates in the input dtype, so two True entries
    # can look like one and a tiny nonzero residual can disappear. Group
    # by row without reducing or promoting the other branches' values.
    from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
    order = np.argsort(x.row, kind="stable")
    offsets = np.r_[0, np.bincount(x.row, minlength=x.shape[0]).cumsum()]
    return csr_matrix((x.data[order], x.col[order], offsets), shape=x.shape)


def _clipping_mask(block, bounds, may_widen):
    """Both tails include their endpoint, even for an in-range original."""
    if np.isinf(block).any():
        raise ValueError("Expected finite scaled values or NaNs")
    with np.errstate(over="ignore", under="ignore"):
        lo, hi = np.asarray(bounds, dtype=block.dtype)
        mask = (block <= lo) | (block >= hi)
        # A wider neighboring block can hide the query precision. Compare
        # exact endpoint images, never a tolerance band around the limits.
        if may_widen:
            for dtype in (np.float16, np.float32):
                if np.dtype(dtype).itemsize >= block.dtype.itemsize:
                    continue
                a, b = np.asarray(bounds, dtype=dtype)
                if not (lo < a < hi or lo < b < hi):
                    continue
                hit = (block == a) | (block == b)
                if hit.any() and np.array_equal(block, block.astype(dtype), equal_nan=True):
                    mask |= hit
    return mask


class _ColumnInverse:
    lineage_: tuple[ColumnLineage, ...]
    transformers_: list[tuple[str, Any, list[int]]]
    n_features_in_: int
    _column_fit: _ColumnFit

    def _column_state(self) -> _ColumnFit:
        if hasattr(self, "_column_fit"):
            return self._column_fit
        if not hasattr(self, "transformers_"):
            raise _not_fitted()
        # Earlier records store only the reports, sometimes without slices.
        steps = tuple((name, step, tuple(idx)) for name, step, idx in self.transformers_)
        return _ColumnFit(self.n_features_in_, getattr(self, "sparse_output_", False),
                          steps, getattr(self, "lineage_", None))

    @staticmethod
    def _column_lineage(fitted, blocks):
        # Use actual training output widths. Recalling transform on this data
        # would be incorrect for cross-fitted target encoders.
        start = 0
        widths = iter(block.shape[1] for _, block in blocks)
        layout = []
        for name, step, cols in fitted:
            kind = _capability(step)
            end = start if kind == "drop" or not cols else start + next(widths)
            layout.append(ColumnLineage(name, tuple(cols), slice(start, end), kind))
            start = end
        return tuple(layout)

    @overload
    def inverse_transform(self, X: Any, *, partial: Literal[False] = False) -> NDArray[np.object_]: ...

    @overload
    def inverse_transform(self, X: Any, *, partial: Literal[True]) -> PartialColumns: ...

    @overload
    def inverse_transform(self, X: Any, *, partial: bool) -> NDArray[np.object_] | PartialColumns: ...

    def inverse_transform(self, X: Any, *, partial: bool = False) -> NDArray[np.object_] | PartialColumns:
        """Restore original input order, raising on information loss by default.

        ``partial=True`` returns ``PartialColumns(values, missing, reasons)``.
        The boolean mask distinguishes an unavailable cell from a real None.
        A clipped endpoint cannot identify the original reading. Use the
        same clipping settings as for ``transform``. Inverse scaling uses
        floating point. Sparse one-hot blocks stay sparse; the reconstructed
        input fields are dense.
        """
        state = self._column_state()
        layout = state.layout
        if layout is None or not hasattr(self, "lineage_"):
            raise ValueError("Refit ColumnTransformer to record fitted output slices")
        values = X if hasattr(X, "tocsr") else _dense_block(X)
        width = layout[-1].output.stop if layout else 0
        if values.ndim != 2 or not values.shape[0] or values.shape[1] != width:
            raise ValueError("Expected a nonempty matrix with the fitted output width")
        if hasattr(values, "tocsr"):
            values = _inverse_rows(values)
        shape = (values.shape[0], state.width)
        decoded = np.full(shape, None, dtype=object)
        missing = np.ones(shape, dtype=bool)
        counts = np.zeros(shape[1], dtype=int)
        # Dense extrema and passthrough branches all preserve the same
        # floating query dtype. A different branch or CSR conversion need not.
        may_widen = hasattr(values, "tocsr")
        for i, branch in enumerate(layout):
            if branch.capability != "drop" and branch.inputs:
                if (branch.capability != "passthrough" and
                        type(state.steps[i][1]) not in (MaxAbsScaler, MinMaxScaler)):
                    may_widen = True
                for col in branch.inputs:
                    counts[col] += 1
        reasons = {j: "dropped input" if count == 0 else "repeated selection"
                   for j, count in enumerate(counts) if count != 1}
        for i, branch in enumerate(layout):
            kind = branch.capability
            if kind == "drop" or not branch.inputs:
                continue
            if kind == "unsupported":
                for col in branch.inputs:
                    reasons.setdefault(col, f"{branch.name!r} has no verified inverse")
                continue
            block = values[:, branch.output]
            if kind == "scale":
                block = numeric_entries(block, allow_nan=True)
            if hasattr(block, "toarray") and (kind != "onehot" or not block.shape[1]):
                # Native CSR needs positive width. A zero-width branch
                # still encodes a baseline, but needs no indicator storage.
                block = block.toarray()
            ambiguous = None
            lost = None
            if kind == "onehot":
                # Decode and mark ambiguous cells in one native pass using
                # the same fitted vocabulary, drop and unknown policies.
                block, ambiguous = state.steps[i][1]._inverse_partial(block)
            elif kind == "scale":
                # A neighboring indicator branch can promote the whole
                # stack to complex even though the scaled values are real.
                if np.iscomplexobj(block):
                    if np.any(block.imag):
                        raise ValueError("Expected real scaled values")
                    block = block.real
                step = state.steps[i][1]
                lost = step._undefined_scales()
                # Check the scaled values before copy=False can overwrite
                # them. Skip arithmetic on endpoints with no unique inverse.
                block = block.copy()
                if type(step) in (MaxAbsScaler, MinMaxScaler) and step.clip:
                    block = step._input(block, step.n_features_in_)
                    ambiguous = _clipping_mask(block, step._bounds(), may_widen)
                    block[ambiguous] = np.nan
                block = step.inverse_transform(block)
            for j, col in enumerate(branch.inputs):
                if counts[col] != 1:
                    continue
                if lost is not None and lost[j]:
                    reasons[col] = "undefined fitted scale or center"
                    continue
                decoded[:, col] = block[:, j]
                missing[:, col] = False if ambiguous is None else ambiguous[:, j]
                if missing[:, col].any():
                    if kind == "scale":
                        decoded[missing[:, col], col] = None
                        reasons[col] = "at or beyond clipping bounds"
                    else:
                        reasons[col] = "unknown or ambiguous all-zero category"
        if partial:
            return PartialColumns(decoded, missing, reasons)
        if reasons:
            detail = "; ".join(f"column {k}: {v}" for k, v in sorted(reasons.items()))
            raise ValueError(f"Cannot reconstruct inputs: {detail}")
        return decoded
