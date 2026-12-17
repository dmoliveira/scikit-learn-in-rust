"""Describe fitted column order and invert branches with known loss semantics."""
from typing import Any, Literal, NamedTuple, overload

import numpy as np
from numpy.typing import NDArray

from ._base import _not_fitted
from ._sparse import numeric_entries
from .preprocessing import OneHotEncoder


class ColumnLineage(NamedTuple):
    name: str
    inputs: tuple[int, ...]
    output: slice
    capability: str


class PartialColumns(NamedTuple):
    values: NDArray[np.object_]
    missing: NDArray[np.bool_]
    reasons: dict[int, str]


def _capability(branch):
    # Imported lazily because the public scalers live in the package initializer.
    from . import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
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
    from scipy.sparse import csr_matrix
    order = np.argsort(x.row, kind="stable")
    offsets = np.r_[0, np.bincount(x.row, minlength=x.shape[0]).cumsum()]
    return csr_matrix((x.data[order], x.col[order], offsets), shape=x.shape)


class _ColumnInverse:
    lineage_: tuple[ColumnLineage, ...]
    transformers_: list[tuple[str, Any, list[int]]]
    n_features_in_: int

    @staticmethod
    def _column_lineage(fitted, blocks):
        # Use actual training output widths. Recalling transform on this data
        # would be incorrect for cross-fitted target encoders.
        start = 0
        widths = iter(block.shape[1] for block in blocks)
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
        Inverse scaling uses floating point. Sparse one-hot blocks stay sparse;
        the reconstructed input fields are dense.
        """
        if not hasattr(self, "lineage_"):
            if hasattr(self, "transformers_"):
                raise ValueError("Refit ColumnTransformer to record fitted output slices")
            raise _not_fitted()
        values = X if hasattr(X, "tocsr") else np.asarray(X)
        width = self.lineage_[-1].output.stop if self.lineage_ else 0
        if values.ndim != 2 or not values.shape[0] or values.shape[1] != width:
            raise ValueError("Expected a nonempty matrix with the fitted output width")
        if hasattr(values, "tocsr"):
            values = _inverse_rows(values)
        shape = (values.shape[0], self.n_features_in_)
        decoded = np.full(shape, None, dtype=object)
        missing = np.ones(shape, dtype=bool)
        counts = np.zeros(shape[1], dtype=int)
        for branch in self.lineage_:
            if branch.capability != "drop":
                for col in branch.inputs:
                    counts[col] += 1
        reasons = {j: "dropped input" if count == 0 else "repeated selection"
                   for j, count in enumerate(counts) if count != 1}
        for i, branch in enumerate(self.lineage_):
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
                block, ambiguous = self.transformers_[i][1]._inverse_partial(block)
            elif kind == "scale":
                # A neighboring indicator branch can promote the whole
                # stack to complex even though the scaled values are real.
                if np.iscomplexobj(block):
                    if np.any(block.imag):
                        raise ValueError("Expected real scaled values")
                    block = block.real
                step = self.transformers_[i][1]
                lost = step._undefined_scales()
                block = step.inverse_transform(block.copy())  # StandardScaler(copy=False) can mutate a view.
            for j, col in enumerate(branch.inputs):
                if counts[col] != 1:
                    continue
                if lost is not None and lost[j]:
                    reasons[col] = "undefined fitted scale or center"
                    continue
                decoded[:, col] = block[:, j]
                missing[:, col] = False if ambiguous is None else ambiguous[:, j]
                if missing[:, col].any():
                    reasons[col] = "unknown or ambiguous all-zero category"
        if partial:
            return PartialColumns(decoded, missing, reasons)
        if reasons:
            detail = "; ".join(f"column {k}: {v}" for k, v in sorted(reasons.items()))
            raise ValueError(f"Cannot reconstruct inputs: {detail}")
        return decoded
