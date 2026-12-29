"""Describe fitted column order and invert branches with known loss semantics."""
from numbers import Real
from typing import Any, Literal, NamedTuple, overload

import numpy as np
from numpy.typing import NDArray

from ._base import _csr_rows, _features, _label_array, _not_fitted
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


def _undefined_scales(step):
    """A feature with no observed fit values can send every new value to NaN."""
    lost = np.zeros(step.n_features_in_, dtype=bool)
    for name in ("mean_", "center_", "min_", "scale_"):
        values = getattr(step, name, None)
        if values is not None:
            lost |= ~np.isfinite(values)
            if name == "scale_":
                lost |= values == 0
    return lost


class _ColumnInverse:
    lineage_: tuple[ColumnLineage, ...]
    transformers_: list[tuple[str, Any, list[int]]]
    n_features_in_: int
    transformer_weights: dict[str, float] | None

    def _branch_weight(self, name):
        weights = self.transformer_weights
        if weights is None:
            return None
        if not isinstance(weights, dict):
            raise ValueError("transformer_weights must be a dictionary or None")
        if name not in weights:
            return None
        value = weights[name]
        if not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"Expected a finite scalar weight for branch {name!r}")
        return value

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
        values = _csr_rows(X) if hasattr(X, "tocsr") else _label_array(X)
        width = self.lineage_[-1].output.stop if self.lineage_ else 0
        if values.ndim != 2 or not values.shape[0] or values.shape[1] != width:
            raise ValueError("Expected a nonempty matrix with the fitted output width")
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
            weight = self._branch_weight(branch.name)
            if weight == 0:
                for col in branch.inputs:
                    reasons.setdefault(col, f"{branch.name!r} has zero weight")
                continue
            if kind == "unsupported":
                for col in branch.inputs:
                    reasons.setdefault(col, f"{branch.name!r} has no verified inverse")
                continue
            block = values[:, branch.output]
            if hasattr(block, "toarray") and (kind != "onehot" or not block.shape[1]):
                # Native CSR needs positive width. A zero-width branch
                # still encodes a baseline, but needs no indicator storage.
                block = block.toarray()
            if weight is not None and weight != 1:
                if hasattr(block, "tocsr"):
                    # Sparse scalar division can multiply by a rounded
                    # reciprocal: 49 * (1 / 49) is not an exact indicator.
                    indicators = block.tocsr(copy=True)
                    indicators.data = indicators.data / weight
                    block = indicators
                elif kind == "passthrough" and block.dtype.kind in "iu" and isinstance(weight, (int, np.integer)):
                    block = block // weight
                else:
                    block = block / weight
            ambiguous = None
            lost = None
            if kind == "onehot":
                # A label may literally be None or "infrequent_sklearn".
                # Ask for loss information before converting native labels.
                step = self.transformers_[i][1]
                rows, ambiguous = step._fitted().recover(_features(block))
                block = np.asarray(rows, dtype=object)
            elif kind != "passthrough":
                step = self.transformers_[i][1]
                if kind == "scale":
                    lost = _undefined_scales(step)
                    block = block.copy()  # StandardScaler(copy=False) can mutate a view.
                block = step.inverse_transform(block)
            for j, col in enumerate(branch.inputs):
                if counts[col] != 1:
                    continue
                if lost is not None and lost[j]:
                    reasons[col] = "undefined fitted scale or center"
                    continue
                decoded[:, col] = block[:, j]
                missing[:, col] = False
                if ambiguous is not None and ambiguous[:, j].any():
                    reasons[col] = "unknown, infrequent or ambiguous category"
                    decoded[ambiguous[:, j], col] = None
                    missing[ambiguous[:, j], col] = True
        if partial:
            return PartialColumns(decoded, missing, reasons)
        if reasons:
            detail = "; ".join(f"column {k}: {v}" for k, v in sorted(reasons.items()))
            raise ValueError(f"Cannot reconstruct inputs: {detail}")
        return decoded
