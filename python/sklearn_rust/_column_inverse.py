"""Describe fitted column order and invert branches with known loss semantics."""
from typing import NamedTuple

import numpy as np

from ._base import _not_fitted
from .preprocessing import OneHotEncoder


class ColumnLineage(NamedTuple):
    name: str
    inputs: tuple[int, ...]
    output: slice
    capability: str


class PartialColumns(NamedTuple):
    values: np.ndarray
    missing: np.ndarray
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


def _ambiguous_zeros(encoder, block):
    """An ignored unknown is indistinguishable from a dropped reference."""
    start = 0
    for categories in encoder._output_categories():
        end = start + len(categories)
        yield np.all(block[:, start:end] == 0, axis=1)
        start = end


class _ColumnInverse:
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

    def get_feature_names_out(self, input_features=None):
        """Name the fitted output in concatenation order, prefixed by branch."""
        if not hasattr(self, "lineage_"):
            raise _not_fitted()
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        names = np.asarray(input_features, dtype=object)
        if names.shape != (self.n_features_in_,):
            raise ValueError("Expected one name per input feature")
        result = []
        for branch, (_, step, _) in zip(self.lineage_, self.transformers_):
            if not branch.inputs or branch.capability == "drop":
                continue
            labels = names[list(branch.inputs)]
            if branch.capability not in ("passthrough", "scale"):
                if not hasattr(step, "get_feature_names_out"):
                    raise AttributeError(f"Branch {branch.name!r} does not provide get_feature_names_out")
                labels = step.get_feature_names_out(labels)
            if np.shape(labels) != (branch.output.stop - branch.output.start,):
                raise ValueError(f"Branch {branch.name!r} names do not match the fitted output width")
            result.extend(f"{branch.name}__{label}" for label in labels)
        return np.asarray(result, dtype=object)

    def inverse_transform(self, X, *, partial=False):
        """Restore original input order, raising on information loss by default.

        ``partial=True`` returns ``PartialColumns(values, missing, reasons)``.
        The boolean mask distinguishes an unavailable cell from a real None.
        Inverse scaling uses floating point. Sparse inputs are materialized.
        """
        if not hasattr(self, "lineage_"):
            raise _not_fitted()
        values = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        width = self.lineage_[-1].output.stop if self.lineage_ else 0
        if values.ndim != 2 or not len(values) or values.shape[1] != width:
            raise ValueError("Expected a nonempty matrix with the fitted output width")
        shape = (len(values), self.n_features_in_)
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
            ambiguous = None
            if kind != "passthrough":
                step = self.transformers_[i][1]
                if kind == "onehot" and step._ignore_unknown:
                    ambiguous = list(_ambiguous_zeros(step, block))
                block = step.inverse_transform(block.copy())
            for j, col in enumerate(branch.inputs):
                if counts[col] != 1:
                    continue
                decoded[:, col] = block[:, j]
                missing[:, col] = False
                if ambiguous is not None and ambiguous[j].any():
                    reasons[col] = "unknown or ambiguous all-zero category"
                    decoded[ambiguous[j], col] = None
                    missing[ambiguous[j], col] = True
        if partial:
            return PartialColumns(decoded, missing, reasons)
        if reasons:
            detail = "; ".join(f"column {k}: {v}" for k, v in sorted(reasons.items()))
            raise ValueError(f"Cannot reconstruct inputs: {detail}")
        return decoded
