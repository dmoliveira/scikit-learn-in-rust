"""Combine repeated readings before rounding each native feature to float64."""
from math import fsum
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _coordinate_sum(values: NDArray[Any]) -> float:
    if values.dtype.kind in "biu":
        return float(sum(map(int, values)))
    if values.dtype.itemsize <= 8:
        try:
            return fsum(values)
        except OverflowError:
            pass  # Later terms can bring an overflowing subtotal back into range.
    from fractions import Fraction
    if np.isnan(values).any():
        return np.nan
    try:
        return float(sum(Fraction(*v.as_integer_ratio()) for v in values))
    except OverflowError as exc:
        raise ValueError("Expected finite sparse coordinate sums") from exc


def _sorted_rows(source: Any, rows: Any) -> Any:
    """Put the original terms in CSR order without reducing or casting them."""
    if source.format != "coo":
        return source if source.has_sorted_indices else source.sorted_indices()
    order = np.argsort(source.row, kind="stable")
    offsets = np.r_[0, np.bincount(source.row, minlength=source.shape[0]).cumsum()]
    result = type(rows)((source.data[order], source.col[order], offsets), shape=source.shape)
    result.sort_indices()
    return result


def correct_sums(source: Any, rows: Any) -> bool:
    """Repair a private float64 CSR reduction. Report changes for DBSCAN's core rows."""
    values = source.data
    if values.dtype.kind == "f" and np.isinf(values).any():
        # Opposite infinities, or infinity plus NaN, must not become a gap.
        raise ValueError("Expected finite sparse entries or NaN")
    # Two binary64 terms already get one rounded addition. Wide integers
    # can lose a difference even before that first addition.
    pair_exact = values.dtype.kind == "f" and values.dtype.itemsize <= 8
    # At most all removed entries and one survivor can belong to a single cell.
    terms = int(source.nnz - rows.nnz) + 1
    if pair_exact and terms == 2:
        return False
    limit = 2**53 // terms
    if (values.min().item() >= -limit and values.max().item() <= limit
            and (values.dtype.kind in "biu" or np.array_equal(values, np.trunc(values)))):
        return False  # Every intermediate integer sum fits exactly.

    source = _sorted_rows(source, rows)
    # Mark repetitions, breaking runs at every row boundary, including
    # empty rows. Changes in this mask delimit the repeated cells only.
    same = np.empty(source.nnz + 1, dtype=bool)
    np.equal(source.indices[1:], source.indices[:-1], out=same[1:-1])
    same[source.indptr] = False
    if pair_exact and not np.any(same[1:] & same[:-1]):
        return False
    first, last = np.flatnonzero(same[1:] != same[:-1]).reshape(-1, 2).T
    # Subtract all terms removed up to and including this coordinate.
    index = last - np.cumsum(last - first)
    changed = False
    for i in np.flatnonzero(last - first >= (2 if pair_exact else 1)):
        value = _coordinate_sum(source.data[first[i]:last[i] + 1])
        if value != rows.data[index[i]]:
            rows.data[index[i]] = value
            changed = True
    return changed
