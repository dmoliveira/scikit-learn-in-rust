"""Reduce repeated coordinates before a dtype or storage conversion can lose them."""
from copy import copy
from fractions import Fraction

import numpy as np


def _total(values):
    if values.dtype.kind in "biu":
        return sum(map(int, values))
    return sum(Fraction(*v.as_integer_ratio()) for v in values)


def combine_duplicates(x, convert, *, dtype=None, min_run=2, allow_nan=False, singles=None):
    """Reduce repeated coordinates from the originals, optionally mapping singleton values."""
    x = x.tocoo(copy=True)
    source = x.data
    missing = not np.isfinite(source).all()
    if missing:
        # NaN propagates within a reading but must never hide infinity.
        if not allow_nan or np.isinf(source).any() or (np.iscomplexobj(source) and np.isnan(source.imag).any()):
            raise ValueError("Expected finite sparse entries")
    if singles is not None:
        x.data = singles(source)
    elif dtype is not None:
        x.data = source.astype(dtype, copy=False)
    order = np.lexsort((x.col, x.row))
    rows, cols = x.row[order], x.col[order]
    different = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    edges = np.flatnonzero(np.r_[True, different, True])
    for i in np.flatnonzero(np.diff(edges) >= min_run):
        group = order[edges[i]:edges[i + 1]]
        values = source[group]
        if np.iscomplexobj(values) and _total(values.imag):
            raise ValueError("Expected real sparse entries")
        # Leave only one contribution for the subsequent CSR reduction.
        # Storing a zero at this coordinate is distinct from dropping it.
        x.data[group[0]] = (np.nan if missing and np.isnan(values.real).any()
                            else convert(_total(values.real)))
        x.data[group[1:]] = 0
    return x


def _rounded(value):
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("sparse entry overflow") from exc
    if value and not number:
        raise ValueError("sparse entry underflow")
    return number


def numeric_entries(x, *, allow_nan=False):
    """Round each logical coordinate once before CSR conversion or densification."""
    if getattr(x, "has_canonical_format", True):
        return x
    values = x.data
    if np.iscomplexobj(values):
        # A neighboring branch can promote a real block to complex. Leave
        # singleton imaginary parts visible for validation after summation.
        return combine_duplicates(x, _rounded, dtype=np.complex128, allow_nan=allow_nan)
    # Even if every entry belonged to a single cell, every intermediate
    # sum of these integral contributions would be exact in float64.
    limit = 2**53 // max(1, values.size)
    if (values.min(initial=0).item() >= -limit and values.max(initial=0).item() <= limit
            and (values.dtype.kind in "biu" or np.array_equal(values, np.trunc(values)))):
        return x.astype(np.float64, copy=False)
    # Two binary64 values need only one rounded addition. Wider integers
    # can already lose their difference when converted individually.
    pair = values.dtype.kind == "f" and values.dtype.itemsize <= 8
    if pair and x.format == "coo" and np.isfinite(values).all():
        # Count multiplicities without reducing the original contributions.
        # For ordinary COO batches this avoids a second, global sort.
        counts = copy(x)
        counts.data = np.ones(values.size, dtype=np.intp)
        if counts.tocsr().data.max(initial=0) <= 2:
            return x.astype(np.float64, copy=False)
    return combine_duplicates(x, _rounded, dtype=np.float64, min_run=3 if pair else 2, allow_nan=allow_nan)


def logical_entries(x, *, allow_nan=False):
    """Combine repeated real coordinates, preserving unrelated integer keys and explicit zeros.

    ColumnTransformer counts storage before this step. FeatureUnion needs
    the resulting readings before multiplying a branch by its weight.
    """
    if getattr(x, "has_canonical_format", True) or x.dtype.kind not in "biuf":
        return x
    # COO does not promise uniqueness, even for a simple unsorted list.
    # Count positions without adding any of the actual values.
    counts = copy(x)
    counts.data = np.ones(x.data.shape, dtype=np.intp)
    rows = counts.tocsr(copy=True)
    rows.sum_duplicates()
    if rows.nnz == x.nnz:
        return x
    if x.dtype.kind in "biu":
        # A repeated small integer must not promote an unrelated 64-bit
        # reading to double. Only the final sum needs to fit the storage.
        dtype = np.int64 if x.dtype.kind == "i" else np.uint64
        try:
            entries = combine_duplicates(x, int, dtype=dtype)
        except OverflowError as exc:
            raise ValueError("Sparse integer total exceeds 64-bit storage") from exc
        if x.dtype.itemsize < 8:
            lo, hi = (0, 1) if x.dtype.kind == "b" else (np.iinfo(x.dtype).min, np.iinfo(x.dtype).max)
            if entries.data.min() >= lo and entries.data.max() <= hi:
                entries.data = entries.data.astype(x.dtype)
    else:
        entries = numeric_entries(x, allow_nan=allow_nan)
    rows = entries.tocsr(copy=True)
    rows.sum_duplicates()
    return rows.asformat(x.format)
