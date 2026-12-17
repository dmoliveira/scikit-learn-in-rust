"""Reduce repeated coordinates before a dtype or storage conversion can lose them."""
from fractions import Fraction

import numpy as np


def _total(values):
    if values.dtype.kind in "biu":
        return sum(map(int, values))
    return sum(Fraction(*v.as_integer_ratio()) for v in values)


def combine_duplicates(x, convert, *, dtype=None, min_run=2):
    """Reduce runs of at least min_run entries, leaving shorter ones to CSR."""
    x = x.tocoo(copy=True)
    source = x.data
    if not np.isfinite(source).all():
        raise ValueError("Expected finite sparse entries")
    if dtype is not None:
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
        x.data[group[0]] = convert(_total(values.real))
        x.data[group[1:]] = 0
    return x
