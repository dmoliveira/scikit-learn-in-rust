"""Measure tail loss in long normalized rows against independent unit formulas."""
import math

import numpy as np
from scipy import sparse

from sklearn_rust import Normalizer, TfidfTransformer


def rows(norm):
    # With all entries positive and every column present, all IDFs are
    # exactly one. Each tiny contribution is less than half an ulp at 1.
    for n in (64, 1024, 16384, 65536):
        for exponent in (54, 56, 60):
            tail = 2. ** (-exponent if norm == "l1" else -exponent // 2)
            x = np.full((3, n + 1), tail)
            x[np.arange(3), [0, n // 2, n]] = 1.
            unit = math.fsum(x[0]) if norm == "l1" else math.hypot(*x[0])
            yield np.vstack([np.ldexp(x, power) for power in (-900, 0, 900)]), np.tile(x / unit, (3, 1))


def measure(model, norm):
    cells = wrong = bad_rows = count = 0
    worst = 0.
    for x, expected in rows(norm):
        if isinstance(model, TfidfTransformer):
            x = sparse.csr_matrix(x)
        actual = model.fit_transform(x)
        relative = np.abs(actual - expected) / expected
        bad = ~(relative <= 4 * np.finfo(float).eps)
        count += len(actual)
        cells += bad.size
        wrong += np.count_nonzero(bad)
        bad_rows += np.count_nonzero(bad.any(axis=1))
        worst = max(worst, float(relative.max()))
    print(f"{type(model).__name__} {norm}: {wrong}/{cells} cells, {bad_rows}/{count} rows "
          f"outside four epsilons; worst relative error {worst:.3g}")
    return wrong


def main():
    errors = 0
    for norm in ("l1", "l2"):
        errors += measure(Normalizer(norm), norm)
        for options in ({}, {"smooth_idf": False}, {"use_idf": False}):
            print(options, end=" ")
            errors += measure(TfidfTransformer(norm=norm, **options), norm)
    assert errors == 0


if __name__ == "__main__":
    main()
