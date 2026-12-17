"""Compare stateless decisions with exact integer, rational and dense controls."""
from fractions import Fraction
from itertools import product
import math

import numpy as np
from scipy import sparse
from sklearn import preprocessing

from sklearn_rust import Binarizer, Normalizer


def wide():
    cells = errors = 0
    for dtype, center in [(np.int64, -(2**60)), (np.int64, 2**60), (np.uint64, 2**63)]:
        values = list(range(center - 63, center + 64))
        x = np.array([values], dtype)
        for change in range(-53, 54):
            k = center + change
            for cut in (dtype(k), k, float(k), Fraction(3 * k + 1, 3)):
                threshold = int(cut) if isinstance(cut, np.integer) else cut
                expected = [[v > threshold for v in values]]
                for inputs in (x, x.astype(object), x.tolist()):
                    actual = Binarizer(threshold=cut).transform(inputs)
                    cells += x.size
                    errors += np.count_nonzero(actual != expected)
    print(f"wide integers: {errors}/{cells} wrong decisions")
    return errors


def repeated():
    readings = [-2.**60, -2., -1., -2.**-60, 0., 2.**-60, 1., 2., 2.**60]
    triples = np.array(list(product(readings, repeat=3)))
    totals = [sum(map(Fraction, row)) for row in triples]
    n = len(totals)
    # One logical field per row plus implicit zeros, with cancellation
    # and exact totals just to either side of a representable threshold.
    ids = np.arange(n) % 5
    csr = sparse.csr_matrix((triples.ravel(), ids.repeat(3), 3 * np.arange(n + 1)), shape=(n, 5))
    errors = cells = 0
    for data in (csr, csr.tocsc(), csr.tocoo()):
        assert data.nnz == triples.size
        for cut in (0., 2.**-60, .5, 1., 2., 2.**60):
            expected = np.zeros(csr.shape)
            expected[np.arange(n), ids] = [total > cut for total in totals]
            result = Binarizer(threshold=cut).fit_transform(data)
            assert result.nnz == np.count_nonzero(expected)
            errors += np.count_nonzero(result.toarray() != expected)
            cells += expected.size
    print(f"repeated coordinates: {errors}/{cells} wrong decisions")
    return errors


def ordinary():
    cells = checks = 0
    worst = 0.
    for width in range(1, 5):
        x = np.array(list(product([-2., -1., 0., .25, .5, 1., 2.], repeat=width)))
        for norm in ("l1", "l2", "max", 0., .25, .5, 1., 1.5, 2.):
            if isinstance(norm, str):
                model, ref = Normalizer(norm), preprocessing.Normalizer(norm)
                length = {"l1": math.fsum, "l2": lambda row: math.hypot(*row), "max": max}[norm]
                expected = np.array([row / (length(abs(row)) or 1.) for row in x])
            else:
                model, ref = Binarizer(threshold=norm), preprocessing.Binarizer(threshold=norm)
                expected = (x > norm).astype(float)
            for data in (x, sparse.csr_array(x), sparse.csc_matrix(x), sparse.coo_array(x)):
                actual = model.fit_transform(data)
                control = ref.fit_transform(data)
                if sparse.issparse(data):
                    assert sparse.issparse(actual) and actual.has_canonical_format
                    actual, control = actual.toarray(), control.toarray()
                np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=0.)
                np.testing.assert_allclose(actual, control, rtol=1e-15, atol=0.)
                worst = max(worst, float(np.max(np.abs(expected - actual))))
                cells += x.size
                checks += 1
    print(f"{checks} dense and sparse reference comparisons; {cells} cells; worst absolute error {worst:.3g}")


if __name__ == "__main__":
    wrong = wide() + repeated()
    ordinary()
    assert not wrong
