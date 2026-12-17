"""Audit the sampled inverse check against observed reference positions and injected faults."""
import warnings

import numpy as np
from scipy import sparse
from sklearn import preprocessing

from sklearn_rust import FunctionTransformer


def positions(x):
    seen = []

    def record(sample):
        seen.extend(sample[:, 0].astype(int) - 1)
        return sample

    preprocessing.FunctionTransformer(record, lambda z: z, validate=True).fit(x)
    return seen


def faults(x, ids, compressed):
    source = sparse.csr_array(x) if compressed else x.copy()
    n = len(x)
    for target in sorted({0, 1, n // 2, n - 1, n}):
        for inplace in (False, True):
            def change(rows):
                out = rows if inplace else rows.copy()
                values = out.data.reshape(-1, 2) if compressed else out
                assert np.array_equal(values, x[ids])
                values[values[:, 0] == target + 1, 1] *= -1
                return out

            model = FunctionTransformer(lambda z: z, change, validate=True, accept_sparse=True)
            with warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter("always")
                model.fit(source)
            assert all("inverse" in str(w.message) for w in emitted)
            wrong = len(emitted) != int(target in ids)
            changed = np.count_nonzero((source.toarray() if compressed else source) != x)
            yield inplace, wrong, changed
            if changed:
                source = sparse.csr_array(x) if compressed else x.copy()


def main():
    counts = np.zeros((2, 3), dtype=int)
    samples = shape_misses = rereads = 0
    sizes = list(range(1, 402)) + [999, 1000, 1001, 9999, 10000, 10001]
    for n in sizes:
        x = np.column_stack([np.arange(1., n + 1), np.ones(n)])
        ids = positions(x)
        samples += len(ids)
        for compressed in (False, True):
            for inplace, wrong, changed in faults(x, ids, compressed):
                counts[int(inplace)] += [1, wrong, changed]

        constant = np.ones_like(x)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            FunctionTransformer(lambda x: x, lambda x: x[:, :1]).fit(constant)
        shape_misses += not any("inverse" in str(w.message) for w in seen)

        class Changing:
            calls = 0

            def __array__(self, dtype=None, **kwargs):
                self.calls += 1
                return np.asarray(x * self.calls, dtype=dtype)

        provider = Changing()
        result = FunctionTransformer(np.negative, np.negative, validate=True).fit_transform(provider)
        rereads += provider.calls != 1 or not np.array_equal(result, -x)

    print(f"{len(sizes)} schedules; {samples} reference probe positions")
    for label, (total, wrong, changed) in zip(("fresh", "in-place"), counts):
        print(f"{label}: {wrong}/{total} wrong inverse warnings; {changed} caller cells changed")
    print(f"{shape_misses} undetected width changes; {rereads} repeated or inconsistent training reads")
    assert not counts[:, 1:].any() and not shape_misses and not rereads


if __name__ == "__main__":
    main()
