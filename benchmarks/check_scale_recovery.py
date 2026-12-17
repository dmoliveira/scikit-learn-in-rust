"""Derive recoverable fields from training gaps and the requested operations."""
from itertools import product
import pickle

import numpy as np
from scipy import sparse

from sklearn_rust import ColumnTransformer, MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler


def cases():
    # Each observed batch varies, so a new variance after an empty
    # dense batch is positive even if the running mean is still NaN.
    for step in (MinMaxScaler(), MaxAbsScaler(), RobustScaler(),
                 *(StandardScaler(with_mean=m, with_std=s, copy=False)
                   for m, s in product([False, True], repeat=2))):
        standard = isinstance(step, StandardScaler)
        for old in map(np.array, product([False, True], repeat=4)):
            active = not standard or step.with_mean or step.with_std
            yield step, old, None, False, old & active
            if isinstance(step, RobustScaler):
                continue
            for new in map(np.array, product([False, True], repeat=4)):
                if not standard:
                    yield step, old, new, False, old | new
                    if isinstance(step, MaxAbsScaler):
                        yield step, old, new, True, old | new
                else:
                    # Dense: the old mean and incoming scatter determine
                    # availability independently. CSR: no new readings
                    # preserves prior scatter; all old counts zero resets it.
                    lost = (old & step.with_mean) | (new & step.with_std)
                    yield step, old, new, False, lost
                    if not step.with_mean:
                        yield step, old, new, True, (new if old.all() else old) & step.with_std


def batch(gaps):
    values = np.array([[-1., 0., -6., 4.], [1., 4., 2., 6.]])
    values[:, gaps] = np.nan
    return values


def main():
    fits = checks = flags = unavailable = bad_flags = bad_values = bad_strict = 0
    order = [2, 0, 3, 1]
    query = np.array([[0., 7., np.nan, 3.], [np.nan, -1., 5., 6.], [-4., 0., 0., np.nan]])
    for step, first, second, csr, lost in cases():
        model = ColumnTransformer([("measure", step, order)]).fit(batch(first))
        branch = model.transformers_[0][1]
        if second is not None:
            rows = batch(second)[:, order]
            branch.partial_fit(sparse.csr_matrix(rows) if csr else rows)
        fits += 1
        expected = np.broadcast_to(lost, query.shape)
        for edited in (False, True):
            if edited:
                for key in ("mean_", "center_", "min_", "scale_"):
                    report = getattr(branch, key, None)
                    if report is not None:
                        report[:] = np.where(lost[order], 1., np.nan)
            saved = pickle.loads(pickle.dumps(model))
            values = saved.transform(query)
            before = values.copy()
            partial = saved.inverse_transform(values, partial=True)
            try:
                saved.inverse_transform(values)
                rejected = False
            except ValueError:
                rejected = True
            np.testing.assert_array_equal(values, before)
            checks += 1
            flags += expected.size
            unavailable += np.count_nonzero(expected)
            bad_flags += np.count_nonzero(partial.missing != expected)
            bad_strict += rejected != bool(lost.any())
            bad_values += sum(v is not None for v in partial.values[expected])
            bad_values += np.count_nonzero(~np.isclose(
                partial.values[~expected].astype(float), query[~expected],
                rtol=1e-14, atol=1e-14, equal_nan=True))
    print(f"{fits} fits; {checks} restored checks; {flags} cells; {unavailable} unavailable")
    print(f"mismatches: {bad_flags} flags, {bad_values} values, {bad_strict} strict decisions")
    if bad_flags or bad_values or bad_strict:
        raise AssertionError("reconstruction did not match the training history")


if __name__ == "__main__":
    main()
