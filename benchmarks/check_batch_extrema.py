"""Compare incremental extrema and quartile slots with integer-grid controls."""
from itertools import combinations_with_replacement, product
import pickle
import warnings

import numpy as np
from scipy import sparse
from sklearn import preprocessing

from sklearn_rust import MaxAbsScaler, MinMaxScaler, RobustScaler


def restart(model):
    return pickle.loads(pickle.dumps(model))


def extrema():
    # One column per six-reading history; adjacent rows form three batches.
    data = np.array(list(product([np.nan, -3., 0., .5, 1.], repeat=6))).T
    batches = np.split(data, 3)
    gaps = np.isnan(data).reshape(3, 2, -1).all(axis=1)
    changed = gaps.any(axis=0) & ~gaps.all(axis=0)
    n = data.shape[1]
    histories = 0
    for cls in (MinMaxScaler, MaxAbsScaler):
        single = cls().fit(data)
        layouts = (False, True) if cls is MaxAbsScaler else (False,)
        for plan in product(layouts, repeat=3):
            model = cls()
            lo = hi = None
            for part, store in zip(batches, plan):
                # Within-batch fmin/fmax ignore NaNs. Across batches
                # minimum/maximum propagate a missing endpoint instead.
                low, high = np.fmin(*part), np.fmax(*part)
                lo = low if lo is None else np.minimum(lo, low)
                hi = high if hi is None else np.maximum(hi, high)
                model = restart(model.partial_fit(sparse.csc_array(part) if store else part))
                if cls is MaxAbsScaler:
                    raw = np.maximum(-lo, hi)
                    np.testing.assert_array_equal(model.max_abs_, raw)
                    expected = np.where(raw == 0, 1., raw)
                else:
                    np.testing.assert_array_equal(model.data_min_, lo)
                    np.testing.assert_array_equal(model.data_max_, hi)
                    expected = 1 / np.where(hi == lo, 1., hi - lo)
                np.testing.assert_array_equal(model.scale_, expected)
            np.testing.assert_array_equal(np.isnan(model.scale_) != np.isnan(single.scale_), changed)
            np.testing.assert_array_equal(model.scale_[~changed], single.scale_[~changed])
            histories += n
    print(f"{histories} histories; {histories * 3} reloaded scales; "
          f"{np.count_nonzero(changed)} of {n} partitions changed availability per layout")


def quartiles():
    # Use integer weights on neighboring slots. Every answer on this grid
    # is dyadic. Keep one entirely missing column at the end.
    alphabet = [-7, -1, 0, 2, 5]
    columns = [xs for n in range(1, 16) for xs in combinations_with_replacement(alphabet, n)]
    data = np.full((16, len(columns) + 1), np.nan)
    expected = np.full((3, data.shape[1]), np.nan)
    collapsed = 0
    for j, xs in enumerate(columns):
        n = len(xs)
        data[:n, j] = xs[::-1]
        for k in (1, 2, 3):
            slot, rem = divmod(k * (n - 1), 4)
            expected[k-1, j] = ((4 - rem) * xs[slot] + rem * xs[slot + (rem != 0)]) / 4
        tied = xs[(n-1)//4] == xs[(3*(n-1) + 3)//4]
        if tied != (expected[0, j] == expected[2, j]):
            raise AssertionError("outer quartile slots disagree with interpolated width")
        collapsed += tied and xs[0] != xs[-1]

    eps = np.finfo(float).eps
    for unit in (1., 4 * eps, 10 * eps):
        model = restart(RobustScaler().fit(unit * data))
        width = unit * (expected[2] - expected[0])
        np.testing.assert_array_equal(model.center_, unit * expected[1])
        np.testing.assert_array_equal(model.scale_, np.where(width < 10 * eps, 1., width))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            reference = preprocessing.RobustScaler().fit(unit * data[:, ::97])
        np.testing.assert_array_equal(model.center_[::97], reference.center_)
        np.testing.assert_array_equal(model.scale_[::97], reference.scale_)
    print(f"{len(columns)} ordered samples; {collapsed} varying with zero IQR; "
          f"{data.shape[1] * 3} center/divisor pairs; {reference.scale_.size * 3} reference pairs")


if __name__ == "__main__":
    extrema()
    quartiles()
