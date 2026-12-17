"""Check training labels against independently interpolated score percentiles."""
from itertools import combinations_with_replacement

import numpy as np
from scipy.sparse import csr_array

from sklearn_rust import (
    DummyRegressor, EllipticEnvelope, LocalOutlierFactor, RobustScaler, SimpleImputer,
)


def cutoffs(cls, options, scores):
    fits = cells = ties = outside = wrong = 0
    for n in range(5, 26):
        i = np.arange(n)
        # Include every integral rank, where conversion through a percentage
        # can change which side of a score the interpolated cutoff falls on.
        fractions = np.unique(np.r_[np.arange(1, 501)/1000, np.arange(1, (n-1)//2+1)/(n-1)])
        positions = (fractions * 100 / 100) * (n-1)
        for v in (i, i//2, i**2, i % 5):
            x = v.astype(float)[:, None]
            model = cls(**options).fit(x)
            s = scores(model)
            ordered = np.sort(s)
            cuts = np.percentile(s, fractions * 100)
            for q, rank, cut in zip(fractions, positions, cuts):
                actual = model.set_params(contamination=q).fit_predict(x)
                assert np.array_equal(s, scores(model))
                outside += not ordered[int(rank)] <= model.offset_ <= ordered[int(np.ceil(rank))]
                wrong += np.count_nonzero(actual != np.where(s < cut, -1, 1))
                ties += np.count_nonzero(s == cut)
                fits += 1
                cells += n
    print(f"{cls.__name__}: {fits} fits; {cells} labels; {ties} ties; "
          f"{outside} cutoffs outside rank neighbors; {wrong} wrong labels")
    return outside + wrong


def medians():
    # Round the exact midpoint to even in integer subnormal units.
    a, b = np.array(list(combinations_with_replacement(range(-64, 65), 2))).T
    unit = np.nextafter(0., 1.)
    expected = np.rint((a+b)/2) * unit
    x = np.stack([a, b]) * unit
    reports = [
        SimpleImputer(strategy="median").fit(x).statistics_,
        SimpleImputer(strategy="median").fit(csr_array(x)).statistics_,
        RobustScaler().fit(x).center_,
        DummyRegressor(strategy="median").fit(x[:, :1], x).constant_[0],
    ]
    errors = [np.count_nonzero(v != expected) for v in reports]
    print(f"{len(expected)} pairs; wrong dense/CSR imputer, scaler and baseline medians: {errors}")
    return sum(errors)


if __name__ == "__main__":
    errors = cutoffs(LocalOutlierFactor, dict(n_neighbors=4), lambda m: m.negative_outlier_factor_)
    errors += cutoffs(EllipticEnvelope, dict(random_state=7), lambda m: -m.dist_)
    if errors + medians():
        raise AssertionError("percentile decisions disagree with independent controls")
