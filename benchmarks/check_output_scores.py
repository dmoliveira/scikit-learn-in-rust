"""Compare multi-output reductions with exact ratios and duplicated RidgeCV folds."""
from fractions import Fraction
from itertools import permutations, product
from math import isclose, ldexp, ulp

import numpy as np
from scipy import sparse

from sklearn_rust import RidgeCV
from sklearn_rust.metrics import explained_variance_score, r2_score


def weighted():
    # The individual scores are exactly +1, +1 and -1. The outer
    # contributions cancel, leaving the middle weight over total mass.
    y = np.array([[0., 0., 0.], [1., 1., 1.]])
    p = np.array([[0., 0., 0.], [1., 1., 0.]])
    powers = (-1074, -1061, -1022, -990, -600, -150, -53, 0, 48, 126, 471, 800, 1000, 1023)
    for i, j in product(powers, repeat=2):
        a, b = ldexp(1., i), ldexp(1., j)
        weights = np.array([a, b, a])
        expected = float(Fraction(b) / (2*Fraction(a) + Fraction(b)))
        for perm in permutations(range(3)):
            yield r2_score, (y[:, perm], p[:, perm]), weights[list(perm)], expected


def variance():
    # A constant prediction gives the first target zero R² and explained
    # variance. Only the second contributes, no matter how small its share.
    for i, j, gap in product((50, 150, 300, 480, 500, 510, 512),
                             (-510, -450, -300, -180, -50, -41, 0, 2),
                             (0, 23, 75, 200, 360, 490, 508)):
        h, l = ldexp(1., i), ldexp(1., j)
        y = np.array([[0., 0.], [h, l]])
        p = np.array([[h/2, 0.], [h/2, -ldexp(l, gap)]])
        share = Fraction(l)**2 / (Fraction(h)**2 + Fraction(l)**2)
        for metric, factor in ((r2_score, 2), (explained_variance_score, 1)):
            exact = share * (1 - factor * (1 + 2**gap)**2)
            for step in (1, -1):
                yield metric, (y[:, ::step], p[:, ::step]), "variance_weighted", float(exact)

    # Each nonconstant column contributes 2^1023 units of scatter. A
    # constant column is ignored, except when all columns are constant.
    for n, perfect, flat in product((2, 3, 5, 11, 19, 64), (0, 1, 2), (0, 1, 5)):
        v = np.full(n + flat, 2.**512)
        v[n:] = 0.
        y = np.stack([np.zeros_like(v), v])
        p = y.copy()
        p[:, perfect:n] /= 2
        for metric, score in ((r2_score, .5), (explained_variance_score, .75)):
            yield metric, (y, p), "variance_weighted", (perfect + (n-perfect)*score) / n
    for n, perfect in product((2, 3, 5, 11, 19, 64), (0, 1, 2)):
        y = np.zeros((2, n))
        p = y.copy()
        p[1, perfect:] = 1.
        for metric in (r2_score, explained_variance_score):
            yield metric, (y, p), "variance_weighted", perfect / n


def check(cases):
    count = rejected = wrong = 0
    for metric, args, mode, expected in cases():
        count += 1
        try:
            value = metric(*args, multioutput=mode)
        except ValueError:
            rejected += 1
            continue
        wrong += not isclose(value, expected, rel_tol=0., abs_tol=4*ulp(expected))
    print(f"{cases.__name__}: {count} scores; {rejected} rejections; {wrong} wrong values")
    return rejected + wrong


def validation():
    x = np.array([[1.], [0.], [0.], [1.]])
    count = rejected = wrong = 0
    for value, n, step, design in product((9.5e153, 1e154, 1.05e154),
                                          (1, 2, 3, 5, 11, 19, 47, 128), (1, -1),
                                          (x, sparse.csr_array(x))):
        y = np.repeat(np.array([[value], [0.], [0.], [1.]]), n, axis=1)
        fit = RidgeCV(alphas=[.125, .25], fit_intercept=False, cv=[([0, 1], [2, 3][::step])])
        count += 1
        try:
            fit.fit(design, y)
        except ValueError:
            rejected += 1
            continue
        slope = Fraction(value) * 4 / 5
        expected = float(1 - 2*(slope-1)**2)
        wrong += fit.alpha_ != .25 or not isclose(fit.best_score_, expected, rel_tol=2e-15)
    print(f"RidgeCV: {count} fits; {rejected} rejections; {wrong} wrong selections or scores")
    return rejected + wrong


if __name__ == "__main__":
    failures = check(weighted) + check(variance) + validation()
    assert not failures
