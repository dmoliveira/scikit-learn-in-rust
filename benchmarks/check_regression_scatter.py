"""Check weighted R², explained variance and RidgeCV against two-point identities."""
from fractions import Fraction
from itertools import product
from math import isclose, ldexp

import numpy as np
from scipy import sparse

from sklearn_rust import RidgeCV
from sklearn_rust.metrics import explained_variance_score, r2_score


def pairs():
    # Target [0, x], residual [0, d*x]. The target scatter is
    # a*b*x²/(a+b); the residual scatter is d² times that. Choose x
    # so both scatters are ordinary doubles even for subnormal weights.
    checks = r2_errors = ev_errors = 0
    for lo in (-1074, -1073, -1061, -1030, -1023, -1022, -1000, -800, -500,
               -220, -110, -99, -78, -55, -33, -12, -1, 0, 1, 102, 512, 1000):
        gaps = (0, 1, 3, 17, 52, 56, 512, 1022, 1024, 1034, 1068, 1074, 1075, 1100, 1600)
        for hi in sorted({lo + gap for gap in gaps if lo + gap <= 1023} | {1023}):
            for mantissa, shift in product((1., 1.375), (-320, 0, 384)):
                a, b = ldexp(mantissa, hi), ldexp(1., lo)
                if not np.isfinite(a + b):
                    continue
                x = ldexp(1., shift - lo // 2)
                ratio = Fraction(b) / Fraction(a)
                for d in (-.25, .5, .75, 1.):
                    y = np.array([0., x])
                    pred = (1. - d) * y
                    expected = float(1 - Fraction(d)**2 * (1 + ratio))
                    for step in (1, -1):
                        yy, pp, w = y[::step], pred[::step], [a, b][::step]
                        r2 = r2_score(yy, pp, sample_weight=w)
                        ev = explained_variance_score(yy, pp, sample_weight=w)
                        checks += 1
                        r2_errors += not isclose(r2, expected, rel_tol=0., abs_tol=2e-15)
                        ev_errors += not isclose(ev, 1 - d*d, rel_tol=0., abs_tol=2e-15)
    print(f"{checks} ordered pairs; {r2_errors} wrong R²; {ev_errors} wrong explained variances")
    return r2_errors + ev_errors


def folds():
    # No intercept, one unit training observation and one all-zero row.
    # The slope at penalty a is 1/(1+a). In the validation pair only the
    # light row has an error. Its small mass cancels in the loss ratio.
    x = np.array([[1.], [0.], [0.], [1.]])
    alphas = (3., 1., 7.)
    checks = scores = winners = 0
    for hi, lo, goal in product((128, 512, 768, 960, 1023), (-920, -777, -512, -240, -100, -53),
                                (5, 7, 10, 13, 20, 32)):
        a, b = ldexp(1., hi), ldexp(1., lo)
        t = Fraction(goal, 32)
        exact = [1 - (1 - 1 / ((1 + Fraction(alpha)) * t))**2 * (1 + Fraction(b) / Fraction(a))
                 for alpha in alphas]
        best = max(exact)
        assert exact.count(best) == 1
        for design, test in product((x, sparse.csr_array(x)), ([2, 3], [3, 2])):
            fit = RidgeCV(alphas=alphas, fit_intercept=False, cv=[([0, 1], test)])
            fit.fit(design, [1., 0., 0., float(t)], sample_weight=[1., 1., a, b])
            checks += 1
            scores += not isclose(fit.best_score_, float(best), rel_tol=0., abs_tol=2e-14)
            winners += fit.alpha_ != alphas[exact.index(best)]
    print(f"{checks} RidgeCV fits; {scores} wrong best scores; {winners} wrong penalties")
    return scores + winners


if __name__ == "__main__":
    failures = pairs() + folds()
    assert not failures
