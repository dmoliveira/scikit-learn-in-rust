"""Compare response means, deviances and D² with high-precision direct definitions."""
from decimal import Decimal, localcontext
from itertools import product
import math
import pickle

import numpy as np
from scipy.sparse import csr_matrix

from sklearn_rust import GammaRegressor, PoissonRegressor, TweedieRegressor, metrics


def deviance(y, mu, p):
    if p == 0:
        return (y - mu)**2
    if p == 1:
        return 2 * (y * (y / mu).ln() + mu - y)
    if p == 2:
        return 2 * (y / mu - 1 - (y / mu).ln())
    a, b = Decimal(2) - Decimal(p), Decimal(1) - Decimal(p)
    return 2 * (y**a / (a * b) - y * mu**b / b + mu**a / a)


def exposures():
    failed = wrong = fits = 0
    worst = 0.
    for exponent, level in product(range(54, 1024, 7), [.25, 1., 16., 1024.]):
        tiny = 2.**-exponent
        # Each target contributes at the same order, even when adding
        # the two weights rounds to exactly one.
        expected = float(Decimal(tiny) * (Decimal(level) + 1) / (1 + Decimal(tiny)))
        for cls, order, sign in product([PoissonRegressor, GammaRegressor], [1, -1], [1, -1]):
            x = np.zeros((2, 1))
            y = np.array([level, tiny])[::order]
            w = sign * np.array([tiny, 1.])[::order]
            fits += 1
            try:
                model = cls().fit(x, y, w)
                error = abs(model.predict(x)[0] / expected - 1.)
                score = model.score(x, y, w)
            except ValueError:
                failed += 1
                continue
            worst = max(worst, error)
            wrong += int(not (error < 2e-13 and abs(score) < 2e-12 and model.converged_))
    print(f"{fits} exposure fits: {failed} rejected, {wrong} wrong, worst relative mean error {worst:.3g}")
    return failed + wrong


def losses():
    failed = wrong = checked = 0
    worst = 0.

    def check(p, y, mu, w):
        nonlocal failed, wrong, checked, worst
        expected = float(Decimal(w) * deviance(Decimal(y), Decimal(mu), p) / (1 + Decimal(w)))
        if not math.isfinite(expected) or expected == 0.:
            return
        checked += 1
        try:
            actual = metrics.mean_tweedie_deviance([y, 1.], [mu, 1.], power=p, sample_weight=[w, 1.])
        except ValueError:
            failed += 1
            return
        error = abs(actual - expected)
        wrong += not math.isclose(actual, expected, rel_tol=5e-13, abs_tol=4 * math.ulp(0.))
        if expected >= np.finfo(float).tiny:
            worst = max(worst, error / expected)

    for p, exponent, direction in product([0, 1, 1.5, 2, 3], range(-1020, 1024, 53), [-1, 1]):
        y = 2.**exponent
        for k in (1, 4, 8, 12, 14, 15, 16, 21, 28, 38, 46, 50, 52):
            check(p, y, y * (1 + direction * 2.**-k), 1.)
    for exponent, k in product(range(501, 1024, 3), (0, 2, 10)):
        y = 2.**exponent
        for p in (1, 2):
            check(p, y, 2.**(k - exponent), 1. / y)
    print(f"{checked} finite deviances: {failed} rejected, {wrong} wrong, "
          f"worst relative error for normal results {worst:.3g}")
    return failed + wrong


def scores():
    checked = failed = wrong = 0
    worst = 0.
    for p, gap, weight in product([0, 1, 1.5, 2, 3], [1, 2, 3, 5, 17, 65, 1023], [1, 2, 5, 13]):
        a, b = 1., 1. + gap * math.ulp(1.)
        y, z = Decimal(a), Decimal(b)
        mean = (y + weight * z) / (weight + 1)
        baseline = deviance(y, mean, p) + weight * deviance(z, mean, p)
        expected = float(1 - weight * deviance(z, y, p) / baseline)
        # Homogeneity cancels the common power of two. Keep the mean in
        # Decimal: it need not round to a value between the two responses.
        for e, sign in product(range(-1020, 1024, 37), [1, -1]):
            checked += 1
            scale = 2.**e
            try:
                actual = metrics.d2_tweedie_score(
                    [scale, b * scale], [scale, scale], power=p, sample_weight=[sign, sign * weight])
            except ValueError:
                failed += 1
                continue
            error = abs(actual - expected)
            wrong += not error < 2e-12
            if math.isfinite(error):
                worst = max(worst, error)
    print(f"{checked} close-response scores: {failed} rejected, {wrong} wrong, "
          f"worst finite error {worst:.3g}")
    return failed + wrong


def predictions():
    cells = wrong = failed = resumed = 0
    for cls, width in product([PoissonRegressor, GammaRegressor, TweedieRegressor], (3, 7, 13)):
        opts = dict(power=1.5) if cls is TweedieRegressor else {}
        x = np.vstack([np.zeros(width), np.eye(width), -np.eye(width)])
        y = np.exp(x.sum(axis=1))
        model = cls(alpha=0, tol=1e-9, warm_start=True, **opts).fit(x, y)
        try:
            worker = pickle.loads(pickle.dumps(model))
        except TypeError:
            failed += 1
            worker = model
        else:
            worker.coef_.fill(0.)
            worker.fit(csr_matrix(x), y)
            assert worker.n_iter_ == 0
            resumed += 1
        assert model.coef_[0] == model.coef_[-1]
        q = np.zeros((101, width))
        q[:, 0] = np.ldexp(1., np.arange(20, 1021, 10))
        q[:, -1] = -q[:, 0]
        q[:, 1] = np.arange(-50, 51) / 16.
        expected = np.exp(model.intercept_ + model.coef_[1] * q[:, 1])
        for make in (np.asarray, csr_matrix):
            actual = worker.predict(make(q))
            wrong += np.count_nonzero(~np.isclose(actual, expected, rtol=1e-13, atol=0.))
            cells += actual.size
    print(f"{resumed} resumed, {failed} unsavable fits: {wrong}/{cells} wrong log-link predictions")
    return wrong + failed


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 96
        failures = exposures() + losses() + scores() + predictions()
    assert not failures
