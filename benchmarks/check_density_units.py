"""Score the same Gaussian neighborhoods in every binary64 power-of-two unit."""
from itertools import combinations_with_replacement
import math
import pickle

import numpy as np
from sklearn.neighbors import KernelDensity as Reference

from sklearn_rust import KernelDensity


def grid():
    # In bandwidth units the points are small integers, even when the
    # difference of the actual observations cannot be stored in binary64.
    widths = [math.ldexp(1., k) for k in range(-1074, 1024)] + [np.finfo(float).max]
    query = np.array(list(combinations_with_replacement([-1., 0., 1.], 3)))
    fits = scores = comparisons = infinite = wrong = 0
    worst = 0.
    for shift in range(len(query)):
        train = np.roll(query, shift, axis=0)[:5, ::-1]
        # Sum unshifted weights directly; no underflow on this small grid.
        logs = [math.log(math.fsum(math.exp(-math.dist(x, q)**2 / 2) for x in train) / len(train))
                - 1.5 * math.log(math.tau) for q in query]
        for h in widths:
            model = KernelDensity(bandwidth=h).fit(train * h)
            model.set_params(bandwidth=2.)
            actual = pickle.loads(pickle.dumps(model)).score_samples(query * h)
            expected = np.array(logs) - 3 * math.log(h)
            finite = np.isfinite(actual)
            errors = np.abs(actual[finite] - expected[finite])
            worst = max(worst, errors.max(initial=0.))
            wrong += np.count_nonzero(errors > 1e-12)
            infinite += np.count_nonzero(~finite)
            fits += 1
            scores += len(actual)
            if 2.**-8 <= h <= 2.**8:
                ref = Reference(bandwidth=h).fit(train * h).score_samples(query * h)
                np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)
                comparisons += len(actual)
    print(f"{fits} restored fits; {scores} scores; {comparisons} reference scores; "
          f"{infinite} nonfinite; {wrong} finite errors above 1e-12; worst finite error {worst:.3g}")
    return infinite + wrong


def tails():
    # Small weights can collectively move the answer even when none of
    # them alone changes the rounded sum. Vary when a larger peak arrives.
    worst = 0.
    wrong = checks = 0
    n = 20000
    for log in (34, 36, 38, 40):
        for peaks in ([0.], [0., 0.], [0., 1., -2.]):
            tail = math.sqrt(2 * log)
            values = np.full(n, tail)
            mass = n * math.exp(-tail * tail / 2) + math.fsum(math.exp(-p*p/2) for p in peaks)
            expected = math.log(mass / (n + len(peaks))) - .5 * math.log(math.tau)
            for i in (0, n//4, n//2, n):
                x = np.r_[values[:i], peaks, values[i:]][:, None]
                actual = KernelDensity().fit(x).score_samples([[0.]])[0]
                error = abs(actual - expected)
                worst = max(worst, error)
                wrong += not error < 1e-14
                checks += 1
    print(f"{checks} tail orders; {wrong} errors at least 1e-14; worst error {worst:.3g}")
    return wrong


if __name__ == "__main__":
    if grid() + tails():
        raise AssertionError("log densities disagree with unscaled controls")
