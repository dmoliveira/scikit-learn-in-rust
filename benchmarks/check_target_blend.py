"""Check target smoothing with rational masses from the original rows."""
from fractions import Fraction as F
from itertools import product
import math

import numpy as np
from sklearn.model_selection import KFold, PredefinedSplit
from sklearn.preprocessing import TargetEncoder as Reference

from sklearn_rust import TargetEncoder


def check_reference():
    # At key zero the selected column contains only the prior contribution.
    # Use a relative check even far below the usual absolute tolerance.
    errors = {cls: [] for cls in (TargetEncoder, Reference)}
    for kind, labels, prior in [("binary", [0, 1], F(1, 2)),
                                ("multiclass", [0, 1, 2], F(1, 3)),
                                ("continuous", [0., 2.e100], F(1.e100))]:
        x = np.tile(np.arange(len(labels)), 2)[:, None]
        y = np.tile(labels, 2)
        for s in [0., 2.**-600, 2.**-55, 1.e-15, 1.e-8, .25, 1., 2., 100., 2.**500]:
            for cls, ulps in errors.items():
                model = cls(target_type=kind, cv=KFold(2), smooth=s)
                held = model.fit_transform(x, y)[0, -1]
                full = model.transform(x)[0, -1]
                for n, value in [(1, held), (2, full)]:
                    exact = float(prior * F(s) / (n + F(s)))
                    ulps.append(abs(float(value) - exact) / math.ulp(exact))
    for cls, ulps in errors.items():
        print(f"{cls.__module__}: {len(ulps)} prior contributions, max {max(ulps):g} ulps")
        assert all(e <= 2 for e in ulps)


def check_tails():
    errors = {"fixed": [], "adaptive": []}
    lost = 0

    def compare(kind, result, exact):
        nonlocal lost
        ref = float(exact)
        lost += int(result == 0. and ref != 0.)
        errors[kind].append(abs(float(result) - ref) / math.ulp(ref))

    # The same two training halves give the same prior, but the full
    # category has twice the count. Probe each side of the cancellation.
    smooth = [0., math.nextafter(0., 1.), 2.**-1022, 2.**-600, 2.**-100,
              2.**-55, 1.e-15, 1.e-12, math.nextafter(1., 0.), 1.,
              math.nextafter(1., 2.), math.nextafter(2., 0.), 2.,
              math.nextafter(2., 3.), 2.**500, np.finfo(float).max.item()]
    for power, sign, ratio, s in product((-450, -100, 0, 100, 400, 500),
                                         (-1, 1), (0, -1, 2), smooth):
        p = sign * 2.**power
        g = p * ratio
        x = [[0], [1]] * 2
        model = TargetEncoder(target_type="continuous", cv=KFold(2), smooth=s)
        held = model.fit_transform(x, [g, 2*p-g] * 2)[0, 0]
        full = model.transform([[0]])[0, 0]
        for n, result in [(1, held), (2, full)]:
            compare("fixed", result, (n * F(g) + F(s) * F(p)) / (n + F(s)))

    for height, power in product((-380, -100, -2, 0, 100, 380),
                                 (-537, -536, -520, -450, -400, -250, -150, -80, -30, -10, 0)):
        if power > height:
            continue
        p, t = 2.**height, 2.**power
        x = [[0], [0], [1], [1]] * 2
        model = TargetEncoder(target_type="continuous", cv=KFold(2))
        held = model.fit_transform(x, [-t, t, 2*p, 2*p] * 2)[0, 0]
        full = model.transform([[0]])[0, 0]
        variance = F(p)**2 + F(t)**2/2
        for n, result in [(2, held), (4, full)]:
            compare("adaptive", result, F(p) * F(t)**2 / (n * variance + F(t)**2))
    bad = 0
    for kind, ulps in errors.items():
        outliers = sum(not math.isfinite(e) or e > 4 for e in ulps)
        print(f"{kind}: {len(ulps)} estimates, {outliers} over four ulps, max {max(ulps):g}")
        bad += outliers
    print(f"{lost} representable nonzeros returned as zero")
    assert bad == lost == 0


def counts(n, width):
    if width == 1:
        yield (n,)
    else:
        for k in range(n+1):
            for rest in counts(n-k, width-1):
                yield (k, *rest)


def direct(a, b):
    # For an indicator of frequency q, population variance is q(1-q).
    n = sum(a)
    x = [F(v, n) for v in a]
    prior = [F(v+w, n+sum(b)) for v, w in zip(a, b)]
    encoded = []
    for g, p in zip(x, prior):
        if p == 0 or p == 1:
            encoded.append(p)
        else:
            pseudo = g*(1-g) / (p*(1-p))
            encoded.append((n*g + pseudo*p) / (n+pseudo))
    assert all(min(g, p) <= z <= max(g, p) for g, p, z in zip(x, prior, encoded))
    unit = x == prior or max(x) == 1 or sum(p > 0 for p in prior) <= 2
    assert sum(encoded) <= 1 and (sum(encoded) == 1) == unit
    return np.array(encoded, dtype=float), unit


def check_multiclass():
    checks = units = 0
    worst = 0.
    # The held fold introduces all four class IDs, even if the nine
    # training rows have only one. Query category zero on each side.
    cv = PredefinedSplit([0]*9 + [1]*4)
    for n in range(1, 10):
        x = np.array([0]*n + [1]*(9-n) + [0, 1, 1, 1])[:, None]
        for a, b in product(counts(n, 4), counts(9-n, 4)):
            y = np.repeat(np.tile(np.arange(4), 3), [*a, *b, 1, 1, 1, 1])
            model = TargetEncoder(target_type="multiclass", cv=cv)
            held = model.fit_transform(x, y)[9]
            full = model.transform([[0]])[0]
            for z, group, other in [(held, a, b),
                                    (full, (a[0]+1, *a[1:]), (b[0], *(k+1 for k in b[1:])))]:
                exact, unit = direct(group, other)
                assert np.all((z >= 0.) & (z <= 1.))
                worst = max(worst, float(np.max(np.abs(z - exact))))
                units += unit
                checks += 1
    print(f"{checks} multiclass blocks: {units} sum to one exactly in rationals, "
          f"{checks-units} below one; max class error {worst:.3g}")
    assert worst <= 4 * np.finfo(float).eps


if __name__ == "__main__":
    check_reference()
    check_multiclass()
    check_tails()
