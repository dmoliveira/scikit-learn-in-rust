"""Check score interpolation, equal-fold means and the selected decision rule."""
import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import TunedThresholdClassifierCV as Reference
from sklearn_rust import model_selection as ms


LIMIT = float(np.finfo(float).max)


class Margins(ClassifierMixin, BaseEstimator):
    def fit(self, x, y):
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, x):
        return x[:, 0]


def ratio(x):
    return list(x.as_integer_ratio())


def locations(lo, hi, n):
    return [((n - 1 - i) * F(lo) + i * F(hi)) / (n - 1) for i in range(n)]


def value(xs, ys, q):
    # Find the two bounding observations by exhaustive search. At a
    # repeated knot equality belongs to the last occurrence.
    left = [i for i, x in enumerate(xs) if x <= q]
    right = [i for i, x in enumerate(xs) if x > q]
    if not left or not right:
        return F(ys[0] if not left else ys[-1])
    i, j = left[-1], right[0]
    return (ys[i] * (xs[j] - q) + ys[j] * (q - xs[i])) / F(xs[j] - xs[i])


def compare(cases):
    output = subprocess.run(["lake", "env", "lean", "--run", str(Path(__file__).with_suffix(".lean"))],
                            input="".join(" ".join(map(str, row)) + "\n" for row, _ in cases),
                            text=True, stdout=subprocess.PIPE, check=True, timeout=130)
    for (row, want), line in zip(cases, output.stdout.splitlines(), strict=True):
        assert json.loads(line) == want, (row, want, line)
    print("Lean cases by mode (knots, two folds, signed means)", dict(Counter(r[0] for r, _ in cases)))


def knots(cases):
    stats = Counter()
    queries = range(-1, 6)
    for n in range(1, 6):
        for xs in combinations_with_replacement([0, 2, 4], n):
            for ys in product([-2, 0, 2], repeat=n):
                data = np.array(xs, float), np.array(ys, float)
                expected = [value(xs, ys, q) for q in queries]
                out = ms._interpolate_cutoffs(np.array(queries, float), *data)
                assert np.array_equal(out, np.array(expected, float))
                same = len(set(xs)) == len(set(zip(xs, ys)))
                assert np.array_equal(ms._interpolate_cutoffs(data[0], *data), data[1]) == same
                stats["queries"] += len(queries)
                stats["conflicting_runs"] += not same
                cases.append(([0, *xs, *ys], [[sum(x <= q for x in xs), *ratio(v)]
                                               for q, v in zip(queries, expected)]))
    print("knot queries", dict(stats))


def check(model, grid, expected, stats):
    actual = model.cv_results_
    best = grid[np.argmax(expected)]
    stats["fits"] += 1
    stats["cells"] += len(grid)
    stats["grid_errors"] += int(not np.array_equal(grid, actual["thresholds"]))
    stats["curve_errors"] += int(not np.array_equal(expected, actual["scores"]))
    stats["winner_errors"] += int(model.best_threshold_ != best)
    stats["best_score_errors"] += int(model.best_score_ != max(expected))
    stats["label_errors"] += int(not np.array_equal(model.predict(grid[:, None]), grid >= best))


def ordinary(cases):
    stats, ref = Counter(), Counter()
    labels = [y for y in product([0, 1], repeat=4) if sum(y) == 2]
    cv = [(np.arange(4, 8), np.arange(4)), (np.arange(4), np.arange(4, 8))]
    ranges = [(-2, 2, 0, 4), (-2, 0, 1, 3), (-8, 8, -1, 1),
              (-4, 4, -4, 4), (0, 4, -1, 1), (-3, 1, 1, 3)]
    for bounds, n, first, second in product(ranges, [2, 3, 5, 9, 17], labels, labels):
        a, b, c, d = bounds
        xs = [locations(l, h, 5) for l, h in [(a, b), (c, d)]]
        x = np.array([z[i] for z in xs for i in [0, 1, 3, 4]])[:, None].astype(float)
        y = np.array(first + second)
        aligned, tape = [], []
        common = locations(min(a, c), max(b, d), n)
        for (_, test), l, h in zip(cv, (a, c), (b, d)):
            local = locations(l, h, n)
            hits = [int(np.count_nonzero((x[test, 0] >= float(t)) == y[test])) for t in local]
            tape.extend(hits)
            aligned.append([value(local, hits, q) / 4 for q in common])
        scores = [(u + v) / 2 for u, v in zip(*aligned)]
        best = scores.index(max(scores))
        if cases is not None:
            cases.append(([1, *bounds, *tape], [list(map(ratio, common)), list(map(ratio, scores)), best]))
        grid, truth = np.array(common, float), np.array(scores, float)
        literal = np.mean((x >= grid) == y[:, None], axis=0)
        stats["direct_rescore_changes_winner"] += int(np.argmax(literal) != best)
        opts = dict(cv=cv, thresholds=n, scoring="accuracy", store_cv_results=True)
        check(ms.TunedThresholdClassifierCV(Margins(), **opts).fit(x, y), grid, truth, stats)
        if first == second:
            check(Reference(Margins(), **opts).fit(x, y), grid, truth, ref)
    print("ordinary", dict(stats), "reference", dict(ref))
    return stats + ref


def wide():
    stats = Counter()
    y = np.array([0, 0, 1, 1])
    model = ms.TunedThresholdClassifierCV(Margins().fit(None, y), scoring="accuracy",
                                         cv="prefit", refit=False, store_cv_results=True)
    for k, swap, n in product([1., .75, .5, .25, .125], [False, True],
                              [2, 3, 4, 5, 7, 9, 18, 19, 31, 51, 99, 100]):
        if k == 1. and swap:
            continue
        a, b = (-k * LIMIT, LIMIT) if swap else (-LIMIT, k * LIMIT)
        grid = np.array(locations(a, b, n), float)
        x = np.array([a, a / 2., b / 2., b])[:, None]
        expected = np.mean((x >= grid) == y[:, None], axis=0)
        check(model.set_params(thresholds=n).fit(x, y), grid, expected, stats)
    for sign, e in product([-1, 1], range(-30, 1001, 10)):
        hi = sign * 2.**e
        gap = 1e-8 + 1e-5 * abs(hi)
        for lo in [hi, np.nextafter(hi-gap, hi), hi-gap, np.nextafter(hi-gap, -np.inf)]:
            try:
                model.set_params(thresholds=5).fit(np.array([lo, hi] * 2)[:, None], y)
            except ValueError as err:
                assert "constant" in str(err) and hi - lo <= gap
                stats["near_constant_rejected"] += 1
            else:
                assert hi - lo > gap
                stats["near_constant_admitted"] += 1
    print("wide intervals and guards", dict(stats))
    return stats


def callbacks(cases):
    stats = Counter()
    y = np.array([0, 1] * 2)
    pair = [([2, 3], [0, 1])]

    def fit(x, thresholds, values, cv):
        calls = iter(values.ravel())
        fitted = ms.TunedThresholdClassifierCV(Margins(), scoring=lambda y, p: next(calls),
                                              thresholds=thresholds, cv=cv,
                                              store_cv_results=True).fit(x, y)
        assert next(calls, None) is None
        return fitted

    x = np.array([0., 1.] * 2)[:, None]
    for e in range(2047):
        bits = e << 52 | [0, 1, 2**51, 2**52-1][e % 4]
        v = float(np.uint64(bits).view(float))
        m = LIMIT
        columns = [(m, m, -m, -m, -v), (m, v, -m, 0., -0.), (v, v, v, v, v), (-v, -v, v, v, 0.)]
        means = [sum(map(F, col)) / len(col) for col in columns]
        if cases is not None:
            for col, mean in zip(columns, means):
                cases.append(([2, *np.array(col).view(np.uint64)], ratio(mean)))
        for grid in [np.linspace(0., 1., 4), np.array([1., .5, .5, 0.])]:
            values = np.array(columns).T
            model = fit(x, 4 if grid[0] == 0 else grid, values, pair * len(values))
            stats["calls"] += values.size
            check(model, grid, np.array(means, float), stats)
    print("signed callbacks", dict(stats))
    slopes = Counter()
    cv = pair + [([0, 1], [2, 3])]
    for e in range(-20, 1001, 10):
        for a, b in [(LIMIT, -LIMIT), (-LIMIT, LIMIT), (0., 2.**-750), (2.**-750, 0.)]:
            scale = 2.**e
            x = np.array([0., 2., 1., 3.])[:, None] * scale
            grid = np.array([0., 1.5, 3.]) * scale
            scores = np.array([[0., a, b], [0., 0., 0.]])
            expected = np.array([0., float((F(a) + F(b)) / 4), b / 2])
            check(fit(x, 3, scores, cv), grid, expected, slopes)
            slopes["calls"] += scores.size
    print("slope probes", dict(slopes))
    return stats + slopes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true")
    cases = [] if parser.parse_args().lean else None
    if cases is not None:
        knots(cases)
    with np.errstate(all="raise"):
        stats = ordinary(cases) + wide() + callbacks(cases)
    if cases is not None:
        compare(cases)
    assert not {key: n for key, n in stats.items() if key.endswith("_errors") and n}
