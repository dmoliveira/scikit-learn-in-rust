"""Compare stored plateaus, boundary policies and binary64 interpolation with rational controls."""
import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
import json
from math import inf, nextafter
from pathlib import Path
import subprocess

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn_rust import CalibratedClassifierCV, IsotonicRegression, QuantileTransformer


def line(x, lo, hi, a, b):
    return F(a) + (F(b) - F(a)) * (F(x) - F(lo)) / (F(hi) - F(lo))


def expected(q, xs, ys):
    if q <= xs[0]:
        return F(ys[0])
    if q >= xs[-1]:
        return F(ys[-1])
    j = next(i for i, x in enumerate(xs) if x >= q)
    return line(q, xs[j - 1], xs[j], ys[j - 1], ys[j])


def plateaus(lean):
    cases, stats = [], Counter()
    for n in range(1, 8):
        heights = combinations_with_replacement(range(4), n)
        for row, reverse, clip, uneven in product(heights, *([[False, True]] * 3)):
            xs = [i * (i + 1) if uneven else 2 * i for i in range(n)]
            ys = row[::-1] if reverse else row
            levels = [max(1, min(2, y)) if clip else y for y in ys]
            keep = [[x, y] for i, (x, y) in enumerate(zip(xs, levels))
                    if i == 0 or i == n - 1 or levels[i-1] != y or levels[i+1] != y]
            queries = range(-1, xs[-1] + 2)
            values = [expected(q, xs, levels) for q in queries]
            frames = []
            for mode in ["clip", "nan", "raise"]:
                opts = dict(y_min=1, y_max=2) if clip else {}
                model = IsotonicRegression(increasing=not reverse, out_of_bounds=mode, **opts).fit(xs, ys)
                assert np.array_equal(np.column_stack([model.X_thresholds_, model.y_thresholds_]), keep)
                stats["models"] += 1
                stats["knots"] += len(keep)
                stats["removed"] += n - len(keep)
                for i in [0, -1]:
                    try:
                        y = model.predict([queries[i]])[0]
                    except ValueError:
                        assert n > 1 and mode == "raise"
                        stats["rejected"] += 1
                    else:
                        if n > 1 and mode == "nan":
                            assert np.isnan(y)
                            stats["missing"] += 1
                        else:
                            assert y == float(values[i])
                            stats["extended"] += 1
                out = model.predict(queries[1:-1])
                stats["interior"] += len(out)
                stats["score_errors"] += int(np.count_nonzero(out != np.array(values[1:-1], float)))
                if lean:
                    saved = [list(v.as_integer_ratio()) for v in values]
                    if n > 1 and mode != "clip":
                        saved[0] = saved[-1] = [] if mode == "raise" else [0]
                    frames.extend(saved)
            if lean:
                data = [int(clip), len(queries), *(v for pair in zip(xs, ys) for v in pair)]
                cases.append((" ".join(map(str, data)), [keep, frames]))
    print("plateau layouts", dict(stats))
    if lean:
        output = subprocess.run(["lake", "env", "lean", "--run", str(Path(__file__).with_suffix(".lean"))],
                                input="".join(row + "\n" for row, _ in cases),
                                text=True, stdout=subprocess.PIPE, check=True, timeout=130)
        for (row, want), result in zip(cases, output.stdout.splitlines(), strict=True):
            assert json.loads(result) == want, (row, result, want)
        print("Lean tables", len(cases), "decisions", sum(len(w[1]) for _, w in cases))
    return stats


def adjacent():
    # Challenge both sides of cancellation and of a binary decision.
    rng, stats = np.random.default_rng(718), Counter()
    eps = np.finfo(float).eps
    for _ in range(1500):
        a, b = rng.uniform(-10, 10, 2)
        lo, hi = np.sort(rng.uniform(-10, 10, 2))
        model = IsotonicRegression(increasing=a < b).fit([lo, hi], [a, b])
        for target in [.25*a, -.25*a, .5-4*eps, .5+4*eps]:
            if not min(a, b) < target < max(a, b):
                continue
            center = float(line(target, a, b, lo, hi))
            qs = [center]
            for _ in range(16):
                qs = [nextafter(qs[0], -inf), *qs, nextafter(qs[-1], inf)]
            actual = model.predict(qs)
            truth = [float(line(x, lo, hi, a, b)) for x in qs]
            stats["groups"] += 1
            stats["cells"] += len(qs)
            stats["order_errors"] += int(np.count_nonzero(np.diff(actual) * np.sign(b-a) < 0))
            stats["value_errors"] += int(np.count_nonzero(actual != truth))
    print("adjacent queries", dict(stats))
    return stats


class Margins(ClassifierMixin, BaseEstimator):
    def fit(self, x, y):
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, x):
        return x[:, 0]


def extremes():
    stats, calibration = Counter(), Counter()
    ranks = [nextafter(.5, 0.), .5, nextafter(.5, 1.)]
    for e in range(2047):
        bits = (e << 52) | [2**52-1, 1, 2**51, 2**51-1][e % 4]
        v = float(np.uint64(bits).view(float))
        queries = [-v, -v / 3, -v * 2.**-53, 0., v * 2.**-53, v / 3, v]
        for sign in [-1, 1]:
            model = IsotonicRegression(increasing=sign > 0).fit([-v, v], [-sign * v, sign * v])
            actual = model.predict(queries)
            stats["identity_errors"] += int(np.count_nonzero(actual != np.array(queries) * sign))
            stats["identity_cells"] += len(queries)
        quantiles = QuantileTransformer(n_quantiles=2).fit([[-v], [v]])
        inverse = [float(line(x, 0, 1, -v, v)) for x in ranks]
        assert np.isfinite(inverse).all()
        actual = quantiles.inverse_transform(np.array(ranks)[:, None])[:, 0]
        stats["inverse_cells"] += len(ranks)
        stats["inverse_errors"] += int(np.count_nonzero(actual != inverse))
        expected_ranks = [float(line(x, -v, v, 0, 1)) for x in inverse]
        actual = quantiles.transform(np.array(inverse)[:, None])[:, 0]
        stats["rank_cells"] += len(actual)
        stats["rank_errors"] += int(np.count_nonzero(actual != expected_ranks))
        if e % 16 == 0 or e == 2046:
            for ensemble in [False, True]:
                m = CalibratedClassifierCV(Margins(), method="isotonic", cv=2, ensemble=ensemble)
                m.fit(np.array([-v, v] * 2)[:, None], [7, 42] * 2)
                at = v * 2.**-53
                qs = [0., nextafter(at, -inf), at, nextafter(at, inf)]
                p = np.array([float(line(x, -v, v, 0, 1)) for x in qs])
                x = np.array(qs)[:, None]
                calibration["fits"] += 1
                calibration["predictions"] += len(qs)
                calibration["ties"] += int(np.count_nonzero(p == .5))
                calibration["probability_errors"] += int(np.count_nonzero(m.predict_proba(x)[:, 1] != p))
                calibration["label_errors"] += int(np.count_nonzero(m.predict(x) != np.where(p > .5, 42, 7)))
    print("finite exponents", dict(stats), "binary calibration", dict(calibration))
    return stats + calibration


def masses():
    stats = Counter()
    for i, j, direction in product(range(64, 1024, 16), range(0, 896, 32), [-1, 1]):
        high, weight = 2.**i, 2.**-j
        for b in [0., 1., -weight]:
            ys = [direction * high, direction * b]
            want = float((F(ys[0]) * F(weight) + F(ys[1]) * F(high)) / (F(weight) + F(high)))
            for xs in [[0., 1.], [1., 1.]]:
                model = IsotonicRegression(increasing=direction > 0).fit(xs, ys, sample_weight=[weight, high])
                stats["fits"] += 1
                stats["height_errors"] += int(not np.all(model.y_thresholds_ == want))
                stats["range_errors"] += int(not min(ys) <= model.y_thresholds_[0] <= max(ys))
    print("weighted blocks", dict(stats))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true")
    totals = plateaus(parser.parse_args().lean) + adjacent() + extremes() + masses()
    assert not {k: v for k, v in totals.items() if k.endswith("_errors") and v}
