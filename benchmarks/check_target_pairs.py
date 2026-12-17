"""Check category/class support, count ties and rare prior contributions."""
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.model_selection import PredefinedSplit
from sklearn.preprocessing import TargetEncoder as Reference

from sklearn_rust import TargetEncoder, _native


def compare(cases):
    lines = [" ".join(map(str, args)) + "\n" for args, _ in cases]
    proc = subprocess.run(["lake", "env", "lean", "--run", str(Path(__file__).with_suffix(".lean"))],
                          text=True, input="".join(lines), stdout=subprocess.PIPE, check=True, timeout=140)
    for (args, want), answer in zip(cases, proc.stdout.splitlines(), strict=True):
        assert json.loads(answer) == want, (args, answer, want)
    print("Lean cases by kind", dict(Counter(args[0] for args, _ in cases)))


@cache
def refit(total, hits, n, local):
    p = F(hits, total)
    if not n or p in (0, 1):
        return (p, p, p)
    g = F(local, n)
    pseudo = g * (1-g) / (p * (1-p))
    return g, (local+p)/(n+1), (local+pseudo*p)/(n+pseudo)


def partitions(n):
    # Every partition into two or three nonempty folds, up to renaming.
    for ids in product(range(3), repeat=n):
        if max(ids) and all(v <= 1 + max(ids[:i], default=-1) for i, v in enumerate(ids)):
            yield ids


def complements(cases):
    stats = Counter()
    columns = list(product(range(2), repeat=6))
    x = np.array(columns).T
    worst = 0.
    for labels in [(0, 1, 0, 0, 1, 0), (2, 0, 1, 0, 1, 0), (1, 2, 0, 2, 1, 0)]:
        width = len(set(labels))
        for seq, ids in enumerate(partitions(len(labels))):
            stats["plans"] += 1
            outputs = []
            for smooth in (0., 1., "auto"):
                model = TargetEncoder(target_type="multiclass", cv=PredefinedSplit(ids), smooth=smooth)
                outputs.append(model.fit_transform(x, labels).reshape(*x.shape, width))
            actual = np.array(outputs)
            expected = np.empty_like(actual)
            for j, keys in enumerate(columns):
                frames = []
                for i, c in enumerate(labels):
                    train = [r for r, d in enumerate(ids) if d != ids[i]]
                    y = [labels[r] for r in train]
                    group = [labels[r] for r in train if keys[r] == keys[i]]
                    for v in range(width):
                        exact = refit(len(y), y.count(v), len(group), group.count(v))
                        expected[:, i, j, v] = exact
                    owners = {d for d, a, b in zip(ids, keys, labels) if (a, b) == (keys[i], c)}
                    assert (c in group) == (len(owners) > 1)
                    stats["own_pairs"] += 1
                    if group and c in y and c not in group:
                        stats["lost_despite_marginals"] += 1
                        stats["lost_repeated"] += sum(a == keys[i] and b == c for a, b in zip(keys, labels)) > 1
                    if cases is not None and seq % 20 == 0:
                        counts = [len(y), y.count(c), len(group), group.count(c)]
                        values = [a for v in refit(*counts) for a in v.as_integer_ratio()]
                        frames.append([*counts, int(c in group), *values])
                if frames:
                    cases.append(([0, len(labels), *labels, *ids, *keys], frames))
            assert np.isfinite(actual).all()
            stats["cells"] += actual.size
            stats["support_errors"] += int(np.count_nonzero((actual > 0) != (expected > 0)))
            stats["unsmoothed_errors"] += int(np.count_nonzero(actual[0] != expected[0]))
            worst = max(worst, float(np.max(abs(actual-expected))))
    print("training complements", dict(stats), "max abs error", worst)
    assert worst < 1e-14
    return stats


def quotas(cases):
    stats = Counter()
    for k in (2, 3, 4):
        for start, m in product(range(k), range(1, 8)):
            ids = [(i+start) % k for i in range(m)]
            orders = set(permutations(ids))
            for mask in product(range(2), repeat=m):
                active = [i for i, bit in enumerate(mask) if bit]
                spread = [len({order[i] for i in active}) > 1 for order in orders]
                robust = all(spread)
                assert robust == (len(active) > (m+k-1)//k)
                stats["masks"] += 1
                stats["permutations"] += len(orders)
                stats["guaranteed"] += robust
                stats["order_sensitive"] += any(spread) and not robust
                if cases is not None:
                    # Reserve the start ID for matching rows. Use the
                    # other IDs in sorted order for the remaining rows.
                    rest = iter(sorted(f for f in ids if f != start))
                    order = ([start if bit else next(rest, start) for bit in mask]
                             if not robust else sorted(ids))
                    assert tuple(order) in orders
                    cases.append(([1, k, start, *mask], [int(robust), order]))
    print("stratified quotas", dict(stats))


def ties():
    stats = Counter()
    for kind, w in [("binary", 2), ("multiclass", 3)]:
        for n in [8, 10, 12]:
            x = np.column_stack((np.zeros(n+w), np.arange(n+w)))
            cv = PredefinedSplit([0]*n + [1]*w)
            for seq, ones in enumerate(combinations(range(n), n//2)):
                y = np.array([int(i in ones) for i in range(n)] + list(range(w)))
                for smooth in (0., 1., "auto"):
                    opts = dict(target_type=kind, cv=cv, smooth=smooth)
                    model = TargetEncoder(**opts)
                    z = model.fit_transform(x, y)
                    # The last fold sees equal numbers of 0 and 1 in a
                    # constant category and in the unseen-key fallback.
                    want = [0.5] * 2 if w == 2 else [0.5, 0.5, 0.] * 2
                    stats["fits"] += 1
                    stats["held_errors"] += int(not np.array_equal(z[-1], want))
                    wrong = z[-1, 0] > 0.5 if w == 2 else z[-1, :w].argmax() != 0
                    stats["winner_errors"] += int(wrong)
                    prior = 0.5 if w == 2 else [(1+n//2)/(n+w)] * 2 + [1/(n+w)]
                    stats["prior_errors"] += int(not np.array_equal(model.target_mean_, prior))
                    future = model.transform(x)
                    other = TargetEncoder(**opts).fit(x, y)
                    stats["refit_errors"] += int(not np.array_equal(future, other.transform(x)))
                    if seq % 40 == 0:
                        ref = Reference(**opts)
                        np.testing.assert_allclose(z, ref.fit_transform(x, y), rtol=1e-14, atol=0)
                        np.testing.assert_allclose(future, ref.transform(x), rtol=1e-14, atol=0)
                        stats["reference"] += 1
    print("balanced classes", dict(stats))
    return stats


def tiny(cases):
    stats = Counter()
    units = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 17, 21, 53, 409, 2**52-1,
             2**52, 2**52+1, 2**53-1]
    for total in range(2, 15):
        for hits in range(1, total):
            # The last row is the only occurrence of (key=0, class=1).
            y = np.array([0.]*(total-hits) + [1.]*(hits+1))
            folds = np.array([0]*total + [1], np.uintp)
            for n in range(1, total-hits+1):
                x = np.array([0.]*n + [1.]*(total-n) + [0.])[:, None]
                for t in units:
                    s = float(np.uint64(t).view(float))
                    exact = F(hits, total) * F(s) / (n + F(s))
                    want = float(exact)
                    _, z = _native.TargetMeans.fit(x, y, ("binary", s, 2, False, 0, True), None, folds)
                    got = z[-1, 0]
                    stats["cells"] += 1
                    stats["rounded_zero"] += int(want == 0)
                    stats["value_errors"] += int(got != want)
                    stats["support_errors"] += int((got > 0) != (want > 0))
                    if cases is not None:
                        cases.append(([2, t, hits, n, total], int(np.float64(want).view(np.uint64))))
    print("tiny priors", dict(stats))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true")
    cases = [] if parser.parse_args().lean else None
    quotas(cases)
    total = complements(cases) + ties() + tiny(cases)
    if cases is not None:
        compare(cases)
    assert not {k: v for k, v in total.items() if k.endswith("_errors") and v}
