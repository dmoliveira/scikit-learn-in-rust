"""Cross-check target ID admission, regression blocks and class shuffle traces."""
import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np

from sklearn_rust import TargetEncoder, _native
from sklearn_rust.model_selection import _stratified_test_folds


def compare(cases, lean):
    requests, expected = [], []
    for kind, k, args, answer in cases:
        if lean:
            requests.append(f"{kind} {k} " + " ".join(map(str, args)) + "\n")
            expected.append(answer)
    if lean:
        result = subprocess.run(["lake", "env", "lean", "--run", str(Path(__file__).with_suffix(".lean"))],
                                text=True, input="".join(requests), stdout=subprocess.PIPE,
                                check=True, timeout=120)
        for case, line, want in zip(requests, result.stdout.splitlines(), expected, strict=True):
            assert json.loads(line) == want, (case, line, want)
        print(f"Lean matched all {len(requests):,} cases")


def admissions():
    good = bad = 0
    for n in range(1, 6):
        y = np.arange(n, dtype=float)
        x = y[:, None]
        for ids in product(range(n + 1), repeat=n):  # includes the unassigned sentinel
            k = max(ids) + 1
            valid = k >= 2 and set(ids) == set(range(k))
            try:
                _, held = _native.TargetMeans.fit(x, y, ("continuous", 0., 2, False, 0, True),
                                                  None, np.array(ids, dtype=np.uintp))
            except ValueError:
                assert not valid, ids
                bad += 1
            else:
                assert valid, ids
                # Each key occurs once: its only admissible value is the
                # mean over the other folds, including when k == n.
                want = [y[np.array(ids) != f].mean() for f in ids]
                np.testing.assert_allclose(held[:, 0], want, rtol=0, atol=1e-14)
                good += 1
            yield "ids", k, ids, list(ids) if valid else None
    print(f"native fold IDs: {good:,} reconstructed, {bad:,} rejected")


class Order(np.random.RandomState):
    """Supply positions to the public encoder, including deliberate repeats."""

    def permutation(self, n):
        assert n == len(self.rows)
        return self.rows


def refit(y, train, i):
    prior = Fraction(sum(y[r] for r in train), len(train))
    group = [y[r] for r in train if r % 2 == i % 2]
    return (sum(group) + 2 * prior) / (len(group) + 2)


def orders():
    good = bad = cells = singleton = uneven = 0
    worst = 0.
    rng = Order(0)
    for n in range(2, 6):
        x = (np.arange(n) % 2)[:, None]
        y = [3**i for i in range(n)]
        full = [float(refit(y, range(n), i)) for i in range(n)]
        for k in range(2, n + 1):
            model = TargetEncoder(target_type="continuous", smooth=2., cv=k, random_state=rng)
            for rows in product(range(n), repeat=n):
                rng.rows = np.array(rows)
                valid = len(set(rows)) == n
                try:
                    held = model.fit_transform(x, y)[:, 0]
                except ValueError:
                    assert not valid, rows
                    bad += 1
                    yield "order", k, rows, None
                    continue
                assert valid, rows
                # A cursor based only on remaining work, independent of
                # the implementation's closed-form starts and extra rows.
                ids, values = [None] * n, [None] * n
                start = 0
                for f in range(k):
                    stop = start + (n - start + k - f - 1) // (k - f)
                    train = rows[:start] + rows[stop:]
                    for i in rows[start:stop]:
                        ids[i] = f
                        values[i] = refit(y, train, i)
                    singleton += int(stop - start == 1)
                    start = stop
                assert start == n
                inference = model.transform(x)[:, 0]
                worst = max(worst, max(abs(held - list(map(float, values)))), max(abs(inference - full)))
                assert np.isfinite(held).all() and np.isfinite(inference).all() and worst < 1e-12
                good += 1
                cells += 2 * n
                uneven += int(n % k != 0)
                yield "order", k, rows, [ids, [[q.numerator, q.denominator] for q in values]]
    print(f"row orders: {good:,} accepted ({uneven:,} uneven, {singleton:,} singleton holdouts), "
          f"{bad:,} rejected, {cells:,} held/full cells, worst error {worst:.3g}")


def reference(groups, k, rng):
    # Count labels at k-strided positions in the class-major list. Build
    # shuffle traces from individual interval returns, not array shuffles.
    ranked = [c for c, group in enumerate(groups) for _ in group]
    out = [-1] * len(ranked)
    tape = [] if rng is None else [0] * len(out)
    for c, group in enumerate(groups):
        ids = [f for f in range(k) for _ in range(ranked[f::k].count(c))]
        if rng is not None:
            for i in range(len(group) - 1, 0, -1):
                j = tape[group[i]] = rng.randint(i + 1)
                ids[i], ids[j] = ids[j], ids[i]
        for row, f in zip(group, ids, strict=True):
            out[row] = f
    return tape, out


def class_plans():
    good = bad = 0
    rng, control = np.random.RandomState(73), np.random.RandomState(73)
    for labels in product((8, 2, 5), repeat=7):
        y = np.array(labels)
        groups = [[i for i, v in enumerate(labels) if v == c] for c in dict.fromkeys(labels)]
        for k in range(2, 8):
            if max(map(len, groups)) < k:
                try:
                    _stratified_test_folds(y, k, rng=rng)
                except ValueError:
                    bad += 1
                else:
                    raise AssertionError((labels, k))
                yield "classes", k, labels, None
            else:
                for shuffle in (False, True, True):
                    tape, expected = reference(groups, k, control if shuffle else None)
                    got = _stratified_test_folds(y, k, rng=rng if shuffle else None)
                    assert got.tolist() == expected, (labels, k, tape)
                    good += 1
                    yield "classes", k, (*labels, *tape), expected
            assert rng.get_state()[2] == control.get_state()[2]
    np.testing.assert_array_equal(rng.get_state()[1], control.get_state()[1])
    print(f"class plans: {good:,} exact IDs, {bad:,} rejected; final MT19937 state agrees")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true", help="also run the executable Lean models")
    args = parser.parse_args()
    compare(admissions(), args.lean)
    compare(orders(), args.lean)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        compare(class_plans(), args.lean)
