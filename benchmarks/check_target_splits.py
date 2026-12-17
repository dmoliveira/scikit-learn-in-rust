"""Compare TargetEncoder's streamed IDs to sorted plans and literal training-row refits."""
import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import tracemalloc

import numpy as np

from sklearn_rust import TargetEncoder


def complement(n, test):
    return [i for i in reversed(range(n)) if i not in test], list(test)


def reference(plan, n):
    rows = list(range(n))
    if any(not a or not b or sorted(a + b) != rows for a, b in plan):
        return None
    labels = sorted((i, f) for f, (_, test) in enumerate(plan) for i in test)
    if [i for i, _ in labels] != rows:
        return None
    return [f for _, f in labels]


def small_plans():
    # All placements of a boundary in two to four writes to three rows.
    # Finish by holding out every row missed by the first validation side.
    for length in range(2, 5):
        for word, cut in product(product(range(3), repeat=length), range(1, length)):
            train, test = list(word[:cut]), list(word[cut:])
            rest = [complement(3, [i]) for i in range(3) if i not in test]
            yield 3, [(train, test), *rest]
    # Every sequence of up to four nontrivial complements on four rows.
    splits = [complement(4, [i for i in range(4) if mask & (1 << i)]) for mask in range(1, 15)]
    for k in range(1, 5):
        for plan in product(splits, repeat=k):
            yield 4, plan


def lean_assignments():
    def side(rows):
        return ",".join(map(str, rows))

    def request(n, plan):
        return " ".join([str(n), *(f"{side(a)}:{side(b)}" for a, b in plan)])

    payload = "".join(request(n, plan) + "\n" for n, plan in small_plans())
    worker = Path(__file__).with_suffix(".lean")
    run = subprocess.run(["lake", "env", "lean", "--run", str(worker)], input=payload,
                         stdout=subprocess.PIPE, text=True, check=True, timeout=90)
    return [json.loads(line) for line in run.stdout.splitlines()]


def check_plans(lean):
    from sklearn_rust.model_selection import _checked_pairs
    from sklearn_rust.preprocessing import _fold_assignments

    answers = lean_assignments() if lean else None
    count = valid = 0
    for n, plan in small_plans():
        expected = reference(plan, n)
        if answers is not None:
            assert answers[count] == expected, plan
        try:
            ids = _fold_assignments(_checked_pairs(iter(plan), range(n), None, None), n)
        except ValueError:
            assert expected is None, plan
        else:
            assert ids.dtype == np.uintp and ids.tolist() == expected, plan
            valid += 1
        count += 1
    print(f"{count} plans: {valid} exact ID vectors, {count - valid} expected rejections")
    if answers is not None:
        assert len(answers) == count
        print(f"Lean, Python and sorted reference agree on all {count} plans")


def reused(plan, n, style):
    scratch = np.empty(2 * n, dtype=np.int16)[::-2]
    mask = np.empty(2 * n, dtype=bool)[1::2]

    def pair(train, test):
        for j, side in enumerate((train, test)):
            if style == "masks" or style == "mixed" and j == 0:
                mask.fill(False)
                mask[side] = True
                yield mask
                mask.fill(False)
            else:
                scratch[:len(side)] = side
                yield scratch[:len(side)]
                scratch.fill(-1)

    for a, b in plan:
        yield pair(a, b)


def check_refits():
    fits = cells = 0
    worst = 0.
    for n in range(2, 6):
        x = np.column_stack((np.zeros(n), np.arange(n) % 3))
        y = [3**i for i in range(n)]

        def row(train, i):
            prior = Fraction(sum(y[r] for r in train), len(train))
            values = []
            for j in range(x.shape[1]):
                matches = [y[r] for r in train if x[r, j] == x[i, j]]
                values.append(float((sum(matches) + 2 * prior) / (len(matches) + 2)))
            return values

        full = np.array([row(range(n), i) for i in range(n)])
        for k in range(2, n + 1):
            for ids in product(range(k), repeat=n):
                if len(set(ids)) != k:
                    continue
                plan = [complement(n, [i for i in reversed(range(n)) if ids[i] == f])
                        for f in range(k)]
                expected = np.empty_like(x)
                for train, test in plan:
                    expected[test] = [row(train, i) for i in test]
                for style in ("indices", "masks", "mixed"):
                    enc = TargetEncoder(cv=reused(plan, n, style), target_type="continuous", smooth=2.)
                    for actual, ref in ((enc.fit_transform(x, y), expected), (enc.transform(x), full)):
                        assert actual.shape == ref.shape and np.isfinite(actual).all()
                        worst = max(worst, float(np.max(np.abs(actual - ref))))
                        cells += actual.size
                    fits += 1
    print(f"{fits} lazy fits; {cells} held and full cells; max absolute error {worst:.3g}")
    assert worst < 3.e-14


def peak(k, masks):
    # Trace Python allocations during the public fit only. The generator
    # builds a single fold at a time. Native solver storage is separate.
    n = 32768
    ids = np.arange(n) % k
    x = (np.arange(n) % 7).reshape(-1, 1).astype(float)
    y = (np.arange(n) % 11).astype(float)

    def plan():
        for f in range(k):
            test = ids == f
            if masks:
                yield ~test, test
            else:
                yield np.flatnonzero(~test)[::-1], np.flatnonzero(test)

    def run():
        return TargetEncoder(cv=plan(), target_type="continuous", smooth=0.).fit_transform(x, y)

    expected = run()
    tracemalloc.start()
    try:
        actual = run()
        size = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert np.array_equal(actual, expected)
    return size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true", help="also run the built TargetSplits model")
    check_plans(parser.parse_args().lean)
    check_refits()
    for masks in (False, True):
        short, long = peak(8, masks), peak(128, masks)
        print(f"masks={masks}: 8 vs 128 folds, {short} vs {long} peak bytes")
        assert long < 2 * short
