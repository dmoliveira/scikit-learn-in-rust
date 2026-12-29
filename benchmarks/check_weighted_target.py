"""Compare weighted target encoding with exact binary-fraction refits."""
import argparse
from fractions import Fraction
import math
import random
import struct
import subprocess
import sys


TINY = float.fromhex("0x0.0000000000001p-1022")
SCALES = [TINY, 2.0**-1022, 1e-300, 2.0**-800, 2.0**-200,
          0.1, 1.0 / 3.0, 1.0, math.pi, 2.0**200, 2.0**800,
          1e300, sys.float_info.max]
QUERIES = [[99.0, math.nan], [math.nan, -99.0]]


def same(a, b):
    return a == b or (math.isnan(a) and math.isnan(b))


def exact(case, rows, category, feature):
    x, y, w, _, alpha = case
    weights = [Fraction.from_float(w[i]) for i in rows]
    prior_mass = sum(weights)
    prior_sum = sum(weights[j] * Fraction.from_float(y[i]) for j, i in enumerate(rows))
    prior = prior_sum / prior_mass
    chosen = [(weights[j], Fraction.from_float(y[i])) for j, i in enumerate(rows)
              if same(x[i][feature], category)]
    mass = sum(wi for wi, _ in chosen)
    if mass == 0:
        return float(prior)
    total = sum(wi * yi for wi, yi in chosen)
    alpha = Fraction.from_float(alpha)
    return float((total + alpha * prior) / (mass + alpha))


def ordered_bits(value):
    bits = struct.unpack(">Q", struct.pack(">d", value))[0]
    return (~bits & ((1 << 64) - 1)) if bits >> 63 else (bits | (1 << 63))


def generate(rng, trial):
    n = rng.randrange(5, 15)
    k = rng.randrange(2, min(n, 5) + 1)
    folds = [i % k for i in range(n)]
    rng.shuffle(folds)
    x = [[rng.choice([0.0, 1.0, 2.0, 3.0, math.nan]) for _ in range(2)]
         for _ in range(n)]
    if trial % 2:
        y = [rng.choice([-1.0, 0.0, 1.0]) * rng.choice(SCALES) for _ in range(n)]
        w = [rng.choice([0.0] + SCALES) for _ in range(n)]
        alpha = rng.choice([0.0] + SCALES)
    else:
        y = [rng.randrange(-100, 101) / rng.choice([1.0, 2.0, 8.0]) for _ in range(n)]
        w = [rng.choice([0.0, 0.25, 0.5, 1.0, 2.0, 10.0]) for _ in range(n)]
        alpha = rng.choice([0.0, 0.25, 1.0, 2.0, 10.0])
    w[0] = rng.choice(SCALES) if trial % 2 else 1.0
    other = next(i for i in range(1, n) if folds[i] != folds[0])
    w[other] = rng.choice(SCALES) if trial % 2 else 2.0
    return x, y, w, folds, alpha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    args = parser.parse_args()
    rng = random.Random(832)
    cases = [generate(rng, i) for i in range(360)]
    input_lines = []
    expected = []
    for case in cases:
        x, y, w, folds, alpha = case
        n = len(y)
        fields = [n, 2, alpha] + [value for row in x for value in row] + y + w + folds
        input_lines.append(" ".join(map(str, fields)))
        all_rows = list(range(n))
        train = [exact(case, [j for j in all_rows if folds[j] != folds[i]], x[i][f], f)
                 for i in all_rows for f in range(2)]
        full = [exact(case, all_rows, x[i][f], f) for i in all_rows for f in range(2)]
        extra = [exact(case, all_rows, row[f], f) for row in QUERIES for f in range(2)]
        weights = list(map(Fraction.from_float, w))
        prior = float(sum(weights[i] * Fraction.from_float(y[i]) for i in all_rows)
                      / sum(weights))
        expected.append(train + full + extra + [prior])

    result = subprocess.run([args.exe], input="\n".join(input_lines) + "\n",
                            text=True, capture_output=True, timeout=180, check=True)
    lines = result.stdout.splitlines()
    assert len(lines) == len(expected), (len(lines), len(expected), result.stderr)
    worst = (0, None)
    count = 0
    for trial, (line, reference) in enumerate(zip(lines, expected)):
        actual = list(map(float, line.split()))
        assert len(actual) == len(reference), (trial, len(actual), len(reference))
        for index, (a, b) in enumerate(zip(actual, reference)):
            assert math.isfinite(a), (trial, index, a, b)
            distance = abs(ordered_bits(a) - ordered_bits(b))
            if distance > worst[0]:
                worst = (distance, (trial, index, a, b))
            assert distance <= 4, (trial, index, distance, a, b, cases[trial])
            count += 1

    assert (1e300 + 1.0 + 2.0 + 3.0) - 1e300 == 0.0
    print(f"{len(cases)} cases and {count} values matched exact fractions within 4 ULP.")
    print("Worst:", worst, "; subtraction control erased positive complement mass.")


if __name__ == "__main__":
    main()
