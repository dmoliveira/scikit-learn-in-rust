"""Reduce the binary64 scores returned by validation folds."""
import math

import numpy as np


# Every finite score is an integer number of least subnormal units.
UNIT = 1 << 1074


def units(value):
    num, den = value.as_integer_ratio()
    return num << (1075 - den.bit_length())


def _deviation(spread, n):
    """Round sqrt(spread) / n in least units, without rounding the variance."""
    if not spread:
        return 0.
    # Find the spacing at the root, then the lower of its two neighbors.
    # Flooring the squared value here preserves both integer decisions.
    squared = spread // (n * n)
    shift = max(0, (squared.bit_length() - 1) // 2 - 52)
    lower = math.isqrt(squared >> (2 * shift))
    # Compare to the squared midpoint using the *original* numerator.
    gap = 4 * spread - (((2 * lower + 1) * n) << shift) ** 2
    if gap > 0 or (gap == 0 and lower % 2):
        lower += 1
    return math.ldexp(lower, shift - 1074)


def score_report(scores):
    """One equally weighted mean and population deviation per candidate."""
    rows, n = scores.shape
    means = np.empty(rows)
    stds = np.empty(rows)
    for i, row in enumerate(scores):
        total = squares = 0
        for value in row:
            if not math.isfinite(value):
                # Only actual infinities and NaNs determine this mean.
                # A finite prefix could itself overflow a floating sum.
                means[i] = sum(float(x) for x in row if not math.isfinite(x))
                stds[i] = math.nan
                break
            x = units(value)
            total += x
            squares += x * x
        else:
            means[i] = total / (n * UNIT)
            stds[i] = _deviation(n * squares - total * total, n)
    return means, stds
