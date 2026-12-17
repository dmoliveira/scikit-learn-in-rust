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


def _compact_mean(high, low, folds, shift):
    """Divide exact unsigned totals, keeping a sticky bit below the window."""
    if low is None:
        window, scale, discarded = high, shift, False
    else:
        # Each limb was summed separately. Carry once, then bring as
        # many low bits as fit into one word before dividing. frexp can
        # overestimate the high width by one, even returning 65 near 2**64.
        top = high + (low >> shift)
        extra = np.clip(64 - np.frexp(top)[1], 0, shift).astype(np.uint64)
        drop = shift - extra
        window = (top << extra) + ((low & ((1 << shift) - 1)) >> drop)
        scale = (shift + extra).astype(np.int32)
        discarded = low != ((low >> drop) << drop)
    whole, remainder = np.divmod(window, np.uint64(folds))
    tail = (remainder != 0) | discarded
    # At 2**54 and above, neighboring binary64 integers are at least
    # four apart. Their midpoint is even. Setting the low bit for a
    # nonzero remainder leaves us on the exact quotient's side of it.
    values = np.ldexp((whole | tail).astype(float), -scale)
    small = (whole < 2**54) & tail
    if small.any():
        if low is None:
            values[small] = [int(v) / (folds << shift) for v in high[small]]
        else:
            divisor = folds << (2 * shift)
            values[small] = [((int(h) << shift) + int(l)) / divisor
                             for h, l in zip(high[small], low[small])]
    return values


class CutoffMean:
    """One running total per cutoff, after any fold interpolation."""

    def __init__(self, count, folds, custom):
        self._folds = folds
        # Even if every fold returns one, the sum fits in a uint64.
        self._shift = 64 - folds.bit_length()
        self._scale = float(1 << self._shift)
        self._low = None
        if custom:
            self._total = [0] * count
        else:
            # With one or two bounded scores, at most one addition
            # rounds and division by two only changes the exponent.
            self._total = np.zeros(count, dtype=float if folds <= 2 else np.uint64)

    def add(self, scores):
        if isinstance(self._total, np.ndarray):
            if self._folds <= 2:
                self._total += scores
                return
            if scores.min() >= 0 and scores.max() <= 1:
                scaled = scores * self._scale
                high = np.trunc(scaled)
                if np.array_equal(scaled, high):
                    self._total += high.astype(np.uint64)
                    return
                # A single low F1 score can require more precision.
                # Use another word only when the first isn't sufficient.
                low = (scaled - high) * self._scale
                if np.array_equal(low, np.trunc(low)):
                    if self._low is None:
                        self._low = np.zeros_like(self._total)
                    self._total += high.astype(np.uint64)
                    self._low += low.astype(np.uint64)
                    return
            # Interpolation or a tiny rate can need more low bits.
            # Promote the exact prefix without replaying earlier folds.
            self._total = [int(x) << (1074 - self._shift) for x in self._total]
            if self._low is not None:
                for i, x in enumerate(self._low):
                    self._total[i] += int(x) << (1074 - 2 * self._shift)
                self._low = None
        for i, value in enumerate(scores):
            self._total[i] += units(value)

    def mean(self):
        if isinstance(self._total, np.ndarray):
            if self._folds <= 2:
                with np.errstate(under="ignore"):
                    return self._total / self._folds
            return _compact_mean(self._total, self._low, self._folds, self._shift)
        divisor = self._folds * UNIT
        return np.fromiter((x / divisor for x in self._total), float, count=len(self._total))
