"""Exact decision boundaries as the last RidgeClassifier row gains weight.

Three signed responses, two features and an unpenalized intercept. This
small rational calculation uses neither estimator nor a floating point solve.
"""
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path


FIXTURE = Path(__file__).parent / "fixtures/ridge-classifier.json"
# Decimal strings specify the intended rational value independently of how
# either binary64 implementation represents it. Drop is a separate refit.
WEIGHTS = ["drop", "0", "0.000010", "0.000011", "0.000040", "0.000050", "0.001", "1"]


def det(a, b, c):
    return (a[0] * (b[1]*c[2] - b[2]*c[1]) - a[1] * (b[0]*c[2] - b[2]*c[0])
            + a[2] * (b[0]*c[1] - b[1]*c[0]))


def normal_equations(data, weight):
    """Return a common denominator and all unnormalized query margins."""
    classes = sorted(set(data["y"]))
    if len(classes) != 3 or set(data["y"][:-1]) != set(classes) or data["weights"][-1] != 0:
        raise ValueError("the last row must be redundant for class discovery and initially masked")
    alpha = Fraction(str(data["options"]["alpha"]))
    # Store the three left-hand columns followed by one RHS per class.
    cols = [[alpha * int(i == j and j < 2) for i in range(3)] for j in range(6)]
    weights = [*data["weights"][:-1], weight]
    for x, y, w in zip(data["x"], data["y"], weights, strict=True):
        z = [*map(Fraction, x), Fraction(1)]
        targets = [1 if y == label else -1 for label in classes]
        for col, value in zip(cols, z + targets, strict=True):
            for i, zi in enumerate(z):
                col[i] += Fraction(w) * zi * value
    a, b, c, *rhs = cols
    denominator = det(a, b, c)
    if denominator <= 0:
        raise ValueError("expected positive definite regularized equations")
    # Cramer's rule: replace column j with the signed target product.
    coefs = [(det(r, b, c), det(a, r, c), det(a, b, r)) for r in rhs]
    return denominator, [[Fraction(u)*a + Fraction(v)*b + c for a, b, c in coefs]
                         for u, v in data["query"]]


def exact(data):
    """All determinants are affine in w: the update columns are collinear."""
    labels = sorted(set(data["y"]))
    d0, m0 = normal_equations(data, 0)
    d1, m1 = normal_equations(data, 1)
    crossing = []
    for query, (left, right) in enumerate(zip(m0, m1, strict=True), 1):
        slope = [b-a for a, b in zip(left, right, strict=True)]
        for i, j in combinations(range(3), 2):
            if slope[i] == slope[j]:
                continue
            w = (left[j] - left[i]) / (slope[i] - slope[j])
            if 0 < w < 1:
                scores = [a + w*b for a, b in zip(left, slope, strict=True)]
                if scores[i] == max(scores):
                    before, after = sorted((i, j), key=slope.__getitem__)
                    crossing.append((w, query, labels[before], labels[after]))
    responses = []
    for key in data["last_row_weights"]:
        w = Fraction(0 if key == "drop" else key)
        denominator = d0 + w * (d1 - d0)
        scores = [[(a + w * (b-a)) / denominator for a, b in zip(left, right, strict=True)]
                  for left, right in zip(m0, m1, strict=True)]
        winners = [labels[row.index(max(row))] for row in scores]
        responses.extend((labels, winners, scores))
    return sorted(crossing), responses


def fixture():
    data = json.loads(FIXTURE.read_bytes())
    data["options"] = {"alpha": data.pop("alpha")}
    return data


if __name__ == "__main__":
    changes, _ = exact(dict(**fixture(), last_row_weights=WEIGHTS))
    for w, query, before, after in changes:
        print(f"Query {query}: {before} → {after} at w = {w} ≈ {float(w):.12g}")
