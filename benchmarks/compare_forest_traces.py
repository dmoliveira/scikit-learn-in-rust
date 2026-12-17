"""Replay saved predictions and align trees by bootstrapped training membership."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from forest_gap import rmse
from forest_portability import digest, inputs


def check_means(tree, x, y, draws):
    """Check every node, including leaves that no test query reaches."""
    feature, threshold, left, right, value = tree
    weight = np.bincount(draws, minlength=len(y))
    if len(weight) != len(y) or not all(a.shape == value.shape for a in tree):
        raise ValueError("invalid rows or tree dimensions")
    visited = np.zeros(len(value), dtype=bool)
    stack = [(0, np.flatnonzero(weight), 0)]
    while stack:
        node, rows, depth = stack.pop()
        if depth > 10 or not len(rows) or not 0 <= node < len(value) or visited[node]:
            raise ValueError("invalid node or training partition")
        visited[node] = True
        mean = np.sum(weight[rows] * y[rows]) / np.sum(weight[rows])
        if abs(mean - value[node]) > 1e-10 or not np.isfinite(value[node]):
            raise ValueError("node mean does not match bootstrap weights")
        if left[node] != -1:
            side = x[rows, feature[node]] <= threshold[node]
            stack.append((left[node], rows[side], depth + 1))
            stack.append((right[node], rows[~side], depth + 1))
    if not visited.all():
        raise ValueError("unreachable nodes")


def load(folder, split, x, y, q, truth):
    report = json.loads((folder / "summary.json").read_bytes())
    if report["split_sha256"] != split:
        raise ValueError("wrong housing split")
    for name, target in [("original", y), ("rounded", y.astype("<f4"))]:
        section = report[name]
        if section["targets_sha256"] != digest(target, "<f8"):
            raise ValueError("wrong training responses")
        for seed, trial in zip(range(42, 50), section["trials"], strict=True):
            if trial["seed"] != seed:
                raise ValueError("missing or reordered seed")
    with np.load(folder / "seed42.npz", allow_pickle=False) as arrays:
        saved = dict(arrays)
    draws = saved["draws"]
    first = report["original"]["trials"][0]
    if draws.shape != (16, len(y)) or digest(draws, "<u4") != first["draws_sha256"]:
        raise ValueError("wrong bootstrap rows")
    structure = sha256()
    votes = []
    trees = []
    for i in range(16):
        tree = [saved[f"{i}_{k}"] for k in ("feature", "threshold", "children_left",
                                            "children_right", "value")]
        for field in tree[:-1]:
            structure.update(field.tobytes())
        check_means(tree, x, y, draws[i])
        trees.append(tree)
        feature, threshold, left, right, value = tree
        nodes = np.zeros(len(q), dtype=int)
        for _ in range(10):
            rows = np.flatnonzero(left[nodes] != -1)
            parent = nodes[rows]
            go_left = q[rows, feature[parent]] <= threshold[parent]
            nodes[rows] = np.where(go_left, left[parent], right[parent])
        if np.any(left[nodes] != -1):
            raise ValueError("tree exceeds depth ten")
        votes.append(value[nodes])
    predictions = sum(votes) / len(votes)
    if (first["structure_sha256"] != structure.hexdigest()
            or first["predictions_sha256"] != digest(predictions, "<f8")
            or not np.isclose(rmse(predictions, truth), first["rmse"], rtol=0, atol=1e-12)):
        raise ValueError("saved splits or predictions do not reproduce the report")
    return report, draws, trees, predictions


def exact_scores(x, y, counts, rows, cuts):
    """Score all distinct midpoints, with exact binary64 targets and integer weights."""
    weighted = {i: int(counts[i]) * Fraction(float(y[i])) for i in rows}
    total = sum(weighted.values())
    mass = int(counts[rows].sum())
    scores = {}
    for j in range(x.shape[1]):
        order = rows[np.argsort(x[rows, j])]
        left, weight = Fraction(), 0
        for a, b in zip(order[:-1], order[1:], strict=True):
            left += weighted[a]
            weight += int(counts[a])
            if x[a, j] < x[b, j]:
                mid = (x[a, j] + x[b, j]) / 2
                scores[j, mid] = left**2 / weight + (total - left)**2 / (mass - weight)
    best = max(scores.values())
    if any(scores.get(tuple(cut)) != best for cut in cuts):
        raise ValueError("a changed cut is not an exact optimum")
    return dict(candidates=len(scores), optima=sum(score == best for score in scores.values()))


def branches(x, y, q, draws, trees_a, trees_b):
    for i, (a, b) in enumerate(zip(trees_a, trees_b, strict=True)):
        counts = np.bincount(draws[i], minlength=len(x))
        stack = [("", "", 0, 0, np.flatnonzero(counts), np.arange(len(q)), False)]
        while stack:
            path, path_b, u, v, train, test, nested = stack.pop()
            fa, ta = a[0][u], a[1][u]
            fb, tb = b[0][v], b[1][v]
            if (fa < 0) != (fb < 0):
                raise ValueError("one platform stopped splitting earlier")
            if fa < 0:
                continue
            left = x[train, fa] <= ta
            query = q[test, fa] <= ta
            # Equal training partitions can put the same rows on opposite
            # sides. Follow the rows, not the left/right names or node IDs.
            other = x[train, fb] <= tb
            flipped = np.array_equal(left, ~other)
            if not flipped and not np.array_equal(left, other):
                raise ValueError(f"tree {i} at {path}: different training partitions")
            aligned = (q[test, fb] <= tb) ^ flipped
            if (fa, ta) != (fb, tb):
                cuts = [[int(fa), float(ta)], [int(fb), float(tb)]]
                yield dict(tree=i, paths=[path, path_b], train=len(train), queries=len(test),
                           cuts=cuts, exact=exact_scores(x, y, counts, train, cuts), nested=nested,
                           reversed_children=flipped, switched=test[query != aligned].tolist())
                nested = True
            # A switched query has already left the common path. Count it
            # once per tree and compare descendants on the remaining queries.
            stack.append((path + "R", path_b + ("L" if flipped else "R"),
                          a[3][u], b[3 - flipped][v], train[~left], test[~query & ~aligned], nested))
            stack.append((path + "L", path_b + ("R" if flipped else "L"),
                          a[2][u], b[2 + flipped][v], train[left], test[query & aligned], nested))


def compare(a, b):
    split, (x, y, q, truth) = inputs()
    # The sklearn trees see binary32 features but keep binary64 thresholds.
    x, q = (matrix.astype("<f4").astype("<f8") for matrix in (x, q))
    first, draws, trees_a, pa = load(a, split, x, y, q, truth)
    second, other, trees_b, pb = load(b, split, x, y, q, truth)
    np.testing.assert_array_equal(draws, other)
    for field in ["revision", "runner_sha256", "sklearn", "scipy", "numpy"]:
        if first[field] != second[field]:
            raise ValueError(f"unmatched {field}")
    result = {}
    for mode in ["original", "rounded"]:
        pairs = list(zip(first[mode]["trials"], second[mode]["trials"], strict=True))
        if any(s["draws_sha256"] != t["draws_sha256"]
               or s["draws_sha256"] != first["original"]["trials"][j]["draws_sha256"]
               for j, (s, t) in enumerate(pairs)):
            raise ValueError("unmatched bootstrap rows")
        result[mode] = {key: sum(s[key] != t[key] for s, t in pairs)
                        for key in ["structure_sha256", "predictions_sha256", "rmse"]}
    cuts = list(branches(x, y, q, draws, trees_a, trees_b))
    result["seed42"] = dict(
        changed_predictions=np.flatnonzero(pa != pb).tolist(),
        largest_change=float(abs(pa - pb).max()),
        prediction_rmse=rmse(pa, pb), changed_trees=len({c["tree"] for c in cuts}),
        aligned_leaves=sum(int(np.count_nonzero(tree[0] < 0)) for tree in trees_a),
        nested_changes=sum(c["nested"] for c in cuts),
        reversed_children=sum(c["reversed_children"] for c in cuts),
        switched_tree_queries=sum(len(c["switched"]) for c in cuts), changed_cuts=cuts,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hosts", type=Path, nargs=2)
    print(json.dumps(compare(*parser.parse_args().hosts), indent=2, allow_nan=False))
