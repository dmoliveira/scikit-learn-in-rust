"""Compare axis cuts and dense projections with common samples and fixed node budgets."""
from common import fingerprint, np, publish
from statistics import fmean, median
from time import perf_counter

from scipy.special import digamma
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.metrics import auc, average_precision_score, balanced_accuracy_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TREES, SAMPLE, DEPTH = 16, 256, 8
METHODS = ("axis", "oblique")
VIEWS = ("original", "rotated")


def plan(seed, task, shape, labeled):
    # Allocate by heap position, never by visitation order. A terminal
    # node on one side must not shift the other side's random draws.
    n, width = shape
    source = np.random.SeedSequence(seed, spawn_key=(task,))
    sampler, axis, dense, cutter, timer = map(np.random.default_rng, source.spawn(5))
    samples = np.stack([sampler.choice(n, SAMPLE, replace=False) for _ in range(TREES)])
    slots = (TREES, 2**DEPTH-1)
    count = min(4, width) if labeled else 1
    if labeled:
        columns = np.broadcast_to(np.arange(width), (*slots, width))
        indices = axis.permuted(columns, axis=-1)[..., :count]
    else:
        indices = axis.integers(width, size=(*slots, 1))
    normals = dense.normal(size=(*slots, count, width))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    fractions = cutter.random(slots)
    # Five balanced pairs of consecutive rounds, random first method per pair.
    first = timer.integers(2, size=5)
    order = np.column_stack([first, 1-first]).ravel().tolist()
    return samples, {"axis": indices, "oblique": normals}, fractions, order


def project(x, vectors, oblique, rows=None):
    if rows is None:
        return x @ vectors.T if oblique else x[:, vectors]
    # At prediction we need a single projection per node. Don't copy the
    # full feature matrix when gathering a single coordinate.
    return x[rows] @ vectors if oblique else x[rows, vectors]


def supervised(z, y):
    """Minimize weighted binary Gini over all distinct cuts on every projection."""
    order = np.argsort(z, axis=0, kind="stable")
    values = np.take_along_axis(z, order, axis=0)
    left = y[order].cumsum(axis=0)[:-1]
    n = np.arange(1, len(y))[:, None]
    right = y.sum() - left
    cost = left*(n-left)/n + right*(len(y)-n-right)/(len(y)-n)
    cost[values[:-1] >= values[1:]] = np.inf
    if not np.isfinite(cost).any():
        return None
    i, j = np.unravel_index(cost.argmin(), cost.shape)
    lo, hi = values[i, j], values[i+1, j]
    midpoint = (lo + hi) / 2
    return j, midpoint if lo <= midpoint < hi else lo


def isolation(z, fraction):
    # Uniform cut along the observed projected extent of one random normal.
    low, high = z.min(), z.max()
    if high == low:
        return None
    return 0, min(low + fraction*(high-low), np.nextafter(high, low))


def correction(n):
    # Expected unsuccessful binary search depth; c(1)=0, c(2)=1.
    return 2 * (digamma(n) + np.euler_gamma - (n-1)/n)


def grow(x, y, directions, cuts, oblique, depth=0, slot=0):
    label = y is not None
    if depth < DEPTH and len(x) > 1 and (not label or y.min() != y.max()):
        vectors = directions[slot]
        z = project(x, vectors, oblique)
        choice = supervised(z, y) if label else isolation(z, cuts[slot])
        if choice is not None:
            j, cut = choice
            left = z[:, j] <= cut
            if not left.any() or left.all():
                raise AssertionError("a finite cut must yield two children")
            children = [grow(x[take], y[take] if label else None, directions, cuts, oblique,
                             depth+1, 2*slot+side)
                        for side, take in enumerate((left, ~left), 1)]
            return vectors[j].copy(), oblique, cut, children
    return float(y.mean() if label else depth + correction(len(x)))


def predict(tree, x, rows, output):
    if isinstance(tree, float):
        output[rows] = tree
    else:
        normal, oblique, cut, children = tree
        left = project(x, normal, oblique, rows) <= cut
        for child, choose in zip(children, (left, ~left)):
            if choose.any():
                predict(child, x, rows[choose], output)


def infer(trees, test, labeled):
    output = np.empty((len(trees), len(test)))
    for tree, row in zip(trees, output, strict=True):
        predict(tree, test, np.arange(len(test)), row)
    result = output.mean(axis=0)
    return result if labeled else 2**(-result / correction(SAMPLE))


def routes(tree, x, rows, leaves, output, margins, rotation=None, node=1):
    """Outside timing: rotate each fitted normal with the queries, not just the points."""
    if isinstance(tree, float):
        leaves[rows] = node
        output[rows] = tree
        return 0
    vector, oblique, cut, children = tree
    if rotation is None:
        value = project(x, vector, oblique, rows)
    else:
        normal = vector @ rotation if oblique else rotation[vector]
        value = x[rows] @ normal
    left = value <= cut
    margins[rows, node.bit_length()-1] = value - cut
    return 1 + sum(routes(child, x, rows[choose], leaves, output, margins, rotation, 2*node+side)
                   for side, (child, choose) in enumerate(zip(children, (left, ~left))))


def transport(trees, test, other, rotation, labeled, scores):
    """Record the first differing split, including ties, before averaging trees."""
    leaves = np.empty((2, TREES, len(test)), dtype=np.uint16)
    values = np.empty(leaves.shape)
    rows = np.arange(len(test))
    changes = []
    branches = 0
    for i, tree in enumerate(trees):
        before, after = np.zeros((2, len(test), DEPTH))
        branches += routes(tree, test, rows, leaves[0, i], values[0, i], before)
        routes(tree, other, rows, leaves[1, i], values[1, i], after, rotation)
        for row in np.flatnonzero(leaves[0, i] != leaves[1, i]):
            level = np.flatnonzero((before[row] <= 0) != (after[row] <= 0))[0]
            changes.append(dict(tree=i, row=int(row), depth=int(level),
                                margin=float(before[row, level]), moved=float(after[row, level])))
    predictions = values.mean(axis=1)
    if not labeled:
        predictions = 2**(-predictions / correction(SAMPLE))
    np.testing.assert_array_equal(predictions[0], scores)
    outputs = predictions >= .5 if labeled else predictions
    return dict(branches=branches, routes_sha256=fingerprint(leaves[0]),
                transported_sha256=fingerprint(leaves[1]), first_differences=changes,
                changed_outputs=int(np.count_nonzero(outputs[0] != outputs[1])))


def evaluate(train, y, test, truth, other, rotation, schedule):
    samples, directions, fractions, order = schedule
    forests, predictions, result = {}, {}, {}
    for method in (METHODS if order[0] == 0 else METHODS[::-1]):
        start = perf_counter()
        trees = [grow(train[rows], None if y is None else y[rows], vectors, cuts, method == "oblique")
                 for rows, vectors, cuts in zip(samples, directions[method], fractions, strict=True)]
        result[method] = dict(fit_s=perf_counter()-start, predict_s=[])
        forests[method] = trees
        predictions[method] = infer(trees, test, y is not None)
    for first in order:
        for method in (METHODS if first == 0 else METHODS[::-1]):
            start = perf_counter()
            repeat = infer(forests[method], test, y is not None)
            result[method]["predict_s"].append(perf_counter()-start)
            np.testing.assert_array_equal(predictions[method], repeat)

    for method, fit in result.items():
        scores = predictions[method]
        if y is None:
            fit["score"] = float(average_precision_score(truth, scores))
            precision, recall, _ = precision_recall_curve(truth, scores)
            fit["trapezoid_pr_auc"] = float(auc(recall, precision))
        else:
            fit["score"] = float(balanced_accuracy_score(truth, scores >= .5))
        fit.update(rows_per_s=len(test)/median(fit["predict_s"]), scores_sha256=fingerprint(scores),
                   **transport(forests[method], test, other, rotation, y is not None, scores))
    return result


def fixtures(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1600, 2))
    label = (x[:, 0] + .1*rng.normal(size=len(x)) > 0).astype(int)
    yield "boundary", x[:800], label[:800], x[800:], label[800:]
    # A thin cloud with a small second parallel cloud, shifted along the narrow axis.
    clouds = rng.normal(size=(1600, 2)) * [1., .055]
    clouds[-80:, 1] += .28
    yield "cloud", clouds[:800], None, clouds[800:], np.arange(800) >= 720
    x, label = load_breast_cancer(return_X_y=True)
    a, b, y, truth = train_test_split(x, label, test_size=.35, random_state=seed, stratify=label)
    scale = StandardScaler().fit(a)
    yield "breast_cancer", scale.transform(a), y, scale.transform(b), truth
    x, digits = load_digits(return_X_y=True)
    a, b, labels, truth = train_test_split(x/16., digits, test_size=.4, random_state=seed,
                                           stratify=digits)
    yield "novel_digit", a[labels != 9], None, b, truth == 9


def rotate(x, test, seed):
    if x.shape[1] == 2:
        rotation = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2)
    else:
        rng = np.random.default_rng([seed, 99])
        # Compose plane rotations, each of determinant +1, in random coordinate pairs.
        rotation = np.eye(x.shape[1])
        for _ in range(8):
            pairs = rng.permutation(x.shape[1])
            for i, j in zip(pairs[::2], pairs[1::2]):
                angle = rng.uniform(0, 2*np.pi)
                c, s = np.cos(angle), np.sin(angle)
                rotation[[i, j]] = np.array([[c, -s], [s, c]]) @ rotation[[i, j]]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(x.shape[1]), atol=1e-12)
    return x @ rotation, test @ rotation, rotation


def decision(trials, task):
    rows = [t for t in trials if t["dataset"] == task]
    gains = {v: fmean(t[v]["oblique"]["score"]-t[v]["axis"]["score"] for t in rows)
             for v in VIEWS}
    pairs = [t[v] for t in rows for v in VIEWS]
    axis, oblique = [median(p[m]["rows_per_s"] for p in pairs) for m in METHODS]
    paired = median(p["oblique"]["rows_per_s"]/p["axis"]["rows_per_s"] for p in pairs)
    passed = fmean(gains.values()) >= .01 and min(gains.values()) > 0 and oblique/axis >= .5
    return dict(gains=gains, throughput_ratio=oblique/axis, median_paired_ratio=paired,
                passed=passed)


def main():
    """Rotate four tasks and check two eight-seed panels against the frozen stopping rule."""
    np.testing.assert_allclose([correction(1), correction(2)], [0., 1.])
    # Swapped ID order and tied values must not split identical observations.
    z = np.array([[2., 0.], [0., 0.], [0., 0.], [2., 0.]])
    if supervised(z, np.array([1, 0, 0, 1])) != (0, 1.) or isolation(z[:, 1:], .5) is not None:
        raise AssertionError("incorrect handling of a constant projection")
    adjacent = np.array([[1.], [np.nextafter(1., 0.)]])
    if supervised(adjacent, np.array([0, 1])) != (0, adjacent.min()):
        raise AssertionError("rounded midpoint sent both rows left")
    trials = []
    for seed in range(42, 58):
        for task, (name, x, y, test, truth) in enumerate(fixtures(seed)):
            a, b, rotation = rotate(x, test, seed)
            schedule = plan(seed, task, x.shape, y is not None)
            samples, vectors, fractions, order = schedule
            trial = dict(dataset=name, seed=seed, train=list(x.shape), test=len(test),
                         positives=int(truth.sum()), first=[METHODS[i] for i in order],
                         sha256=fingerprint(x, [] if y is None else y, test, truth, a, b),
                         samples_sha256=fingerprint(samples), rotation_sha256=fingerprint(rotation),
                         projections_sha256=fingerprint(vectors["axis"], vectors["oblique"], fractions))
            trial["original"] = evaluate(x, y, test, truth, b, rotation, schedule)
            trial["rotated"] = evaluate(a, y, b, truth, test, rotation.T, schedule)
            trials.append(trial)
    decisions = {}
    for task in ("breast_cancer", "novel_digit"):
        panels = [decision(trials[i:i+32], task) for i in (0, 32)]
        decisions[task] = dict(panels=panels, proceed=all(p["passed"] for p in panels))
    return dict(trees=TREES, sample=SAMPLE, depth=DEPTH, trials=trials, decisions=decisions)


if __name__ == "__main__":
    publish(main)
