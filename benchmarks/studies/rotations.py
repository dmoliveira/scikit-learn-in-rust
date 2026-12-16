"""Change only the split direction generator in two small forest experiments."""
from common import fingerprint, np, publish
from time import perf_counter

from scipy.special import digamma
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TREES, SAMPLE, DEPTH = 16, 256, 8


def directions(rng, width, count, oblique):
    if oblique:
        normal = rng.normal(size=(count, width))
        return normal / np.linalg.norm(normal, axis=1, keepdims=True)
    return rng.choice(width, count, replace=False)


def project(x, vectors, oblique):
    # Avoid charging the axis baseline for dense multiplication by one-hot vectors.
    return x @ vectors.T if oblique else x[:, vectors]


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
    return j, (values[i, j] + values[i+1, j]) / 2


def isolation(z, rng):
    # Uniform cut along the observed projected extent of one random normal.
    low, high = z.min(), z.max()
    return None if high == low else (0, rng.uniform(low, high))


def correction(n):
    # Expected unsuccessful binary search depth; c(1)=0, c(2)=1.
    return 2 * (digamma(n) + np.euler_gamma - (n-1)/n)


def grow(x, y, rng, oblique, depth=0):
    label = y is not None
    if depth < DEPTH and len(x) > 1 and (not label or y.min() != y.max()):
        vectors = directions(rng, x.shape[1], min(4, x.shape[1]) if label else 1, oblique)
        z = project(x, vectors, oblique)
        choice = supervised(z, y) if label else isolation(z, rng)
        if choice is not None:
            j, cut = choice
            left = z[:, j] <= cut
            if left.any() and not left.all():
                children = [grow(x[take], y[take] if label else None, rng, oblique, depth+1)
                            for take in (left, ~left)]
                return vectors[j].copy(), oblique, cut, children
    return float(y.mean() if label else depth + correction(len(x)))


def predict(tree, x, rows, output):
    if isinstance(tree, float):
        output[rows] = tree
    else:
        normal, oblique, cut, children = tree
        left = project(x[rows], normal, oblique) <= cut
        for child, choose in zip(children, (left, ~left)):
            if choose.any():
                predict(child, x, rows[choose], output)


def evaluate(train, y, test, truth, seed, oblique):
    start = perf_counter()
    trees = []
    for i in range(TREES):
        # Do not let an early terminal node change the next tree's sample.
        rows = np.random.default_rng([seed, i, 0]).choice(len(train), SAMPLE, replace=False)
        trees.append(grow(train[rows], None if y is None else y[rows],
                          np.random.default_rng([seed, i, 1]), oblique))
    fit = perf_counter() - start

    def infer():
        output = np.empty((TREES, len(test)))
        for tree, row in zip(trees, output):
            predict(tree, test, np.arange(len(test)), row)
        result = output.mean(axis=0)
        return 2**(-result / correction(SAMPLE)) if y is None else result

    scores = infer()
    seconds = []
    for _ in range(5):
        start = perf_counter()
        repeat = infer()
        seconds.append(perf_counter() - start)
        np.testing.assert_array_equal(scores, repeat)
    metric = (average_precision_score(truth, scores) if y is None else
              balanced_accuracy_score(truth, scores >= .5))
    return dict(score=float(metric), fit_s=fit, predict_s=seconds,
                rows_per_s=float(len(test)/np.median(seconds)))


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
    return x @ rotation, test @ rotation


def main():
    np.testing.assert_allclose([correction(1), correction(2)], [0., 1.])
    # Swapped ID order and tied values must not split identical observations.
    z = np.array([[2., 0.], [0., 0.], [0., 0.], [2., 0.]])
    if supervised(z, np.array([1, 0, 0, 1])) != (0, 1.) or isolation(z[:, 1:], None) is not None:
        raise AssertionError("incorrect handling of a constant projection")
    trials = []
    for seed in range(42, 50):
        for name, x, y, test, truth in fixtures(seed):
            a, b = rotate(x, test, seed)
            trial = dict(dataset=name, seed=seed, train=list(x.shape), test=len(test),
                         positives=int(truth.sum()), sha256=fingerprint(x, [] if y is None else y,
                                                                      test, truth, a, b))
            for view, train, query in [("original", x, test), ("rotated", a, b)]:
                trial[view] = {}
                for oblique in (False, True) if seed % 2 else (True, False):
                    trial[view]["oblique" if oblique else "axis"] = evaluate(
                        train, y, query, truth, seed, oblique)
            trials.append(trial)
    return dict(trees=TREES, sample=SAMPLE, depth=DEPTH, trials=trials)


if __name__ == "__main__":
    publish(main)
