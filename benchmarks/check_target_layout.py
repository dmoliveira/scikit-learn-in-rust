"""Compare class columns of a saved TargetEncoder against exact count tables."""
from fractions import Fraction
from itertools import product
import pickle

import numpy as np

from sklearn_rust import TargetEncoder


# Source identities in declaration order. -1 means outside the vocabulary,
# even when that value has training rows. Each feature has an unused key.
ROWS = [(0, 0, 3), (1, 1, 3), (0, 0, 1), (1, 1, 2), (0, 2, -1)]
FOLDS = [([2, 3, 4], [0, 1]), ([0, 1], [2, 3, 4])]


def estimate(labels, axis, train, feature, level, smooth):
    peers = [i for i in train if level >= 0 and ROWS[i][feature] == level]
    out = []
    for c in axis:
        p = Fraction(sum(labels[i] == c for i in train), len(train))
        if not peers or p in (0, 1):
            out.append(float(p))
            continue
        n = len(peers)
        g = Fraction(sum(labels[i] == c for i in peers), n)
        mass = g * (1-g) / (p * (1-p)) if smooth == "auto" else smooth
        out.append(float((n*g + mass*p) / (n+mass)))
    return out


def error(actual, expected):
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    return float(np.max(np.abs(actual - expected)))


def check_splitters():
    class Split:
        def __init__(self, writes):
            self.writes = writes

        def split(self, X, y, *, groups):
            if self.writes & 1:
                X[:] = 1
            if self.writes & 2:
                y[:] = 0
            if self.writes & 4:
                groups[:] = 1
            yield [2, 3], [0, 1]
            yield [0, 1], [2, 3]

    altered = held = future = fits = 0
    for dtype, label, kind in product((np.float32, np.float64, object), (int, float),
                                      ("continuous", "binary", "multiclass")):
        x = np.array([[1], [2]] * 2, dtype=dtype)
        y = np.array([0, 1, 1, 0] if kind == "binary" else [0, 1, 2, 2], dtype=label)
        groups = np.array([1, 1, 2, 2])
        options = dict(target_type=kind, smooth=0.)
        model = TargetEncoder(cv=Split(0), **options)
        expected = model.fit_transform(x, y, groups=groups)
        full = model.transform(x)
        for writes in range(1, 8):
            a, b, g = x.copy(), y.copy(), groups.copy()
            model = TargetEncoder(cv=Split(writes), **options)
            actual = model.fit_transform(a, b, groups=g)
            altered += not (np.array_equal(a, x) and np.array_equal(b, y) and np.array_equal(g, groups))
            held += not np.array_equal(actual, expected)
            future += not np.array_equal(model.transform(x), full)
            fits += 1
    print(f"{fits} splitter fits; {altered} caller changes; {held} held and {future} future mismatches")
    assert altered == held == future == 0


def check():
    k = 2**100 + 1
    vocab = [[None, np.nan, 41], [k+1, k, k+2, k+3], ["empty", "a", "b", "c", "vacant"]]
    unseen = [42, k+4, "other"]

    def cells(rows):
        return np.array([[vocab[j][i] if i >= 0 else unseen[j] for j, i in enumerate(row)]
                         for row in rows], dtype=object)

    probes = ROWS + [(2, 3, 0), (-1, -1, -1), (1, -1, 4), (-1, 0, 1)]
    query = cells(probes)
    fits = held = empty = tables = queries = absent = 0
    worst = 0.
    for labels, smooth in product(product([k, k+1, k+2], repeat=len(ROWS)), (0, 3, "auto")):
        axis = sorted(set(labels))
        enc = TargetEncoder(categories=vocab, target_type="multiclass", smooth=smooth, cv=FOLDS)
        z = enc.fit_transform(cells(ROWS), labels)
        all_rows = range(len(ROWS))
        width = len(axis)
        assert enc.classes_.tolist() == axis
        names = [f"x{j}_{c}" for j in range(3) for c in axis]
        assert enc.get_feature_names_out().tolist() == names

        def row(train, keys):
            return [v for j, key in enumerate(keys) for v in estimate(labels, axis, train, j, key, smooth)]

        expected = np.empty((len(ROWS), len(names)))
        for train, test in FOLDS:
            expected[test] = [row(train, ROWS[i]) for i in test]
            absent += sum(c not in {labels[i] for i in train} for c in axis) * len(test) * 3
        held += expected.size
        worst = max(worst, error(z, expected))
        assert len(enc.encodings_) == len(names)
        for j, levels in enumerate(vocab):
            ref = np.array([estimate(labels, axis, all_rows, j, i, smooth) for i in range(len(levels))])
            actual = np.column_stack(enc.encodings_[j*width:(j+1)*width])
            worst = max(worst, error(actual, ref))
            tables += ref.size
            empty += sum(all(r[j] != i for r in ROWS) for i in range(len(levels))) * width
        future = enc.transform(query)
        expected = np.array([row(all_rows, keys) for keys in probes])
        worst = max(worst, error(future, expected))
        # A checkpoint of an edited report must still read the native tables
        # and the fitted class axis, including the NaN dictionary key.
        enc.encodings_.clear()
        enc.categories_.clear()
        enc.classes_[:] = 0
        enc.target_mean_[:] = 0
        enc.target_type_ = "binary"
        enc.n_features_in_ = 1
        loaded = pickle.loads(pickle.dumps(enc))
        assert loaded.get_feature_names_out().tolist() == names
        assert np.array_equal(future.view(np.uint64), loaded.transform(query).view(np.uint64))
        queries += future.size
        fits += 1
    print(f"{fits} saved maps; {held} held cells ({absent} absent-class); "
          f"{tables} table cells ({empty} declared-empty); {queries} bit-exact query cells; "
          f"max absolute error {worst:.3g}")
    assert worst <= 1.e-15


if __name__ == "__main__":
    check()
    check_splitters()
