"""Cross-check partition training outputs, leaf columns and contamination ties."""
from itertools import product
import math
import pickle

import numpy as np
from scipy import sparse

from sklearn_rust import IsolationForest, RandomTreesEmbedding


class Batch:
    """A later read describes a different batch of the same size."""

    def __init__(self, rows):
        self.rows = rows
        self.reads = 0

    def __array__(self, dtype=None, copy=None):
        self.reads += 1
        return np.asarray(self.rows if self.reads == 1 else self.rows[::-1], dtype)


def offset(scores, fraction):
    if fraction == "auto":
        return -.5
    # Preserve the historical conversion through a percentage. Interpolation
    # can round onto an endpoint, so count ties at the resulting binary64 cut.
    position = ((fraction * 100) / 100) * (len(scores) - 1)
    ordered = sorted(map(float, scores))
    i = math.floor(position)
    return ordered[i] + (ordered[math.ceil(position)] - ordered[i]) * (position - i)


def isolation():
    fits = cells = ties = wrong = reread = 0
    for row, seed, fraction in product(product([-1., 1., np.nan], repeat=4),
                                       range(8), ["auto", .1, 1/3, .5]):
        x = np.array(row)[:, None]
        opts = dict(random_state=seed, n_estimators=5, contamination=fraction)
        control = IsolationForest(**opts).fit(x)
        scores = control.score_samples(x)
        cut = offset(scores, fraction)
        labels = np.where(scores < cut, -1, 1)
        assert control.offset_ == cut
        batch = Batch(x)
        model = IsolationForest(**opts)
        actual = model.fit_predict(batch)
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.predict(sparse.csc_array(x)), labels)
        np.testing.assert_array_equal(restored.decision_function(x), scores - cut)
        fits += 1
        cells += len(x)
        ties += np.count_nonzero(scores == cut)
        wrong += np.count_nonzero(actual != labels)
        reread += batch.reads != 1
    print(f"{fits} isolation fits; {cells} labels; {ties} cutoff ties; "
          f"{reread} rereads; {wrong} wrong training labels")
    return reread + wrong


def embedding():
    fits = cells = wrong = reread = 0
    q = np.array([[-2.], [0.], [.5], [2.], [np.nan]])
    for row, seed, compressed in product(product([0., 1., 2., np.nan], repeat=4),
                                         range(4), [False, True]):
        x = np.array(row)[:, None]
        model = RandomTreesEmbedding(n_estimators=3, max_depth=3, random_state=seed,
                                     sparse_output=compressed)
        batch = Batch(x)
        actual = model.fit_transform(batch)
        # Recover all fitted columns by sorting the distinct training node
        # IDs per tree. A held-out row must also hit one of these leaves.
        blocks = [np.unique(nodes) for nodes in model.apply(x).T]
        names = [f"randomtreesembedding_{j}_{node}" for j, ids in enumerate(blocks) for node in ids]
        np.testing.assert_array_equal(model.get_feature_names_out(), names)
        for data, z in ((x, actual), (q, model.transform(q))):
            hits = model.apply(data)
            expected = np.hstack([hits[:, [j]] == ids for j, ids in enumerate(blocks)])
            if compressed:
                assert z.has_canonical_format
                np.testing.assert_array_equal(z.indptr, np.arange(len(data) + 1) * len(blocks))
                np.testing.assert_array_equal(z.data, 1.)
                z = z.toarray()
            np.testing.assert_array_equal(expected.sum(axis=1), len(blocks))
            if data is x:
                wrong += np.count_nonzero(z != expected)
            else:
                np.testing.assert_array_equal(z, expected)
            cells += expected.size
        reread += batch.reads != 1
        fits += 1
    print(f"{fits} embedding fits; {cells} indicator cells; "
          f"{reread} rereads; {wrong} wrong training cells")
    return reread + wrong


def extremes():
    unit = np.array([[1.], [-1.], [-1.], [-1.]])
    query = np.array([[-1.], [0.], [1.], [np.nan]])
    limit = np.finfo(float).max
    forests = embeddings = 0
    for seed, trees in product(range(128), [1, 5, 11]):
        opts = dict(n_estimators=trees, random_state=seed)
        a, b = (IsolationForest(**opts).fit(data) for data in (unit, limit * unit))
        forests += np.count_nonzero(a.score_samples(query) != b.score_samples(limit * query))
        a, b = (RandomTreesEmbedding(**opts).fit(data) for data in (unit, limit * unit))
        embeddings += np.count_nonzero(a.apply(query) != b.apply(limit * query))
    print(f"384 paired fits per estimator; {forests} changed scores; {embeddings} changed nodes")
    return forests + embeddings


if __name__ == "__main__":
    if isolation() + embedding() + extremes():
        raise AssertionError("partition results changed with input reads or coordinate units")
