"""Check ColumnTransformer storage against sklearn and FeatureUnion cells against exact sums."""
from fractions import Fraction
from itertools import permutations, product

import numpy as np
from scipy import sparse
from sklearn import compose, preprocessing

import sklearn_rust as rust


def dense(block):
    return block.toarray() if sparse.issparse(block) else block


def cutoffs():
    decisions = wrong = edits = changed = 0
    for rows, width, extra in product((1, 3), (1, 3, 7), (0, 2)):
        x = np.zeros((rows, extra + 1))
        query = np.ones((rows + 1, extra + 1))
        for stored in range(rows * width + 2):
            # Count a stored zero at every other position. Entries beyond
            # the end revisit the first position; query blocks are full.
            pos = np.arange(stored)
            raw = sparse.coo_matrix((pos % 2, (pos % rows, pos // rows % width)), shape=(rows, width))

            def expand(a):
                return raw if len(a) == rows else sparse.csr_matrix(np.ones((len(a), width)))

            ratio = (stored + rows * extra) / (rows * (width + extra))
            t = min(1., ratio)
            for threshold in (0., 1., t, np.nextafter(t, 1.), np.nextafter(t, 0.),
                              np.float16(t), np.float32(t)):
                def build(cls, lib):
                    return cls([("active", lib.FunctionTransformer(expand), [0]),
                                ("skip", "passthrough", [])],
                               remainder="passthrough", sparse_threshold=threshold)

                ref = build(compose.ColumnTransformer, preprocessing)
                model = build(rust.ColumnTransformer, rust)
                train, control = model.fit_transform(x), ref.fit_transform(x)
                for result, expected in ((train, control), (model.transform(query), ref.transform(query))):
                    decisions += 1
                    wrong += sparse.issparse(result) != sparse.issparse(expected)
                    np.testing.assert_array_equal(dense(result), dense(expected))
                model.sparse_output_ = not ref.sparse_output_
                model.sparse_threshold = float(not threshold)
                edits += 1
                changed += sparse.issparse(model.transform(query)) != ref.sparse_output_
    print(f"{wrong}/{decisions} different storage decisions vs sklearn; {changed}/{edits} changed after edits")
    return wrong + changed


def positions():
    cells = wrong = modes = runs = rejected = 0
    cases = [(bool, (True, True)), (np.int8, (100, 60)), (np.uint8, (180, 120)),
             (np.float32, (2**30, 5, -2**30)), (float, (2**60, -3, -2**60))]
    for (dtype, parts), rows, fmt in product(cases, (1, 3, 6), ("coo", "csr", "csc")):
        x = np.arange(1, 2 * rows + 1, dtype=float).reshape(rows, 2)
        n = len(parts)
        for order in set(permutations(parts)):
            # Each row has a run of repeated readings and a stored zero.
            entries = np.tile(np.array([*order, 0], dtype=dtype), rows)
            cols = np.column_stack([np.repeat((np.arange(rows) % 5)[:, None], n, axis=1),
                                    np.full(rows, 6)]).ravel()
            raw = sparse.csr_array((entries, cols, np.arange(0, entries.size + 1, n + 1)), shape=(rows, 7))
            raw = raw.asformat(fmt)
            assert raw.nnz == len(entries)
            total = sum(Fraction(float(v)) for v in order)
            for weight, reverse in product((0, 1, -2, .5), (False, True)):
                steps = [("readings", rust.FunctionTransformer(lambda _: raw)),
                         ("empty", rust.FunctionTransformer(lambda a: a[:, :0])),
                         ("original", "passthrough")]
                if reverse:
                    steps.reverse()
                model = rust.FeatureUnion(steps, transformer_weights={"readings": weight})
                expected = np.zeros((rows, 9))
                expected[np.arange(rows), np.arange(rows) % 5 + (2 if reverse else 0)] = float(total * weight)
                start = 0 if reverse else 7
                expected[:, start:start + 2] = x
                try:
                    results = model.fit_transform(x), model.transform(x)
                except OverflowError:
                    rejected += 1
                    continue
                for actual in results:
                    runs += 1
                    modes += not sparse.isspmatrix_csr(actual)
                    wrong += np.count_nonzero(dense(actual) != expected)
                    cells += expected.size
    print(f"{wrong}/{cells} wrong weighted or passthrough cells; {modes}/{runs} non-CSR unions; {rejected} rejections")
    return wrong + modes + rejected


def products():
    accepted = bad = wrong = cases = 0
    for dtype in (bool, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
        low, high = (0, 1) if dtype is bool else (int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))
        pairs = ([0, 1], [low, high], [low, 0], [0, high], [high - 1, high])
        weights = (-2**65, -2**63, -257, -1, 0, 1, 2, 256, 2**63, 2**65, np.int64(-2), np.uint64(3), True, False)
        for values, weight, compressed in product(pairs, weights, (False, True)):
            x = np.array(values, dtype=dtype)[:, None]
            expected = [v * int(weight) for v in values]
            fits = (all(-2**63 <= v < 2**63 for v in expected) or all(0 <= v < 2**64 for v in expected))
            model = rust.FeatureUnion([("x", "passthrough")], transformer_weights={"x": weight})
            cases += 1
            try:
                result = model.fit_transform(sparse.csr_matrix(x) if compressed else x)
            except (OverflowError, ValueError):
                bad += fits
                continue
            accepted += 1
            wrong += not fits or dense(result)[:, 0].tolist() != expected
    print(f"{wrong}/{accepted} wrong or out-of-range integer products; {bad}/{cases-accepted} false rejections")
    return bad + wrong


if __name__ == "__main__":
    failures = cutoffs() + positions() + products()
    assert not failures
