"""Check fitted flag positions and CSC columns directly from the original readings."""
from itertools import combinations, product
import pickle

import numpy as np
from scipy import sparse
from sklearn_rust import MissingIndicator, SimpleImputer


def check_columns(actual, columns):
    """Keep stored signed zeros distinct from absent coordinates."""
    if actual.format != "csc" or not actual.has_canonical_format:
        raise ValueError("expected canonical CSC")
    offsets, indices, data = [0], [], []
    for column in columns:
        for i, value in column:
            indices.append(i)
            data.append(value)
        offsets.append(len(data))
    np.testing.assert_array_equal(actual.indptr, offsets)
    np.testing.assert_array_equal(actual.indices, indices)
    np.testing.assert_array_equal(actual.data, data)
    np.testing.assert_array_equal(np.signbit(actual.data), np.signbit(data))
    return actual.toarray()


def main():
    width = 5
    missing = np.array(list(product([False, True], repeat=width)))
    query = np.where(missing, np.nan, np.arange(1., width + 1))
    query[::3] = np.where(missing[::3], np.nan, 0.)
    query[1::3] = np.where(missing[1::3], np.nan, -0.)
    stored = missing | (np.arange(len(query))[:, None] % 3 != 0)
    rows, cols = np.nonzero(stored)
    raw = sparse.coo_array((query[rows, cols], (rows, cols)), shape=query.shape)
    layouts = [raw.tocsr(), raw.tocsc(), raw]
    pairs = collisions = splits = matrices = cells = offsets = entries = 0
    for n, pattern in enumerate(product(range(3), repeat=width)):
        # Each field is complete, missing once, or missing in every row.
        # Its observed training values agree, so both statistics are exact.
        train = sparse.csr_matrix([[np.nan if gaps == 2 or i < gaps else 2. * j - 4.
                                    for j, gaps in enumerate(pattern)] for i in range(3)])
        batch = layouts[n % len(layouts)]
        ids = [j for j, gaps in enumerate(pattern) if gaps]
        flags = [[(i, True) for i in range(len(query)) if missing[i, j]] for j in ids]
        indicator = MissingIndicator(error_on_new=False).fit(train)
        np.testing.assert_array_equal(indicator.features_, ids)
        results = [indicator.transform(batch)]
        mask = check_columns(results[0], flags)
        for i, h in combinations(range(len(query)), 2):
            same = all(missing[i, j] == missing[h, j] for j in ids)
            if np.array_equal(mask[i], mask[h]) != same:
                raise ValueError(f"unexpected collision decision at {pattern}, rows {i}, {h}")
            pairs += 1
            collisions += int(same)
        for keep, strategy in product([True, False], ["mean", "median"]):
            model = SimpleImputer(strategy=strategy, add_indicator=True, keep_empty_features=keep)
            fitted = pickle.loads(pickle.dumps(model.fit(train)))
            np.testing.assert_array_equal(fitted.indicator_.features_, ids)
            values = []
            for j, gaps in enumerate(pattern):
                if keep or gaps != 2:
                    fill = 0. if gaps == 2 else 2. * j - 4.
                    values.append([(i, fill if missing[i, j] else query[i, j])
                                   for i in range(len(query)) if stored[i, j]])
            results.append(fitted.transform(batch))
            actual = check_columns(results[-1], values + flags)
            np.testing.assert_array_equal(actual, fitted.transform(query))
            np.testing.assert_array_equal(actual[:, len(values):], mask)
            blocks = [fitted.transform(layouts[0][part]).toarray()
                      for part in np.split(np.arange(len(query)), [2, 17, 18])]
            np.testing.assert_array_equal(actual, np.vstack(blocks))
            splits += 1
        for result in results:
            matrices += 1
            offsets += result.indptr.size
            entries += result.nnz
            cells += result.shape[0] * result.shape[1]
    print(f"{matrices} layouts; {cells} cells; {entries} stored; {offsets} CSC offsets")
    print(f"{collisions} equal masks in {pairs} row pairs; {splits} split batches")


if __name__ == "__main__":
    main()
