"""Compare direct and two-stage TF-IDF with counts from the original token lists."""
from itertools import product
import pickle

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import text

from sklearn_rust import CountVectorizer, TfidfTransformer, TfidfVectorizer


def counts(rows, names):
    return np.array([[row.count(term) for term in names] for row in rows], dtype=float)


def check_csr(matrix, expected):
    rows, cols = np.nonzero(expected)
    offsets = np.r_[0, np.bincount(rows, minlength=len(expected)).cumsum()]
    np.testing.assert_equal(matrix.shape, expected.shape)
    np.testing.assert_array_equal(matrix.indptr, offsets)
    np.testing.assert_array_equal(matrix.indices, cols)
    np.testing.assert_array_equal(matrix.data, expected[rows, cols])


def weighted(count, train, *, norm, use_idf, smooth_idf, sublinear_tf):
    result = count.copy()
    if sublinear_tf:
        positive = result > 0
        result[positive] = 1 + np.log(result[positive])
    # Count rows, not occurrences. Every learned column occurs at least once.
    frequency = np.count_nonzero(train, axis=0)
    idf = 1 + np.log((len(train) + smooth_idf) / (frequency + smooth_idf))
    if use_idf:
        result *= idf
    if norm:
        divisor = np.linalg.norm(result, ord=1 if norm == "l1" else 2, axis=1)
        result /= np.where(divisor == 0, 1, divisor)[:, None]
    return result, idf


def main():
    options = [dict(norm=norm, use_idf=use, smooth_idf=smooth, sublinear_tf=log)
               for norm in (None, "l1", "l2")
               for use, smooth, log in product([False, True], repeat=3)]
    terms = ["red", "blue", "café"]
    queries = [[word for word, n in zip(terms, copies) for _ in range(n)]
               for copies in product(range(3), repeat=3)]
    queries += [["unknown"], ["unknown", "blue", "blue", "red"]]
    held_out = [" ".join(row) for row in queries]
    examples = ["", "red", "red red", "blue", "blue blue", "red blue", "blue red blue", "café red"]
    fits = trials = cells = stored = offsets = weights = reference = 0
    error = 0.
    for n, docs in enumerate(product(examples, repeat=3)):
        rows = [doc.split() for doc in docs]
        names = sorted({word for row in rows for word in row})
        if not names:
            for cls in (CountVectorizer, TfidfVectorizer):
                with np.testing.assert_raises_regex(ValueError, "empty vocabulary"):
                    cls().fit(docs)
            continue
        fits += 1
        counter = CountVectorizer(sparse_output=True)
        train = counter.fit_transform(iter(docs))
        test = counter.transform(held_out)
        np.testing.assert_array_equal(counter.get_feature_names_out(), names)
        base, query = counts(rows, names), counts(queries, names)
        check_csr(train, base)
        check_csr(test, query)
        stored += train.nnz + test.nnz
        offsets += train.indptr.size + test.indptr.size
        # Include a count matrix storing all zeros explicitly.
        all_cells = sparse.csr_array((base.ravel(), np.tile(np.arange(len(names)), len(rows)),
                                      np.arange(len(rows) + 1) * len(names)), shape=base.shape)
        inputs = [base, train, train.tocsc(), all_cells]
        for k, opts in enumerate(options):
            trials += 1
            direct = TfidfVectorizer(**opts).fit(docs)
            staged = TfidfTransformer(**opts, sparse_output=True).fit(inputs[(n + k) % len(inputs)])
            direct, staged = pickle.loads(pickle.dumps((direct, staged)))
            expected, idf = weighted(query, base, **opts)
            if opts["use_idf"]:
                np.testing.assert_array_equal(direct.idf_, staged.idf_)
                np.testing.assert_allclose(direct.idf_, idf, atol=0, rtol=1e-14)
                weights += len(idf)
            elif hasattr(direct, "idf_") or hasattr(staged, "idf_"):
                raise ValueError("disabled IDF left a learned weight vector")
            actual = direct.transform(held_out)
            via_counts = staged.transform(test)
            np.testing.assert_array_equal(via_counts.toarray(), actual)
            np.testing.assert_array_equal(via_counts.indptr, test.indptr)
            np.testing.assert_array_equal(via_counts.indices, test.indices)
            np.testing.assert_allclose(actual, expected, atol=0, rtol=1e-14)
            error = max(error, np.max(np.abs(actual - expected)))
            cells += expected.size
            if n % 32 == 1:
                ref = text.TfidfVectorizer(**opts).fit(docs)
                np.testing.assert_allclose(actual, ref.transform(held_out).toarray(), atol=0, rtol=1e-14)
                reference += 1
    print(f"{fits} vocabularies; {stored} stored counts; {offsets} row offsets")
    print(f"{trials} reloaded pairs; {weights} IDFs; {cells} weighted cells; max error {error:.3g}")
    print(f"{reference} scikit-learn comparisons")


if __name__ == "__main__":
    main()
