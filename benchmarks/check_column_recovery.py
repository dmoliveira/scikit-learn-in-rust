"""Compare fitted layouts to scikit-learn and derive loss directly from the inputs."""
import itertools
import pickle
import warnings

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, issparse
from sklearn import compose, preprocessing

import sklearn_rust as rust


def check(scale, drop, ignore, threshold, seed):
    rng = np.random.default_rng(seed)
    train = rng.integers(-50, 50, size=(39, 6))
    query = rng.integers(-100, 100, size=(13, 6))
    lost = np.zeros(query.shape, dtype=bool)
    for j, levels in [(1, 1), (2, 2), (4, 5)]:
        train[:, j] = np.arange(len(train)) % levels
        query[:, j] = rng.integers(0, levels + int(ignore), len(query))
        # Level zero is the dropped baseline. The extra level is unseen.
        if ignore:
            lost[:, j] = query[:, j] == levels
            if drop == "first" or (drop == "if_binary" and levels == 2):
                lost[:, j] |= query[:, j] == 0

    def model(cls, lib):
        encoder = lib.OneHotEncoder(drop=drop, handle_unknown="ignore" if ignore else "error")
        return cls([("num", getattr(lib, scale)(), [3, 0]), ("flags", encoder, [4, 1, 2])],
                   remainder="passthrough", sparse_threshold=threshold).fit(train)

    reference = model(compose.ColumnTransformer, preprocessing)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Found unknown categories", UserWarning)
        expected = reference.transform(query)
    fitted = pickle.loads(pickle.dumps(model(rust.ColumnTransformer, rust)))
    actual = fitted.transform(query)
    np.testing.assert_array_equal(fitted.get_feature_names_out(), reference.get_feature_names_out())
    np.testing.assert_equal(issparse(actual), issparse(expected))
    np.testing.assert_allclose(actual.toarray() if issparse(actual) else actual,
                               expected.toarray() if issparse(expected) else expected,
                               atol=1e-13, rtol=1e-13)
    recovered = fitted.inverse_transform(actual, partial=True)
    np.testing.assert_array_equal(recovered.missing, lost)
    np.testing.assert_array_equal(sorted(recovered.reasons), np.flatnonzero(lost.any(axis=0)))
    if any(value is not None for value in recovered.values[lost]):
        raise ValueError("a lost cell was assigned a value")
    error = np.max(np.abs(recovered.values[~lost].astype(float) - query[~lost]))
    if not error <= 1e-12:
        raise ValueError(f"reconstruction error {error}")
    if lost.any():
        with np.testing.assert_raises_regex(ValueError, "ambiguous"):
            fitted.inverse_transform(actual)
    else:
        np.testing.assert_allclose(fitted.inverse_transform(actual).astype(float), query,
                                   atol=1e-12, rtol=0)
    return issparse(actual), lost.size, lost.sum(), error


def check_preimages(widths, drop, policy):
    """A cell is known if every source row with that encoding agrees on it."""
    train = np.array([[i % w for w in widths] + [8] for i in range(3)])
    step = rust.OneHotEncoder(drop=drop, handle_unknown=policy, sparse_output=False)
    model = rust.ColumnTransformer([("number", "passthrough", [3]), ("flags", step, [2, 0, 1])])
    model.fit(train)
    # Two unseen keys let even a field with no dropped baseline have
    # distinct explanations for an ignored unknown.
    axes = [range(-2 if policy == "ignore" else 0, w) for w in widths]
    query = np.array([list(row) + [17] for row in itertools.product(*axes)])
    encoded = model.transform(query)
    groups = {}
    for i, row in enumerate(encoded):
        groups.setdefault(tuple(row), []).append(i)
    lost = np.empty_like(query, dtype=bool)
    for ids in groups.values():
        lost[ids] = np.any(query[ids] != query[ids[0]], axis=0)
    expected = query.astype(object)
    expected[lost] = None
    layouts = [encoded, csr_matrix(encoded), csc_matrix(encoded), coo_matrix(encoded)]
    for z in layouts:
        result = model.inverse_transform(z, partial=True)
        np.testing.assert_array_equal(result.missing, lost)
        np.testing.assert_array_equal(result.values, expected)
        np.testing.assert_array_equal(sorted(result.reasons), np.flatnonzero(lost.any(axis=0)))
        if lost.any():
            with np.testing.assert_raises_regex(ValueError, "ambiguous"):
                model.inverse_transform(z)
        else:
            np.testing.assert_array_equal(model.inverse_transform(z), query)
    return len(layouts) * np.array([len(query), query.size, lost.sum()])


if __name__ == "__main__":
    cases = itertools.product(["MaxAbsScaler", "MinMaxScaler", "RobustScaler", "StandardScaler"],
                              [None, "if_binary", "first"], [True, False], [0., 1.], range(6))
    results = [check(*case) for case in cases]
    sparse, cells, lost, error = zip(*results)
    print(f"{len(results)} reloads ({sum(sparse)} sparse); {sum(cells)} cells; "
          f"{sum(lost)} unavailable; max absolute error {max(error):.3g}")
    cases = itertools.product(itertools.product(range(1, 4), repeat=3),
                              [None, "if_binary", "first"], ["error", "ignore"])
    rows, total, masked = sum(check_preimages(*case) for case in cases)
    print(f"Equal encodings: {rows} rows; {total - masked} forced cells; {masked} ambiguous")
