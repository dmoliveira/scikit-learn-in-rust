"""Does it matter whether zero was observed or filled in?"""
from fractions import Fraction
import pickle
from statistics import median
import warnings

import numpy as np
from scipy.sparse import csr_matrix


def fixture():
    # Column 2 is never observed. In column 3 the median is exactly zero.
    # The last coordinate of each query is absent, stored zero, stored NaN.
    return dict(csr=True, x=[[0, 1, None, -1], [1, None, None, 0],
                             [0, 3, None, 0], [-2, -3, None, 1],
                             [4, 0, None, None], [2, None, None, 6],
                             [0, -5, None, 7], [1, 2, None, 0]],
                query=[[1, -3, 0, 0], [1, -3, 0, 0], [1, -3, 0, None]],
                stored_query_zeros=[[1, 3]])


def pipeline_fixture():
    return dict(**fixture(), y=[7]*4 + [99]*4, strategy="median", flags=[False, True],
                with_mean=False, alpha=1, reference_tol=1e-12)


def matrices(data):
    """Keep the zero coordinates in the fixture digest, even for equal dense rows."""
    q = np.asarray(data["query"], dtype=float)
    stored = q != 0
    for i, j in data.get("stored_query_zeros", []):
        if not (0 <= i < len(q) and 0 <= j < q.shape[1]) or stored[i, j]:
            raise ValueError("expected a unique zero coordinate")
        stored[i, j] = True
    return (csr_matrix(np.asarray(data["x"], dtype=float)),
            csr_matrix((q[stored], np.nonzero(stored)), shape=q.shape))


def projection(api, name, data):
    x, q = matrices(data)
    fit = api(name, **data.get("options", {})).fit(x)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping features without any observed values")
        out = fit.transform(q)
    names = fit.get_feature_names_out()
    indicator = fit if name == "MissingIndicator" else fit.indicator_
    if (out.format != "csc" or not out.has_canonical_format or out.shape != (q.shape[0], len(names))
            or len(set(names)) != len(names) or out.dtype != (np.bool_ if fit is indicator else np.float64)):
        raise ValueError("expected canonical CSC with one column per fitted name")
    rows = {}
    if fit is not indicator:
        # A dropped statistic is NaN. Record the original column of every
        # retained fill, rather than coercing a dropped column to zero.
        np.testing.assert_array_equal(np.isnan(fit.statistics_), np.isnan(x.toarray()).all(axis=0))
        rows.update((f"Fill · x{i}", v) for i, v in enumerate(fit.statistics_) if not np.isnan(v))
    rows.update((f"Flag {i+1} · original column", j) for i, j in enumerate(indicator.features_))
    rows.update((f"CSC offset {i}", v) for i, v in enumerate(out.indptr))
    rows.update((f"Stored row · entry {i+1}", v) for i, v in enumerate(out.indices))
    for i, row in enumerate(out.toarray(), 1):
        rows.update((f"Query {i} · {label}", v) for label, v in zip(names, row, strict=True))
    return list(rows), list(rows.values())


def exact(data, flags):
    """Solve in original units. The penalty is alpha times the population
    variance per column (one for a constant), so no square roots are needed.
    """
    if data["strategy"] != "median" or data["with_mean"] or len(set(data["y"])) != 2:
        raise ValueError("expected median imputation and uncentered scaling for binary ridge")
    columns = list(zip(*data["x"], strict=True))
    fills = {j: median([Fraction(v) for v in col if v is not None])
             for j, col in enumerate(columns) if any(v is not None for v in col)}
    gaps = [j for j, col in enumerate(columns) if flags and None in col]

    def project(row):
        return [v if row[j] is None else Fraction(row[j]) for j, v in fills.items()] + [
            Fraction(row[j] is None) for j in gaps] + [Fraction(1)]

    train = list(map(project, data["x"]))
    cols = list(zip(*train, strict=True))
    positive = max(data["y"])
    labels = [1 if y == positive else -1 for y in data["y"]]
    system = []
    for j, col in enumerate(cols):
        row = [sum(x*y for x, y in zip(col, other, strict=True)) for other in [*cols, labels]]
        if j < len(cols) - 1:  # unpenalized intercept
            mean = sum(col) / len(col)
            variance = sum((x - mean)**2 for x in col) / len(col)
            row[j] += data["alpha"] * (variance or 1)
        system.append(row)
    # Positive definite, including the column of ones.
    for i, row in enumerate(system):
        pivot = row[i]
        if pivot <= 0:
            raise ArithmeticError("expected a positive ridge pivot")
        system[i] = [v / pivot for v in row]
        for j, other in enumerate(system):
            if j != i:
                system[j] = [v - other[i]*u for u, v in zip(system[i], other, strict=True)]
    return [sum(v * row[-1] for v, row in zip(project(q), system, strict=True))
            for q in data["query"]]


def pipeline(api, data, tolerance):
    x, q = matrices(data)
    classes = np.unique(data["y"])
    rows = {}
    for flags in data["flags"]:
        steps = [("fill", api("SimpleImputer", strategy=data["strategy"], add_indicator=flags)),
                 ("scale", api("StandardScaler", with_mean=data["with_mean"])),
                 ("ridge", api("RidgeClassifier", alpha=data["alpha"],
                               **({} if api.rust else {"tol": data["reference_tol"]})))]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Skipping features without any observed values")
            fit = api("Pipeline", steps=steps).fit(x, data["y"])
            restored = pickle.loads(pickle.dumps(fit))
            fill = restored.named_steps["fill"]
            z = fill.transform(q)
            if z.format != "csc" or restored.named_steps["scale"].transform(z).format != "csr":
                raise ValueError("expected CSC imputation and CSR scaling")
            original = fit.named_steps["fill"]
            before = original.transform(q)
            np.testing.assert_array_equal(fill.get_feature_names_out(), original.get_feature_names_out())
            for attr in ("indptr", "indices", "data"):
                np.testing.assert_array_equal(getattr(z, attr), getattr(before, attr))
            scores, labels = restored.decision_function(q), restored.predict(q)
            np.testing.assert_array_equal(scores, fit.decision_function(q))
            np.testing.assert_array_equal(labels, fit.predict(q))
        np.testing.assert_array_equal(restored.classes_, classes)
        truth = exact(data, flags)
        np.testing.assert_allclose(scores, np.asarray(truth, dtype=float), atol=tolerance, rtol=0)
        np.testing.assert_array_equal(labels, [classes[int(v > 0)] for v in truth])
        names = fill.get_feature_names_out().tolist()
        for i, (score, label) in enumerate(zip(scores, labels, strict=True)):
            prefix = f"Flags {'on' if flags else 'off'} · query {i+1} · "
            rows[prefix + "Input slots"] = q.indptr[i+1] - q.indptr[i]
            rows[prefix + "Filled x3"] = z[i, names.index("x3")]
            if flags:
                rows[prefix + "Flag x3"] = z[i, names.index("missingindicator_x3")]
            rows[prefix + "Margin"] = score
            rows[prefix + "Label"] = label
    return list(rows), list(rows.values())


if __name__ == "__main__":
    case = pipeline_fixture()
    for flags in case["flags"]:
        for q, score in enumerate(exact(case, flags), 1):
            print(f"flags={flags}, query {q}: {score} ≈ {float(score):.12g}")
