"""Check an empty document and a rounding boundary against rational class means."""
from fractions import Fraction
import pickle

import numpy as np
from scipy.sparse import csr_matrix


def fixture():
    return dict(x=["red red", "blue", "blue blue", ""], y=[99, 7, 7, 99],
                train_sizes=[3, 4], query=["green", "red", "blue", ""])


def boundary():
    return dict(x=[[10**15], [1], [-10**15], [0], [0]], y=[99, 99, 99, 7, 7],
                query=[[.125], [.15625], [.16], [.17]], layouts=["dense", "CSR"])


def counts(documents):
    # The two known words are deliberately fixed for this intervention.
    return [[doc.split().count(term) for term in ("blue", "red")] for doc in documents]


def solve(x, y, query, *, divide_first=False):
    classes = sorted(set(y))
    centers = []
    for label in classes:
        rows = [row for row, key in zip(x, y, strict=True) if key == label]
        if divide_first:
            # Reproduce SciPy's CSR rounding in this one-column counterexample.
            # Add explicitly in binary64: Python's sum can compensate floats.
            center = 0.
            for value, in rows:
                center += value / len(rows)
            centers.append([Fraction(center)])
        else:
            centers.append([sum(map(Fraction, column)) / len(rows)
                            for column in zip(*rows, strict=True)])
    labels = []
    for row in query:
        distances = [sum((Fraction(x) - u)**2 for x, u in zip(row, mean, strict=True))
                     for mean in centers]
        labels.append(classes[distances.index(min(distances))])
    return classes, centers, labels


def responses(api, data):
    names, values = [], []

    def check(prefix, model, inputs, expected, features):
        ids, centers, labels = expected
        actual = model.predict(inputs)
        fitted = model.named_steps["means"] if hasattr(model, "named_steps") else model
        np.testing.assert_array_equal(fitted.classes_, ids)
        np.testing.assert_array_equal(fitted.centroids_, np.asarray(centers, dtype=float))
        np.testing.assert_array_equal(actual, labels)
        names.extend(f"{prefix} · Class {j+1}" for j in range(len(ids)))
        names.extend(f"{prefix} · Mean {key} · {feature}" for key in ids for feature in features)
        names.extend(f"{prefix} · query {j+1} · Label" for j in range(len(labels)))
        values.extend((fitted.classes_, fitted.centroids_, actual))

    x, y, q = data["x"], data["y"], data["query"]
    if "train_sizes" in data:
        for n in data["train_sizes"]:
            vector = api("CountVectorizer", sparse_output=True) if api.rust else api("CountVectorizer")
            model = api("Pipeline", steps=[("words", vector), ("means", api("NearestCentroid"))])
            saved = pickle.loads(pickle.dumps(model.fit(x[:n], y[:n])))
            words = saved.named_steps["words"]
            np.testing.assert_array_equal(words.get_feature_names_out(), ["blue", "red"])
            for docs in (x[:n], q):
                encoded = words.transform(docs)
                if getattr(encoded, "format", None) != "csr":
                    raise ValueError("expected compressed word counts")
                np.testing.assert_array_equal(encoded.toarray(), counts(docs))
            exact = solve(counts(x[:n]), y[:n], counts(q))
            check(f"{n} rows", saved, q, exact, ["blue", "red"])
    else:
        for layout in data.get("layouts", ["CSR"]):
            make = csr_matrix if layout == "CSR" else np.asarray
            model = api("NearestCentroid").fit(make(x, dtype=float), y)
            saved = pickle.loads(pickle.dumps(model))
            rounded = "layouts" in data and not api.rust and layout == "CSR"
            expected = solve(x, y, q, divide_first=rounded)
            check(layout, saved, make(q, dtype=float), expected, [f"x{j}" for j in range(len(x[0]))])
    return names, values


if __name__ == "__main__":
    for n in fixture()["train_sizes"]:
        data = fixture()
        print(n, "training documents:", solve(counts(data["x"][:n]), data["y"][:n],
                                               counts(data["query"])))
    data = boundary()
    for rounded in (False, True):
        print("divide first" if rounded else "exact",
              solve(data["x"], data["y"], data["query"], divide_first=rounded))
