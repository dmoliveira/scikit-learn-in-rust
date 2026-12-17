"""Can a row of weight zero change a prediction after all?"""
from fractions import Fraction
from functools import partial
from math import exp, log
import pickle

import numpy as np
from scipy.sparse import csr_matrix


MODELS = ("BernoulliNB", "MultinomialNB", "ComplementNB", "CategoricalNB")
FIT = "weighted fit → reload → classes, counts, labels and probabilities"
UPDATE = "weighted fit → reload → add mass to a zero-mass class → counts and predictions"
WIDTH = "omit or include a zero-weight code → reload → half-weight update"
TIE = "weighted fit → reload → normalized complement labels and probabilities"
ROUNDING = ("Equal word counts tie exactly. Rounded reference scores can change the label "
            "(a gap of 34 between IDs). At 1e100 the reference can also lose the log(2) "
            "correction and return two ones.")


def categories():
    return dict(estimator="CategoricalNB", x=[[0], [1], [3]], y=[7, 41, 7], weights=[1, 3, 0],
                train_sizes=[2, 3], query=[[0]],
                update=dict(x=[[0]], y=[7], weights=[.5], query=[[0], [3]]))


def cases():
    # Include the estimator in the digest: --fixture must select exactly one
    # result even when the observations are identical across estimators.
    for name in MODELS:
        ordinary = dict(estimator=name, x=[[2, 0], [0, 1], [1, 0], [0, 2]], y=[7, 41, 7, 41],
                        weights=[1, 2, .5, 1], query=[[1, 0], [0, 1], [0, 0]], options=dict(alpha=.5))
        yield name, "ordinary", ordinary, FIT, None
        if name == "CategoricalNB":
            yield name, "difficult", categories(), WIDTH, None
        elif name == "ComplementNB":
            yield name, "difficult", dict(
                estimator=name, csr=True, x=[[0, 1], [0, 0]], y=[7, 41], weights=[1, .5],
                options=dict(norm=True), query=[[3, 3], [7, 7], [4, 3], [3, 4], [1e100, 1e100]]
            ), TIE, ROUNDING
        else:
            yield name, "difficult", dict(
                estimator=name, csr=True, x=[[1, 0], [0, 1], [0, 0], [2, 1]], y=[7, 41, 7, 99],
                weights=[.25, 2, .5, 0], options=dict(alpha=.5), query=[[3, 0], [0, 1], [0, 0]],
                update=dict(x=[[3, 0]], y=[99], weights=[.5])
            ), UPDATE, None
        yield name, "invalid", dict(
            ordinary, csr=name != "CategoricalNB",
            update=dict(x=[[2, 0], [0, 1]], y=[7, 41], weights=[0, 0])
        ), None, None


def rows(data, x):
    return csr_matrix(x, dtype=float) if data.get("csr") else np.asarray(x)


def restored(api, data, n=None):
    model = api(data["estimator"], **data.get("options", {}))
    model.fit(rows(data, data["x"][:n]), data["y"][:n], sample_weight=data["weights"][:n])
    return pickle.loads(pickle.dumps(model))


def update_call(model, data):
    batch = data["update"]
    return partial(model.partial_fit, rows(data, batch["x"]), batch["y"], sample_weight=batch["weights"])


def exact_categories(x, y, weights, query):
    """Compute class probabilities at unit smoothing, including gaps in the code range."""
    width = 1 + max(code for code, in x)
    scores = []
    for label in sorted(set(y)):
        group = [(code, Fraction(w)) for (code,), key, w in zip(x, y, weights, strict=True)
                 if key == label]
        mass = sum((w for _, w in group), Fraction())
        hits = sum(w for code, w in group if code == query)
        scores.append(mass * (1 + hits) / (mass + width))
    return [score / sum(scores) for score in scores]


def check_ties(rust, model, query, labels, probabilities, tolerance):
    # The first weight for class 41 is proportional to -log(1/3). Subtract
    # the common offset before evaluating either product, even at 1e100.
    np.testing.assert_array_equal(model.class_count_, [1, .5])
    np.testing.assert_array_equal(model.feature_count_, [[0, 1], [0, 0]])
    delta = log(3) / (log(3) + log(1.5)) - .5
    for (a, b), label, p in zip(query, labels, probabilities, strict=True):
        if a == b and not rust:
            # Rounded reference scores can put either tied class first.
            if label not in (7, 41):
                raise ValueError("unseen complement class")
            if a == 1e100 and tuple(p) in ((1., 1.), (0., 1.), (1., 0.)):
                continue
        else:
            np.testing.assert_equal(label, 7 if a <= b else 41)
        first = 1 / (1 + exp(delta * (a - b)))
        np.testing.assert_allclose(p, [first, 1-first], atol=0 if rust and a == b else tolerance, rtol=0)


def responses(api, data, tolerance):
    names, values = [], []

    def record(stage, model, query):
        # partial_fit may change the original arrays in place. Snapshot the
        # learned counts now, before measuring the effect of the next batch.
        ids = model.classes_.copy()
        inputs = rows(data, query)
        labels, probabilities = model.predict(inputs), model.predict_proba(inputs)
        np.testing.assert_array_equal(ids, sorted(set(data["y"])))
        names.extend(f"{stage} · Class {i+1}" for i in range(len(ids)))
        names.extend(f"{stage} · Mass {c}" for c in ids)
        values.extend([ids, model.class_count_.copy()])
        if data["estimator"] == "CategoricalNB":
            widths = model.n_categories_.copy()
            names.extend(f"{stage} · Batch width {i+1}" for i in range(len(widths)))
            values.append(widths)
        else:
            counts = model.feature_count_.copy()
            names.extend(f"{stage} · Count {c} · word {i+1}" for c in ids
                         for i in range(counts.shape[1]))
            values.append(counts)
        for i, (label, p) in enumerate(zip(labels, probabilities, strict=True)):
            prefix = f"{stage} · query {i+1}"
            names.append(f"{prefix} · Label")
            names.extend(f"{prefix} · P({c})" for c in ids)
            values.extend([label, p])
        return labels, probabilities

    if "train_sizes" in data:
        for n in data["train_sizes"]:
            model = restored(api, data, n)
            _, p = record(f"{n} rows", model, data["query"])
            exact = exact_categories(data["x"][:n], data["y"][:n], data["weights"][:n], 0)
            np.testing.assert_allclose(p[0], np.asarray(exact, dtype=float), atol=tolerance, rtol=0)
    else:
        model = restored(api, data)
        labels, p = record("Fit", model, data["query"])
        if data.get("options", {}).get("norm"):
            check_ties(api.rust, model, data["query"], labels, p, tolerance)
    if "update" in data:
        update_call(model, data)()
        batch = data["update"]
        query = batch.get("query", data["query"])
        _, p = record("Update", model, query)
        if "train_sizes" in data:
            history = [data[key] + batch[key] for key in ("x", "y", "weights")]
            exact = [exact_categories(*history, code) for code, in query]
            np.testing.assert_allclose(p, np.asarray(exact, dtype=float), atol=tolerance, rtol=0)
    return names, values


if __name__ == "__main__":
    data = categories()
    for n in data["train_sizes"]:
        history = [data[key][:n] for key in ("x", "y", "weights")]
        print(f"{n} rows: P(7 | 0) =", exact_categories(*history, 0)[0])
    history = [data[key] + data["update"][key] for key in ("x", "y", "weights")]
    for code, in data["update"]["query"]:
        print(f"Updated: P(7 | {code}) =", exact_categories(*history, code)[0])
