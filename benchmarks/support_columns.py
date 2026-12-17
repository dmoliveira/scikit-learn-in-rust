"""Does a zero-weight training row still need its own kernel column?"""
from fractions import Fraction
from functools import partial
import pickle

import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.model_selection import GridSearchCV


MODEL = "OneClassSVM"
GRID = "support_grid"


def cases():
    yield MODEL, "ordinary", dict(
        x=[[3], [1], [2], [0]], weights=[1] * 4, query=[[1], [1.5], [2]],
        layouts=["dense", "CSR"], options=dict(kernel="linear", nu=.5)
    ), "fit capped supports → reload → offset, scores and boundary labels", None
    x = [[0], [4], [1], [2]]
    weights = [0, 1, .5, 1.5]
    options = dict(kernel="precomputed", nu=.5)
    yield MODEL, "difficult", dict(
        x=x, weights=weights, query=[[2], [3]], options=options,
        orders=dict(first=[0, 1, 2, 3], last=[1, 2, 3, 0])
    ), "move a zero-weight row → precomputed fit → reload → support indices, scores and labels", (
        "With the zero first, scikit-learn 1.10.0 uses compressed support indices on the original "
        "columns. At 2 the decision is +1 instead of 0. The gap of 2 is a changed label.")
    gram = np.outer(np.ravel(x), np.ravel(x))
    yield MODEL, "invalid", dict(
        x=gram.tolist(), weights=weights, options=options, query=[[8, 2, 4]]
    ), None, None
    search = dict(
        x=x + [[2], [3]], y=[1, 1, 1, 1, -1, 1], weights=weights + [1, 2],
        orders=dict(first=[0, 1, 2, 3, 4, 5], last=[1, 2, 3, 4, 5, 0]),
        test_ids=[4, 5], nu=[.75, .5, .125],
        search="sklearn.model_selection.GridSearchCV", scoring="accuracy",
    )
    operation = "route detector__sample_weight → score three ν in the same sklearn grid → reload the refit"
    # The CSR control has a separate outcome: a known difference on the
    # Gram matrix must not imply the same problem on the feature rows.
    yield GRID, "pipeline", dict(search, kernel="linear"), operation, None
    yield GRID, "pipeline", dict(search, kernel="precomputed"), operation, (
        "Only the precomputed pipeline with the zero first changes winner. The 1.10.0 lookup "
        "ties all three scores, choosing ν=0.75 instead of 0.5. The gap of 16.25 is between "
        "the six-row refit offsets, 30 and 13.75.")


def invalid_call(api, data):
    fit = api(MODEL, **data["options"]).fit(
        np.asarray(data["x"], float), sample_weight=data["weights"])
    saved = pickle.loads(pickle.dumps(fit))
    return partial(saved.predict, np.asarray(data["query"], float))


def exact(x, weights, nu):
    """Minimize the nonnegative slope subject to the row caps and total mass."""
    if min(x) < 0 or min(weights) < 0 or not 0 < nu < 1 or not sum(weights):
        raise ValueError("expected nonnegative readings and caps with an interior mass")
    remaining = Fraction(nu) * sum(map(Fraction, weights))
    dual = [Fraction(0)] * len(x)
    for i in sorted(range(len(x)), key=x.__getitem__):
        dual[i] = min(Fraction(weights[i]), remaining)
        remaining -= dual[i]
    support = [i for i, a in enumerate(dual) if a]
    slope = sum(dual[i] * Fraction(x[i]) for i in support)
    # A free row belongs to both sets. If every support is capped, the
    # two closest constraints give the endpoints of the feasible interval.
    lower = max(Fraction(x[i]) for i in support)
    upper = min(Fraction(v) for v, a, cap in zip(x, dual, weights, strict=True) if a < cap)
    return support, [dual[i] for i in support], slope * (lower + upper) / 2


def matrix(rows, train, kernel, sparse):
    if kernel == "precomputed":
        return rows @ train.T
    return csr_matrix(rows) if sparse else rows


def trace(api, model, x, w, query, inputs, *, direct=False):
    """Check the fitted expansion, including which columns prediction reads."""
    def dense(a):
        return a.toarray() if issparse(a) else a

    ids, dual, offset = exact(x[:, 0].tolist(), w.tolist(), model.nu)
    positions = ids if api.rust else np.searchsorted(np.flatnonzero(w), ids).tolist()
    np.testing.assert_array_equal(model.support_, positions)
    np.testing.assert_array_equal(dense(model.dual_coef_), [list(map(float, dual))])
    np.testing.assert_array_equal(model.offset_, [float(offset)])
    if model.kernel == "linear":
        np.testing.assert_array_equal(dense(model.support_vectors_), x[ids])
        positions = ids  # Both implementations store the correct vectors.
    slope = sum(a * Fraction(x[i, 0]) for a, i in zip(dual, positions, strict=True))
    raw = [slope * Fraction(q) for q in query[:, 0]]
    scores = model.score_samples(inputs)
    margins = model.decision_function(inputs)
    labels = model.predict(inputs)
    np.testing.assert_array_equal(scores, list(map(float, raw)))
    np.testing.assert_array_equal(margins, [float(v - offset) for v in raw])
    np.testing.assert_array_equal(labels, [1 if v > offset else -1 for v in raw])

    fields = {}
    if direct:
        for j, (i, a) in enumerate(zip(model.support_, dense(model.dual_coef_)[0], strict=True), 1):
            fields[f"Support {j}"] = i
            fields[f"Dual {j}"] = a
    fields["Offset"] = model.offset_[0]
    for (q,), score, margin, label in zip(query, scores, margins, labels, strict=True):
        if direct:
            fields[f"Score at {q:g}"] = score
        fields[f"Decision at {q:g}"] = margin
        fields[f"Label at {q:g}"] = label
    return fields


def grid(api, data, order):
    if data["search"] != "sklearn.model_selection.GridSearchCV":
        raise ValueError("expected the same scikit-learn grid for both pipelines")
    kernel = data["kernel"]
    x, w, y = (np.asarray(data[k], float)[order] for k in ("x", "weights", "y"))
    # Move the zero after *all* rows, so both the fold and the separate
    # six-row refit see it last. The same two IDs stay in validation.
    held_out = np.isin(order, data["test_ids"])
    train, test = np.flatnonzero(~held_out), np.flatnonzero(held_out)
    line = api("Pipeline", steps=[("detector", api(MODEL, kernel=kernel))])
    search = GridSearchCV(line, {"detector__nu": data["nu"]}, cv=[(train, test)],
                          scoring=data["scoring"], error_score="raise")
    rows = matrix(x, x, kernel, True)
    search.fit(rows, y, detector__sample_weight=w)
    saved = pickle.loads(pickle.dumps(search))
    fields, scores = {}, []
    query = x[test]
    fit = matrix(x[train], x[train], kernel, True)
    valid = matrix(query, x[train], kernel, True)
    for nu in data["nu"]:
        # Refit only the training rows to explain the grid's reported
        # score. These decisions can differ from the winning full fit.
        model = api(MODEL, kernel=kernel, nu=nu).fit(fit, sample_weight=w[train])
        result = trace(api, model, x[train], w[train], query, valid)
        scores.append(np.mean(model.predict(valid) == y[test]))
        result["Accuracy"] = saved.cv_results_["split0_test_score"][len(scores) - 1]
        fields.update({f"ν {nu} · {k}": v for k, v in result.items()})
    for obj in search, saved:
        np.testing.assert_equal(obj.cv_results_["params"], [{"detector__nu": n} for n in data["nu"]])
        np.testing.assert_array_equal(obj.cv_results_["split0_test_score"], scores)
        np.testing.assert_array_equal(obj.cv_results_["mean_test_score"], scores)
        np.testing.assert_equal(obj.best_index_, int(np.argmax(scores)))
        np.testing.assert_equal(obj.best_params_["detector__nu"], data["nu"][obj.best_index_])
        np.testing.assert_equal(obj.best_score_, max(scores))
    winner = saved.best_estimator_.named_steps["detector"]
    np.testing.assert_equal(winner.nu, saved.best_params_["detector__nu"])
    fields["Selected ν"] = winner.nu
    fields["Best score"] = saved.best_score_
    result = trace(api, winner, x, w, query, rows[test])
    for obj in search, saved:
        np.testing.assert_array_equal(obj.decision_function(rows[test]), winner.decision_function(rows[test]))
        np.testing.assert_array_equal(obj.predict(rows[test]), winner.predict(rows[test]))
    fields.update({f"Refit · {k}": v for k, v in result.items()})
    return fields


def responses(api, data):
    fields = {}
    if "search" in data:
        for position, order in data["orders"].items():
            result = grid(api, data, order)
            fields.update({f"{position} · {k}": v for k, v in result.items()})
    else:
        options = data["options"]
        layouts = data.get("orders") or dict.fromkeys(data["layouts"], np.arange(len(data["x"])))
        for name, order in layouts.items():
            x, w = (np.asarray(data[k], float)[order] for k in ("x", "weights"))
            q = np.asarray(data["query"], float)
            rows = matrix(x, x, options["kernel"], name == "CSR")
            inputs = matrix(q, x, options["kernel"], name == "CSR")
            model = api(MODEL, **options).fit(rows, sample_weight=w)
            saved = pickle.loads(pickle.dumps(model))
            result = trace(api, saved, x, w, q, inputs, direct=True)
            np.testing.assert_equal(result, trace(api, model, x, w, q, inputs, direct=True))
            fields.update({f"{name} · {k}": v for k, v in result.items()})
    return list(fields), list(fields.values())
