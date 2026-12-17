"""SVR: a constant optimum, a wrong column and a refit that changes the answer."""
from fractions import Fraction
from functools import partial
import pickle

import numpy as np
from scipy.sparse import issparse

from support_columns import matrix


MODEL = "SVR"
GRID = "tube_grid"


def cases():
    line = [[-1], [0], [1], [2]]
    yield MODEL, "ordinary", dict(
        x=line, y=[-2, 0, 2, 4], query=line, layouts=["dense", "CSR"],
        options=dict(kernel="linear", max_iter=128), epsilon=[.1, 3],
    ), "widen the tube → reload → support IDs, signed coefficients and predictions", 1e-14, None
    x, y, weights = [[2], [-1], [0], [1]], [4, -2, 0, 2], [0, .25, .5, 1]
    yield MODEL, "difficult", dict(
        x=x, y=y, weights=weights, query=[[-2], [2]], orders=dict(first=[0, 1, 2, 3], last=[1, 2, 3, 0]),
        options=dict(kernel="precomputed", epsilon=.25),
    ), "move a zero-weight row → reload → signed kernel columns and predictions", 0, (
        "With the zero first, scikit-learn 1.10.0 reads columns 0, 1, 2 instead of 1, 2, 3. "
        "The signed sum gives a zero slope instead of one. Both predictions become 0.75.")
    yield MODEL, "invalid", dict(
        x=np.outer(np.ravel(x), np.ravel(x)).tolist(), y=y, weights=weights,
        options=dict(kernel="precomputed", epsilon=2), query=[[2, 0, -2]],
    ), None, 0, None
    grid = dict(
        x=x + [[-2], [2]], y=y + [-2, 2], weights=weights + [1, 2],
        orders=dict(first=[0, 1, 2, 3, 4, 5], fourth=[1, 2, 3, 0, 4, 5], last=[1, 2, 3, 4, 5, 0]),
        test_ids=[4, 5], epsilon=[2, 1, .25, 0],
    )
    operation = "route reg__sample_weight → score four ε by R² → reload the six-row refit"
    yield GRID, "pipeline", dict(grid, kernel="linear"), operation, 0, None
    yield GRID, "pipeline", dict(grid, kernel="precomputed"), operation, 0, (
        "The 1.10.0 precomputed lookup changes the winning ε from 0.25 to 2 with the zero first. "
        "The refit then has zero supports instead of five. With the zero fourth, all validation "
        "scores agree but the refit still reads the wrong columns. Moving it last restores agreement.")


def invalid_call(api, data):
    fit = api(MODEL, **data["options"]).fit(
        np.asarray(data["x"], float), data["y"], sample_weight=data["weights"])
    saved = pickle.loads(pickle.dumps(fit))
    np.testing.assert_equal(saved.support_.size, 0)
    return partial(saved.predict, np.asarray(data["query"], float))


def trace(api, model, x, y, weights, query, inputs, *, direct=False, tol=0):
    """Certify the training optimum independently of the query column lookup."""
    ids = model.support_
    active = np.flatnonzero(weights)
    if np.any(ids < 0) or np.any(ids >= (len(x) if api.rust else len(active))):
        raise AssertionError("out-of-range support IDs")
    rows = ids if api.rust else active[ids]
    if not np.all(weights[rows] > 0) or np.any(np.diff(rows) <= 0):
        raise AssertionError("invalid support IDs")
    # Count actual rows. The pinned sparse reference does not reliably
    # populate n_support_ for regression, including empty expansions.
    if api.rust or not issparse(model.dual_coef_):
        np.testing.assert_array_equal(model.n_support_, [len(rows)])
    dual = model.dual_coef_.toarray() if issparse(model.dual_coef_) else model.dual_coef_
    np.testing.assert_equal(dual.shape, (1, len(rows)))
    np.testing.assert_equal(model.fit_status_, 0)
    np.testing.assert_equal(model.C, 1)

    # Recover the small fractions in these fixtures only. Bound the
    # reconstruction error before comparing primal and dual *exactly*.
    def rational(v):
        r = Fraction(float(v)).limit_denominator(1000)
        if abs(float(r) - v) > tol:
            raise AssertionError("inexact fixture coefficient")
        return r

    a = list(map(rational, dual[0]))
    b = rational(model.intercept_[0])
    eps = Fraction(str(model.epsilon))
    values = list(map(Fraction, x[:, 0]))
    caps = list(map(Fraction, weights))
    targets = list(map(Fraction, y))
    if sum(a) or any(not 0 < abs(c) <= caps[i] for c, i in zip(a, rows, strict=True)):
        raise AssertionError("infeasible signed coefficients")

    def slope(indices):
        return sum(c * values[i] for c, i in zip(a, indices, strict=True))

    s = slope(rows)
    loss = sum(w * max(0, abs(s*v + b - t) - eps)
               for v, t, w in zip(values, targets, caps, strict=True))
    # The two half-squared slopes add to s² in the duality gap.
    if s*s + loss != sum(c * targets[i] - eps * abs(c) for c, i in zip(a, rows, strict=True)):
        raise AssertionError("nonoptimal epsilon tube")
    if model.kernel == "linear":
        vectors = model.support_vectors_
        np.testing.assert_array_equal(vectors.toarray() if issparse(vectors) else vectors, x[rows])
    else:
        s = slope(ids)  # Which original columns does prediction actually read?
    predictions = model.predict(inputs)
    np.testing.assert_allclose(predictions, [float(s*Fraction(q) + b) for q in query[:, 0]],
                               atol=tol, rtol=0)
    fields = {"Supports": len(ids), "Intercept": model.intercept_[0]}
    if direct:
        for j, (i, c) in enumerate(zip(ids, dual[0], strict=True), 1):
            fields[f"Support {j}"] = i
            fields[f"Dual {j}"] = c
    for (q,), prediction in zip(query, predictions, strict=True):
        fields[f"Prediction at {q:g}"] = prediction
    return fields


def grid(api, data, order):
    kernel = data["kernel"]
    x, y, w = (np.asarray(data[k], float)[order] for k in ("x", "y", "weights"))
    held = np.isin(order, data["test_ids"])
    train, test = np.flatnonzero(~held), np.flatnonzero(held)
    rows = matrix(x, x, kernel, True)
    pipe = api("Pipeline", steps=[("reg", api(MODEL, kernel=kernel))])
    search = api("GridSearchCV", estimator=pipe, param_grid={"reg__epsilon": data["epsilon"]},
                 cv=[(train, test)]).fit(rows, y, reg__sample_weight=w)
    saved = pickle.loads(pickle.dumps(search))
    fit = matrix(x[train], x[train], kernel, True)
    valid = matrix(x[test], x[train], kernel, True)
    fields, scores = {}, []
    for eps in data["epsilon"]:
        model = api(MODEL, kernel=kernel, epsilon=eps).fit(fit, y[train], sample_weight=w[train])
        item = trace(api, model, x[train], y[train], w[train], x[test], valid)
        # Only the step receives weights. Independent validation uses
        # the two held-out residuals, before either row enters the refit.
        residual = y[test] - model.predict(valid)
        scores.append(1 - residual @ residual / np.square(y[test] - y[test].mean()).sum())
        item["R²"] = saved.cv_results_["split0_test_score"][len(scores) - 1]
        fields.update({f"ε {eps} · {k}": v for k, v in item.items()})
    winner = saved.best_estimator_.named_steps["reg"]
    result = trace(api, winner, x, y, w, x[test], rows[test])
    for obj in search, saved:
        np.testing.assert_equal(obj.cv_results_["params"], [{"reg__epsilon": e} for e in data["epsilon"]])
        np.testing.assert_array_equal(obj.cv_results_["split0_test_score"], scores)
        np.testing.assert_array_equal(obj.cv_results_["mean_test_score"], scores)
        np.testing.assert_equal(obj.best_index_, int(np.argmax(scores)))
        np.testing.assert_equal(obj.best_params_["reg__epsilon"], data["epsilon"][obj.best_index_])
        np.testing.assert_equal(winner.epsilon, obj.best_params_["reg__epsilon"])
        np.testing.assert_equal(obj.best_score_, max(scores))
        np.testing.assert_array_equal(obj.predict(rows[test]), winner.predict(rows[test]))
    fields["Selected ε"] = winner.epsilon
    fields["Best score"] = saved.best_score_
    fields.update({f"Refit · {k}": v for k, v in result.items()})
    return fields


def responses(api, data, tol):
    fields = {}
    if "test_ids" in data:
        for pos, order in data["orders"].items():
            fields.update({f"{pos} · {k}": v for k, v in grid(api, data, order).items()})
        return list(fields), list(fields.values())

    query = np.asarray(data["query"], float)
    options = data["options"]
    layouts = data.get("orders") or dict.fromkeys(data["layouts"], np.arange(len(data["x"])))
    for name, order in layouts.items():
        x = np.asarray(data["x"], float)[order]
        y = np.asarray(data["y"], float)[order]
        w = np.asarray(data.get("weights", np.ones(len(x))), float)[order]
        rows = matrix(x, x, options["kernel"], name == "CSR")
        inputs = matrix(query, x, options["kernel"], name == "CSR")
        for eps in data["epsilon"] if "epsilon" in data else [options["epsilon"]]:
            model = api(MODEL, **dict(options, epsilon=eps))
            model.fit(rows, y, sample_weight=w if "weights" in data else None)
            saved = pickle.loads(pickle.dumps(model))
            args = x, y, w, query, inputs
            result = trace(api, saved, *args, direct=True, tol=tol)
            np.testing.assert_equal(result, trace(api, model, *args, direct=True, tol=tol))
            prefix = f"{name} · ε {eps}" if "epsilon" in data else name
            fields.update({f"{prefix} · {k}": v for k, v in result.items()})
    return list(fields), list(fields.values())
