"""Fixed and learned regression tubes: certify the fit before testing column lookups."""
from fractions import Fraction
from functools import partial
import pickle

import numpy as np
from scipy.sparse import issparse

from support_columns import matrix


MODEL = "SVR"
GRID = "tube_grid"
NU_MODEL = "NuSVR"
NU_GRID = "nu_tube_grid"
GRIDS = {GRID: MODEL, NU_GRID: NU_MODEL}
MODELS = tuple(GRIDS.values())


def search_rows(x, y, weights):
    return dict(
        x=x + [[-2], [2]], y=y + [-2, 2], weights=weights + [1, 2],
        orders=dict(first=[0, 1, 2, 3, 4, 5], fourth=[1, 2, 3, 0, 4, 5], last=[1, 2, 3, 4, 5, 0]),
        test_ids=[4, 5],
    )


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
    grid = dict(search_rows(x, y, weights), epsilon=[2, 1, .25, 0])
    operation = "route reg__sample_weight → score four ε by R² → reload the six-row refit"
    yield GRID, "pipeline", dict(grid, kernel="linear"), operation, 0, None
    yield GRID, "pipeline", dict(grid, kernel="precomputed"), operation, 0, (
        "The 1.10.0 precomputed lookup changes the winning ε from 0.25 to 2 with the zero first. "
        "The refit then has zero supports instead of five. With the zero fourth, all validation "
        "scores agree but the refit still reads the wrong columns. Moving it last restores agreement.")


def nu_cases():
    yield NU_MODEL, "ordinary", dict(
        x=[[-1], [0], [1], [2]], y=[-2, 0, 2, 4], weights=[.25, .5, 1, 0],
        query=[[-2], [2]], layouts=["dense", "CSR"], options=dict(kernel="linear"), nu=[.5, 1],
    ), "raise ν → reload → learned half-width, cancelled mass and signed supports", 0, None
    x, y, weights = [[2], [-1], [0], [1]], [4, -2, 0, 2], [0, .25, .5, 1]
    yield NU_MODEL, "difficult", dict(
        x=x, y=y, weights=weights, query=[[-2], [2]], orders=dict(first=[0, 1, 2, 3], last=[1, 2, 3, 0]),
        options=dict(kernel="precomputed", nu=.5),
    ), "move a zero-weight row → reload → learned tube and signed kernel columns", 0, (
        "The two fits agree on a half-width of 21/32. With the zero first, scikit-learn 1.10.0 "
        "reads columns 0, 1, 2 instead of 1, 2, 3, giving 1/32 instead of 65/32 at 2.")
    yield NU_MODEL, "invalid", dict(
        x=x, y=y, weights=[0] * 4, options=dict(kernel="linear", nu=.5),
    ), None, 0, None
    grid = dict(search_rows(x, y, weights), nu=[.125, .25, .5, .75, 1])
    operation = "route reg__sample_weight → score five ν by R² → reload the six-row refit"
    yield NU_GRID, "pipeline", dict(grid, kernel="linear"), operation, 0, None
    yield NU_GRID, "pipeline", dict(grid, kernel="precomputed"), operation, 0, (
        "With the zero first, the 1.10.0 column lookup changes the winner from ν=0.75 to 1. "
        "With it fourth, all five scores agree but the refit predicts 3 instead of 2 at 2. "
        "Move it last and both predictions and scores agree.")


def invalid_call(api, data):
    fit = api(MODEL, **data["options"]).fit(
        np.asarray(data["x"], float), data["y"], sample_weight=data["weights"])
    saved = pickle.loads(pickle.dumps(fit))
    np.testing.assert_equal(saved.support_.size, 0)
    return partial(saved.predict, np.asarray(data["query"], float))


def learned_tube(model, rows, dual, caps, residuals):
    """Recover the reference half-width: scikit-learn does not expose epsilon_."""
    mass = Fraction(model.nu) * sum(caps) / 2
    cancelled = mass - sum(map(abs, dual), Fraction(0)) / 2
    if not 0 < model.nu <= 1 or cancelled < 0:
        raise AssertionError("infeasible side mass")
    # If the two sides overlap on a row, both edges touch it. Otherwise
    # these fixtures have a free support, which fixes the distance to an
    # edge. Do not assume a unique width for arbitrary saturated fits.
    if cancelled:
        width = Fraction(0)
    else:
        edges = {abs(residuals[i]) for i, c in zip(rows, dual, strict=True) if abs(c) < caps[i]}
        if len(edges) != 1:
            raise AssertionError("no unique free-support width")
        width, = edges
    return width, mass, cancelled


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
    values = list(map(Fraction, x[:, 0]))
    caps = list(map(Fraction, weights))
    targets = list(map(Fraction, y))
    if sum(a) or any(not 0 < abs(c) <= caps[i] for c, i in zip(a, rows, strict=True)):
        raise AssertionError("infeasible signed coefficients")

    def slope(indices):
        return sum(c * values[i] for c, i in zip(a, indices, strict=True))

    s = slope(rows)
    residuals = [t - s*v - b for v, t in zip(values, targets, strict=True)]
    fields = {"Supports": len(ids), "Intercept": model.intercept_[0]}
    if "nu" in model.get_params(deep=False):
        eps, mass, cancelled = learned_tube(model, rows, a, caps, residuals)
        if api.rust:
            np.testing.assert_equal(model.epsilon_, float(eps))
        fields["Half-width"] = model.epsilon_ if api.rust else float(eps)
        fields["Mass per side"] = float(mass)
        fields["Cancelled per side"] = float(cancelled)
        penalty = 2 * mass * eps
    else:
        eps = Fraction(str(model.epsilon))
        penalty = eps * sum(map(abs, a))
    loss = sum(w * max(0, abs(r) - eps) for w, r in zip(caps, residuals, strict=True))
    # The two half-squared slopes add to s² in the duality gap.
    if s*s + loss + penalty != sum(c * targets[i] for c, i in zip(a, rows, strict=True)):
        raise AssertionError("nonoptimal regression tube")
    if model.kernel == "linear":
        vectors = model.support_vectors_
        np.testing.assert_array_equal(vectors.toarray() if issparse(vectors) else vectors, x[rows])
    else:
        s = slope(ids)  # Which original columns does prediction actually read?
    predictions = model.predict(inputs)
    np.testing.assert_allclose(predictions, [float(s*Fraction(q) + b) for q in query[:, 0]],
                               atol=tol, rtol=0)
    if direct:
        for j, (i, c) in enumerate(zip(ids, dual[0], strict=True), 1):
            fields[f"Support {j}"] = i
            fields[f"Dual {j}"] = c
    for (q,), prediction in zip(query, predictions, strict=True):
        fields[f"Prediction at {q:g}"] = prediction
    return fields


def grid(api, data, order, model_name, parameter, symbol):
    kernel = data["kernel"]
    x, y, w = (np.asarray(data[k], float)[order] for k in ("x", "y", "weights"))
    held = np.isin(order, data["test_ids"])
    train, test = np.flatnonzero(~held), np.flatnonzero(held)
    rows = matrix(x, x, kernel, True)
    key, candidates = f"reg__{parameter}", data[parameter]
    pipe = api("Pipeline", steps=[("reg", api(model_name, kernel=kernel))])
    search = api("GridSearchCV", estimator=pipe, param_grid={key: candidates},
                 cv=[(train, test)]).fit(rows, y, reg__sample_weight=w)
    saved = pickle.loads(pickle.dumps(search))
    fit = matrix(x[train], x[train], kernel, True)
    valid = matrix(x[test], x[train], kernel, True)
    fields, scores = {}, []
    for value in candidates:
        model = api(model_name, kernel=kernel, **{parameter: value}).fit(fit, y[train], sample_weight=w[train])
        item = trace(api, model, x[train], y[train], w[train], x[test], valid)
        # Only the step receives weights. Independent validation uses
        # the two held-out residuals, before either row enters the refit.
        residual = y[test] - model.predict(valid)
        scores.append(1 - residual @ residual / np.square(y[test] - y[test].mean()).sum())
        item["R²"] = saved.cv_results_["split0_test_score"][len(scores) - 1]
        fields.update({f"{symbol} {value} · {k}": v for k, v in item.items()})
    winner = saved.best_estimator_.named_steps["reg"]
    result = trace(api, winner, x, y, w, x[test], rows[test])
    for obj in search, saved:
        np.testing.assert_equal(obj.cv_results_["params"], [{key: v} for v in candidates])
        np.testing.assert_array_equal(obj.cv_results_["split0_test_score"], scores)
        np.testing.assert_array_equal(obj.cv_results_["mean_test_score"], scores)
        np.testing.assert_equal(obj.best_index_, int(np.argmax(scores)))
        np.testing.assert_equal(obj.best_params_[key], candidates[obj.best_index_])
        np.testing.assert_equal(getattr(winner, parameter), obj.best_params_[key])
        np.testing.assert_equal(obj.best_score_, max(scores))
        np.testing.assert_array_equal(obj.predict(rows[test]), winner.predict(rows[test]))
    fields[f"Selected {symbol}"] = getattr(winner, parameter)
    fields["Best score"] = saved.best_score_
    fields.update({f"Refit · {k}": v for k, v in result.items()})
    return fields


def responses(api, data, tol, model_name=MODEL):
    fields = {}
    parameter, symbol = ("nu", "ν") if model_name == NU_MODEL else ("epsilon", "ε")
    if "test_ids" in data:
        for pos, order in data["orders"].items():
            result = grid(api, data, order, model_name, parameter, symbol)
            fields.update({f"{pos} · {k}": v for k, v in result.items()})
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
        for value in data[parameter] if parameter in data else [options[parameter]]:
            model = api(model_name, **{**options, parameter: value})
            model.fit(rows, y, sample_weight=w if "weights" in data else None)
            saved = pickle.loads(pickle.dumps(model))
            args = x, y, w, query, inputs
            result = trace(api, saved, *args, direct=True, tol=tol)
            np.testing.assert_equal(result, trace(api, model, *args, direct=True, tol=tol))
            prefix = f"{name} · {symbol} {value}" if parameter in data else name
            fields.update({f"{prefix} · {k}": v for k, v in result.items()})
    return list(fields), list(fields.values())
