"""Which one-hot queries can change class without changing a single fold score?"""
from fractions import Fraction
from functools import partial
import pickle

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold


MODELS = ("LinearSVC", "LinearSVR")
LOSSES = ("epsilon_insensitive", "squared_epsilon_insensitive")
REFERENCE = dict(random_state=42, dual=True)
CLASSIFY = "weighted fit → reload → classes, predict, decision_function"
REGRESS = "weighted fit → reload → compare slopes and predictions for both ε losses"
BOUNDARY = "one-hot → weighted hinge grid → reload → fold scores, coefficients, margins and labels"


def cases():
    common = dict(fit_intercept=False)
    opts = dict(common, dual=True, class_weight="balanced")
    yield "LinearSVC", "ordinary", dict(
        x=[[-1], [2], [16]], y=[7, 41, 7], weights=[1, 3, 0], query=[[-1], [0], [1]],
        options=dict(opts, loss="hinge", C=.0625), reference=REFERENCE), CLASSIFY
    eye = np.eye(6, dtype=int).tolist()
    yield "LinearSVC", "difficult", dict(
        x=eye, y=[9, 9, 9, 6, 6, 2], weights=[0, 1, 2, 3, 4, 5], csr=True, query=eye,
        options=dict(opts, loss="squared_hinge", C=.125), reference=REFERENCE), CLASSIFY
    active = dict(x=[[1]], y=[2], weights=[.25], query=[[-2], [0], [2]],
                  options=dict(common, epsilon=.5, C=2), reference=REFERENCE, losses=LOSSES)
    yield "LinearSVR", "ordinary", active, REGRESS
    yield "LinearSVR", "difficult", dict(
        active, csr=True, x=[[1], [2.**550]], y=[2, -7], weights=[.25, 0]), REGRESS
    for name in MODELS:
        yield name, "invalid", dict(estimator=name, csr=True, x=[[-1], [1]], y=[7, 41],
                                    weights=[0, 0], options=common, reference=REFERENCE), None


def estimator(api, name, data, **changes):
    # The Rust solvers shuffle active coordinates from seed zero. liblinear
    # has its own draw order; pin that separately and request the dual.
    reference = {} if api.rust else data["reference"]
    return api(name, **{**data["options"], **reference, **changes})


def fit_call(model, data):
    make = csr_matrix if data.get("csr") else np.asarray
    return partial(model.fit, make(data["x"], dtype=float), np.asarray(data["y"]),
                   sample_weight=np.asarray(data["weights"], dtype=float))


def responses(api, name, data):
    query = np.asarray(data["query"], dtype=float)
    inputs = csr_matrix(query) if data.get("csr") else query
    values = []
    if name == "LinearSVR" and tuple(data["losses"]) != LOSSES:
        raise ValueError("unexpected regression loss order")
    losses = data["losses"] if name == "LinearSVR" else [data["options"]["loss"]]
    for loss in losses:
        model = fit_call(estimator(api, name, data, loss=loss), data)()
        saved = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(saved.coef_, model.coef_)
        np.testing.assert_array_equal(saved.intercept_, model.intercept_)
        predicted = saved.predict(inputs)
        np.testing.assert_array_equal(predicted, model.predict(inputs))
        if name == "LinearSVC":
            scores = saved.decision_function(inputs)
            np.testing.assert_array_equal(scores, model.decision_function(inputs))
            classes = saved.classes_
            np.testing.assert_array_equal(classes, model.classes_)
            return [classes, predicted, scores]
        values.extend((saved.coef_, predicted))
    return values


def fixture():
    rng = np.random.Generator(np.random.PCG64(164))
    hue = np.arange(150) % 2
    tone = np.array(["dark", "medium", "light"])[rng.integers(3, size=len(hue))]
    x = np.column_stack((np.array(["sky", "ash"])[hue], tone))
    hue[::7] = 1 - hue[::7]
    y = np.array(["sky", "ash"])[hue]
    weights = rng.integers(1, 9, len(y)) / 4
    weights[1::9] = 0.
    fold_ids = np.empty(len(y), dtype=int)
    for i, (_, test) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(x, y)):
        fold_ids[test] = i
    return dict(x=x.tolist(), y=y.tolist(), weights=weights.tolist(), fold_ids=fold_ids.tolist(),
                query=[["sky", "dark"], ["missing", "light"], ["ash", "missing"],
                       ["unknown", "new"], ["unknown", "dark"], ["ash", "dark"], ["missing", "dark"]],
                encoder=dict(categories=[["sky", "ash", "missing"],
                                         ["light", "dark", "medium", "missing"]],
                             handle_unknown="ignore", sparse_output=True),
                options=dict(dual=True, class_weight="balanced", fit_intercept=True,
                             loss="hinge", max_iter=30_000),
                reference=REFERENCE, penalties=[.025, .1, .4], tolerances=["1e-4", "1e-9"])


def certify(data):
    """Check that [1, -1, 0, …, 0] and bias 0 minimize the full hinge objective."""
    rows = list(zip(data["x"], data["y"], map(Fraction, data["weights"]), strict=True))
    mass = {c: sum(w for _, y, w in rows if y == c) for c in ("ash", "sky")}
    tones = ("light", "dark", "medium")
    if any(h not in mass or t not in tones or y not in mass or w < 0 for (h, t), y, w in rows):
        raise ValueError("unexpected training group, label or weight")
    cost = {c: Fraction(data["penalties"][0]) * sum(mass.values()) / (2*m) for c, m in mass.items()}
    # Wrong labels are inside the hinge and spend their full cost. Correct
    # ones lie at the kink; each group can spend enough to leave 1/3 net.
    # Across tones this gives +1 and -1; each tone and the bias cancel.
    for hue in mass:
        for tone in tones:
            net = sum(w * cost[y] * (1 if hue == y else -1)
                      for x, y, w in rows if x == [hue, tone])
            if net < Fraction(1, 3):
                raise ValueError(f"insufficient hinge mass for {hue}, {tone}")


def pipeline(api, data):
    certify(data)
    x, y, query = (np.asarray(data[key]) for key in ("x", "y", "query"))
    folds = np.asarray(data["fold_ids"])
    splits = [(np.flatnonzero(folds != i), np.flatnonzero(folds == i)) for i in range(3)]
    categories = data["encoder"]["categories"]
    columns = [f"{key}_{s}" for key, levels in zip(["hue", "tone"], categories, strict=True)
               for s in levels]
    expected = np.asarray([[v == s for v, levels in zip(row, categories, strict=True)
                            for s in levels] for row in query], dtype=float)
    sparse = csr_matrix(expected)
    labels, values = [], []
    for key in data["tolerances"]:
        tol = float(key)
        features = api("Pipeline", steps=[("kind", api("OneHotEncoder", **data["encoder"]))])
        svm = estimator(api, "LinearSVC", data, tol=tol)
        pipe = api("Pipeline", steps=[("features", features), ("svm", svm)])
        # Use the same scikit-learn search and exact training indices for
        # both engines. Fit weights are sliced; test accuracy is unweighted.
        grid = GridSearchCV(pipe, {"svm__C": data["penalties"]}, cv=splits, error_score="raise")
        grid.fit(x, y, svm__sample_weight=np.asarray(data["weights"]))
        saved = pickle.loads(pickle.dumps(grid))
        steps = saved.best_estimator_.named_steps
        block = steps["features"].transform(query)
        if getattr(block, "format", None) != "csr":
            raise ValueError("expected sparse one-hot queries")
        np.testing.assert_array_equal(steps["features"].get_feature_names_out(["hue", "tone"]), columns)
        for field in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(getattr(block, field), getattr(sparse, field))
        np.testing.assert_equal(block.shape, expected.shape)
        fitted = steps["svm"]
        np.testing.assert_array_equal(fitted.classes_, ["ash", "sky"])
        margins = saved.decision_function(query)
        predictions = saved.predict(query)
        np.testing.assert_array_equal(margins, grid.decision_function(query))
        np.testing.assert_array_equal(predictions, grid.predict(query))
        np.testing.assert_array_equal(margins, fitted.decision_function(expected))
        np.testing.assert_array_equal(predictions, np.where(margins > 0, "sky", "ash"))
        plane = np.r_[fitted.intercept_, fitted.coef_[0]]
        np.testing.assert_array_equal(plane[[3, 7]], 0)  # Declared but unseen columns.
        np.testing.assert_allclose(plane, [0, 1, -1, 0, 0, 0, 0, 0], atol=tol, rtol=0)
        np.testing.assert_allclose(margins, expected[:, 0] - expected[:, 1], atol=tol, rtol=0)
        prefix = f"tol {key} · "
        for i, (_, test) in enumerate(splits):
            scores = saved.cv_results_[f"split{i}_test_score"]
            np.testing.assert_array_equal(scores, np.mean(x[test, 0] == y[test]))
            labels.extend(f"{prefix}Fold {i+1} · C {c}" for c in data["penalties"])
            values.extend(scores)
        selected = saved.best_params_["svm__C"]
        np.testing.assert_equal(selected, data["penalties"][0])
        labels.extend(prefix + title for title in ["Selected C", "Bias", *columns])
        values.extend([selected, *plane])
        for i, (score, label) in enumerate(zip(margins, predictions, strict=True), 1):
            labels.extend([f"{prefix}Margin · query {i}", f"{prefix}Predict sky · query {i}"])
            values.extend([score, int(label == "sky")])
    return labels, values
