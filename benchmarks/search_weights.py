"""Hold the scikit-learn estimators fixed. Compare only the outer searches."""
from fractions import Fraction
from functools import partial
import pickle

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import Pipeline


MODELS = ("GridSearchCV", "RandomizedSearchCV")
VOTES = "move sample_weight to a step → reload → scores, selected constant and priors"
READINGS = "change COO storage width → reload → scores, selected α, margins and labels"
DIFFERENCE = ("Two uint8 readings of 150 sum to 300 in the Rust binding and wrap to 44 "
              "in the reference. The gap of 990000 is between selected penalties. "
              "Both searches agree when the same entries start as float64.")


def cases():
    for name in MODELS:
        random = name == "RandomizedSearchCV"
        # Seed 23 draws positions 1, 0 from three and 1, 0, 2 from four.
        # The grid deliberately visits the same settings in a different order.
        common = dict(search=name, fold_ids=[0, 0, 0, 1, 1, 1])
        votes = dict(**common, estimator="sklearn.dummy.DummyClassifier",
                     x=[[1]] * 6, y=[0, 0, 1] * 2, weights=[1, 1, 5] * 2,
                     options=dict(n_iter=2, random_state=23) if random else {},
                     space=[{"constant": [0, 1]}] + ([{"strategy": ["prior"]}] if random else []),
                     order=[1, 0] if random else [0, 1], routes=["sample_weight", "guess__sample_weight"])
        yield name, "ordinary", votes, VOTES, 0., None
        readings = [30, 30, 90, 30, 30, 150]
        data = dict(**common, estimator="sklearn.linear_model.RidgeClassifier",
                    x=[[row, 0, value] for row, value in enumerate(readings) for _ in range(2)],
                    shape=[6, 1], storage=["uint8", "float64"], query=[[60], [180], [300]],
                    y=[0, 1] * 3, weights=[1, 2, 3] * 2,
                    options=dict(n_iter=3, random_state=23) if random else {},
                    space=[{"alpha": [1, 10000, 1000000] + ([10] if random else [])}],
                    order=[10000, 1, 1000000] if random else [1, 10000, 1000000])
        yield name, "difficult", data, READINGS, 1e-12, DIFFERENCE
        yield name, "invalid", dict(votes, weights=[1, 2], routes=["sample_weight"]), None, 0., None


def fit_call(api, data, mode):
    """Build every input, including duplicate coordinates, before calling fit."""
    route = "sample_weight"
    prefix = ""
    if "storage" in data:
        rows, columns, values = zip(*data["x"], strict=True)
        # Build both COO variants from the original triples. Converting an
        # existing sparse matrix can combine entries before the measured call.
        x = coo_matrix((np.asarray(values, dtype=mode), (rows, columns)), shape=data["shape"])
        estimator = RidgeClassifier()
    else:
        x = np.asarray(data["x"])
        estimator = DummyClassifier(strategy="constant")
        route = mode
        if route == "guess__sample_weight":
            prefix = "guess__"
            estimator = Pipeline([("guess", estimator)])
    space = [{prefix + k: v for k, v in block.items()} for block in data["space"]]
    folds = np.asarray(data["fold_ids"])
    splits = [(np.flatnonzero(folds != i), np.flatnonzero(folds == i)) for i in range(2)]
    key = "param_grid" if data["search"] == "GridSearchCV" else "param_distributions"
    options = {} if api.rust else {"error_score": "raise"}
    search = api(data["search"], estimator=estimator, cv=splits,
                 **{key: space}, **data["options"], **options)
    return partial(search.fit, x, np.asarray(data["y"]), **{route: np.asarray(data["weights"])})


def exact(data, *, wrap):
    """Solve the weighted one-feature ridge problem before any floating conversion."""
    x = [0] * len(data["y"])
    for row, col, value in data["x"]:
        if col != 0 or not 0 <= value <= 255:
            raise ValueError("expected one column of byte readings")
        x[row] += value
    if wrap:
        x = [v % 256 for v in x]
    y, weights = data["y"], data["weights"]

    def margin(train, alpha):
        mass = sum(weights[i] for i in train)
        mean = Fraction(sum(weights[i] * x[i] for i in train), mass)
        target = Fraction(sum(weights[i] * (2*y[i] - 1) for i in train), mass)
        cov = sum(weights[i] * (x[i] - mean) * (2*y[i] - 1) for i in train)
        var = sum(weights[i] * (x[i] - mean)**2 for i in train)
        return lambda reading: target + (reading - mean) * cov / (var + alpha)

    halves = [[i for i, f in enumerate(data["fold_ids"]) if f == fold] for fold in (0, 1)]
    scores = []
    for alpha in data["order"]:
        pair = []
        for test, train in (halves, halves[::-1]):
            predict = margin(train, alpha)
            hits = sum(weights[i] for i in test if (predict(x[i]) > 0) == y[i])
            pair.append(Fraction(hits, sum(weights[i] for i in test)))
        scores.append(pair)
    means = [sum(pair) / 2 for pair in scores]
    best = means.index(max(means))
    alpha = data["order"][best]
    fit = margin(range(len(y)), alpha)
    return scores, alpha, [fit(q) for q, in data["query"]]


def responses(api, data, tolerance):
    labels, values = [], []
    sparse = "storage" in data
    for mode in data["storage"] if sparse else data["routes"]:
        call = fit_call(api, data, mode)
        fitted = call()
        saved = pickle.loads(pickle.dumps(fitted))
        result = saved.cv_results_
        key = "alpha" if sparse else mode.replace("sample_weight", "constant")
        if result["params"] != [{key: value} for value in data["order"]]:
            raise ValueError("unexpected search candidate or draw order")
        np.testing.assert_array_equal(result["param_" + key], data["order"])
        np.testing.assert_equal(saved.best_params_, result["params"][saved.best_index_])
        np.testing.assert_equal(saved.best_score_, result["mean_test_score"][saved.best_index_])

        def record(title, value):
            labels.append(f"{mode} · {title}")
            values.append(value)

        for i, value in enumerate(data["order"]):
            candidate = f"{'α' if sparse else 'Constant'} {value}"
            for title, column in [("Fold 1", "split0"), ("Fold 2", "split1"),
                                  ("Mean", "mean"), ("Rank", "rank")]:
                record(f"{candidate} · {title}", result[f"{column}_test_score"][i])
        record("Selected α" if sparse else "Selected constant", saved.best_params_[key])
        record("Best score", saved.best_score_)
        if sparse:
            query = data["query"]
            margins, predictions = saved.decision_function(query), saved.predict(query)
            np.testing.assert_array_equal(margins, fitted.decision_function(query))
            np.testing.assert_array_equal(predictions, fitted.predict(query))
            # A known penalty gap cannot excuse an unrelated change in a
            # fold or a wrong prediction in the non-overflowing control.
            scores, alpha, expected = exact(data, wrap=not api.rust and mode == "uint8")
            for i, fold in enumerate(zip(*scores, strict=True)):
                np.testing.assert_array_equal(result[f"split{i}_test_score"], list(map(float, fold)))
            np.testing.assert_equal(saved.best_params_[key], alpha)
            np.testing.assert_allclose(margins, list(map(float, expected)), atol=tolerance, rtol=0)
            np.testing.assert_array_equal(predictions, [v > 0 for v in expected])
            for (x,), margin, label in zip(query, margins, predictions, strict=True):
                record(f"Reading {x} · Margin", margin)
                record(f"Reading {x} · Label", label)
        else:
            model = saved.best_estimator_
            if mode == "guess__sample_weight":
                model = model.named_steps["guess"]
            for label, prior in zip(model.classes_, model.class_prior_, strict=True):
                record(f"Prior {label}", prior)
            record("Later score", saved.score(data["x"], data["y"]))
    return labels, values
