"""One input and one bias: which part of a saved optimizer changes the answer?"""
from functools import partial
import pickle
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.exceptions import ConvergenceWarning


MODELS = ("MLPClassifier", "MLPRegressor")
MOMENTUM = "fit → reload → compare partial_fit with warm fit on the same rows"
ADAM = "weighted Adam partial_fit → reload → weighted update → labels and probabilities"
VALIDATION = "validation fit → reload → warm fit → scores and selected bias"
SELECTION = ("The two new validation scores are both below the previous best. Rust restores "
             "the best epoch of this call; scikit-learn 1.10.0 returns its last weights. "
             "Each engine makes the same selection without reloading.")


def cases():
    for name in MODELS:
        classifier = name == "MLPClassifier"
        options = dict(hidden_layer_sizes=[], random_state=42, alpha=0, shuffle=False)
        sgd = dict(options, solver="sgd", warm_start=True, max_iter=1, learning_rate_init=1,
                   momentum=.5, nesterovs_momentum=False)
        yield name, "ordinary", dict(
            estimator=name, x=[[-1], [1]] if classifier else [[0], [0]],
            y=[7, 41] if classifier else [2, 2], query=[[-1], [1]] if classifier else [[0]],
            options=sgd, calls=["partial_fit", "fit"]
        ), MOMENTUM, None
        adam = dict(
            estimator=name, csr=True, x=[[-1], [1]], y=[7, 41] if classifier else [1, -1],
            weights=[1, 3], options=dict(options, solver="adam", learning_rate_init=.125,
                                         batch_size=2, beta_1=.75, beta_2=.875, epsilon=.0001)
        )
        if classifier:
            yield name, "difficult", dict(
                adam, query=[[-1], [0], [5]], calls=["partial_fit"],
                update=dict(x=[[0], [2]], y=[7, 41], weights=[2, .5])
            ), ADAM, None
        else:
            yield name, "difficult", dict(
                estimator=name, x=[[0]] * 4, y=[0] * 4, query=[[0]], calls=["fit"],
                options=dict(sgd, max_iter=2, momentum=0, learning_rate_init=.5,
                             early_stopping=True, validation_fraction=.5),
                update=dict(x=[[0]] * 4, y=[4, -1, 4, 1])
            ), VALIDATION, SELECTION
        update = (dict(x=[[0], [2]], y=[7, 99]) if classifier
                  else dict(x=[[0, 0], [2, 0]], y=[1, -1]))
        yield name, "invalid", dict(adam, update=update), None, None


def rows(data, x):
    return csr_matrix(x, dtype=float) if data.get("csr") else np.asarray(x, dtype=float)


def train(api, data):
    model = api(data["estimator"], **data["options"])
    x, y = rows(data, data["x"]), np.asarray(data["y"])
    if "weights" in data:
        classes = {"classes": np.unique(y)} if data["estimator"] == "MLPClassifier" else {}
        return model.partial_fit(x, y, sample_weight=data["weights"], **classes)
    return model.fit(x, y)


def next_call(model, data, method):
    batch = data.get("update", data)
    return partial(getattr(model, method), rows(data, batch["x"]), np.asarray(batch["y"]),
                   sample_weight=batch.get("weights"))


def invalid_call(api, data):
    return next_call(pickle.loads(pickle.dumps(train(api, data))), data, "partial_fit")


def snapshot(model, query):
    """Copy scalars now: a later call can update the original arrays in place."""
    result = {"Samples": model.t_, "Weight": model.coefs_[0].item(),
              "Bias": model.intercepts_[0].item(), "Last loss": model.loss_}
    if model.validation_scores_ is not None:
        for i, score in enumerate(model.validation_scores_[-model.n_iter_:], 1):
            result[f"Validation {i}"] = score
    predictions = model.predict(query)
    if not hasattr(model, "classes_"):
        result["Prediction"] = predictions.item()
        return result
    np.testing.assert_array_equal(model.classes_, [7, 41])
    result.update({"Class 1": model.classes_[0], "Class 2": model.classes_[1]})
    for i, (label, p) in enumerate(zip(predictions, model.predict_proba(query), strict=True), 1):
        result[f"query {i} · Label"] = label
        result[f"query {i} · P(7)"], result[f"query {i} · P(41)"] = p
    return result


def check_validation(rust, first, refit, tolerance):
    # One unused weight draw precedes the bias. Seed 42 holds out indices
    # 1 and 3 both times. On the second split, R² = -bias² for [-1, 1].
    initial = np.random.RandomState(42).uniform(-np.sqrt(3.), np.sqrt(3.), 2)[1]
    after_one, after_two = 2 + initial / 4, 3 + initial / 8
    selected = after_one if rust else after_two
    for result, expected in [
        (first, [4, initial/2, initial**2/8, 0., 0., initial/2]),
        (refit, [8, selected, (4 - after_one)**2 / 2, -after_one**2, -after_two**2, selected]),
    ]:
        fields = ["Samples", "Bias", "Last loss", "Validation 1", "Validation 2", "Prediction"]
        np.testing.assert_allclose([result[k] for k in fields], expected, rtol=0, atol=tolerance)
    np.testing.assert_equal(first["Weight"], refit["Weight"])


def responses(api, data, tolerance):
    query = rows(data, data["query"])
    # The exact epoch budget is the intervention, not a convergence test.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Stochastic Optimizer: Maximum iterations",
                                category=ConvergenceWarning)
        model = train(api, data)
        saved = pickle.dumps(model)
        first = snapshot(model, query)
        stages = {"Saved": first}
        for method in data["calls"]:
            resumed = pickle.loads(saved)
            np.testing.assert_equal(snapshot(resumed, query), first)
            current = snapshot(next_call(resumed, data, method)(), query)
            live = snapshot(next_call(train(api, data), data, method)(), query)
            np.testing.assert_equal(current, live)
            if data["options"].get("early_stopping"):
                check_validation(api.rust, first, current, tolerance)
            stages[method] = current
    names, values = [], []
    for stage, result in stages.items():
        for key, value in result.items():
            names.append(f"{stage} · {key}")
            values.append(value)
    return names, values
