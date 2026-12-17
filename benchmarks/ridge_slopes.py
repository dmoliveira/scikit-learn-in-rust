"""Can the refitted labels hide a different RidgeClassifierCV penalty?"""
from fractions import Fraction
import pickle

import numpy as np
from scipy.sparse import csr_matrix


OPERATION = "score two penalties → reload → selected α, slopes and refit labels"


def cases():
    common = dict(x=[[-1], [0], [-1], [1], [2], [1], [-1]], y=[3, 41, 97, 41, 3, 3, 97],
                  weights=[1] * 7, layouts=["dense", "CSR"],
                  options=dict(alphas=[1, 2], fit_intercept=False, cv=[([0, 1, 2, 3, 4], [5, 6])]))
    yield "ordinary", dict(common, weights=[1, 1, 1, 1, 2, 1, 1])
    yield "difficult", common
    yield "invalid", dict(common, x=[[-1], [None], *common["x"][2:]], layouts=["dense"],
                          one_shot=True)


def exact(data, train, test, alpha):
    """Group weighted readings by label. Only the final division needs fractions."""
    x = [value for value, in data["x"]]
    y, w = data["y"], data["weights"]
    classes = sorted(set(y))
    totals = [sum(w[i] * x[i] for i in train if y[i] == c) for c in classes]
    energy = sum(w[i] * x[i]**2 for i in train)
    slopes = [Fraction(2*t - sum(totals), energy + alpha) for t in totals]
    labels = [classes[max(range(len(classes)), key=lambda j: slopes[j] * x[i])] for i in test]
    return slopes, labels


def responses(api, data, tolerance):
    names, values = [], []
    options = data["options"]
    (train, test), = options["cv"]
    y = np.asarray(data["y"])
    w = np.asarray(data["weights"], dtype=float)
    for layout in data["layouts"]:
        x = np.asarray(data["x"], dtype=float)
        if layout == "CSR":
            x = csr_matrix(x)

        def fit(alphas):
            model = api("RidgeClassifierCV", **dict(options, alphas=alphas))
            return model.fit(x, y, sample_weight=w)

        def record(name, value):
            names.append(f"{layout} · {name}")
            values.append(value)

        def trace(prefix, model, rows, alpha):
            slopes, labels = exact(data, rows, test, alpha)
            predicted = model.predict(x[test])
            np.testing.assert_array_equal(model.classes_, np.unique(y))
            # On these small integer inputs the Rust sums and denominator
            # are exact. Check the rounded ratios even if the labels agree.
            expected = list(map(float, slopes))
            if api.rust:
                np.testing.assert_array_equal(model.coef_[:, 0], expected)
            else:
                np.testing.assert_allclose(model.coef_[:, 0], expected, atol=tolerance, rtol=0)
            if slopes[0] == slopes[1]:
                np.testing.assert_equal(model.coef_[0, 0], model.coef_[1, 0])
            np.testing.assert_array_equal(predicted, labels)
            for c, slope in zip(model.classes_, model.coef_[:, 0], strict=True):
                record(f"{prefix} · Slope {c}", slope)
            for i, label in zip(test, predicted, strict=True):
                record(f"{prefix} · Label at {data['x'][i][0]}", label)
            return predicted

        # The reference exposes only the winning score. Repeat each α alone.
        # A separate RidgeClassifier on the training rows explains that score;
        # the seven-row refit cannot tell us who won on the held-out rows.
        scores = []
        for alpha in options["alphas"]:
            score = fit([alpha]).best_score_
            line = api("RidgeClassifier", alpha=alpha, fit_intercept=options["fit_intercept"])
            line.fit(x[train], y[train], sample_weight=w[train])
            predicted = trace(f"α {alpha}", line, train, alpha)
            np.testing.assert_equal(score, np.average(predicted == y[test], weights=w[test]))
            record(f"α {alpha} · Accuracy", score)
            scores.append(score)
        fitted = fit(options["alphas"])
        saved = pickle.loads(pickle.dumps(fitted))
        for model in fitted, saved:
            np.testing.assert_equal(model.alpha_, options["alphas"][np.argmax(scores)])
            np.testing.assert_equal(model.best_score_, max(scores))
            if api.rust:
                np.testing.assert_array_equal(model.scores_[:, 0], scores)
        record("Selected α", saved.alpha_)
        record("Best score", saved.best_score_)
        labels = trace("Refit", saved, range(len(y)), int(saved.alpha_))
        np.testing.assert_array_equal(labels, fitted.predict(x[test]))
        np.testing.assert_array_equal(saved.coef_, fitted.coef_)
    return names, values
