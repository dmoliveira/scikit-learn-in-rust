"""Which ridge decisions change because of a fold, and which because of rounding?"""
from fractions import Fraction

import numpy as np
from sklearn.model_selection import KFold


def fixture():
    return dict(x=[[1], [1], [2], [2], [3], [3]], y=[3, 3, 41, 41, 3, 3],
                query=[[1], [2], [3], [4]], folds=[0, 0, 1, 1, 2, 2],
                encoder=dict(smooth=0., target_type="binary"),
                alphas=["0.5", "0.99999999", "0.9999999999999999", "1",
                        "1.0000000000000002", "1.00000001", "2"])


def exact_features(data):
    """Unsmoothed means, using the eligible global mean for an absent level."""
    positive = max(data["y"])
    rows = list(zip(data["x"], data["y"], data["folds"], strict=True))

    def encode(x, exclude=None):
        eligible = [(v, y) for v, y, fold in rows if fold != exclude]
        labels = [y for v, y in eligible if v == x] or [y for _, y in eligible]
        return Fraction(labels.count(positive), len(labels))

    return ([encode(x, fold) for x, _, fold in rows],
            [encode(x) for x in data["x"]], [encode(x) for x in data["query"]])


def exact_line(train, y, query, alpha):
    """Solve the one-feature problem for the actual binary64 input penalty."""
    z = [Fraction(1 if label == max(y) else -1) for label in y]
    x_mean, y_mean = sum(train) / len(train), sum(z) / len(z)
    cov = sum((x - x_mean) * (t - y_mean) for x, t in zip(train, z, strict=True))
    slope = cov / (sum((x - x_mean)**2 for x in train) + Fraction(float(alpha)))
    offset = y_mean - slope * x_mean
    return [slope, offset, *(slope * x + offset for x in query)]


def responses(api, data, tolerance):
    """Check both the real pipeline and a deliberately leaky shortcut."""
    x, q = (np.asarray(data[key], dtype=float) for key in ("x", "query"))
    y = np.asarray(data["y"])
    classes = np.unique(y)

    def encoder():
        return api("TargetEncoder", cv=KFold(3), **data["encoder"])

    enc = encoder()
    cross = enc.fit_transform(x, y)
    full, query = enc.transform(x), enc.transform(q)
    exact_cross, exact_full, exact_query = exact_features(data)
    labels, values = [], []
    for title, block, expected in [("Cross-fit training", cross, exact_cross),
                                   ("Full training", full, exact_full),
                                   ("Query", query, exact_query)]:
        target = np.asarray(expected, dtype=float)[:, None]
        if title == "Query":
            # The unseen fourth level defaults to 1/3. A running mean and
            # a sum followed by division can round to adjacent floats.
            np.testing.assert_array_max_ulp(block[-1:], target[-1:], maxulp=1)
            np.testing.assert_array_equal(block[:-1], target[:-1])
        else:
            np.testing.assert_array_equal(block, target)
        labels.extend(f"{title} · row {i+1}" for i in range(len(block)))
        values.extend(block[:, 0])

    for key in data["alphas"]:
        alpha = float(key)
        pipe = api("Pipeline", steps=[("encode", encoder()), ("ridge", api("RidgeClassifier", alpha=alpha))])
        pipe.fit(x, y)
        np.testing.assert_array_equal(pipe.named_steps["encode"].transform(q), query)
        for title, train, exact in [("Cross-fit", cross, exact_cross), ("Full", full, exact_full)]:
            separate = api("RidgeClassifier", alpha=alpha).fit(train, y)
            fit = pipe.named_steps["ridge"] if title == "Cross-fit" else separate
            model, test = (pipe, q) if title == "Cross-fit" else (separate, query)
            scores = model.decision_function(test)
            predicted = model.predict(test)
            np.testing.assert_array_equal(fit.classes_, classes)
            np.testing.assert_array_equal(predicted, classes[(scores > 0).astype(int)])
            shared = np.asarray(exact_query, dtype=float)[:, None]
            np.testing.assert_array_equal(predicted, fit.predict(shared))
            if title == "Cross-fit":
                # The full encoder has already seen y. Refitting the classifier
                # on those values instead would reverse the sign of the slope.
                np.testing.assert_array_equal(scores, separate.decision_function(query))
                np.testing.assert_array_equal(predicted, separate.predict(query))
            line = [fit.coef_.item(), fit.intercept_.item(), *scores]
            oracle = exact_line(exact, data["y"], exact_query, alpha)
            np.testing.assert_allclose(line, np.asarray(oracle, dtype=float), rtol=0, atol=tolerance)
            flags = predicted == classes[1]
            for level, margin, flag, score in zip(exact_query, oracle[2:], flags, scores, strict=True):
                near = (title == "Cross-fit" and level == 0 and abs(alpha-1) <= np.spacing(1.)
                        and abs(score) <= 4 * np.spacing(1.))
                if flag != (margin > 0) and not near:
                    raise AssertionError(f"wrong winner away from the tie: {title}, α={key}")
            prefix = f"α {key} · {title} · "
            labels.extend(prefix + field for field in (
                "Slope", "Intercept", *(f"Margin {i+1}" for i in range(len(q))),
                *(f"Predict 41 · query {i+1}" for i in range(len(q)))))
            values.extend([*line, *flags])
    return labels, values


if __name__ == "__main__":
    case = fixture()
    cross, full, query = exact_features(case)
    for key in case["alphas"]:
        for name, train in (("Cross-fit", cross), ("Full", full)):
            slope, intercept, *scores = exact_line(train, case["y"], query, key)
            print(key, name, "slope", slope, "intercept", intercept,
                  "labels", [41 if score > 0 else 3 for score in scores])
