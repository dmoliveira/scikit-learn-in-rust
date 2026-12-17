"""Compare fitted estimators' public R² with exact two-row scores. Requires full."""
from fractions import Fraction
from inspect import signature
from math import isclose

import numpy as np

import sklearn_rust as sk


WEIGHTED = """
TransformedTargetRegressor AdaBoostRegressor BaggingRegressor ExtraTreesRegressor
GradientBoostingRegressor HistGradientBoostingRegressor RandomForestRegressor
StackingRegressor VotingRegressor GaussianProcessRegressor IsotonicRegression
ARDRegression BayesianRidge ElasticNet ElasticNetCV HuberRegressor Lars LarsCV
Lasso LassoCV LassoLars LassoLarsCV LassoLarsIC LinearRegression MultiTaskElasticNet
MultiTaskElasticNetCV MultiTaskLasso MultiTaskLassoCV OrthogonalMatchingPursuit
OrthogonalMatchingPursuitCV QuantileRegressor RANSACRegressor Ridge RidgeCV
SGDRegressor TheilSenRegressor MultiOutputRegressor RegressorChain
KNeighborsRegressor RadiusNeighborsRegressor MLPRegressor LinearSVR NuSVR SVR
DecisionTreeRegressor ExtraTreeRegressor
""".split()
UNWEIGHTED = ["KernelRidge", "CCA", "PLSCanonical", "PLSRegression"]
MULTIPLE = UNWEIGHTED + [
    "MultiOutputRegressor", "RegressorChain", "RidgeCV", "MultiTaskElasticNet",
    "MultiTaskLasso", "MultiTaskLassoCV", "MultiTaskElasticNetCV",
]


def fitted(name, width=None):
    model = getattr(sk, name)
    params = signature(model).parameters
    opts = {k: v for k, v in (("random_state", 42), ("n_estimators", 5)) if k in params}
    if "estimators" in params:
        opts["estimators"] = [("slope", sk.LinearRegression())]
    if name == "RegressorChain":
        opts["base_estimator"] = sk.LinearRegression()
    if name == "MultiOutputRegressor":
        opts["estimator"] = sk.LinearRegression()
    if name == "MLPRegressor":
        opts.update(hidden_layer_sizes=(), max_iter=4)
    if name == "QuantileRegressor":
        opts["alpha"] = .01
    if "n_components" in params:
        opts["n_components"] = 1
    t = np.linspace(-3., 3., 48)
    x, y = t[:, None], 2*t + np.sin(2*t)/4
    if name == "IsotonicRegression":
        x = t
    if name == "OrthogonalMatchingPursuitCV":
        x = np.column_stack([t, t**2])
    if width is not None:
        y = np.repeat(y[:, None], width, axis=1)
    elif name.startswith("MultiTask") or name in ("RegressorChain", "MultiOutputRegressor", "KernelRidge"):
        y = np.column_stack([y, -y/2])
    return model(**opts).fit(x, y), x[[2, -3]]


def exact(truth, prediction, weights):
    a, b = map(Fraction, weights)
    scores = []
    for y, p in zip(truth.reshape(2, -1).T, prediction.reshape(2, -1).T, strict=True):
        u, v = map(Fraction, y)
        x, z = map(Fraction, p)
        loss = a*(u-x)**2 + b*(v-z)**2
        scatter = a*b*(v-u)**2 / (a+b)
        scores.append(1 - loss / scatter if scatter else int(loss == 0))
    return float(sum(scores) / len(scores))


def repeated():
    # Pick the scale from the actual predictions: scatter = delta²/2
    # gives individual R² near -1.11e308. Even two copies overflow a sum.
    checks = failures = 0
    affected = set()
    for name in MULTIPLE:
        for width in (2, 3, 5, 11):
            model, query = fitted(name, width)
            pred = model.predict(query)
            assert pred.shape == (2, width)
            y = np.zeros_like(pred)
            y[1] = np.ldexp(1.8*np.hypot(pred[0], pred[1]), -512)
            assert np.all(y[1] > 0)
            for mixed in (False, True):
                if mixed:
                    y[:, 0] = 1.
                    y[:, 1] = pred[:, 1]
                expected = exact(y, pred, [1., 1.])
                for step in (1, -1):
                    checks += 1
                    with np.errstate(over="ignore"):
                        got = model.score(query[::step], y[::step])
                    if not isclose(got, expected, rel_tol=2e-14, abs_tol=1e-15):
                        failures += 1
                        affected.add(name)
    print(f"{checks} repeated-output scores on {len(MULTIPLE)} estimators; "
          f"{failures} wrong across {len(affected)} estimators")
    assert not affected, sorted(affected)


def main():
    checks = errors = 0
    affected = set()
    for name in WEIGHTED + UNWEIGHTED:
        model, query = fitted(name)
        pred = model.predict(query)
        assert np.all(pred[0] != pred[1]), name
        weights = [None]
        if name in WEIGHTED:
            weights += [[1., 0.], [2.**800, 2.**-300], [2.**512, 2.**-600]]
        # A constant target, a perfect fit and two imperfect fits. Keep
        # the heavy row exact; vary the other error by output column.
        for factor in (0, 1, 2, 3):
            y = pred.copy()
            scale = factor if factor < 2 or y.ndim == 1 else factor + np.arange(y.shape[1])
            y[1] = pred[0] + scale*(pred[1] - pred[0]) if factor != 1 else pred[1]
            for w in weights:
                expected = exact(y, pred, w or [1., 1.])
                for step in (1, -1):
                    kw = {} if w is None else {"sample_weight": w[::step]}
                    score = model.score(query[::step], y[::step], **kw)
                    checks += 1
                    if not isclose(score, expected, rel_tol=0., abs_tol=2e-13):
                        errors += 1
                        affected.add(name)
    print(f"{checks} scores on {len(WEIGHTED + UNWEIGHTED)} fits; "
          f"{errors} wrong scores across {len(affected)} estimators")
    assert not affected, sorted(affected)


if __name__ == "__main__":
    main()
    repeated()
