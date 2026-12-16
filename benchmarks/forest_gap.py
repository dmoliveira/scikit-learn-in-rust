"""Separate quality, seed variation and split ties on the published housing split."""
from hashlib import sha256
import json
import subprocess

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

import sklearn_rust as rust


def rmse(a, b):
    return float(np.mean((a - b) ** 2) ** .5)


def tied_root():
    x = np.array([[0., 0.], [0., 0.], [1., 1.], [1., 1.]])
    y = np.array([0., 0., 1., 1.])
    q = np.array([[0., 1.], [1., 0.]])
    trace = {}
    for name, tree in [("rust", rust.DecisionTreeRegressor), ("sklearn", DecisionTreeRegressor)]:
        stump = tree(max_depth=1, random_state=3).fit(x, y)
        np.testing.assert_array_equal(stump.predict(x), y)
        feature = int(stump.feature_importances_.argmax())
        np.testing.assert_array_equal(stump.predict(q), q[:, feature])
        trace[name] = dict(feature=feature, prediction=stump.predict(q).tolist())
    return trace


def main():
    data = subprocess.check_output(["target/release/examples/workload_curve", "forest"])
    values = np.frombuffer(data, dtype="=f8")
    x, y, q, truth = np.split(values, [80000, 90000, 106000])
    x, q = x.reshape(-1, 8), q.reshape(-1, 8)
    seeds = range(42, 50)
    trials, predictions = [], {}
    for seed in seeds:
        settings = dict(random_state=seed, n_estimators=16, max_depth=10, max_features=1.)
        a, b = [model(**settings).fit(x, y).predict(q)
                for model in (rust.RandomForestRegressor, RandomForestRegressor)]
        predictions[seed] = (a, b)
        trials.append(dict(seed=seed, rust=rmse(a, truth), sklearn=rmse(b, truth), gap=rmse(a, b)))

    # Common counts avoid treating duplicate rows as distinct split candidates.
    # All eight features are available at every node. Tied gains can still
    # depend on the engine's traversal order, even given identical counts.
    rng = np.random.default_rng(42)
    control = np.zeros((2, len(q)))
    draws = sha256()
    for i in range(16):
        sample = rng.integers(len(y), size=len(y))
        draws.update(sample.astype("<u4").tobytes())
        weights = np.bincount(sample, minlength=len(y)).astype(float)
        for j, model in enumerate((rust.DecisionTreeRegressor, DecisionTreeRegressor)):
            tree = model(max_depth=10, random_state=i, max_features=1.)
            control[j] += tree.fit(x, y, sample_weight=weights).predict(q) / 16
    within = {name: [rmse(predictions[a][j], predictions[b][j]) for a in seeds for b in seeds if a < b]
              for j, name in enumerate(("rust", "sklearn"))}
    print(json.dumps(dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        split_sha256=sha256(data).hexdigest(), trials=trials, within=within,
        common=dict(draws_sha256=draws.hexdigest(), gap=rmse(*control),
                    rust=rmse(control[0], truth), sklearn=rmse(control[1], truth)),
        tied_root=tied_root()), indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
