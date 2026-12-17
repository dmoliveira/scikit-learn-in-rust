"""Separate quality, seed variation and split ties on the published housing split."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits


def rmse(a, b):
    return float(np.mean((a - b) ** 2) ** .5)


def tied_root(rust):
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


def housing(data, expected=None):
    """Little-endian training X, y then test X, y; row-major, eight columns."""
    if len(data) != (10_000 + 2_000) * 9 * 8:
        raise ValueError("wrong housing split length")
    if expected is not None and sha256(data).hexdigest() != expected["split_sha256"]:
        raise ValueError("housing bytes differ from the recorded split")
    values = np.frombuffer(data, dtype="<f8")
    if not np.isfinite(values).all():
        raise ValueError("non-finite housing split")
    x, y, q, truth = np.split(values, [80000, 90000, 106000])
    return x.reshape(-1, 8), y, q.reshape(-1, 8), truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save-split", type=Path, help="save this host's exact float64 buffers")
    mode.add_argument("--replay-split", type=Path, help="use another host's buffers with --match")
    parser.add_argument("--match", type=Path, help="require the split SHA-256 from this forest report")
    args = parser.parse_args()
    if args.replay_split and not args.match:
        parser.error("--replay-split requires --match")
    expected = json.loads(args.match.read_bytes()) if args.match else None
    if args.replay_split:
        data = args.replay_split.read_bytes()
    else:
        raw = subprocess.check_output(["target/release/examples/workload_curve", "forest"], timeout=30)
        data = np.frombuffer(raw, dtype="=f8").astype("<f8", copy=False).tobytes()
    x, y, q, truth = housing(data, expected)
    if args.save_split:
        with args.save_split.open("xb") as output:
            output.write(data)
    import sklearn_rust as rust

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
        split_source="replayed" if args.replay_split else "generated",
        split_sha256=sha256(data).hexdigest(), trials=trials, within=within,
        common=dict(draws_sha256=draws.hexdigest(), gap=rmse(*control),
                    rust=rmse(control[0], truth), sklearn=rmse(control[1], truth)),
        tied_root=tied_root(rust)), indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
