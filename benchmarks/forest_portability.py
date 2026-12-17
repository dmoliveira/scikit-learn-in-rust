"""Check tree structure and predictions on one byte-identical housing split."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from forest_gap import housing, rmse


FIXTURE = Path(__file__).resolve().parents[1] / "docs/research/curves-e3e5f13/x86_64"


def inputs():
    report = json.loads((FIXTURE / "forest.json").read_bytes())
    data = (FIXTURE / "forest.f64le").read_bytes()
    return report["split_sha256"], housing(data, report)


def digest(a, dtype):
    return sha256(np.asarray(a, dtype=dtype).tobytes()).hexdigest()


def three_rows(x, y, q):
    """Reduce the exchanged seed-42 tree 5, path RRRRLRLR, to two columns."""
    ids = [4033, 4453, 8807]
    features = x[ids, :2]
    targets = y[ids]
    weights = [3, 3, 2]

    # For these three distinct feature values the candidate cuts move one
    # row at a time. Compare two legal roundings of the weighted left sum.
    def best(col, fused):
        def add(acc, i):
            product = weights[i] * Fraction(float(targets[i]))
            if not fused:
                product = Fraction(float(product))
            return float(Fraction(acc) + product)

        total = 0.
        for i in range(3):
            total = add(total, i)
        left, mass = 0., 0
        scores = []
        for i in np.argsort(features[:, col])[:-1]:
            left = add(left, i)
            mass += weights[i]
            right = total - left
            scores.append(left * left / mass + right * right / (sum(weights) - mass))
        return max(scores).hex()

    stumps = []
    for seed in [0, 2]:
        tree = DecisionTreeRegressor(max_depth=1, random_state=seed)
        tree.fit(features, targets, sample_weight=weights)
        leaves = tree.apply(features)
        np.testing.assert_array_equal(leaves == leaves[1], [False, True, False])
        stumps.append(dict(seed=seed, feature=int(tree.tree_.feature[0]),
                           prediction=float(tree.predict(q[1:2, :2])[0])))
    return dict(separate=[best(i, False) for i in range(2)],
                fused=[best(i, True) for i in range(2)], stumps=stumps)


def record(output):
    split, (x, y, q, truth) = inputs()
    result = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        split_sha256=split, runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        platform=platform.platform(), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
    )
    output.mkdir(parents=True, exist_ok=False)
    # Only the training response changes. Binary32 targets, promoted back to
    # binary64, leave more room for exact weighted sums with integer counts.
    for name, response in [("original", y), ("rounded", y.astype("<f4").astype("<f8"))]:
        trials = []
        for seed in range(42, 50):
            forest = RandomForestRegressor(n_estimators=16, max_depth=10, max_features=1.,
                                           random_state=seed, n_jobs=1).fit(x, response)
            guesses = forest.predict(q)
            draws = np.asarray(forest.estimators_samples_, dtype="<u4")
            structure = sha256()
            snapshot = {}
            for i, estimator in enumerate(forest.estimators_):
                tree = estimator.tree_
                for field, dtype in [("feature", "<i4"), ("threshold", "<f8"),
                                     ("children_left", "<i4"), ("children_right", "<i4")]:
                    values = np.asarray(getattr(tree, field), dtype=dtype)
                    structure.update(values.tobytes())
                    if seed == 42 and name == "original":
                        snapshot[f"{i}_{field}"] = values
                if seed == 42 and name == "original":
                    snapshot[f"{i}_value"] = tree.value[:, 0, 0]
            if snapshot:
                np.savez_compressed(output / "seed42.npz", draws=draws, **snapshot)
            trials.append(dict(
                seed=seed, draws_sha256=digest(draws, "<u4"),
                structure_sha256=structure.hexdigest(),
                predictions_sha256=digest(guesses, "<f8"), rmse=rmse(guesses, truth),
            ))
        result[name] = dict(targets_sha256=digest(response, "<f8"), probe=three_rows(x, response, q),
                            max_change=float(abs(response - y).max()), trials=trials)
    for a, b in zip(result["original"]["trials"], result["rounded"]["trials"], strict=True):
        if a["draws_sha256"] != b["draws_sha256"]:
            raise ValueError("rounding targets changed bootstrap rows")
        print(a["seed"], a["rmse"], b["rmse"], a["draws_sha256"][:12])
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for scores and the seed-42 trace")
    with threadpool_limits(limits=1):
        record(parser.parse_args().output)
