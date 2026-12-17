"""Held-out log-loss perturbations for native histogram boosting, one thread."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

for key in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy.special import expit
import sklearn
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from sklearn_rust import HistGradientBoostingClassifier, _native


DATA = Path("target/datasets/adult")
SETTINGS = dict(max_iter=40, max_bins=64, max_leaf_nodes=15, min_samples_leaf=20,
                learning_rate=.1, l2_regularization=1., early_stopping=False)
GROUPS = {"signal": [0], "copy": [-2], "joint": [0, -2], "noise": [-1]}


def digest(*arrays, dtype="<f8"):
    h = hashlib.sha256()
    for values in arrays:
        h.update(values.astype(dtype, copy=False).tobytes())
    return h.hexdigest()


def adult(name):
    with (DATA / name).open() as f:
        rows = [row for row in csv.reader(f, skipinitialspace=True) if row and not row[0].startswith("|")]
    table = np.asarray(rows)
    target = np.char.rstrip(table[:, 14], ".")
    if not set(target) == {"<=50K", ">50K"}:
        raise ValueError("unexpected Adult labels")
    return table[:, :14], (target == ">50K").astype(int)


def design(train, test):
    numeric, category = [0, 2, 4, 10, 11, 12], [1, 3, 5, 6, 7, 8, 9, 13]
    scaler = StandardScaler().fit(train[:, numeric].astype(float))
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(train[:, category])

    def matrix(rows):
        return np.c_[scaler.transform(rows[:, numeric].astype(float)),
                     encoder.transform(rows[:, category])]

    return matrix(train), matrix(test)


def experiment(train, y, test, truth, seed, noise, orders, max_features=.6):
    # In Adult column zero is age. Synthetic column zero drives the label.
    x = np.c_[train, train[:, 0], noise[:len(train)]]
    q = np.c_[test, test[:, 0], noise[len(train):]]
    inputs = digest(x, y, q, truth)
    start = perf_counter()
    model = HistGradientBoostingClassifier(
        **SETTINGS, max_features=max_features, random_state=seed).fit(x, y)
    fit_time = perf_counter() - start

    def loss(features):
        return float(log_loss(truth, model.predict_proba(features)))

    start = perf_counter()
    original = loss(q)
    differences = {k: [] for k in GROUPS}
    for order in orders:
        # Identical row permutation for the comparisons and both group members.
        for name, columns in GROUPS.items():
            perturbed = q.copy()
            perturbed[:, columns] = q[np.ix_(order, columns)]
            if name == "joint":
                np.testing.assert_array_equal(perturbed[:, 0], perturbed[:, -2])
            differences[name].append(loss(perturbed) - original)
    score_time = perf_counter() - start
    return dict(seed=seed, max_features=max_features, shape=[len(x), len(q), x.shape[1]],
                base_sha256=digest(train, y, test, truth), sha256=inputs,
                orders_sha256=digest(*orders, dtype="<u4"), original=original,
                deltas=differences, fit_s=fit_time, score_s=score_time)


def adult_trial(train, y, test, truth, seed, max_features=.6):
    # Preserve the original Adult stream: the inputs come from files.
    x, q = design(train, test)
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=len(x) + len(q))
    orders = [rng.permutation(len(q)) for _ in range(7)]
    return experiment(x, y, q, truth, seed, noise, orders, max_features)


def synthetic_pair(seed):
    # Keep the historical X, labels and fit seed. Restarting this generator
    # for "noise" would copy the first 4,000 training values, even into test.
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4000, 6))
    y = rng.binomial(1, expit(2*x[:, 0] - x[:, 1]))
    noise_rng, order_rng = [np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(k,)))
                            for k in (1, 2)]
    noise = noise_rng.normal(size=len(x))
    orders = [order_rng.permutation(1000) for _ in range(7)]
    copied = x.ravel()[:len(x)]
    if np.isin(noise, x).any():
        raise ValueError("synthetic noise reuses feature values")
    # A paired diagnostic changes only the noise column, keeping even the
    # held-out permutations fixed. Neither arm reuses X to choose the orders.
    args = (x[:3000], y[:3000], x[3000:], y[3000:], seed)
    return experiment(*args, noise, orders), experiment(*args, copied, orders)


def summarize(trials):
    summary = {}
    means = {key: np.array([np.mean(t["deltas"][key]) for t in trials]) for key in GROUPS}
    means["joint_minus_singles"] = means["joint"] - means["signal"] - means["copy"]
    for key, values in means.items():
        rng = np.random.default_rng(42)
        draws = rng.choice(values, (2000, len(values))).mean(axis=1)
        summary[key] = dict(mean=float(values.mean()), fold_range=[float(values.min()), float(values.max())],
                            positive=int((values > 0).sum()), interval=np.percentile(draws, [2.5, 97.5]).tolist())
    return dict(trials=trials, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new JSON file; defaults to stdout")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("choose a new output path")
    if (sklearn.__version__, np.__version__, scipy.__version__) != ("1.10.0", "2.3.5", "1.18.1"):
        parser.error("install benchmarks/requirements.txt")
    verifier = os.environ.get("SKLEARN_BENCH", "target/release/sklearn-bench")
    subprocess.run([verifier, "dataset", "verify", "adult"],
                   check=True, stdout=subprocess.DEVNULL, timeout=30)
    files = {name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
             for name in ("adult.data", "adult.test")}
    revision = subprocess.check_output(["git", "--no-pager", "rev-parse", "HEAD"],
                                       text=True, timeout=10).strip()
    system = dict(host=platform.platform(), python=platform.python_version(), threads=1,
                  numpy=np.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__,
                  rustc=subprocess.check_output(["rustc", "--version"], text=True, timeout=20).strip(),
                  extension_sha256=hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    train, y = adult("adult.data")
    test, truth = adult("adult.test")
    folds = []
    for i, (tr, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y)):
        folds.append(adult_trial(train[tr], y[tr], train[val], y[val], 50+i))
    held_out = adult_trial(train, y, test, truth, 42)
    all_features = adult_trial(train, y, test, truth, 42, max_features=1.)
    controls, copied = zip(*(synthetic_pair(seed) for seed in range(100, 112)))
    report = dict(revision=revision, system=system, files=files, settings=SETTINGS,
                  folds=summarize(folds), official=held_out, all_features=all_features,
                  synthetic=summarize(controls), copied_noise=summarize(copied))
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as out:
            print(text, file=out)
    else:
        print(text)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
