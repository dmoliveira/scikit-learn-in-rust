"""Rebuild both histogram studies from raw rows and score the native margins."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import statistics

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from sklearn_rust import HistGradientBoostingClassifier


DATA = Path("target/datasets/adult")
FILES = {
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
}
HISTORICAL = Path("docs/research/permutation-804cb09.json")
OPTIONS = dict(max_iter=40, max_bins=64, max_leaf_nodes=15, min_samples_leaf=20,
               learning_rate=.1, l2_regularization=1., early_stopping=False)


def read(name):
    raw = (DATA / name).read_bytes()
    if sha256(raw).hexdigest() != FILES[name]:
        raise ValueError(f"unexpected {name} digest")
    rows = [line.split(", ") for line in raw.decode("ascii").splitlines()
            if line and not line.startswith("|")]
    return np.array([r[:14] for r in rows]), np.array([int(r[14].startswith(">")) for r in rows])


def folds(y):
    # Distribute sorted labels round-robin, shuffle the assignments separately
    # in each class, keep original file order inside train and validation.
    rng = np.random.RandomState(42)
    offsets = np.arange(len(y)) % 5
    assigned = np.empty(len(y), int)
    start = 0
    for label in dict.fromkeys(y):
        rows = np.flatnonzero(y == label)
        stop = start + len(rows)
        assigned[rows] = rng.permutation(np.sort(offsets[start:stop]))
        start = stop
    for i in range(5):
        yield assigned != i, assigned == i


def design(train, query):
    columns = []
    for j in [0, 2, 4, 10, 11, 12]:
        x = train[:, j].astype(float)
        columns.append((np.r_[x, query[:, j].astype(float)] - x.mean()) / x.std())
    for j in [1, 3, 5, 6, 7, 8, 9, 13]:
        both = np.r_[train[:, j], query[:, j]]
        columns.extend(both == level for level in np.unique(train[:, j]))
    return np.column_stack(columns)


def reconstruct(base, labels, n, seed, noise, shuffles, fraction=.6):
    def fingerprint(matrix):
        h = sha256()
        for a in (matrix[:n], labels[:n], matrix[n:], labels[n:]):
            h.update(np.asarray(a, dtype="<f8").tobytes())
        return h.hexdigest()

    data = np.column_stack((base, base[:, 0], noise))
    fitted = HistGradientBoostingClassifier(**OPTIONS, max_features=fraction,
                                            random_state=seed).fit(data[:n], labels[:n])
    query = data[n:]
    sign = 1 - 2 * labels[n:]

    def loss(matrix):
        margins = fitted.decision_function(matrix)
        return statistics.fmean(np.logaddexp(0., sign * margins))

    original = loss(query)
    deltas = {key: [] for key in ("signal", "copy", "joint", "noise")}
    permutations = sha256()
    for _ in range(7):
        order = np.arange(len(query))
        shuffles.shuffle(order)
        permutations.update(order.astype("<u4").tobytes())
        moved = query[order, 0]
        for key in deltas:
            probe = query.copy()
            if key in ("signal", "joint"):
                probe[:, 0] = moved
            if key in ("copy", "joint"):
                probe[:, -2] = moved
            if key == "noise":
                probe[:, -1] = query[order, -1]
            deltas[key].append(loss(probe) - original)
    return dict(seed=seed, shape=[n, len(query), data.shape[1]], sha256=fingerprint(data),
                base_sha256=fingerprint(base), orders_sha256=permutations.hexdigest(),
                max_features=fraction, original=original, deltas=deltas)


def expected():
    train, y = read("adult.data")
    test, truth = read("adult.test")
    rows = []
    for i, (tr, val) in enumerate(folds(y)):
        rng = np.random.Generator(np.random.PCG64(50+i))
        rows.append(reconstruct(design(train[tr], train[val]), np.r_[y[tr], y[val]],
                                tr.sum(), 50+i, rng.standard_normal(len(train)), rng))
    base = design(train, test)
    official = []
    for fraction in (.6, 1.):
        rng = np.random.Generator(np.random.PCG64(42))
        official.append(reconstruct(base, np.r_[y, truth], len(train), 42,
                                    rng.standard_normal(len(base)), rng, fraction))
    synthetic, copied, old = [], [], []
    for seed in range(100, 112):
        rng = np.random.Generator(np.random.PCG64(seed))
        x = rng.standard_normal((4000, 6))
        labels = rng.binomial(1, expit(x[:, 0] * 2 - x[:, 1]))
        _, noise, orders = np.random.SeedSequence(seed).spawn(3)
        independent = np.random.Generator(np.random.PCG64(noise)).standard_normal(4000)
        replay = np.random.Generator(np.random.PCG64(seed))
        reused = replay.standard_normal(4000)
        np.testing.assert_array_equal(reused, x[:3000].ravel()[:4000])
        for destination, column, shuffles in [
            (old, reused, replay),
            (copied, reused, np.random.Generator(np.random.PCG64(orders))),
            (synthetic, independent, np.random.Generator(np.random.PCG64(orders))),
        ]:
            destination.append(reconstruct(x, labels, 3000, seed, column, shuffles))
    return dict(folds=rows, official=official[0], all_features=official[1],
                synthetic=synthetic, copied_noise=copied, historical=old)


def compare(actual, expected, field):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"wrong keys for {field}")
        for key, item in expected.items():
            compare(actual[key], item, f"{field}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"wrong shape for {field}")
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{field}[{i}]")
    elif isinstance(expected, float):
        if type(actual) is not float or not math.isclose(actual, expected, abs_tol=1e-13, rel_tol=0):
            raise ValueError(f"{field}: {actual} != {expected}")
    elif actual != expected or isinstance(actual, bool) != isinstance(expected, bool):
        raise ValueError(f"{field}: {actual} != {expected}")


def check_trial(trial, ref, legacy):
    row = trial.copy()
    for field in ("fit_s", "score_s"):
        cost = row.pop(field)
        if not 0 < cost < math.inf:
            raise ValueError(f"invalid {field}")
    if legacy:
        ref = {k: ref[k] for k in ("seed", "shape", "sha256", "original", "deltas")}
    compare(row, ref, f"seed {ref['seed']}")


def check_group(group, reference, legacy):
    for trial, ref in zip(group["trials"], reference, strict=True):
        check_trial(trial, ref, legacy)
    n = len(reference)
    indices = np.random.Generator(np.random.PCG64(42)).integers(n, size=(2000, n))
    means = {key: [statistics.fmean(r["deltas"][key]) for r in reference]
             for key in reference[0]["deltas"]}
    if not legacy:
        means["joint_minus_singles"] = [j-a-b for j, a, b in
                                         zip(means["joint"], means["signal"], means["copy"])]
    summary = {}
    for key, values in means.items():
        draws = sorted(statistics.fmean(values[i] for i in ids) for ids in indices)
        # Linear quantiles at zero-based indices .025 * 1999 and .975 * 1999.
        interval = [.025*draws[49] + .975*draws[50], .975*draws[1949] + .025*draws[1950]]
        summary[key] = dict(mean=statistics.fmean(values), interval=interval,
                            fold_range=[min(values), max(values)], positive=sum(v > 0 for v in values))
    compare(group["summary"], summary, "summary")


def check(report, ref, legacy=False):
    if not re.fullmatch("[0-9a-f]{40}", report["revision"]):
        raise ValueError("invalid source revision")
    if not legacy:
        system = report["system"]
        if (system["threads"], system["sklearn"], system["numpy"], system["scipy"]) != (
                1, "1.10.0", "2.3.5", "1.18.1"):
            raise ValueError("unexpected thread budget or unpinned study")
        for key in ("extension_sha256", "runner_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", system[key]):
                raise ValueError(f"invalid {key}")
    check_trial(report["official"], ref["official"], legacy)
    check_group(report["folds"], ref["folds"], legacy)
    check_group(report["synthetic"], ref["historical" if legacy else "synthetic"], legacy)
    if not legacy:
        compare(report["files"], FILES, "files")
        compare(report["settings"], OPTIONS, "settings")
        check_trial(report["all_features"], ref["all_features"], False)
        check_group(report["copied_noise"], ref["copied_noise"], False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        reference = expected()
    history = HISTORICAL.read_bytes()
    if sha256(history).hexdigest() != "86fb4322b97d4380784de2d07fb416773ee54f724cad402ba3e6a5962bdadc40":
        raise ValueError("historical study changed")
    check(json.loads(history), reference, legacy=True)
    print(HISTORICAL, "matched 18 baselines, 504 perturbations and 16 interval endpoints")
    for path in args.reports:
        check(json.loads(path.read_bytes()), reference)
        print(path, "matched 31 baselines, 868 perturbations and 30 interval endpoints")
