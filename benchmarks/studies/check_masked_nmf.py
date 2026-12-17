"""Replay both NMF archives with sparse products, Gram matrices and Rust SGD."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

from common import fingerprint, np, threadpool_limits
from scipy.sparse import csr_matrix
from sklearn_rust.linear_model import SGDRegressor

HISTORY = Path("docs/research/masked-22ab0a9.json")
MOVIES = Path("target/datasets/movielens/ml-25m.zip")
DIGEST = "8b21cfb7eb1706b4ec0aac894368d90acf26ebdfb6aced3ebd4ad5bd1eb9c6aa"


def ratings():
    """Count training titles before selecting any users. Retain CSV order for test rows."""
    with MOVIES.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != DIGEST:
            raise ValueError("wrong MovieLens archive")

    def rows():
        with ZipFile(MOVIES) as archive, archive.open("ml-25m/ratings.csv") as stream:
            next(stream)
            for line in stream:
                u, i, r, t = line.split(b",")
                if int(u) > 8192:
                    break
                yield int(u), int(i), float(r), int(t) < 1546300800

    counts = Counter(i for _, i, _, past in rows() if past)
    titles = sorted(counts, key=lambda i: (-counts[i], i))[:256]
    items = {i: k for k, i in enumerate(sorted(titles))}
    kept = []
    later = 0
    for u, i, value, past in rows():
        later += not past
        if i in items:
            kept.append((u, items[i], value, past))
    counts = Counter(u for u, _, _, past in kept if past)
    users = {u: k for k, u in enumerate(sorted(u for u in counts if counts[u] >= 5))}
    train = np.full((len(users), len(items)), np.nan)
    test = []
    for u, i, value, past in kept:
        if u in users:
            if past:
                train[users[u], i] = value
            else:
                test.append((users[u], i, value))
    u, i, y = zip(*test)
    return train, (np.array(u), np.array(i)), np.array(y), later


def matrices(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    # Use the exact pinned sampler. Multiplying and adding to random()
    # in two NumPy operations changes the input bytes on Apple Silicon.
    full = rng.uniform(.2, 1.8, (180, 4)) @ rng.uniform(.2, 1.8, (4, 120))
    reserved = rng.random(full.shape) < .2
    uniforms = rng.random(full.shape)
    ranking = sorted(range(120), key=lambda j: math.fsum(full[:, j]))
    rates = np.array([.15 + .7*ranking.index(j)/119 for j in range(120)])
    return full, reserved, [reserved | (uniforms >= p) for p in (.5, rates)]


def bias(train, test, order, seed):
    """Ask the native two-indicator model for predictions on the exact reference order."""
    row, col = np.nonzero(np.isfinite(train))
    y = train[row, col]

    def design(u, i):
        n = len(u)
        return csr_matrix((np.ones(2*n), (np.tile(np.arange(n), 2), np.r_[u, i+len(train)])),
                          shape=(n, sum(train.shape)))

    model = SGDRegressor(alpha=5e-7, eta0=.05, learning_rate="constant", max_iter=3,
                         shuffle=False, tol=None, average=True, random_state=seed, fit_intercept=False)
    model.fit(design(row[order], col[order]), y[order] - y.mean())
    return y.mean() + model.predict(design(*test))


def sparse_fit(x, factors, steps, test, masked):
    # Only observed entries participate in sparse products. Zero filling
    # changes the denominators to the dense (small rank x rank) Gram form.
    w, h = factors[0].copy(), factors[1].T.copy()
    train = x.tocoo()
    predicted = x.copy()

    def pairs(ids):
        return np.einsum("ij,ij->i", w[ids[0]], h[ids[1]])

    def loss():
        if masked:
            predicted.data[:] = pairs((train.row, train.col))
            return np.sum((x.data - predicted.data)**2)
        return np.sum(x.data**2) - 2*np.sum((x @ h)*w) + np.sum((w.T @ w)*(h.T @ h))

    trace = [loss()]
    for _ in range(steps):
        d = predicted.T @ w if masked else h @ (w.T @ w)
        h *= (x.T @ w) / d.clip(min=1e-15)
        if masked:
            predicted.data[:] = pairs((train.row, train.col))
        d = predicted @ h if masked else w @ (h.T @ h)
        w *= (x @ h) / d.clip(min=1e-15)
        trace.append(loss())
    return pairs(test), trace


def equal(actual, expected):
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{actual!r} != {expected!r}")


def close(actual, expected, rtol=0):
    values = actual if isinstance(actual, list) else [actual]
    if not all(type(v) is float and math.isfinite(v) for v in values):
        raise ValueError("expected finite measurements")
    if np.shape(actual) != np.shape(expected):
        raise ValueError("wrong measurement count")
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=1e-11, equal_nan=False)


def cost(value):
    if type(value) is not float or not 0 < value < math.inf:
        raise ValueError("invalid timing")


def trial(record, seed, train, test, truth, historical, real=False):
    rank, steps = (8, 30) if real else (4, 100)
    x = csr_matrix(np.where(np.isnan(train), 0., train))
    if np.isfinite(train[test]).any() or np.min(x.data) <= 0:
        raise ValueError("fixtures require disjoint tests and positive observed values")
    a, b = np.random.SeedSequence(seed).spawn(3)[1:]
    rng = np.random.default_rng(seed if historical else a)
    start = (rng.uniform(.2, 1., (len(train), rank)), rng.uniform(.2, 1., (rank, train.shape[1])))
    order = np.random.default_rng(seed if historical else b).permutation(x.nnz)
    for name, expected in [("seed", seed), ("observed", int(x.nnz)), ("test", len(truth)),
                           ("sha256", fingerprint(train, *test, truth))]:
        equal(record[name], expected)
    if not historical:
        equal(record["rank"], rank)
        equal(record["steps"], steps)
        equal(record["initial_sha256"], fingerprint(*start))
        equal(record["bias_order_sha256"], fingerprint(order))
        equal(record["order"], ["zero", "masked"] if seed % 2 == 0 else ["masked", "zero"])
    cost(record["bias_s"])
    errors = {"mean": (truth - x.data.mean())**2,
              "bias": (truth - bias(train, test, order, seed))**2}
    for name in ("masked", "zero"):
        fit = record[name]
        prediction, trace = sparse_fit(x, start, steps, test, name == "masked")
        cost(fit["seconds"])
        close(fit["sse"], trace, rtol=1e-10)
        if (np.diff(fit["sse"]) > 0).any():
            raise ValueError("loss did not descend")
        close(fit["mean_prediction"], prediction.mean())
        errors[name] = (prediction - truth)**2
    scores = {name: math.sqrt(math.fsum(err)/len(err)) for name, err in errors.items()}
    close(record["train_mean_rmse"], scores["mean"])
    close(record["bias_rmse"], scores["bias"])
    for name in ("zero", "masked"):
        close(record[name]["rmse"], scores[name])
    return errors, scores


def weights(n, child):
    rng = np.random.default_rng(np.random.SeedSequence(42).spawn(5)[child])
    return np.array([np.bincount(ids, minlength=n) for ids in rng.choice(n, (2000, n))])


def endpoints(sample):
    ordered = sorted(sample)
    return [.025*ordered[49] + .975*ordered[50], .975*ordered[1949] + .025*ordered[1950]]


def check(report, movies, historical):
    if not re.fullmatch("[0-9a-f]{40}", report["revision"]):
        raise ValueError("wrong revision")
    for key, expected in [("threads", 1), ("numpy", "2.3.5"), ("scipy", "1.18.1"),
                          ("sklearn", "1.10.0")]:
        equal(report[key], expected)
    if not historical:
        paths = ("benchmarks/requirements.txt", "benchmarks/studies/common.py",
                 "benchmarks/studies/masked_nmf.py")
        equal(report["files"], {p: sha256(Path(p).read_bytes()).hexdigest() for p in paths})
        for pool in report["pools"]:
            equal(pool["num_threads"], 1)
    results = report["results"]
    differences = {}
    for seed, pair in zip(range(42, 54), results["synthetic"], strict=True):
        full, reserved, masks = matrices(seed)
        if not historical:
            equal(pair["complete_sha256"], fingerprint(full))
            equal(pair["holdout_sha256"], fingerprint(reserved))
        for name, missing in zip(("uniform", "popularity"), masks, strict=True):
            _, scores = trial(pair[name], seed, np.where(missing, np.nan, full),
                              np.where(reserved), full[reserved], historical)
            for key in ("zero", "bias"):
                differences.setdefault(f"{name}_masked_minus_{key}", []).append(
                    scores["masked"] - scores[key])
    train, test, truth, later = movies
    real = results["movielens"]
    _, groups = np.unique(test[0], return_inverse=True)
    counts = np.bincount(groups)
    equal(real["shape"], list(train.shape))
    equal(real["future_prefix"], later)
    equal(real["users_scored"], len(counts))
    frequency = weights(len(counts), 3)
    rows = frequency @ counts
    deltas = {name: np.zeros(2000) for name in ("mean", "zero", "bias")}
    wins = 0
    for seed, record in zip(range(42, 47), real["trials"], strict=True):
        loss, score = trial(record, seed, train, test, truth, historical, real=True)
        wins += score["masked"] < min(score["bias"], score["zero"])
        draws = {k: np.sqrt((frequency @ np.bincount(groups, weights=v)) / rows)
                 for k, v in loss.items()}
        for key in deltas:
            deltas[key] += (draws["masked"] - draws[key])/5
    if not historical:
        equal(real["archive_sha256"], DIGEST)
        equal(real["wins"], wins)
        equal(real["decision"], "stop" if wins < 4 else "continue")
        for key, sample in deltas.items():
            close(real["user_intervals"]["masked_minus_" + key], endpoints(sample))
        samples = weights(12, 4)
        for key, delta in differences.items():
            close(results["dataset_intervals"][key], endpoints(samples @ delta / 12))
    print(report["revision"][:8], "matched 29 splits, 58 loss traces and 116 RMSEs;",
          f"{wins}/5 wins over both baselines")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    old = HISTORY.read_bytes()
    if sha256(old).hexdigest() != "6c235492c477011178f900848f02dd8722ba4c6c2385d1dd5f06f6bee8ffaeae":
        raise ValueError("historical archive changed")
    with threadpool_limits(limits=1):
        data = ratings()
        check(json.loads(old), data, historical=True)
        check(json.loads(args.report.read_bytes()), data, historical=False)
