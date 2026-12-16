"""Same multiplicative updates, two different statements about unobserved entries."""
from common import fingerprint, np, publish
from pathlib import Path
import subprocess
from time import perf_counter
from zipfile import ZipFile

from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDRegressor


def factorize(values, mask, initial, steps):
    """Masked Frobenius loss; never read the hidden values in the update."""
    x = np.where(mask, values, 0.)
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("observed values must be finite and nonnegative")
    w, h = (a.copy() for a in initial)
    fitted = w @ h

    def loss():
        return float(np.sum(np.square(x - mask * fitted)))

    trace = [loss()]
    for _ in range(steps):
        h *= (w.T @ x) / np.maximum(w.T @ (mask * fitted), 1e-15)
        w *= (x @ h.T) / np.maximum((mask * (w @ h)) @ h.T, 1e-15)
        fitted = w @ h
        trace.append(loss())
    if not np.isfinite(trace).all() or (np.diff(trace) > 1e-10 * max(1, trace[0])).any():
        raise ArithmeticError("masked loss increased or diverged")
    return fitted, trace


def controls():
    # Ordinary, all-observed update computed independently via Gram matrices.
    x = np.array([[0., 1., 2.], [3., 4., 1.]])
    w = np.array([[1., .5], [.2, .8]])
    h = np.array([[2., 1., 1.], [.3, 1., 2.]])
    mask = np.ones_like(x, dtype=bool)
    fitted, _ = factorize(x, mask, (w, h), 1)
    b = h * (w.T @ x) / ((w.T @ w) @ h)
    a = w * (x @ b.T) / (w @ (b @ b.T))
    np.testing.assert_allclose(fitted, a @ b, rtol=1e-13, atol=1e-13)
    mask[0, 0] = False
    masked, _ = factorize(x, mask, (w, h), 1)
    if np.allclose(fitted, masked):
        raise AssertionError("observed zero lost its weight")
    x[0, 0] = np.nan
    np.testing.assert_array_equal(masked, factorize(x, mask, (w, h), 1)[0])


def bias(train, test, seed):
    # Match the rating benchmark's two active indicators and averaged SGD.
    user, movie = np.nonzero(np.isfinite(train))
    y = train[user, movie]
    features = sum(train.shape)
    perm = np.random.default_rng(seed).permutation(len(y))
    ids = np.column_stack((user[perm], movie[perm] + len(train)))
    x = csr_matrix((np.ones(ids.size), ids.ravel(), np.arange(0, ids.size+1, 2)),
                   shape=(len(y), features))
    model = SGDRegressor(alpha=5e-7, learning_rate="constant", eta0=.05, max_iter=3,
                         average=True, fit_intercept=False, shuffle=False, tol=None,
                         random_state=seed).fit(x, y[perm] - y.mean())
    return y.mean() + model.coef_[test[0]] + model.coef_[test[1] + len(train)]


def compare(train, test, truth, seed, rank, steps):
    rng = np.random.default_rng(seed)
    mask = np.isfinite(train)
    if mask[test].any() or not len(truth):
        raise ValueError("need held-out entries disjoint from training")
    initial = (rng.uniform(.2, 1., (len(train), rank)), rng.uniform(.2, 1., (rank, train.shape[1])))

    def rmse(pred):
        return float(np.sqrt(np.mean((pred - truth)**2)))

    start = perf_counter()
    score = rmse(bias(train, test, seed))
    result = dict(seed=seed, observed=int(mask.sum()), test=len(truth),
                  sha256=fingerprint(train, *test, truth), bias_rmse=score,
                  bias_s=perf_counter() - start, train_mean_rmse=rmse(train[mask].mean()))
    for name in (["masked", "zero"] if seed % 2 else ["zero", "masked"]):
        active = mask if name == "masked" else np.ones(train.shape, bool)
        start = perf_counter()
        pred, trace = factorize(np.nan_to_num(train), active, initial, steps)
        result[name] = dict(seconds=perf_counter() - start, rmse=rmse(pred[test]),
                            sse=trace, mean_prediction=float(pred[test].mean()))
    return result


def synthetic(seed):
    rng = np.random.default_rng(seed)
    # Identical complete matrix and evaluation cells for the two mask mechanisms.
    full = rng.uniform(.2, 1.8, (180, 4)) @ rng.uniform(.2, 1.8, (4, 120))
    holdout = rng.random(full.shape) < .2
    draw = rng.random(full.shape)
    popularity = np.argsort(np.argsort(full.mean(axis=0)))
    result = {}
    for name, p in [("uniform", .5), ("popularity", .15 + .7 * popularity / (full.shape[1]-1))]:
        train = np.where(~holdout & (draw < p), full, np.nan)
        result[name] = compare(train, np.nonzero(holdout), full[holdout], seed, 4, 100)
    return result


def movielens():
    subprocess.run(["target/release/sklearn-bench", "dataset", "verify", "movielens"],
                   check=True, timeout=60, stdout=subprocess.DEVNULL)
    # The archive is sorted by user. Stop after the first 8,192 IDs; choose
    # titles and warm users exclusively from their training histories.
    with ZipFile(Path("target/datasets/movielens/ml-25m.zip")) as archive:
        with archive.open("ml-25m/ratings.csv") as ratings:
            next(ratings)

            def prefix():
                for row in ratings:
                    if int(row.partition(b",")[0]) > 8192:
                        break
                    yield row

            u, i, r, t = np.loadtxt(prefix(), delimiter=",", unpack=True)
    past = t < 1546300800
    movies, counts = np.unique(i[past], return_counts=True)
    titles = np.sort(movies[np.argsort(-counts, kind="stable")[:256]])
    subset = np.isin(i, titles)
    users, counts = np.unique(u[past & subset], return_counts=True)
    warm = users[counts >= 5]
    chosen = subset & np.isin(u, warm)
    user, item = np.searchsorted(warm, u[chosen]), np.searchsorted(titles, i[chosen])
    values, old = r[chosen], past[chosen]
    train = np.full((len(warm), len(titles)), np.nan)
    train[user[old], item[old]] = values[old]
    test = user[~old], item[~old]
    return dict(shape=list(train.shape), future_prefix=int((~past).sum()),
                users_scored=len(np.unique(test[0])),
                trials=[compare(train, test, values[~old], seed, 8, 30)
                        for seed in range(42, 47)])


def main():
    controls()
    trials = [synthetic(seed) for seed in range(42, 54)]
    return dict(synthetic=trials, movielens=movielens())


if __name__ == "__main__":
    publish(main)
