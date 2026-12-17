"""Same multiplicative updates, two different statements about unobserved entries."""
from common import fingerprint, np, publish
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDRegressor

MOVIES = Path("target/datasets/movielens/ml-25m.zip")
SHA256 = "8b21cfb7eb1706b4ec0aac894368d90acf26ebdfb6aced3ebd4ad5bd1eb9c6aa"


def stream(seed, child):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(child,))))


def factorize(values, mask, initial, steps):
    """Masked Frobenius loss; never read the hidden values in the update."""
    if values.ndim != 2 or mask.dtype != bool or mask.shape != values.shape or not mask.any():
        raise ValueError("need a nonempty Boolean observation mask of the same shape")
    x = np.where(mask, values, 0.)
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("observed values must be finite and nonnegative")
    w, h = (a.copy() for a in initial)
    if (w.ndim != 2 or h.ndim != 2 or w.shape[1] != h.shape[0]
            or (w.shape[0], h.shape[1]) != x.shape or steps < 1
            or not all(a.size and np.isfinite(a).all() and (a > 0).all() for a in (w, h))):
        raise ValueError("need conformable, strictly positive starting factors and at least one step")
    fitted = w @ h

    def loss():
        return float(np.sum(np.square(x - mask * fitted)))

    trace = [loss()]
    for _ in range(steps):
        h *= (w.T @ x) / np.maximum(w.T @ (mask * fitted), 1e-15)
        w *= (x @ h.T) / np.maximum((mask * (w @ h)) @ h.T, 1e-15)
        fitted = w @ h
        trace.append(loss())
    if not np.isfinite(trace).all() or (
            np.diff(trace) > 1e-10 * np.maximum(1, trace[:-1])).any():
        raise ArithmeticError("masked loss increased or diverged")
    return fitted, trace


def controls():
    # Ordinary, all-observed updates computed independently via Gram matrices.
    x = np.array([[0., 1., 2.], [3., 4., 1.]])
    w = np.array([[1., .5], [.2, .8]])
    h = np.array([[2., 1., 1.], [.3, 1., 2.]])
    mask = np.ones_like(x, dtype=bool)
    a, b = w.copy(), h.copy()
    for step in range(1, 6):
        fitted, _ = factorize(x, mask, (w, h), step)
        b *= (a.T @ x) / ((a.T @ a) @ b)
        a *= (x @ b.T) / (a @ (b @ b.T))
        np.testing.assert_allclose(fitted, a @ b, rtol=1e-13, atol=1e-13)
    mask[0, 0] = False
    masked, _ = factorize(x, mask, (w, h), 5)
    if np.allclose(fitted, masked):
        raise AssertionError("observed zero lost its weight")
    for hidden in [np.nan, np.inf, -5., 1e200]:
        x[0, 0] = hidden
        np.testing.assert_array_equal(masked, factorize(x, mask, (w, h), 5)[0])

    # With all-one rank-one factors the three observations already fit.
    # Materializing an implicit sparse zero makes H=[1,1/2], W=[6/5,4/5].
    sparse = csr_matrix(([1., 1., 1.], [0, 1, 0], [0, 2, 3]), shape=(2, 2))
    dense = sparse.toarray()
    initial = np.ones((2, 1)), np.ones((1, 2))
    fitted, _ = factorize(dense, np.ones((2, 2), bool), initial, 1)
    np.testing.assert_allclose(fitted, [[1.2, .6], [.8, .4]], rtol=0, atol=1e-15)
    observed = np.array([[True, True], [True, False]])
    masked, _ = factorize(dense, observed, initial, 1)
    np.testing.assert_array_equal(masked, np.ones((2, 2)))


def bias(train, test, seed, perm):
    # Match the rating benchmark's two active indicators and averaged SGD.
    user, movie = np.nonzero(np.isfinite(train))
    y = train[user, movie]
    features = sum(train.shape)
    ids = np.column_stack((user[perm], movie[perm] + len(train)))
    x = csr_matrix((np.ones(ids.size), ids.ravel(), np.arange(0, ids.size+1, 2)),
                   shape=(len(y), features))
    model = SGDRegressor(alpha=5e-7, learning_rate="constant", eta0=.05, max_iter=3,
                         average=True, fit_intercept=False, shuffle=False, tol=None,
                         random_state=seed).fit(x, y[perm] - y.mean())
    return y.mean() + model.coef_[test[0]] + model.coef_[test[1] + len(train)]


def compare(train, test, truth, seed, rank, steps, losses=None):
    mask = np.isfinite(train)
    if (mask[test].any() or not len(truth) or truth.shape != train[test].shape
            or not np.isfinite(truth).all() or np.isinf(train).any()
            or np.unique(np.ravel_multi_index(test, train.shape)).size != truth.size):
        raise ValueError("need held-out entries disjoint from training")
    # The historical synthetic generator consumed exactly these two shapes.
    # Restarting it here would disclose a rescaling of both true factors.
    rng = stream(seed, 1)
    initial = (rng.uniform(.2, 1., (len(train), rank)), rng.uniform(.2, 1., (rank, train.shape[1])))
    perm = stream(seed, 2).permutation(mask.sum())
    zeroed = np.where(mask, train, 0.)

    def score(name, pred):
        error = np.square(pred - truth)
        if losses is not None:
            losses[name].append(error)
        return float(np.sqrt(error.mean()))

    order = ["masked", "zero"] if seed % 2 else ["zero", "masked"]
    result = dict(seed=seed, rank=rank, steps=steps, order=order,
                  observed=int(mask.sum()), test=len(truth), sha256=fingerprint(train, *test, truth),
                  initial_sha256=fingerprint(*initial), bias_order_sha256=fingerprint(perm),
                  train_mean_rmse=score("mean", train[mask].mean()))
    start = perf_counter()
    guesses = bias(train, test, seed, perm)
    result.update(bias_s=perf_counter() - start, bias_rmse=score("bias", guesses))
    for name in order:
        active = mask if name == "masked" else np.ones(train.shape, bool)
        start = perf_counter()
        pred, trace = factorize(zeroed, active, initial, steps)
        guesses = pred[test]
        result[name] = dict(seconds=perf_counter() - start, rmse=score(name, guesses),
                            sse=trace, mean_prediction=float(guesses.mean()))
    return result


def synthetic(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    # Identical complete matrix and evaluation cells for the two mask mechanisms.
    full = rng.uniform(.2, 1.8, (180, 4)) @ rng.uniform(.2, 1.8, (4, 120))
    holdout = rng.random(full.shape) < .2
    draw = rng.random(full.shape)
    popularity = np.argsort(np.argsort(full.mean(axis=0)))
    result = dict(complete_sha256=fingerprint(full), holdout_sha256=fingerprint(holdout))
    for name, p in [("uniform", .5), ("popularity", .15 + .7 * popularity / (full.shape[1]-1))]:
        train = np.where(~holdout & (draw < p), full, np.nan)
        result[name] = compare(train, np.nonzero(holdout), full[holdout], seed, 4, 100)
    return result


def user_intervals(users, losses):
    """Paired rating RMSE differences, averaging over starts inside each draw."""
    _, groups, counts = np.unique(users, return_inverse=True, return_counts=True)
    draws = stream(42, 3).integers(len(counts), size=(2000, len(counts)))
    denominator = counts[draws].sum(axis=1)

    def resample(errors):
        total = np.bincount(groups, weights=errors)
        return np.sqrt(total[draws].sum(axis=1) / denominator)

    rmses = {key: np.mean([resample(err) for err in rows], axis=0)
             for key, rows in losses.items()}
    return {f"masked_minus_{baseline}": np.quantile(
        rmses["masked"] - rmses[baseline], [.025, .975]).tolist()
        for baseline in ("zero", "bias", "mean")}


def movielens():
    with MOVIES.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError("expected the pinned GroupLens 25M archive")
    # The archive is sorted by user. Stop after the first 8,192 IDs; choose
    # titles and warm users exclusively from their training histories.
    with ZipFile(MOVIES) as archive:
        with archive.open("ml-25m/ratings.csv") as ratings:
            if next(ratings).strip() != b"userId,movieId,rating,timestamp":
                raise ValueError("unexpected ratings header")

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
    if np.isfinite(train).sum() != old.sum():
        raise ValueError("repeated training rating")
    test = user[~old], item[~old]
    losses = {name: [] for name in ("mean", "bias", "masked", "zero")}
    trials = [compare(train, test, values[~old], seed, 8, 30, losses) for seed in range(42, 47)]
    wins = sum(t["masked"]["rmse"] < min(t["zero"]["rmse"], t["bias_rmse"]) for t in trials)
    return dict(archive_sha256=SHA256, shape=list(train.shape), future_prefix=int((~past).sum()),
                users_scored=len(np.unique(test[0])), trials=trials,
                user_intervals=user_intervals(test[0], losses), wins=wins,
                decision="continue" if wins >= 4 else "stop")


def main():
    """Compare loss on observed entries with zero filling on synthetic and warm MovieLens data."""
    controls()
    trials = [synthetic(seed) for seed in range(42, 54)]
    draws = stream(42, 4).integers(len(trials), size=(2000, len(trials)))
    intervals = {}
    for arm in ("uniform", "popularity"):
        mask = np.array([row[arm]["masked"]["rmse"] for row in trials])
        for baseline in ("zero", "bias"):
            delta = mask - [row[arm]["zero"]["rmse"] if baseline == "zero"
                            else row[arm]["bias_rmse"] for row in trials]
            intervals[f"{arm}_masked_minus_{baseline}"] = np.quantile(
                delta[draws].mean(axis=1), [.025, .975]).tolist()
    return dict(synthetic=trials, dataset_intervals=intervals, movielens=movielens())


if __name__ == "__main__":
    publish(main)
