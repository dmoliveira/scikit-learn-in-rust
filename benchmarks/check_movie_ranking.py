"""Rebuild the MovieLens split, three rankings and paired user intervals from the ZIP."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix


ARCHIVE = Path("target/datasets/movielens/ml-25m.zip")
PIN = "8b21cfb7eb1706b4ec0aac894368d90acf26ebdfb6aced3ebd4ad5bd1eb9c6aa"
CUTOFF = 1546300800
METHODS = ("popularity", "item_cosine", "pairwise")
FIRST = "499e4fec900a7afd0249749181bc79f78c05a1d7"


def ratings():
    """The archive pin fixes the CSV format, numeric ranges and number of rows."""
    checksum = sha256()
    with ARCHIVE.open("rb") as raw:
        for block in iter(lambda: raw.read(1 << 20), b""):
            checksum.update(block)
    if checksum.hexdigest() != PIN:
        raise ValueError("unexpected MovieLens archive")
    with ZipFile(ARCHIVE) as archive, archive.open("ml-25m/ratings.csv") as source:
        if source.readline().strip() != b"userId,movieId,rating,timestamp":
            raise ValueError("unexpected ratings header")
        while lines := source.readlines(8 << 20):
            batch = np.fromstring(b" ".join(lines).replace(b",", b" "), sep=" ").reshape(-1, 4)
            batch[:, 2] *= 2  # half-stars
            yield batch.astype("<u4")


def matrix(rows, shape):
    # Use original IDs as row and column indices. A repeated rating is
    # still just one observed (or liked) user–movie pair.
    users, movies = rows[:, :2].T
    matrix = csr_matrix((np.ones(len(rows), dtype=np.float32), (users, movies)), shape=shape)
    matrix.data.fill(1)
    return matrix


def split():
    training = sha256()
    past, future = [], []
    for block in ratings():
        before = block[:, 3] < CUTOFF
        past.append(block[before])
        future.append(block[~before])
        training.update(past[-1].tobytes())
    train, later = np.concatenate(past), np.concatenate(future)
    del past, future
    if len(train) + len(later) != 25_000_095:
        raise ValueError("incomplete ratings")
    shape = tuple(np.maximum(train[:, :2].max(axis=0), later[:, :2].max(axis=0)) + 1)
    seen = matrix(train, shape)
    known = seen.getnnz(axis=0) > 0
    catalog = np.flatnonzero(known).astype("<u4")
    positives = train[train[:, 2] >= 8]
    likes = matrix(positives, shape)
    # Ordering a packed (time, movie) key breaks ties in opposite directions
    # for the last training like and the first eligible holdout like.
    def key(rows):
        return (rows[:, 3].astype(np.uint64) << 32) | rows[:, 1]

    last = np.zeros(shape[0], dtype=np.uint64)
    np.maximum.at(last, positives[:, 0], key(positives))
    anchor = last.astype("<u4")
    active = len(np.unique(later[:, 0]))
    future_likes = later[later[:, 2] >= 8]
    u, m = future_likes[:, :2].T
    eligible = known[m] & (np.asarray(seen[u, m]).ravel() == 0)
    first = np.full(shape[0], np.iinfo(np.uint64).max, dtype=np.uint64)
    np.minimum.at(first, u[eligible], key(future_likes[eligible]))
    users = np.flatnonzero(first != np.iinfo(np.uint64).max)
    targets = first[users].astype("<u4")
    queries = np.column_stack((users, targets, first[users] >> 32)).astype("<u4")
    summary = dict(
        cutoff=CUTOFF, train_rows=len(train), future_rows=len(later),
        catalog_size=len(catalog), active_users=active, eligible=len(users),
        no_target=active - len(users), cold_users=int((seen.getnnz(axis=1)[users] == 0).sum()),
        no_past_likes=int((anchor[users] == 0).sum()),
        future_likes_outside_catalog=int((~known[m]).sum()),
        train_sha256=training.hexdigest(), catalog_sha256=sha256(catalog.tobytes()).hexdigest(),
        queries_sha256=sha256(queries.tobytes()).hexdigest(),
    )
    return summary, seen, likes, catalog, users, targets, anchor[users]


def replay(seen, likes, catalog, queries, worker):
    """Send the reference trainer compact training-only CSR rows, never targets."""
    trained = np.flatnonzero((likes.getnnz(axis=1) > 0) & (seen.getnnz(axis=1) < len(catalog)))
    rows = seen[trained] + likes[trained]
    rows.sort_indices()
    # Native-endian pipe, unlike the portable little-endian report hashes.
    codes = np.searchsorted(catalog, rows.indices).astype(np.uint32)
    codes *= 2
    codes += (rows.data == 2)
    header = np.asarray([len(trained), len(catalog), rows.nnz, queries], dtype=np.uint32)
    payload = header.tobytes() + rows.indptr.astype(np.uint32).tobytes() + codes.tobytes()
    output = subprocess.run([worker], input=payload, stdout=subprocess.PIPE,
                            check=True, timeout=600).stdout
    length = (len(trained) + len(catalog)) * 16
    vectors = np.frombuffer(output, np.float32, length).reshape(-1, 16)
    draws = np.frombuffer(output, np.uint32, offset=length * 4).reshape(1000, queries)
    if draws.max() >= queries or not np.isfinite(vectors).all():
        raise ValueError("invalid replay output")
    people = np.zeros((seen.shape[0], 16), dtype=np.float32)
    people[trained] = vectors[len(catalog):]
    # Count occurrences of *whole users*, reusing the same multiplicities
    # for the three methods and their paired differences.
    counts = np.stack([np.bincount(draw, minlength=queries) for draw in draws])
    return people, vectors[:len(catalog)].T.copy(), counts.astype(float)


def intervals(counts, values):
    means = (counts @ values) / len(values)
    return np.quantile(means, [0.025, 0.975], axis=0, method="inverted_cdf").T


def reconstruct(worker):
    summary, seen, likes, catalog, users, targets, anchors = split()
    people, items, counts = replay(seen, likes, catalog, len(users), worker)
    popular = likes.getnnz(axis=0).astype(np.float32)
    warm = anchors != 0
    by_item = likes.T.tocsr()
    baseline = None
    result = {"split": summary}
    for method in METHODS:
        covered = set()
        ordered = sha256()
        ranks = []
        metrics = []
        # Matrix multiplication counts common fans, independently of the
        # native inverted-list scorer. Bound temporary rows to one block.
        for start in range(0, len(users), 32):
            group = slice(start, start + 32)
            if method == "item_cosine":
                overlap = (by_item[anchors[group]] @ likes).toarray()
            for j, user in enumerate(users[group]):
                i = start + j
                if method == "item_cosine" and warm[i]:
                    scores = overlap[j] / np.sqrt(popular[anchors[i]] * np.maximum(popular, 1))
                elif method == "pairwise" and warm[i]:
                    # Match the specified f32 accumulation order without
                    # relying on the local BLAS reduction or fused operations.
                    dot = np.zeros(len(catalog), dtype=np.float32)
                    for weight, axis in zip(people[user], items):
                        dot += weight * axis
                    scores = np.zeros_like(popular)
                    scores[catalog] = dot
                else:
                    scores = popular
                rated = seen.indices[seen.indptr[user]:seen.indptr[user + 1]]
                candidates = np.setdiff1d(catalog, rated, assume_unique=True)
                # Start with ascending movie IDs; a stable *full* sort
                # preserves that order for every score tie.
                top = candidates[np.argsort(-scores[candidates], kind="stable")[:10]]
                covered.update(top)
                ordered.update(np.asarray([len(top), *top], dtype="<u4").tobytes())
                match = np.flatnonzero(top == targets[i])
                rank = int(match[0]) + 1 if len(match) else 0
                ranks.append(rank)
                metrics.append([bool(rank) / len(top), bool(rank), 1 / np.log2(rank + 1) if rank else 0])
        scores = np.asarray(metrics)
        if baseline is None:
            baseline = scores
        np.testing.assert_array_equal(scores[~warm], baseline[~warm])
        delta = scores - baseline
        result[method] = dict(
            macro=scores.mean(axis=0), warm=scores[warm].mean(axis=0),
            no_past_likes=scores[~warm].mean(axis=0), warm_users=int(warm.sum()),
            coverage=len(covered) / len(catalog), recommended_items=len(covered),
            rank_counts=np.bincount(ranks, minlength=11).tolist(), ordered_sha256=ordered.hexdigest(),
            gained_hits=int(np.sum(delta[:, 1] > 0)), lost_hits=int(np.sum(delta[:, 1] < 0)),
            user_ci95=intervals(counts, scores), paired_minus_popularity_ci95=intervals(counts, delta),
        )
        print(method, "miss and rank counts", result[method]["rank_counts"],
              "ordered SHA-256", ordered.hexdigest())
    return result


def check(report, reference):
    legacy = report["revision"] == FIRST
    if report["split"] != reference["split"]:
        raise ValueError("split counts or hashes differ")
    protocol = dict(seed=42, epochs=3, rank=16, metrics=["precision@10", "recall@10", "ndcg@10"])
    if not legacy:
        protocol.update(bootstrap=dict(seed=43, unit="user", resamples=1000), k=10,
                        relevance_stars=4, candidates="all unseen training movies")
        if report["dataset"]["files"][0]["sha256"] != PIN:
            raise ValueError("MovieLens pin differs")
    if any(report[key] != value for key, value in protocol.items()):
        raise ValueError("wrong ranking protocol")
    for method in METHODS:
        for key, value in reference[method].items():
            if legacy and key in {"no_past_likes", "ordered_sha256", "rank_counts",
                                  "gained_hits", "lost_hits"}:
                continue
            actual = report[method][key]
            if isinstance(value, (float, np.ndarray)):
                if np.shape(actual) != np.shape(value):
                    raise ValueError(f"{method}: wrong shape for {key}")
                np.testing.assert_allclose(actual, value, atol=1e-13, rtol=0,
                                           equal_nan=False, err_msg=f"{method}: {key}")
            elif actual != value:
                raise ValueError(f"{method}: different {key}")


def check_archive(record, reference):
    if "rounds" not in record:
        check(record, reference)
        return
    rounds = record["rounds"]
    if len(rounds) != 8 or record["threads"] != 1:
        raise ValueError("expected four pairs with one scoring thread")
    workers = {}
    first = []
    for i, row in enumerate(rounds):
        name, report = row["worker"], row["report"]
        if row["order"] != i or name not in ("base", "new") or report.get("full_sort", False):
            raise ValueError("wrong execution order or worker")
        if i % 2 == 0:
            first.append(name)
        elif name == first[-1]:
            raise ValueError("repeated worker within pair")
        key = (report["revision"], report["worker_sha256"])
        if workers.setdefault(name, key) != key or report["system"] != rounds[0]["report"]["system"]:
            raise ValueError("changed worker or host")
        rss = report["rss_mib"]
        if not (0 < rss["baseline"] <= rss["peak"] and rss["growth"] == rss["peak"] - rss["baseline"]):
            raise ValueError("invalid sampled memory")
        check(report, reference)
    if first.count("new") != 2 or workers["base"][0] == workers["new"][0]:
        raise ValueError("expected balanced order and two revisions")
    if workers["base"][1] == workers["new"][1]:
        raise ValueError("identical worker digests measure repeatability, not two builds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--worker", type=Path, default=Path("target/release/examples/movie_replay"))
    args = parser.parse_args()
    reference = reconstruct(args.worker)
    for path in args.reports:
        check_archive(json.loads(path.read_bytes()), reference)
        print(path, "matched split, scores, coverage and all 36 interval endpoints")
