"""Independent full-sort audit: can integer pixel ranking replace normalized f64 ranking?"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

from digits_transfer import fingerprint
from workload_curve import BATCHES, image_data, np
import scipy
from scipy.spatial.distance import cdist
from sklearn_rust import KNeighborsClassifier, _native


def vote(y, neighbors):
    return np.array([np.bincount(y[row], minlength=10).argmax() for row in neighbors])


def rank(x, y, queries):
    """Two separate distance matrices and stable full sorts. No pruning or early cutoff."""
    pixels = x * 255
    np.rint(pixels, out=pixels)
    for start in range(0, len(x), 1024):
        np.testing.assert_array_equal(pixels[start:start+1024] / 255, x[start:start+1024])
    blocks = []
    for start in range(0, len(queries), 16):
        q = queries[start:start+16]
        raw = np.rint(q * 255)
        np.testing.assert_array_equal(raw / 255, q)
        distances = cdist(q, x)
        # Every sum of squares here is an exactly representable integer.
        squared = cdist(raw, pixels, "sqeuclidean")
        # Retaining a view here would keep both entire 60,000-column sorts
        # alive for all 10,000 queries.
        kept = np.argsort(distances, kind="stable")[:, :5].copy()
        nearest = np.argsort(squared, kind="stable")[:, :6].copy()
        ds = np.take_along_axis(distances, kept, axis=1)
        shells = np.take_along_axis(squared, nearest, axis=1)
        # Recheck the reported distances in original feature order. A vectorized
        # reduction over the last dimension can reassociate additions.
        sums = np.add.accumulate((q[:, None] - x[kept]) ** 2, axis=2)
        np.testing.assert_array_equal(ds, np.sqrt(sums[:, :, -1]))
        np.testing.assert_array_equal(np.take_along_axis(squared, kept, axis=1), shells[:, :5])
        blocks.append((kept, ds, nearest[:, :5], shells))
    ids, ds, raw_ids, shells = (np.concatenate(parts) for parts in zip(*blocks, strict=True))
    tied = shells[:, 4] == shells[:, 5]
    changed = np.any(np.sort(ids) != np.sort(raw_ids), axis=1)
    if np.any(changed & ~tied):
        raise ValueError("different neighbor set without a tied boundary")
    counts = dict(queries=len(ids), boundary_ties=int(tied.sum()),
                  reordered=int(np.any(ids != raw_ids, axis=1).sum()),
                  changed_set=int(changed.sum()), changed_vote=int((vote(y, ids) != vote(y, raw_ids)).sum()),
                  different_distances=int((ds != np.sqrt(shells[:, :5]) / 255).sum()),
                  max_distance_gap=float(np.max(abs(ds - np.sqrt(shells[:, :5]) / 255))))
    model = KNeighborsClassifier(n_neighbors=5).fit(x, y)
    batch = 256 if len(queries) == 10000 else len(queries)
    for start in range(0, len(queries), batch):
        rows = slice(start, start + batch)
        actual, ordered = model.kneighbors(queries[rows])
        np.testing.assert_array_equal(ordered, ids[rows])
        np.testing.assert_array_equal(actual, ds[rows])
        np.testing.assert_array_equal(model.predict(queries[rows]), vote(y, ids[rows]))
    return ids, ds, counts


def challenge():
    # In exact arithmetic all rows are at the same distance. Returning IDs
    # 0..4 votes for 0. Let the last row win by one ULP: the vote becomes 1.
    x = np.zeros((1024, 64))
    x[:13, :3] = [129, 1, 1]
    x[12, :3] = [1, 1, 129]
    x[13:] = 255
    y = np.zeros(len(x), dtype=int)
    y[[0, 1, 12]] = 1
    q = np.zeros((32, 64))
    ids, ds, counts = rank(x / 255, y, q)
    np.testing.assert_array_equal(ids, np.tile([12, 0, 1, 2, 3], (len(q), 1)))
    np.testing.assert_array_equal(np.nextafter(ds[:, 0], np.inf), ds[:, 1])
    if counts["changed_vote"] != len(q):
        raise ValueError("the constructed tie did not change the vote")
    return dict(ids=ids[0].tolist(), distances=[v.hex() for v in ds[0]], **counts)


def audit(name, n):
    x, y, test, truth = image_data(name, n)
    batches = BATCHES if n == 1437 else (32, 256)
    ids, ds, counts = rank(x, y, test[:max(batches)])
    digests = {}
    for size in batches:
        at = np.arange(size) % len(test)
        digests[size] = fingerprint(x, y, test[at], truth, ids[at], ds[at])
    return dict(dataset=name, train=n, distinct_queries=counts, batches=digests)


def voting(y, ids, truth):
    """Hold the selected neighbors fixed. Reverse only the priority of the ten labels."""
    votes = np.array([np.bincount(y[row], minlength=10) for row in ids])
    winners = votes == votes.max(axis=1, keepdims=True)
    first = winners.argmax(axis=1)
    last = 9 - winners[:, ::-1].argmax(axis=1)
    tied = first != last
    examples = [dict(query=int(i), neighbors=ids[i].tolist(), labels=y[ids[i]].tolist(),
                     truth=int(truth[i]), first=int(first[i]), last=int(last[i]))
                for i in np.flatnonzero(tied)[:3]]
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (truth, first), 1)
    tp = confusion.diagonal()
    support = confusion.sum(axis=1)
    return last, dict(
        tied=int(tied.sum()), five_way=int((winners.sum(axis=1) == 5).sum()),
        first_only=int((tied & (first == truth)).sum()), last_only=int((tied & (last == truth)).sum()),
        original_correct=int((first == truth).sum()), reversed_correct=int((last == truth).sum()),
        class_errors=(support - tp).tolist(), test_counts=support.tolist(),
        balanced_accuracy=float(np.mean(tp / support)),
        macro_f1=float(np.mean(2 * tp / (support + confusion.sum(axis=0)))),
        examples=examples)


def check_graph(x, y, queries):
    """Read the production binding's graph in the same batches as the reference run."""
    model = KNeighborsClassifier(n_neighbors=5).fit(x, y)
    graph = []
    for start in range(0, len(queries), 256):
        q = queries[start:start+256]
        distances, ids = model.kneighbors(q)
        np.testing.assert_array_equal(model.predict(q), vote(y, ids))
        graph.append((ids, distances))
    return tuple(np.concatenate(chunks) for chunks in zip(*graph, strict=True))


def full(name, reference=None):
    x, y, q, truth = image_data(name, 60000, test_rows=10000)
    if reference is None:
        ids, ds, counts = rank(x, y, q)
    else:
        ids, ds = check_graph(x, y, q)
    last, results = voting(y, ids, truth)
    # These are actual refits with a bijective recoding, not alternative votes
    # obtained by sorting the original predictions.
    model = KNeighborsClassifier(n_neighbors=5).fit(x, 9 - y)
    for start in range(0, len(q), 256):
        rows = slice(start, start + 256)
        np.testing.assert_array_equal(9 - model.predict(q[rows]), last[rows])
    root = Path("target/datasets") / name
    archives = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.gz"))}
    case = dict(dataset=name, train=len(x), archives=archives)
    if reference is None:
        case["distinct_queries"] = counts
    hashes = fingerprint(x, y, q, truth, ids, ds)
    case.update(voting=results, **hashes)
    if reference is None:
        return case
    for key, value in case.items():
        if reference[key] != value:
            raise ValueError(f"{name} disagrees with the full sort: {key}")
    return dict(dataset=name, queries=len(q), ordered_distances=ids.size, batch=256,
                reversed_correct=results["reversed_correct"], **hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true",
                       help="all 10,000 official queries per dataset, including reversed class order")
    group.add_argument("--check-full", type=Path, metavar="ORACLE",
                       help="compare the current classifier against saved --full fingerprints")
    args = parser.parse_args()
    datasets = ("mnist", "fashion-mnist")
    reference = {}
    source = {}
    if args.check_full:
        raw = args.check_full.read_bytes()
        oracle = json.loads(raw)
        if [r["dataset"] for r in oracle["cases"]] != list(datasets):
            parser.error("expected a full-sort oracle for both datasets")
        reference = {r["dataset"]: r for r in oracle["cases"]}
        source = dict(oracle_revision=oracle["revision"], oracle_sha256=sha256(raw).hexdigest())
    print(json.dumps(dict(
        revision=subprocess.check_output(["git", "--no-pager", "rev-parse", "HEAD"], text=True).strip(),
        runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        extension_sha256=sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        host=platform.platform(), challenge=challenge(), **source,
        cases=([full(name, reference.get(name)) for name in datasets] if args.full or reference else
               [audit(name, n) for name in datasets for n in (1437, 60000)])),
        indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
