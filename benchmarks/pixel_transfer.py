"""Independent full-sort audit: can integer pixel ranking replace normalized f64 ranking?"""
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
        kept = np.argsort(distances, kind="stable")[:, :5]
        nearest = np.argsort(squared, kind="stable")[:, :6]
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
    actual, ordered = model.kneighbors(queries)
    np.testing.assert_array_equal(ordered, ids)
    np.testing.assert_array_equal(actual, ds)
    np.testing.assert_array_equal(model.predict(queries), vote(y, ids))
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


def main():
    print(json.dumps(dict(
        revision=subprocess.check_output(["git", "--no-pager", "rev-parse", "HEAD"], text=True).strip(),
        runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        extension_sha256=sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        host=platform.platform(), challenge=challenge(),
        cases=[audit(name, n) for name in ("mnist", "fashion-mnist") for n in (1437, 60000)]),
        indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
