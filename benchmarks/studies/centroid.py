"""How many sparse prediction batches spend the time saved fitting class means?"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

from common import fingerprint, np, publish, scipy, sklearn, threadpool_info, threadpool_limits
import psutil
from scipy import sparse
from sklearn.neighbors import NearestCentroid
import sklearn_rust as rust

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workload_curve import conditions, cpu_name, measure, ratio_interval


BEFORE = "0830d656a95b98c1426bcb37fc45a0f353fe06bc"
AFTER = "335fcf72f7f601e069baee0f134e9d5b446cfff9"
ENGINES = ("old_dense", "new_dense", "new_csr", "sklearn_dense", "sklearn_csr")
PAIRS = (("old_dense", "new_dense"), ("new_dense", "new_csr"),
         ("sklearn_dense", "new_dense"), ("sklearn_csr", "new_csr"))
SOURCES = ("src/neighbors.rs", "src/impute.rs", "src/csr.rs", "src/reduction.rs",
           "src/neighbors/search.rs", "src/neighbors/search/sparse.rs",
           "src/metrics/pairwise/distance.rs", "src/lib.rs", "bindings/src/features.rs",
           "bindings/src/neighbors.rs", "python/sklearn_rust/_base.py",
           "python/sklearn_rust/linear_model.py", "python/sklearn_rust/neighbors.py")


def documents(width, query=False):
    # Every class sees exactly the same context in the same order. Only
    # the first eight coordinates can favor a class. Each row has six terms.
    i = np.arange(512 if query else 4096)
    rep = i // 8 + (512 if query else 0)
    topic = (3 * i + rep) % 8
    size = (width - 16) // 4
    words = np.column_stack([topic, 8 + rep % 8] +
                            [16 + b * size + (rep + b) % size for b in range(4)])
    counts = np.tile([2., 2., 1., 2., 1., 2.], (len(i), 1))
    counts[:, 0] += rep % 2
    if query:
        counts[15::16] = 0.
    x = sparse.csr_matrix((counts.ravel(), words.ravel(), np.arange(0, counts.size + 1, 6)),
                          shape=(len(i), width))
    if query:
        x.eliminate_zeros()
    return x, 7 + 37 * topic


def answer(width):
    # Compute each column's multiplicity by division, without the CSR rows.
    # There are 512 documents per class. All means are exactly representable.
    size = (width - 16) // 4
    centers = np.empty((8, width))
    centers[:, :8] = 2.5 * np.eye(8)
    centers[:, 8:16] = .25
    for b, count in enumerate((1, 2, 1, 2)):
        visits = 512 // size + ((np.arange(size) - b) % size < 512 % size)
        start = 16 + b * size
        centers[:, start:start + size] = count * visits / 512
    classes = 7 + 37 * np.arange(8)
    # A nonempty query has one positive topic term. In all other coordinates
    # the centers coincide. Empty queries tie and go to the smallest class.
    labels = [7 if i % 16 == 15 else classes[(3 * (i % 8) + i // 8) % 8] for i in range(512)]
    return classes, centers, np.asarray(labels)


def buffers(x):
    return (x.indptr, x.indices, x.data) if sparse.issparse(x) else (x,)


def source(x, y, q):
    return fingerprint(*buffers(x), y, *buffers(q))


def at(revision, path):
    return subprocess.check_output(["git", "--no-pager", "show", f"{revision}:{path}"], timeout=15)


def identity(revision):
    lib = Path(rust._native.__file__)
    for path in SOURCES:
        if path.endswith(".py") and (lib.parent / Path(path).name).read_bytes() != at(revision, path):
            raise ValueError(f"wrong installed wrapper for {revision}: {path}")
    return dict(library=hashlib.sha256(lib.read_bytes()).hexdigest(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                psutil=psutil.__version__)


def checked_calls(call, outputs):
    # Keep only references to the small result arrays for comparisons outside
    # timing. Sample RSS on call zero, before any earlier result is retained.
    cpu, results = [], []

    def run():
        start = time.process_time_ns()
        out = call()
        cpu.append((time.process_time_ns() - start) / 1e6)
        results.append(outputs(out))
        return out

    costs, last = measure(run, 5)
    costs["process_cpu_ms"] = cpu[1:]
    return costs, last, results


def worker(width, engine):
    rows, y = documents(width)
    queries, _ = documents(width, query=True)
    digest = source(rows, y, queries)
    dense = engine.endswith("_dense")
    x, q = (rows.toarray(), queries.toarray()) if dense else (rows, queries)
    api = NearestCentroid if engine.startswith("sklearn") else rust.NearestCentroid
    fit, model, tables = checked_calls(lambda: api().fit(x, y), lambda m: (m.classes_, m.centroids_))
    predict, _, predictions = checked_calls(lambda: model.predict(q), lambda labels: labels)
    classes, centers, labels = answer(width)
    for ids, means in tables:
        np.testing.assert_array_equal(ids, classes)
        np.testing.assert_allclose(means, centers, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(means, model.centroids_)
    for values in predictions:
        np.testing.assert_array_equal(values, labels)
    if dense:
        np.testing.assert_array_equal(x, rows.toarray())
        np.testing.assert_array_equal(q, queries.toarray())
    if digest != source(rows, y, queries):
        raise ValueError("input mutation")
    if any(pool["num_threads"] != 1 for pool in threadpool_info()):
        raise ValueError("thread budget exceeded")
    return dict(fit=fit, predict=predict, source=digest,
                identity=identity(BEFORE if engine == "old_dense" else AFTER),
                input_bytes=sum(a.nbytes for a in (*buffers(x), y, *buffers(q))),
                decisions=fingerprint(model.classes_, predictions[-1]),
                centers=fingerprint(model.centroids_),
                max_error=float(np.max(np.abs(model.centroids_ - centers))))


def launch_orders():
    rng = random.Random(42)
    names = list(ENGINES)
    rng.shuffle(names)
    rotations = [names[i:] + names[:i] for i in range(len(names))]
    rng.shuffle(rotations)
    return [seq for order in rotations for seq in (order, order[::-1])]


def experiment(before_python):
    current = identity(AFTER)
    before = {path: hashlib.sha256(at(BEFORE, path)).hexdigest() for path in SOURCES}
    if any(at(AFTER, path) != Path(path).read_bytes() for path in SOURCES):
        raise ValueError("the treatment source changed")
    baseline = None
    orders = launch_orders()
    start = conditions()
    cases = {}
    for width in (128, 2048):
        x, y = documents(width)
        q, _ = documents(width, query=True)
        digest = source(x, y, q)
        classes, centers, labels = answer(width)
        checks, trials = {}, []
        for order in orders:
            trial = {}
            for engine in order:
                old = engine == "old_dense"
                python = before_python if old else sys.executable
                row = json.loads(subprocess.check_output(
                    [python, __file__, "--worker", str(width), engine], timeout=120))
                env = row.pop("identity")
                if old and baseline is None:
                    baseline = env["library"]
                    if baseline == current["library"]:
                        raise ValueError("expected distinct release libraries")
                if env != dict(current, library=baseline if old else current["library"]):
                    raise ValueError("worker environment changed")
                if row.pop("source") != digest or row.pop("decisions") != fingerprint(classes, labels):
                    raise ValueError("wrong input or class decision")
                trial[engine] = {op: row.pop(op) for op in ("fit", "predict")}
                if checks.setdefault(engine, row) != row:
                    raise ValueError("fit changed across rounds")
            trials.append(trial)
        ratios = {}
        for op in ("fit", "predict"):
            ratios[op] = {}
            for a, b in PAIRS:
                r = [t[a][op]["median_ms"] / t[b][op]["median_ms"] for t in trials]
                ratios[op][f"{a}_over_{b}"] = dict(median=float(np.median(r)),
                                                   interval=ratio_interval(r, balanced=True))
        cases[width] = dict(source=digest, nnz=[x.nnz, q.nnz], decisions=fingerprint(classes, labels),
                            exact_centers=fingerprint(centers), checks=checks, trials=trials, ratios=ratios)
    return dict(orders=orders, cases=cases, baseline=dict(revision=BEFORE, library=baseline, files=before),
                treatment=AFTER, library=current["library"], psutil=psutil.__version__, cpu=cpu_name(),
                rustc=subprocess.check_output(["rustc", "--version"], text=True, timeout=10).strip(),
                before=start, after=conditions())


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        with threadpool_limits(limits=1):
            print(json.dumps(worker(int(sys.argv[2]), sys.argv[3]), allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--before-python", required=True, help=f"Release environment at {BEFORE}")
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        publish(lambda: experiment(args.before_python), "benchmarks/workload_curve.py",
                *SOURCES, output=args.output)
