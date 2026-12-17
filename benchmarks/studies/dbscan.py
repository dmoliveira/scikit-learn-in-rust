"""Compare zero separation with a magnitude gap on four identical DBSCAN graphs."""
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
from sklearn.cluster import DBSCAN
import sklearn_rust as rust

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workload_curve import conditions, cpu_name, measure, ratio_interval


BEFORE = "e3d55e0aea668782f3a76e1b47048d9f916f6948"
GROUPS = 192
ENGINES = ("old_dense", "new_dense", "old_csr", "new_csr", "sklearn_csr")
LAYOUTS = ("axis", "one_hot", "boundary", "chain")


def fixture(layout):
    """All four encodings preserve exactly the same closed radius-one graph."""
    group = np.repeat(np.arange(GROUPS), 5)
    local = np.tile([0., 0., 1., 2., 5.], GROUPS)
    key = np.zeros_like(group) if layout == "axis" else group
    indices = np.column_stack((key, (key + 1) % GROUPS, np.full_like(group, GROUPS)))
    # Every group has a different offset. In the boundary layout each group
    # column also contains ones, so a zero cannot be pruned by support.
    offset = 8. * (group + 1) if layout == "axis" else np.full_like(local, 8.)
    data = np.column_stack((offset, np.full_like(local, float(layout == "boundary")), local))
    if layout == "chain":
        # Move the local reading into the next group's column. Now 1 and 2
        # really are neighbors there, so cutting at magnitude 1 is unsafe.
        data[:, 1], data[:, 2] = local, 0.
    x = sparse.csr_matrix((data.ravel(), indices.ravel(), np.arange(0, data.size + 1, 3)),
                          shape=(len(group), GROUPS + 1))
    x.sort_indices()
    return x, np.tile([1., 1., 1., -1., 3.], GROUPS)


def answer():
    # Within a group the five masses are 3, 3, 2, 0, 3. The point at 1
    # is a border. It cannot extend the cluster to the point at 2.
    labels = np.empty((GROUPS, 5), dtype=np.intp)
    labels[:, :3] = np.arange(GROUPS)[:, None] * 2
    labels[:, 3] = -1
    labels[:, 4] = np.arange(GROUPS) * 2 + 1
    core = np.arange(5 * GROUPS).reshape(-1, 5)[:, [0, 1, 4]]
    return labels.ravel(), core.ravel()


def buffers(x):
    return (x.indptr, x.indices, x.data) if sparse.issparse(x) else (x,)


def identity():
    library = Path(rust._native.__file__)
    for module in ("_base.py", "cluster.py"):
        if (library.parent / module).read_bytes() != (Path("python/sklearn_rust") / module).read_bytes():
            raise ValueError(f"wrong installed wrapper: {module}")
    return dict(library=hashlib.sha256(library.read_bytes()).hexdigest(),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, psutil=psutil.__version__)


def worker(layout, engine):
    encoded, weights = fixture(layout)
    source = fingerprint(*buffers(encoded), weights)
    dense = engine.endswith("_dense")
    x = encoded.toarray() if dense else encoded
    api = DBSCAN if engine == "sklearn_csr" else rust.DBSCAN
    cpu = []

    def run():
        start = time.process_time_ns()
        fit = api(eps=1., min_samples=3).fit(x, sample_weight=weights)
        cpu.append((time.process_time_ns() - start) / 1e6)
        return fit

    costs, fit = measure(run, 5)
    costs["process_cpu_ms"] = cpu[1:]  # Exclude the first call with the RSS monitor.
    labels, core = answer()
    np.testing.assert_array_equal(fit.labels_, labels)
    np.testing.assert_array_equal(fit.core_sample_indices_, core)
    expected = encoded[core]
    if dense:
        expected = expected.toarray()
        np.testing.assert_array_equal(x, encoded.toarray())
    if type(fit.components_) is not type(expected) or fit.components_.shape != expected.shape:
        raise ValueError("wrong component representation")
    components = fingerprint(*buffers(fit.components_))
    if components != fingerprint(*buffers(expected)) or source != fingerprint(*buffers(encoded), weights):
        raise ValueError("component buffers or input changed")
    if any(pool["num_threads"] != 1 for pool in threadpool_info()):
        raise ValueError("thread budget exceeded")
    return dict(costs=costs, identity=identity(), source=source,
                partition=fingerprint(fit.labels_, fit.core_sample_indices_),
                components=components, input_bytes=sum(v.nbytes for v in buffers(x)),
                output_bytes=sum(v.nbytes for v in buffers(fit.components_)))


def launch_orders():
    # Each engine occupies each slot twice; resample a round and its reverse together.
    rng = random.Random(42)
    engines = list(ENGINES)
    rng.shuffle(engines)
    rotations = [engines[i:] + engines[:i] for i in range(len(engines))]
    rng.shuffle(rotations)
    return [seq for order in rotations for seq in (order, order[::-1])]


def experiment(before_python):
    current = identity()
    baseline = None
    old_source = subprocess.check_output(
        ["git", "--no-pager", "show", f"{BEFORE}:src/cluster/density.rs"], timeout=15)
    orders = launch_orders()
    cases = {}
    start = conditions()
    for layout in LAYOUTS:
        encoded, weights = fixture(layout)
        source = fingerprint(*buffers(encoded), weights)
        checks, trials = {}, []
        for order in orders:
            costs = {}
            for engine in order:
                old = engine.startswith("old_")
                python = before_python if old else sys.executable
                result = json.loads(subprocess.check_output(
                    [python, __file__, "--worker", layout, engine], timeout=180))
                env = result.pop("identity")
                if old and baseline is None:
                    baseline = env["library"]
                    if baseline == current["library"]:
                        raise ValueError("expected two different release libraries")
                if env != dict(current, library=baseline if old else current["library"]):
                    raise ValueError("worker environment changed")
                if result.pop("source") != source or result.pop("partition") != fingerprint(*answer()):
                    raise ValueError("worker used different rows or found a different partition")
                costs[engine] = result.pop("costs")
                family = engine.split("_")[-1]
                if checks.setdefault(family, result) != result:
                    raise ValueError("different component storage on the same representation")
            trials.append(costs)
        ratios = {}
        for a, b in (("old_csr", "new_csr"), ("old_dense", "new_dense"),
                     ("new_dense", "new_csr"), ("sklearn_csr", "new_csr")):
            values = [r[a]["median_ms"] / r[b]["median_ms"] for r in trials]
            ratios[f"{a}_over_{b}"] = dict(median=float(np.median(values)),
                                           interval=ratio_interval(values, balanced=True))
        cases[layout] = dict(source=source, buffers=checks, trials=trials, ratios=ratios)
    labels, core = answer()
    return dict(groups=GROUPS, shape=encoded.shape, nnz=encoded.nnz, eps=1, min_samples=3,
                partition=fingerprint(labels, core), clusters=len(set(labels) - {-1}),
                core=len(core), noise=int(np.count_nonzero(labels == -1)), orders=orders, cases=cases,
                baseline=dict(revision=BEFORE, library=baseline,
                              density_sha256=hashlib.sha256(old_source).hexdigest()),
                library=current["library"], psutil=psutil.__version__, cpu=cpu_name(),
                rustc=subprocess.check_output(["rustc", "--version"], text=True, timeout=10).strip(),
                before=start, after=conditions())


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        with threadpool_limits(limits=1):
            print(json.dumps(worker(*sys.argv[2:]), allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--before-python", required=True, help=f"Python with the release wheel from {BEFORE}")
        parser.add_argument("--output", required=True, type=Path)
        args = parser.parse_args()
        publish(lambda: experiment(args.before_python),
                "benchmarks/workload_curve.py", "python/sklearn_rust/_base.py",
                "python/sklearn_rust/cluster.py", "bindings/src/lib.rs", "bindings/src/features.rs",
                "src/cluster/density.rs", "src/metrics/pairwise/distance.rs", "src/csr.rs",
                "src/sample_weight.rs", output=args.output)
