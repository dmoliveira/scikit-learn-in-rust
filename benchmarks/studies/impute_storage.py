"""Measure the same numeric imputation with dense and sparse storage."""
import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import warnings

from common import fingerprint, np, publish, threadpool_info, threadpool_limits
import psutil
from scipy import sparse
from sklearn import impute
import sklearn_rust as rust

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workload_curve import conditions, cpu_name, measure, ratio_interval


ROWS, WIDTH = 32_768, 256
ENGINES = ("binding_dense", "binding_csr", "sklearn_csr")
CASES = ("mean", "median", "flags")


def fixture():
    i = np.arange(ROWS)
    columns = np.tile([0, 1, WIDTH - 2, WIDTH - 1], (ROWS, 1))
    columns[:, 1] += i % (WIDTH - 3)
    # The last column is never observed. The penultimate has only zeros
    # and gaps. In the first the observed triples are [1, 1, 4].
    data = np.column_stack((np.array([1., np.nan, 1., 4.])[i % 4], i % 5 - 2,
                            np.where(i % 8 == 0, np.nan, 0.), np.full(ROWS, np.nan)))
    return sparse.csr_matrix((data.ravel(), columns.ravel(), np.arange(0, data.size + 1, 4)),
                             shape=(ROWS, WIDTH))


def expected(case):
    # Construct the answer by output coordinate, independently of the CSR
    # offsets. Include zero slots even when all imputed values there are 0.
    i = np.arange(ROWS)
    flags = sparse.csc_matrix(np.column_stack((i % 4 == 1, i % 8 == 0, np.ones(ROWS, bool))))
    if case == "flags":
        return flags, None
    fill = 2. if case == "mean" else 1.
    readings = np.where(i % 4 == 1, fill, np.where(i % 4 == 3, 4., 1.))
    rotating = 1 + i % (WIDTH - 3)
    columns = np.r_[np.zeros_like(i), rotating, np.full_like(i, WIDTH - 2)]
    values = sparse.csc_matrix((np.r_[readings, i % 5 - 2, np.zeros(ROWS)], (np.tile(i, 3), columns)),
                               shape=(ROWS, WIDTH - 1))
    stats = np.zeros(WIDTH)
    if case == "mean":
        stats = np.bincount(rotating, weights=i % 5 - 2, minlength=WIDTH) / ROWS
    stats[0], stats[-1] = fill, np.nan
    return sparse.hstack((values, flags), format="csc"), stats


def buffers(x):
    return (x.indptr, x.indices, x.data) if sparse.issparse(x) else (x,)


def native_hash():
    library = Path(rust._native.__file__).resolve()
    if library.parent != Path("python/sklearn_rust").resolve():
        raise ValueError("build the local extension with maturin develop --release --locked")
    return hashlib.sha256(library.read_bytes()).hexdigest()


def worker(case, engine):
    x = fixture()
    source = fingerprint(*buffers(x))
    if engine == "binding_dense":
        x = x.toarray()
    api = impute if engine == "sklearn_csr" else rust
    model = (api.MissingIndicator() if case == "flags" else
             api.SimpleImputer(strategy=case, add_indicator=True))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping features without any observed values")
        costs, out = measure(lambda: model.fit_transform(x), 5)
    answer, stats = expected(case)
    indicator = model if stats is None else model.indicator_
    np.testing.assert_array_equal(indicator.features_, [0, WIDTH - 2, WIDTH - 1])
    if stats is not None:
        np.testing.assert_allclose(model.statistics_, stats, atol=1e-12, rtol=0)
    if out.dtype != answer.dtype or out.shape != answer.shape:
        raise ValueError("wrong projection")
    if sparse.issparse(x):
        if fingerprint(*buffers(x)) != source:
            raise ValueError("input buffers changed")
        if getattr(out, "format", None) != "csc" or not out.has_canonical_format:
            raise ValueError("expected canonical CSC")
        np.testing.assert_array_equal(out.indptr, answer.indptr)
        np.testing.assert_array_equal(out.indices, answer.indices)
        np.testing.assert_array_equal(out.data, answer.data)
    else:
        for start in range(0, ROWS, 256):
            chunk = slice(start, start + 256)
            np.testing.assert_allclose(out[chunk], answer[chunk].toarray(), atol=1e-12, rtol=0)
    if any(p["num_threads"] != 1 for p in threadpool_info()):
        raise ValueError("worker exceeded thread limit")
    return dict(costs=costs, source=source, library=native_hash(), shape=out.shape,
                input_bytes=sum(b.nbytes for b in buffers(x)),
                output_bytes=sum(b.nbytes for b in buffers(out)),
                output_sha256=fingerprint(*buffers(out)))


def experiment():
    """Check each value and measure fit_transform in fresh workers, in all six orders."""
    # A confidence interval resamples whole forward/reverse pairs.
    orders = [order for order in itertools.permutations(ENGINES) if order[0] < order[-1]]
    random.Random(42).shuffle(orders)
    orders = [o for order in orders for o in (order, order[::-1])]
    results = {}
    library, source = native_hash(), fingerprint(*buffers(fixture()))
    before = conditions()
    for case in CASES:
        checks, trials = {}, []
        for order in orders:
            trial = {}
            for engine in order:
                data = json.loads(subprocess.check_output(
                    [sys.executable, __file__, "--worker", case, engine], timeout=90))
                if (data.pop("source"), data.pop("library")) != (source, library):
                    raise ValueError("different input or extension")
                trial[engine] = data.pop("costs")
                if checks.setdefault(engine, data) != data:
                    raise ValueError("output changed across rounds")
            trials.append(trial)
        if checks["binding_csr"] != checks["sklearn_csr"]:
            raise ValueError("sparse output buffers disagree")
        times = np.array([[r[k]["median_ms"] for k in ENGINES] for r in trials])
        ratios = {k: ratio_interval(times[:, i] / times[:, 1], balanced=True)
                  for i, k in enumerate(ENGINES) if i != 1}
        results[case] = dict(buffers=checks, trials=trials, time_over_binding_csr_95=ratios)
    compiler = subprocess.check_output(["rustc", "--version"], text=True, timeout=10).strip()
    return dict(rows=ROWS, width=WIDTH, source=source, library=library, psutil=psutil.__version__, rustc=compiler,
                cpu=cpu_name(), before=before, after=conditions(), orders=orders, cases=results)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        with threadpool_limits(limits=1):
            print(json.dumps(worker(*sys.argv[2:]), allow_nan=False))
    else:
        publish(experiment, "benchmarks/workload_curve.py", "python/sklearn_rust/impute.py",
                "python/sklearn_rust/_base.py", "bindings/src/features.rs",
                "bindings/src/transforms.rs", "src/impute.rs", "src/impute/sparse.rs")
