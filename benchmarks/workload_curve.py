"""Paired, single-thread workload curves. Run from the repository root.

The parent prepares one set of float64 buffers. Each timed worker receives
exactly those bytes in a new process, in a shuffled order in every round.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import threading
import time

for key in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import psutil
from scipy.special import expit
from threadpoolctl import threadpool_info, threadpool_limits

WORKER = "target/release/examples/workload_curve"
BATCHES = (1, 32, 360, 4096)


def measure(fn, repeats):
    process = psutil.Process()
    rss = lambda: process.memory_info().rss / 2**20
    baseline = rss()
    samples = [baseline]
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.0005):
            samples.append(rss())

    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        value = fn()
        samples.append(rss())
    finally:
        stop.set()
        thread.join()
    times = []
    for _ in range(repeats):
        del value
        then = time.perf_counter_ns()
        value = fn()
        times.append((time.perf_counter_ns() - then) / 1e6)
    return dict(trials_ms=times, median_ms=float(np.median(times)), baseline_mib=baseline,
                peak_mib=max(samples), extra_mib=max(samples) - baseline), value


def python_worker(engine, kind, n, width, batch, repeats):
    if engine == "binding":
        import sklearn_rust as api
    elif kind == "knn":
        import sklearn.neighbors as api
    else:
        import sklearn.linear_model as api
    def read(shape):
        values = np.empty(shape, dtype="=f8")
        if sys.stdin.buffer.readinto(values) != values.nbytes:
            raise ValueError("truncated input")
        return values

    x, y, q = read((n, width)), read(n), read((batch, width))
    if kind == "knn":
        kwargs = {"algorithm": "brute"} if engine == "brute" else {}
        construct = lambda: api.KNeighborsClassifier(**kwargs)
    elif kind == "logistic":
        kwargs = {} if engine == "binding" else {"solver": "lbfgs"}
        construct = lambda: api.LogisticRegression(tol=1e-8, max_iter=500, **kwargs)
    else:
        construct = api.Ridge
    if kind != "ridge":
        y = y.astype(np.int64)
    with threadpool_limits(limits=1):
        fit, model = measure(lambda: construct().fit(x, y), repeats)
        fn = model.predict_proba if kind == "logistic" else model.predict
        predict, predictions = measure(lambda: fn(q), repeats)
        if kind == "logistic":
            predictions = predictions[:, 1]
        out = dict(fit=fit, predict=predict, predictions=predictions.tolist())
        if kind == "knn":
            distances, ids = model.kneighbors(q)
            out.update(graph=np.stack((ids, distances), axis=2).tolist(),
                       method=getattr(model, "_fit_method", "scan"))
        else:
            out.update(coef=np.ravel(model.coef_).tolist(), intercept=float(np.ravel(model.intercept_)[0]),
                       steps=int(model.n_iter_[0]) if kind == "logistic" else None)
    print(json.dumps(out, allow_nan=False))


def image_data(name, n, *, test_rows=360):
    if name == "digits":
        from sklearn.datasets import load_digits
        ids = json.loads(subprocess.check_output([WORKER, "permutation"]))
        x, y = load_digits(return_X_y=True)
        return x[ids[:n]], y[ids[:n]], x[ids[n:]], y[ids[n:]]
    subprocess.run(["target/release/sklearn-bench", "dataset", "verify", name],
                   check=True, stdout=subprocess.DEVNULL)
    root = Path("target/datasets") / name

    def read(part, count):
        with gzip.open(root / f"{part}-images-idx3-ubyte.gz") as f:
            x = np.frombuffer(f.read(16 + count * 784), dtype=np.uint8, offset=16)
        with gzip.open(root / f"{part}-labels-idx1-ubyte.gz") as f:
            y = np.frombuffer(f.read(8 + count), dtype=np.uint8, offset=8)
        return x.reshape(count, 784) / 255., y
    return *read("train", n), *read("t10k", test_rows)


def workloads(suite):
    if suite in ("digits", "images"):
        # The duplicate zero and four equidistant points straddle k=5.
        x = np.zeros((6, 64))
        x[:, 0] = [0, 0, -1, 1, -1, 1]
        yield "ties", "knn", x, [1, 0, 0, 1, 0, 1], np.zeros((9, 64)), np.zeros(9)
        names = ["digits"] if suite == "digits" else ["digits", "mnist", "fashion-mnist"]
        for name in names:
            for n in ([1437] if name == "digits" else [1437, 60000]):
                x, y, q, truth = image_data(name, n)
                for batch in (BATCHES if n == 1437 else [32]):
                    ids = np.arange(batch) % len(q)
                    yield name, "knn", x, y, q[ids], truth[ids]
    else:
        for n, p, condition in [(512, 12, "regular"), (8192, 12, "regular"),
                                (8192, 64, "regular"), (8192, 64, "collinear")]:
            rng = np.random.default_rng(42)
            x, q = rng.normal(size=(n, p)), rng.normal(size=(4096, p))
            if condition == "collinear":
                for arr in (x, q):
                    arr[:, -1] = arr[:, 0] + 1e-5 * arr[:, -1]
            signal = 1.3 * x[:, 0] - x[:, 1] + .5
            for kind, y in (("ridge", signal + rng.normal(size=n)),
                            ("logistic", rng.binomial(1, expit(signal)))):
                for batch in (32, 4096):
                    yield condition, kind, x, y, q[:batch], None


def oracle(x, q):
    """Exact full-sort control on each distinct query; no top-k cutoff."""
    from scipy.spatial.distance import cdist
    unique, inverse = np.unique(q, axis=0, return_inverse=True)
    distances = cdist(unique, x)
    ids = np.argsort(distances, axis=1, kind="stable")[:, :5]
    return ids[inverse], np.take_along_axis(distances, ids, axis=1)[inverse]


def check_neighbors(result, x, y, q, truth, control, rust):
    graph = np.array(result.pop("graph"))
    ids, distances = graph[:, :, 0].astype(int), graph[:, :, 1]
    expected_ids, expected_distances = control
    np.testing.assert_allclose(distances, expected_distances, atol=1e-10, rtol=0)
    if np.any(ids < 0) or np.any(ids >= len(x)) or np.any(np.diff(np.sort(ids), axis=1) == 0):
        raise ValueError("invalid neighbor IDs")
    # Validate each reported ID, including alternative legal boundary ties.
    for j in range(5):
        np.testing.assert_allclose(np.linalg.norm(x[ids[:, j]] - q, axis=1), distances[:, j],
                                   atol=1e-10, rtol=0)
    if rust:
        np.testing.assert_array_equal(ids, expected_ids)
    pred = np.asarray(result.pop("predictions"))
    votes = [np.bincount(y[row], minlength=10).argmax() for row in ids]
    np.testing.assert_array_equal(pred, votes)
    return pred, dict(accuracy=float(np.mean(pred == truth)),
                      reordered_rows=int(np.any(expected_ids != ids, axis=1).sum()),
                      different_sets=int(np.any(np.sort(expected_ids) != np.sort(ids), axis=1).sum()),
                      max_distance_error=float(np.max(abs(expected_distances - distances))))


def check_linear(result, x, y, kind):
    w = np.array(result.pop("coef"))
    scores = x @ w + result.pop("intercept")
    residual = (expit(scores) if kind == "logistic" else scores) - y
    gradient = np.r_[x.T @ residual + w, residual.sum()] / len(x)
    norm = float(np.max(np.abs(gradient)))
    if not np.isfinite(norm) or norm > 1e-5:
        raise ValueError(f"unsolved {kind} system: scaled residual {norm}")
    return np.array(result.pop("predictions")), dict(gradient_inf=norm)


def compare(name, kind, x, y, q, truth, rounds, repeats, order, expected=None):
    y = np.asarray(y)
    args = [kind, str(len(x)), str(x.shape[1]), str(len(q)), str(repeats)]
    buffers = b"".join(np.asarray(a, dtype="=f8").tobytes() for a in (x, y, q))
    inputs = dict(name=name, model=kind, shape=[len(x), x.shape[1], len(q)],
                  sha256=hashlib.sha256(buffers).hexdigest())
    if expected is not None and any(expected[k] != value for k, value in inputs.items()):
        raise ValueError(f"unmatched input buffers: {inputs}")
    engines = ["native", "brute", "default"] if kind == "knn" else ["native", "binding", "sklearn"]
    if kind == "knn":
        control = oracle(x, q)
    trials, quality = [], {}
    for _ in range(rounds):
        order.shuffle(engines)
        trial, outputs, checks = {}, {}, {}
        for engine in engines:
            command = [WORKER] if engine == "native" else [sys.executable, __file__, "--worker", engine]
            process = subprocess.run(command + args, input=buffers, capture_output=True, timeout=180)
            if process.returncode:
                raise RuntimeError(process.stderr.decode())
            result = json.loads(process.stdout)
            if kind == "knn":
                pred, metrics = check_neighbors(result, x, y, q, truth, control, engine == "native")
            else:
                pred, metrics = check_linear(result, x, y, kind)
            outputs[engine] = pred
            checks[engine] = metrics
            trial[engine] = result
        for engine, values in outputs.items():
            if kind == "knn":
                checks[engine]["label_disagreements"] = int(np.sum(values != outputs["native"]))
            else:
                gap = float(np.max(abs(values - outputs["native"])))
                if gap > (1e-5 if kind == "logistic" else 1e-8):
                    raise ValueError(f"prediction difference: {gap}")
                checks[engine]["max_prediction_error"] = gap
        if quality and checks != quality:
            raise ValueError("non-reproducible metrics")
        quality = checks
        trials.append(trial)
    return dict(**inputs, quality=quality, trials=trials)


def summary(row):
    trials = row["trials"]
    native = np.array([t["native"]["predict"]["median_ms"] for t in trials])
    out = {"native_ms": float(np.median(native))}
    for engine in sorted(set(trials[0]) - {"native"}):
        reference = np.array([t[engine]["predict"]["median_ms"] for t in trials])
        ratio = reference / native
        rng = np.random.default_rng(42)
        replicates = np.median(rng.choice(ratio, size=(2000, len(ratio))), axis=1)
        fit_gap = np.median([t["native"]["fit"]["median_ms"] - t[engine]["fit"]["median_ms"]
                             for t in trials])
        saved = float(np.median(reference - native))
        out[engine] = dict(predict_ms=float(np.median(reference)), ratio=float(np.median(ratio)),
                           interval=np.percentile(replicates, [2.5, 97.5]).tolist(),
                           native_extra_fit_ms=float(fit_gap), saved_per_batch_ms=saved,
                           recover_batches=0 if fit_gap <= 0 else math.ceil(fit_gap / saved) if saved > 0 else None)
    return out


def cpu_name():
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            field, _, value = line.partition(":")
            if field.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def conditions():
    if sys.platform == "darwin":
        thermal = subprocess.check_output(["pmset", "-g", "therm"], text=True).strip()
    else:
        sensors = getattr(psutil, "sensors_temperatures", dict)()
        thermal = {name: [r.current for r in rows if r.current is not None and math.isfinite(r.current)]
                   for name, rows in sensors.items()}
        if not any(thermal.values()):
            thermal = "temperature sensors not exposed"
    return dict(utc=datetime.now(timezone.utc).isoformat(), load=os.getloadavg(), thermal=thermal)


def match_archive(path, suite):
    """Check case identity before timing; the pinned archive is not a speed threshold."""
    data = path.read_bytes()
    host, *rows = map(json.loads, data.splitlines())
    if host["seed"] != 42 or host["threads"] != 1:
        raise ValueError("comparison archive uses a different seed or thread budget")
    if suite == "digits":
        rows = [r for r in rows if r["name"] in ("ties", "digits")]
    return dict(revision=host["revision"], sha256=hashlib.sha256(data).hexdigest()), rows


def main():
    import sklearn
    import scipy
    if (sklearn.__version__, np.__version__, scipy.__version__) != ("1.10.0", "2.3.5", "1.18.1"):
        raise SystemExit("install benchmarks/requirements.txt")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("digits", "images", "linear"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--match", type=Path, help="require the ordered input hashes in this earlier JSONL")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or not 1 <= args.repeats <= 100:
        parser.error("positive rounds and 1–100 repeats required")
    rng = random.Random(42)
    system = dict(host=platform.platform(), cpu=cpu_name(), architecture=platform.machine(),
                  cpu_count=os.cpu_count(), threads=1, seed=42, suite=args.suite,
                  rounds=args.rounds, repeats=args.repeats, scipy=scipy.__version__,
                  compiler=subprocess.check_output(["rustc", "--version"], text=True).strip(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  worker_sha256=hashlib.sha256(Path(WORKER).read_bytes()).hexdigest(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                  runtime=[{k: item[k] for k in ("internal_api", "num_threads", "version")}
                           for item in threadpool_info()], initial=conditions())
    system["numpy_blas"] = np.__config__.show(mode="dicts")["Build Dependencies"]["blas"]["name"]
    jobs = workloads(args.suite)
    if args.match:
        system["matched_archive"], expected = match_archive(args.match, args.suite)
        paired = zip(jobs, expected, strict=True)
    else:
        paired = ((job, None) for job in jobs)
    with args.output.open("x") as out:
        print(json.dumps(system, allow_nan=False), file=out, flush=True)
        for job, expected_row in paired:
            row = compare(*job, args.rounds, args.repeats, rng, expected_row)
            row["summary"] = summary(row)
            row["after"] = conditions()
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(row["name"], row["model"], row["shape"], "checked", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        python_worker(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]))
    else:
        main()
