"""One process per engine, with byte-identical dense/CSR inputs."""
from functools import partial
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
import time
import warnings

from workload_curve import measure

import numpy as np
from scipy.sparse import csr_matrix, issparse
from threadpoolctl import threadpool_limits


def pack(case):
    """Dense payloads keep the original x/y/q hash. Never densify text."""
    chunks = []
    sizes = []
    for a in (case.x, case.y, case.q):
        if a is None:
            continue
        if issparse(a):
            a = a.tocsr()
            a.sort_indices()
            if max(a.nnz, *a.shape) >= 2**31:
                raise ValueError("CSR index exceeds the local runner budget")
            sizes.append(a.nnz)
            for values in (a.indptr, a.indices):
                chunks.append(values.astype(np.int32, copy=False).tobytes())
            a = a.data
        if not np.isfinite(a).all():
            raise ValueError(f"{case.name}: non-finite input")
        chunks.append(np.asarray(a, dtype=float).tobytes())
    if len(sizes) not in (0, 2) or case.x.shape[1] != case.q.shape[1]:
        raise ValueError("expected matching train and query features")
    return b"".join(chunks), sizes


def unpack(stream, config):
    def read(shape, dtype=float):
        a = np.empty(shape, dtype=dtype)
        if stream.readinto(a) != a.nbytes:
            raise ValueError("truncated input")
        return a

    n, width, batch = config["shape"]
    sizes = iter(config["nnz"])

    def features(rows):
        if not config["nnz"]:
            return read((rows, width))
        count = next(sizes)
        indptr = read(rows + 1, np.int32)
        indices = read(count, np.int32)
        return csr_matrix((read(count), indices, indptr), shape=(rows, width))

    x = features(n)
    y = read(config["targets"]) if config["targets"] else None
    q = features(batch)
    if stream.read(1):
        raise ValueError("unexpected input after query matrix")
    return x, y, q


def online(ctor, x, y, q, repeats, timed):
    """Time each prediction before revealing its label. Reset on every replay."""
    phases = ([], [])
    n = len(x)

    def replay():
        start = time.perf_counter_ns()
        model = ctor().partial_fit(x, y[:n], classes=np.array([0, 1]))
        updates = time.perf_counter_ns() - start
        predictions = 0
        out = np.empty(len(q))
        for i in range(len(q)):
            row = q[i:i + 1]
            start = time.perf_counter_ns()
            out[i] = model.predict(row)[0]
            end = time.perf_counter_ns()
            model.partial_fit(row, y[n + i:n + i + 1])
            updates += time.perf_counter_ns() - end
            predictions += end - start
        phases[0].append(updates / 1e6)
        phases[1].append(predictions / 1e6)
        return out

    stats, output = timed(replay, repeats)
    # One CPU interval covers the interleaved stream. Reading two extra
    # clocks on every row would distort the individual latency samples.
    cpu = {k: stats.pop(k) for k in ("cpu_trials_ms", "cpu_median_ms") if k in stats}
    fit, predict = [dict(stats, trials_ms=v[1:], median_ms=float(np.median(v[1:]))) for v in phases]
    return fit, predict, output, cpu



def rust_api(engine, baseline):
    """Load the selected Rust installation with the same check as a worker."""
    if engine == "baseline":
        sys.path.insert(0, baseline)
    import sklearn_rust as api
    if engine == "baseline" and not Path(api._native.__file__).resolve().is_relative_to(baseline):
        raise ValueError("failed to load the requested baseline")
    return api


def build_identity(api, check_bytecode):
    from .builds import wrapper_digest
    return dict(extension_sha256=sha256(Path(api._native.__file__).read_bytes()).hexdigest(),
                wrapper_sha256=wrapper_digest(api, check_bytecode=check_bytecode))


def identify(engine, check_bytecode, baseline=None):
    """An identity-only subprocess: no model, input buffers or timed calls."""
    if engine not in ("rust", "baseline"):
        raise ValueError("expected a Rust engine")
    print(json.dumps(build_identity(rust_api(engine, baseline), check_bytecode)))


def run(engine, config, baseline=None):
    model, options = config["estimator"], config["options"]
    if engine == "sklearn":
        api = importlib.import_module("sklearn." + config["module"])
    else:
        api = rust_api(engine, baseline)
        # Use the historical Rust default in both wheels. The baseline
        # wheel predates the explicit bootstrap keyword.
        if model == "IsolationForest" and not options.pop("bootstrap"):
            raise ValueError("the Rust Isolation Forest binding requires bootstrap sampling")
    ctor = getattr(api, model)
    x, y, q = unpack(sys.stdin.buffer, config)
    method, repeats = config["method"], config["repeats"]
    if method in ("predict_proba", "online") or model == "RidgeClassifier":
        y = y.astype(np.int64)
    if model == "KMeans":
        rng = np.random.default_rng(options["random_state"])
        options["init"] = x[rng.choice(len(x), options["n_clusters"], replace=False)].copy()
    conversion = {}
    timed = partial(measure, record_cpu=config.get("record_cpu", False))
    replay_cpu = None
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        if method == "online":
            fit, predict, output, replay_cpu = online(ctor, x, y, q, repeats, timed)
        elif method == "retrieve":
            if engine != "sklearn":
                options["sparse_output"] = True

            def index():
                transformer = ctor(**options)
                return transformer, transformer.fit_transform(x).T

            fit, (transformer, docs) = timed(index, repeats)

            def retrieve():
                scores = (transformer.transform(q) @ docs).toarray()
                return np.argsort(-scores, axis=1, kind="stable")[:, :10]

            predict, output = timed(retrieve, repeats)
        else:
            def train():
                estimator = ctor(**options)
                return estimator.fit(x) if y is None else estimator.fit(x, y)

            fit, estimator = timed(train, repeats)
            predict, output = timed(lambda: getattr(estimator, method)(q), repeats)
            if method == "score_samples":
                output = -output
            if method == "predict_proba":
                np.testing.assert_array_equal(estimator.classes_, np.unique(y))
                if (output.shape != (q.shape[0], len(estimator.classes_)) or np.any(output < 0)
                        or np.any(output > 1)):
                    raise ValueError("invalid probability matrix")
                np.testing.assert_allclose(output.sum(axis=1), 1., rtol=0, atol=1e-12)
        if config.get("profile_csr") and config["nnz"] and engine != "sklearn":
            from sklearn_rust._base import _features
            for phase, rows in (("train", x), ("query", q)):
                conversion[phase], owned = timed(lambda: _features(rows), repeats)
                del owned
    output = np.asarray(output, dtype="<f8")
    if output.shape[0] != q.shape[0] or not np.isfinite(output).all():
        raise ValueError("invalid predictions")
    if method not in ("predict_proba", "retrieve"):
        expected = (q.shape[0],) + (() if y is None else y.shape[1:])
        if output.shape != expected:
            raise ValueError(f"expected {expected}, got {output.shape}")
    result = dict(fit=fit, predict=predict, output_shape=output.shape,
                  warnings=sorted({str(w.message).splitlines()[0] for w in caught}))
    if conversion:
        result["csr_conversion"] = conversion
    if replay_cpu:
        result["replay"] = replay_cpu
    if engine != "sklearn":
        # Both identities are collected outside the timed calls and RSS sample.
        result.update(build_identity(api, config.get("check_bytecode", False)))
    if model == "LogisticRegression":
        result["iterations"] = int(estimator.n_iter_[0])
    if model == "QuantileRegressor":
        # Independent of the timed calls. These studies use an unweighted
        # objective, so each dual entry has mass 1 / n.
        result["iterations"] = int(estimator.n_iter_)
        residual = y - estimator.predict(x)
        quantile = options["quantile"]
        penalty = options["alpha"]
        cost = np.maximum(quantile * residual, (quantile - 1) * residual).mean()
        result["objective"] = float(cost + penalty * abs(estimator.coef_).sum())
        if engine != "sklearn":
            dual = estimator.dual_
            gap = abs(result["objective"] - y @ dual)
            violation = max(0., (quantile - 1) / len(y) - dual.min(), dual.max() - quantile / len(y),
                            abs(x.T @ dual).max() - penalty)
            if options["fit_intercept"]:
                violation = max(violation, abs(dual.sum()))
            if (not estimator.converged_ or not np.isfinite(dual).all()
                    or not np.isclose(estimator.objective_, result["objective"], rtol=estimator.tol,
                                      atol=estimator.tol)
                    or violation > estimator.tol or gap > estimator.tol * (1 + result["objective"])):
                raise ValueError("quantile certificate failed")
            result.update(dual_gap=float(gap), max_violation=float(violation))
    if model == "KMeans":
        centers = np.asarray(estimator.cluster_centers_, dtype="<f8")
        result.update(iterations=int(estimator.n_iter_), inertia=float(estimator.inertia_),
                      centers_sha256=sha256(centers.tobytes()).hexdigest())
    if model == "RidgeClassifier":
        # Labels can hide changes near a decision boundary. Check all margins
        # separately, outside both response timing and the RSS sample.
        np.testing.assert_array_equal(estimator.classes_, np.unique(y))
        margins = np.asarray(estimator.decision_function(q), dtype="<f8")
        if not np.isfinite(margins).all():
            raise ValueError("non-finite margins")
        result["margin_shape"] = margins.shape
    sys.stdout.buffer.write(json.dumps(result, allow_nan=False).encode() + b"\n")
    sys.stdout.buffer.write(output.tobytes())
    if model == "RidgeClassifier":
        sys.stdout.buffer.write(margins.tobytes())
