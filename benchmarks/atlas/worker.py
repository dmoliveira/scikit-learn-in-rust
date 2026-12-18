"""One process per engine, with byte-identical dense/CSR inputs."""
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


def online(ctor, x, y, q, repeats):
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

    stats, output = measure(replay, repeats)
    fit, predict = [dict(stats, trials_ms=v[1:], median_ms=float(np.median(v[1:]))) for v in phases]
    return fit, predict, output


def run(engine, config, baseline=None):
    model, options = config["estimator"], config["options"]
    if engine == "sklearn":
        api = importlib.import_module("sklearn." + config["module"])
    else:
        if engine == "baseline":
            sys.path.insert(0, baseline)
        import sklearn_rust as api
        if engine == "baseline" and not Path(api._native.__file__).resolve().is_relative_to(baseline):
            raise ValueError("failed to load the requested baseline")
        # Both Rust bindings always sample rows with replacement. Only
        # scikit-learn exposes the flag (and defaults to no replacement).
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
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        if method == "online":
            fit, predict, output = online(ctor, x, y, q, repeats)
        elif method == "retrieve":
            if engine != "sklearn":
                options["sparse_output"] = True

            def index():
                transformer = ctor(**options)
                return transformer, transformer.fit_transform(x).T

            fit, (transformer, docs) = measure(index, repeats)

            def retrieve():
                scores = (transformer.transform(q) @ docs).toarray()
                return np.argsort(-scores, axis=1, kind="stable")[:, :10]

            predict, output = measure(retrieve, repeats)
        else:
            def train():
                estimator = ctor(**options)
                return estimator.fit(x) if y is None else estimator.fit(x, y)

            fit, estimator = measure(train, repeats)
            predict, output = measure(lambda: getattr(estimator, method)(q), repeats)
            if method == "score_samples":
                output = -output
            if method == "predict_proba":
                np.testing.assert_array_equal(estimator.classes_, np.unique(y))
                if (output.shape != (q.shape[0], len(estimator.classes_)) or np.any(output < 0)
                        or np.any(output > 1)):
                    raise ValueError("invalid probability matrix")
                np.testing.assert_allclose(output.sum(axis=1), 1., rtol=0, atol=1e-12)
    output = np.asarray(output, dtype="<f8")
    if output.shape[0] != q.shape[0] or not np.isfinite(output).all():
        raise ValueError("invalid predictions")
    if method not in ("predict_proba", "retrieve"):
        expected = (q.shape[0],) + (() if y is None else y.shape[1:])
        if output.shape != expected:
            raise ValueError(f"expected {expected}, got {output.shape}")
    result = dict(fit=fit, predict=predict, output_shape=output.shape,
                  warnings=sorted({str(w.message).splitlines()[0] for w in caught}))
    if engine != "sklearn":
        result["extension_sha256"] = sha256(Path(api._native.__file__).read_bytes()).hexdigest()
    if model == "LogisticRegression":
        result["iterations"] = int(estimator.n_iter_[0])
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
