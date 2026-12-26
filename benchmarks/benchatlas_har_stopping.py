"""Diagnose HAR multinomial logistic fits at common stopping tolerances."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from unittest.mock import patch
import warnings

from benchatlas import cases, cpu_name, engine_orders, worker
from atlas.builds import wrapper_digest
from benchatlas_iteration import FROZEN, digest
import numpy as np
import scipy
from scipy.special import logsumexp, softmax
import sklearn
from sklearn.metrics import f1_score, log_loss, recall_score
from threadpoolctl import threadpool_limits


SETTINGS = ((1e-4, 500), (1e-6, 2000), (1e-8, 2000))
ROUNDS = 6
GRADIENT_TARGET = 1e-6


def certificate(x, codes, weights, intercept):
    """Mean multinomial NLL plus unit L2 on slopes, in either engine's units."""
    n = len(x)
    scores = x @ weights.T + intercept
    normalizer = logsumexp(scores, axis=1)
    mass = np.exp(scores - normalizer[:, None])
    mass[np.arange(n), codes] -= 1.
    loss = (normalizer - scores[np.arange(n), codes]).mean() + .5 * np.sum(weights**2) / n
    return loss, (mass.T @ x + weights) / n, mass.mean(axis=0)


def check_certificate():
    # One row per class, with nonconsecutive labels in a different row order.
    x = np.array([[1., 0.], [0., 2.], [-1., -2.]])
    labels = np.array([11, 4, 27])
    y = np.searchsorted([4, 11, 27], labels)
    w, b = np.zeros((3, 2)), np.zeros(3)
    loss, dw, db = certificate(x, y, w, b)
    np.testing.assert_allclose(loss, np.log(3), rtol=0, atol=2e-16)
    np.testing.assert_allclose(dw, [[0., -2 / 3], [-1 / 3, 0.], [1 / 3, 2 / 3]],
                               rtol=0, atol=2e-16)
    np.testing.assert_allclose(db, 0., rtol=0, atol=2e-16)
    # Check the penalized slope and intercept directions at a nonzero point.
    w = np.array([[.3, -.2], [-.25, .1], [.1, .13]])
    b = np.array([-.14, .17, .21])
    direction = np.array([[.8, -.7], [-.3, .6], [.2, .4]])
    offset = np.array([.9, -1.2, .1])
    _, dw, db = certificate(x, y, w, b)
    h = 1e-5
    difference = (certificate(x, y, w + h * direction, b + h * offset)[0]
                  - certificate(x, y, w - h * direction, b - h * offset)[0]) / (2 * h)
    np.testing.assert_allclose(difference, np.sum(dw * direction) + db @ offset,
                               rtol=0, atol=1e-9)


def fit_once(engine, install, config):
    x, y, query = worker.unpack(sys.stdin.buffer, config)
    y = y.astype(np.int64)
    classes = np.unique(y)
    optimizer = {}
    if engine == "rust":
        sys.path.insert(0, str(install))
        import sklearn_rust
        native = Path(sklearn_rust._native.__file__).resolve()
        if not native.is_relative_to(install):
            raise ValueError("did not load the requested Rust wheel")
        ctor = sklearn_rust.LogisticRegression
        identity = dict(extension_sha256=sha256(native.read_bytes()).hexdigest(),
                        wrapper_sha256=wrapper_digest(sklearn_rust, check_bytecode=True))
        capture = nullcontext()
    else:
        from scipy import optimize
        from sklearn.linear_model import LogisticRegression as ctor
        minimize = optimize.minimize

        def observed_minimize(*args, **kwargs):
            result = minimize(*args, **kwargs)
            optimizer.update(success=bool(result.success), status=int(result.status),
                             message=str(result.message), iterations=int(result.nit),
                             loss=float(result.fun), gradient_inf=float(np.max(np.abs(result.jac))))
            return result

        identity = dict(sklearn=sklearn.__version__, scipy=scipy.__version__)
        # Observe the upstream termination message without changing its
        # options or line search. The fit still enters the public API.
        capture = patch.object(optimize, "minimize", observed_minimize)

    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1), capture:
        warnings.simplefilter("always")
        model = ctor(**config["options"])
        started_cpu, started = time.process_time_ns(), time.perf_counter_ns()
        model.fit(x, y)
        elapsed = time.perf_counter_ns() - started
        cpu = time.process_time_ns() - started_cpu

    np.testing.assert_array_equal(model.classes_, classes)
    steps = int(model.n_iter_[0])
    loss, dw, db = certificate(x, np.searchsorted(classes, y), model.coef_, model.intercept_)
    norm = max(np.max(np.abs(dw)), np.max(np.abs(db)))
    if engine == "rust":
        optimizer.update(converged=bool(model.converged_), loss=model.loss_,
                         gradient_inf=model.gradient_norm_)
    elif optimizer.get("iterations") != steps:
        raise ValueError("did not observe the upstream fit's optimizer result")
    np.testing.assert_allclose([loss, norm], [optimizer["loss"], optimizer["gradient_inf"]],
                               rtol=0, atol=3e-13)

    with threadpool_limits(limits=1):
        probability = np.ascontiguousarray(model.predict_proba(query), dtype="<f8")
        np.testing.assert_allclose(probability, softmax(query @ model.coef_.T + model.intercept_, axis=1),
                                   rtol=0, atol=3e-13)
        np.testing.assert_array_equal(model.predict(query), classes[probability.argmax(axis=1)])
    result = dict(identity=identity, classes=classes.tolist(), shape=probability.shape,
                  iterations=steps, objective=float(loss), gradient_inf=float(norm),
                  elapsed_ms=elapsed / 1e6, cpu_ms=cpu / 1e6, optimizer=optimizer,
                  warnings=[f"{w.category.__name__}: {str(w.message).splitlines()[0]}" for w in caught])
    sys.stdout.buffer.write(json.dumps(result, allow_nan=False).encode() + b"\n")
    sys.stdout.buffer.write(probability.tobytes())


def quality(truth, classes, probability):
    labels = classes[probability.argmax(axis=1)]
    return dict(probability_sha256=digest(probability), decisions_sha256=digest(labels),
                macro_f1=f1_score(truth, labels, average="macro"),
                log_loss=log_loss(truth, probability, labels=classes),
                recall=recall_score(truth, labels, labels=classes, average=None).tolist())


def compare(args):
    screen = FROZEN.read_bytes()
    frozen, = (r for r in map(json.loads, screen.splitlines()[1:])
               if r["name"] == "har" and r["model"] == "linear")
    with threadpool_limits(limits=1):
        check_certificate()
        case, = cases(args.atlas, "har", ["linear"])
        payload, sizes = worker.pack(case)
    if (sizes or sha256(payload).hexdigest() != frozen["sha256"]
            or digest(case.truth) != frozen["truth_sha256"]
            or case.source != frozen["source"]):
        raise ValueError("HAR participants or standardized input differ from v9")

    header = dict(dataset="HAR", shape=frozen["shape"], input_sha256=frozen["sha256"],
                  truth_sha256=frozen["truth_sha256"], source=frozen["source"],
                  frozen_sha256=sha256(screen).hexdigest(), rounds=ROUNDS,
                  gradient_target=GRADIENT_TARGET, certificate_fixture="passed",
                  cpu=cpu_name(), host=platform.platform(), threads=1,
                  python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, sklearn=sklearn.__version__,
                  runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    rng = random.Random(42)
    classes = np.unique(case.y).astype(np.int64)
    identities = {}
    with args.output.open("x") as stream:
        print(json.dumps(header), file=stream, flush=True)
        for tol, max_iter in SETTINGS:
            config = dict(shape=frozen["shape"], nnz=[], targets=frozen["target_shape"],
                          options=dict(tol=tol, max_iter=max_iter))
            trials, scores, gaps = [], {}, []
            for order in engine_orders(("rust", "sklearn"), ROUNDS, rng, True):
                runs, probabilities = {}, {}
                for engine in order:
                    command = [sys.executable, "-B", __file__, "--worker", engine,
                               str(args.rust.resolve()), json.dumps(config)]
                    raw = subprocess.check_output(command, input=payload, timeout=180)
                    first, values = raw.split(b"\n", 1)
                    run = json.loads(first)
                    probability = np.frombuffer(values, "<f8").reshape(run.pop("shape"))
                    if identities.setdefault(engine, run["identity"]) != run["identity"]:
                        raise ValueError(f"{engine} installation changed")
                    np.testing.assert_array_equal(run["classes"], classes)
                    score = quality(case.truth, classes, probability)
                    if scores.setdefault(engine, score) != score:
                        raise ValueError(f"{engine} scores or outputs changed between rounds")
                    if config["options"] == frozen["options"]:
                        expected = frozen["quality"][engine]
                        if (score["probability_sha256"] != expected["sha256"]
                                or run["iterations"] != frozen["trials"][0][engine]["iterations"]):
                            raise ValueError(f"{engine} default fit did not reproduce v9")
                    runs[engine], probabilities[engine] = run, probability
                rust, sklearn_prob = probabilities["rust"], probabilities["sklearn"]
                difference = np.abs(rust - sklearn_prob)
                gaps.append(dict(decisions=int(np.count_nonzero(
                    rust.argmax(axis=1) != sklearn_prob.argmax(axis=1))),
                    max_probability=float(difference.max()), mean_probability=float(difference.mean())))
                trials.append(runs)
            if any(gap != gaps[0] for gap in gaps):
                raise ValueError("engine disagreement changed across rounds")
            print(json.dumps(dict(options=config["options"], trials=trials, quality=scores,
                                  comparison=gaps[0]), allow_nan=False), file=stream, flush=True)
            print(f"tol={tol:g}: {gaps[0]['decisions']} different decisions; "
                  + ", ".join(f"{e} gradient={trials[0][e]['gradient_inf']:.3g}" for e in scores),
                  flush=True)


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        fit_once(sys.argv[2], Path(sys.argv[3]), json.loads(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--rust", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
