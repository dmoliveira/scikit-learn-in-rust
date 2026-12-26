"""Audit binary stopping and forest seed sensitivity on the frozen v9 splits."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import time
import warnings
from unittest.mock import patch

from benchatlas import cases, cpu_name, settings, worker
from atlas.builds import wrapper_digest
from atlas.case import quality
import benchatlas_har_stopping as multiclass
from benchatlas_iteration import FROZEN, digest
import numpy as np
import scipy
from scipy import optimize
from scipy.special import expit, softmax
import sklearn
from sklearn import ensemble, linear_model
from threadpoolctl import threadpool_limits


BINARY = ("bank", "fraud", "credit", "ieee", "adult", "santander", "porto", "olist")
FORESTS = ("housing", "bank", "fraud", "har", "ecg", "cancer", "concrete")
SEEDS = tuple(range(42, 62))
STUDIES = {"binary": (BINARY, "linear"), "cover": (("cover",), "linear"),
           "forests": (FORESTS, "extra")}


def certificate(x, y, w, b):
    """Average binary negative log likelihood, C=1, unpenalized intercept."""
    z = x @ w + b
    loss = np.logaddexp(0., np.where(y == 1, -z, z)).mean() + .5 * (w @ w) / len(y)
    residual = expit(z) - y
    return loss, (x.T @ residual + w) / len(y), residual.mean()


def check_certificate():
    x = np.array([[1., 2.], [-1., 4.], [0., -2.]])
    y = np.array([1, 0, 0])
    loss, dw, db = certificate(x, y, np.zeros(2), 0.)
    np.testing.assert_allclose([loss, *dw, db], [np.log(2), -1/3, 0., 1/6], atol=1e-15, rtol=0)
    w, b = np.array([.4, -.6]), .8
    _, dw, db = certificate(x, y, w, b)
    for direction, bias in ((np.array([1., 0.]), 0.), (np.array([0., 1.]), 0.), (np.zeros(2), 1.)):
        h = 1e-5
        values = [certificate(x, y, w + sign*h*direction, b + sign*h*bias)[0] for sign in (1, -1)]
        np.testing.assert_allclose((values[0] - values[1]) / (2*h), dw @ direction + db*bias,
                                   rtol=0, atol=1e-9)


def fit(case, api, engine, options):
    module, name, method, _ = settings(case, 1e-4)
    logistic = case.model == "linear"
    upstream = engine == "sklearn"
    lib = (linear_model if module == "linear_model" else ensemble) if upstream else api
    y = case.y.astype(np.int64) if method == "predict_proba" else case.y
    model = getattr(lib, name)(**options)
    optimizer = {}
    original = optimize.minimize

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        optimizer.update(status=int(result.status), loss=float(result.fun),
                         message=str(result.message), steps=int(result.nit),
                         gradient=float(np.max(np.abs(result.jac))))
        return result

    capture = patch.object(optimize, "minimize", observe) if logistic and upstream else nullcontext()
    with warnings.catch_warnings(record=True) as caught, capture:
        warnings.simplefilter("always")
        cpu, start = time.process_time_ns(), time.perf_counter_ns()
        model.fit(case.x, y)
        elapsed = time.perf_counter_ns() - start
        used = time.process_time_ns() - cpu
    out = getattr(model, method)(case.q)
    if method == "predict_proba":
        np.testing.assert_array_equal(model.classes_, np.unique(y))
        np.testing.assert_allclose(out.sum(axis=1), 1., atol=1e-12, rtol=0)
        if not np.all((out >= 0.) & (out <= 1.)):
            raise ValueError("invalid probabilities")
    record = dict(fit_ms=elapsed/1e6, fit_cpu_ms=used/1e6, output=digest(out),
                  warnings=[w.category.__name__ for w in caught], quality=quality(case, out))
    if logistic:
        classes = model.classes_
        if len(classes) == 2:
            np.testing.assert_array_equal(classes, [0, 1])
            w, b = model.coef_.ravel(), model.intercept_.item()
            loss, dw, db = certificate(case.x, y, w, b)
            p = out[:, 1]
            np.testing.assert_allclose(p, expit(case.q @ w + b), rtol=0, atol=1e-11)
            record.update(brier=float(np.mean((p - case.truth)**2)), ties=len(p) - len(np.unique(p)),
                          tails=np.quantile(p, [.001, .999]).tolist())
        else:
            w, b = model.coef_, model.intercept_
            loss, dw, db = multiclass.certificate(case.x, np.searchsorted(classes, y), w, b)
            np.testing.assert_allclose(out, softmax(case.q @ w.T + b, axis=1), rtol=0, atol=1e-11)
            record["brier"] = float(np.mean(np.sum((out - (case.truth[:, None] == classes))**2, axis=1)))
        np.testing.assert_array_equal(model.predict(case.q), classes[out.argmax(axis=1)])
        gradient = float(max(np.max(np.abs(dw)), np.max(np.abs(db))))
        steps = int(model.n_iter_[0])
        if not upstream:
            optimizer.update(converged=bool(model.converged_), steps=steps,
                             gradient=model.gradient_norm_, loss=model.loss_)
        if optimizer.get("steps") != steps:
            raise ValueError("missing optimizer diagnostics")
        np.testing.assert_allclose([loss, gradient], [optimizer["loss"], optimizer["gradient"]],
                                   rtol=0, atol=1e-11)
        record.update(objective=loss, gradient_inf=gradient, optimizer=optimizer, steps=steps,
                      classes=classes.tolist(), intercept=model.intercept_.tolist())
    return record, out


def evaluate(case, api, frozen):
    # Recreate the dense float64 layout produced by worker.unpack. Identical
    # values with different strides can change the last bits of a dot product.
    case.x, case.y, case.q = (np.ascontiguousarray(v, dtype=float)
                              for v in (case.x, case.y, case.q))
    if (sha256(worker.pack(case)[0]).hexdigest() != frozen["sha256"]
            or digest(case.truth) != frozen["truth_sha256"]
            or any(case.source.get(k) != frozen["source"].get(k)
                   for k in ("split", "revision", "hashes"))
            or case.metric != frozen["metric"]):
        raise ValueError(f"{case.name}: changed split or inputs")
    if case.model == "linear":
        configs = [dict(tol=t, max_iter=m) for t, m in multiclass.SETTINGS]
    else:
        configs = [dict(frozen["options"], random_state=seed) for seed in SEEDS]
    if configs[0] != frozen["options"]:
        raise ValueError("changed reference settings")
    results = []
    for i, options in enumerate(configs):
        pair, outs = {}, {}
        for e in (("rust", "sklearn") if i % 2 == 0 else ("sklearn", "rust")):
            record, outs[e] = fit(case, api, e, options)
            if i == 0 and record["output"] != frozen["quality"][e]["sha256"]:
                raise ValueError(f"{case.name}/{e}: did not reproduce v9")
            if case.model == "linear" and i == 0 and record["steps"] != frozen["trials"][0][e]["iterations"]:
                raise ValueError("changed default iteration count")
            pair[e] = record
        result = dict(options=options, engines=pair)
        if case.model == "linear":
            r, s = outs["rust"], outs["sklearn"]
            result.update(disagreements=int(np.count_nonzero(r.argmax(axis=1) != s.argmax(axis=1))),
                          max_probability_gap=float(np.max(np.abs(r - s))),
                          mean_probability_gap=float(np.mean(np.abs(r - s))))
        results.append(result)
    extra = {}
    if case.name == "ecg":
        labels, counts = np.unique(case.truth, return_counts=True)
        extra = dict(labels=labels.tolist(), counts=counts.tolist())
    return dict(name=case.name, metric=case.metric, shape=frozen["shape"], split=case.source["split"],
                inputs=frozen["sha256"], truth=frozen["truth_sha256"], results=results, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--rust", type=Path, required=True)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.rust.resolve()))
    import sklearn_rust
    path = Path(sklearn_rust._native.__file__).resolve()
    if not path.is_relative_to(args.rust.resolve()):
        raise ValueError("incorrect Rust wheel")
    names, kind = STUDIES[args.study]
    screen = FROZEN.read_bytes()
    frozen = {r["name"]: r for r in map(json.loads, screen.splitlines()[1:]) if r["model"] == kind}
    header = dict(study=args.study, names=names, threads=1, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  cpu=cpu_name(), host=platform.platform(), screen=sha256(screen).hexdigest(),
                  runner=sha256(Path(__file__).read_bytes()).hexdigest(),
                  extension=sha256(path.read_bytes()).hexdigest(),
                  wrapper=wrapper_digest(sklearn_rust, check_bytecode=True))
    with threadpool_limits(limits=1), args.output.open("x") as stream:
        check_certificate()
        multiclass.check_certificate()
        print(json.dumps(header), file=stream, flush=True)
        for name in names:
            case, = cases(args.atlas, name, [kind])
            record = evaluate(case, sklearn_rust, frozen[name])
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            print(name, len(record["results"]), "pairs; v9 reproduced", flush=True)
            del case


if __name__ == "__main__":
    main()
