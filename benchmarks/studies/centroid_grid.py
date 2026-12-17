"""Repeat sparse centroid prediction with exact-grid, off-grid and one-row queries."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import centroid as original
from common import fingerprint, np, publish, threadpool_info, threadpool_limits


BEFORE = "8b1845d5d7c8888a80cfe6926ce8ad9001879102"
AFTER = "8796afd1d62d045a202b5e1761853ccebaa04e09"
SOURCES = (*original.SOURCES, "src/neighbors/centroid.rs", "benchmarks/studies/centroid.py",
           "benchmarks/workload_curve.py", "Cargo.toml", "Cargo.lock", "bindings/Cargo.toml")
ENGINES = ("direct_repeat", "grid_repeat", "grid", "direct", "sklearn")
PAIRS = (("direct", "grid"), ("sklearn", "grid"), ("sklearn", "direct"),
         ("direct_repeat", "direct"), ("grid_repeat", "grid"))


def inputs(width):
    x, y = original.documents(width)
    q, _ = original.documents(width, query=True)
    control = q.copy()
    # In each nonempty row the first context term has count two. Change
    # only this coordinate. Its mean is identical in all eight classes.
    np.testing.assert_array_equal(control.data[1::6], 2.)
    control.data[1::6] = 1/3
    return x, y, {"batch": q, "off_grid": control, "single": q[:1]}


def worker(width, engine):
    x, y, queries = inputs(width)
    sources = {key: original.source(x, y, q) for key, q in queries.items()}
    api = original.NearestCentroid if engine == "sklearn" else original.rust.NearestCentroid
    fit, model, tables = original.checked_calls(lambda: api().fit(x, y), lambda m: (m.classes_, m.centroids_))
    stages = {"fit": fit}
    predictions = {}
    for key, q in queries.items():
        stages[key], _, predictions[key] = original.checked_calls(lambda: model.predict(q), lambda labels: labels)

    # Check every invocation, including the first (RSS) call. Keep the
    # full oracle outside timing and the measured memory windows.
    classes, centers, labels = original.answer(width)
    for ids, means in tables:
        np.testing.assert_array_equal(ids, classes)
        np.testing.assert_array_equal(means, centers)
    checks = {}
    for key, q in queries.items():
        if sources[key] != original.source(x, y, q):
            raise ValueError("input mutation")
        for result in predictions[key]:
            np.testing.assert_array_equal(result, labels[:q.shape[0]])
        checks[key] = dict(source=sources[key], shape=q.shape, nnz=q.nnz,
                           decisions=fingerprint(model.classes_, predictions[key][-1]))
    if any(pool["num_threads"] != 1 for pool in threadpool_info()):
        raise ValueError("thread budget exceeded")
    revision = BEFORE if engine.startswith("direct") else AFTER
    return dict(stages=stages, checks=checks, centers=fingerprint(model.centroids_),
                identity=original.identity(revision))


def experiment(before_python):
    current = original.identity(AFTER)
    if any(original.at(AFTER, path) != Path(path).read_bytes() for path in SOURCES):
        raise ValueError("changed measurement source")
    baseline = None
    # Give each binary two independent slots. Only direct/grid tests the
    # hypothesis. Repeat/direct and repeat/grid are same-build controls.
    names = dict(zip(original.ENGINES, ENGINES, strict=True))
    orders = [[names[k] for k in order] for order in original.launch_orders()]
    start = original.conditions()
    cases = {}
    for width in (128, 2048):
        x, y, queries = inputs(width)
        classes, centers, labels = original.answer(width)
        expected = {key: dict(source=original.source(x, y, q), nnz=q.nnz, shape=list(q.shape),
                              decisions=fingerprint(classes, labels[:q.shape[0]]))
                    for key, q in queries.items()}
        trials = []
        for order in orders:
            trial = {}
            for engine in order:
                old = engine.startswith("direct")
                python = before_python if old else sys.executable
                row = json.loads(subprocess.check_output(
                    [python, "-B", __file__, "--worker", str(width), engine], timeout=150))
                env = row["identity"]
                if old and baseline is None:
                    baseline = env["library"]
                    if baseline == current["library"]:
                        raise ValueError("expected distinct release libraries")
                if env != dict(current, library=baseline if old else current["library"]):
                    raise ValueError("worker environment changed")
                if row["checks"] != expected or row["centers"] != fingerprint(centers):
                    raise ValueError("wrong input, class mean or prediction")
                trial[engine] = row["stages"]
            trials.append(trial)
        ratios = {}
        for stage in ("fit", *queries):
            ratios[stage] = {}
            for a, b in PAIRS:
                r = [t[a][stage]["median_ms"] / t[b][stage]["median_ms"] for t in trials]
                ratios[stage][f"{a}_over_{b}"] = dict(median=float(np.median(r)),
                    interval=original.ratio_interval(r, balanced=True))
        cases[width] = dict(checks=expected, centers=fingerprint(centers), trials=trials, ratios=ratios)
    previous = hashlib.sha256(original.at(BEFORE, "src/neighbors.rs")).hexdigest()
    return dict(orders=orders, cases=cases, treatment=AFTER, library=current["library"],
                baseline=dict(revision=BEFORE, library=baseline, neighbors_sha256=previous),
                cpu=original.cpu_name(), psutil=original.psutil.__version__, before=start,
                after=original.conditions(),
                rustc=subprocess.check_output(["rustc", "--version"], text=True, timeout=10).strip())


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        with threadpool_limits(limits=1):
            print(json.dumps(worker(int(sys.argv[2]), sys.argv[3]), allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--before-python", required=True, help=f"release environment at {BEFORE}")
        parser.add_argument("--output", required=True, type=Path)
        args = parser.parse_args()
        publish(lambda: experiment(args.before_python), *SOURCES, output=args.output)
