"""Paired Ridge CV fits and minute-long searches. Run from the repository root."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import warnings

from workload_curve import cpu_name, engine_orders, measure  # pins thread limits before NumPy
from atlas.builds import wrapper_digest
import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits


ALPHAS = (.1, 1., 10., 100., 1000.)
MINUTE = 60_000_000_000
SHORT = ("digits", "regression")
SUITE = ("fashion", "cifar", "regression")


def digest(array):
    return sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()


def data(name, atlas):
    if name == "digits":
        x, y = load_digits(return_X_y=True)
        # Raw pixels and targets from the BenchAtlas archive. The clustering
        # loader standardizes all rows, inappropriate for supervised folds.
        if digest(np.c_[x, y]) != "30aa855cd90427ff3c4996b3f40109597c57049f8a038cc52db1efeac8ad2e26":
            raise ValueError("unrecognized Digits data")
        x, q, y, truth = train_test_split(x / 16., y, test_size=.2, random_state=42, stratify=y)
    elif name == "regression":
        rng = np.random.default_rng(42)
        x = rng.normal(size=(24000, 32))
        slopes = rng.normal(size=(32, 2))
        y = np.zeros((len(x), 2))
        for j, column in enumerate(x.T):
            y += column[:, None] * slopes[j]
        y += rng.normal(size=y.shape)
        x, q, y, truth = x[:20000], x[20000:], y[:20000], y[20000:]
    else:
        from benchatlas import cases, worker
        case, = cases(atlas, name, None)
        screen = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v9/screen.jsonl"
        frozen, = (r for r in map(json.loads, screen.read_bytes().splitlines()[1:])
                   if r["name"] == name and r["model"] == "ridge_class")
        if (sha256(worker.pack(case)[0]).hexdigest() != frozen["sha256"]
                or digest(case.truth) != frozen["truth_sha256"]):
            raise ValueError(f"{name} differs from v9")
        x, y, q, truth = case.x, case.y.astype(int), case.q, case.truth
    return tuple(np.ascontiguousarray(v) for v in (x, y, q, truth))


def run(config):
    if config["install"]:
        root = Path(config["install"])
        sys.path.insert(0, str(root))
        import sklearn_rust as api
        extension = Path(api._native.__file__).resolve()
        if not extension.is_relative_to(root):
            raise ValueError("unexpected wheel")
        identity = [sha256(extension.read_bytes()).hexdigest(),
                    wrapper_digest(api, check_bytecode=True)]
    else:
        from sklearn import linear_model as api
        identity = [sklearn.__version__]
    arrays = {}
    for name in config["names"]:
        with np.load(Path(config["directory"]) / f"{name}.npz") as src:
            arrays[name] = tuple(src.values())
    if {k: list(map(digest, v)) for k, v in arrays.items()} != config["hashes"]:
        raise ValueError("different worker inputs")

    def fit(name, seed):
        x, y, _, _ = arrays[name]
        cls, splitter = ((api.RidgeCV, KFold) if name == "regression"
                         else (api.RidgeClassifierCV, StratifiedKFold))
        folds = list(splitter(3, shuffle=True, random_state=seed).split(x, y))
        return cls(alphas=ALPHAS, cv=folds).fit(x, y)

    def score(name, model):
        _, _, query, truth = arrays[name]
        pred = model.predict(query)
        if name == "regression":
            return dict(rmse=float(np.sqrt(np.mean((truth - pred)**2))))
        return dict(accuracy=float(np.mean(truth == pred)), labels_sha256=digest(pred))

    def summary(model):
        return [float(model.alpha_), float(model.best_score_)]

    if not config["minute"]:
        name, = arrays
        timing, model = measure(lambda: fit(name, 42), 2, record_cpu=True)
        return dict(identity=identity, timing=timing, selection=summary(model),
                    holdout=score(name, model))

    for name in arrays:
        fit(name, 41)
    records, first = [], {}
    cpu, start = time.process_time_ns(), time.perf_counter_ns()
    while time.perf_counter_ns() - start < MINUTE:
        index, task = divmod(len(records), len(arrays))
        name = config["names"][task]
        model = fit(name, 42 + index)
        selected = summary(model)
        elapsed = time.perf_counter_ns() - start
        if elapsed >= MINUTE:
            break
        records.append([name, 42 + index, elapsed, time.process_time_ns() - cpu, *selected])
        first.setdefault(name, model)
        del model
    elapsed, used = time.perf_counter_ns() - start, time.process_time_ns() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(identity=identity, elapsed_ns=elapsed, cpu_ns=used,
                peak_mib=peak / (2**20 if sys.platform == "darwin" else 2**10),
                completed=records, holdout={k: score(k, v) for k, v in first.items()})


def compare(args, directory):
    engines = {"rust": str(args.rust.resolve()), "sklearn": None}
    if not args.minute:
        engines["released"] = str(args.baseline.resolve())
    groups = [SUITE] if args.minute else [(name,) for name in SHORT]
    shapes, hashes = {}, {}
    for group in groups:
        for name in group:
            arrays = data(name, args.atlas)
            shapes[name] = [list(a.shape) for a in arrays]
            hashes[name] = list(map(digest, arrays))
            np.savez(directory / f"{name}.npz", *arrays)
            del arrays
    rounds = 2 if args.minute else 6
    header = dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  script=sha256(Path(__file__).read_bytes()).hexdigest(), threads=1,
                  shapes=shapes, hashes=hashes, alphas=ALPHAS, folds=3, rounds=rounds,
                  budget_ns=MINUTE if args.minute else None)
    identities, selections, scores = {}, {}, {}
    with args.output.open("x") as out:
        print(json.dumps(header), file=out, flush=True)
        for names in groups:
            orders = ([list(engines), list(reversed(engines))] if args.minute else
                      engine_orders(engines, rounds, random.Random(42), True))
            for i, order in enumerate(orders, 1):
                results = {}
                for engine in order:
                    config = dict(install=engines[engine], names=names, directory=str(directory),
                                  hashes={n: hashes[n] for n in names}, minute=args.minute)
                    command = [sys.executable, "-B", __file__, "--worker", json.dumps(config)]
                    r = json.loads(subprocess.check_output(command, timeout=300))
                    if identities.setdefault(engine, r["identity"]) != r["identity"]:
                        raise ValueError("changed engine")
                    trials = r.get("completed") if args.minute else [[names[0], 42, 0, 0, *r["selection"]]]
                    for name, seed, _, _, alpha, val in trials:
                        old = selections.setdefault((name, seed), (alpha, val))
                        if old[0] != alpha or abs(old[1] - val) > 1e-9:
                            raise ValueError(f"{name}/{seed}: inconsistent validation {old} vs {alpha, val}")
                    holdout = r["holdout"] if args.minute else {names[0]: r["holdout"]}
                    for name, current in holdout.items():
                        expected = scores.setdefault(name, current)
                        if name == "regression":
                            np.testing.assert_allclose(current["rmse"], expected["rmse"], rtol=0, atol=1e-9)
                        elif current != expected:
                            raise ValueError("different holdout labels")
                    results[engine] = r
                print(json.dumps(dict(names=names, round=i, results=results), allow_nan=False),
                      file=out, flush=True)
                print(names, i, {k: len(v["completed"]) if args.minute else
                      v["timing"]["cpu_median_ms"] for k, v in results.items()}, flush=True, file=sys.stderr)


def main():
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        if len(sys.argv) == 3 and sys.argv[1] == "--worker":
            print(json.dumps(run(json.loads(sys.argv[2])), allow_nan=False))
            return
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--rust", type=Path, required=True)
        parser.add_argument("--baseline", type=Path)
        parser.add_argument("--minute", action="store_true")
        parser.add_argument("--atlas", type=Path)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        if not (args.atlas if args.minute else args.baseline):
            parser.error("supply --atlas for --minute, otherwise --baseline")
        with TemporaryDirectory() as work:
            compare(args, Path(work))


if __name__ == "__main__":
    main()
