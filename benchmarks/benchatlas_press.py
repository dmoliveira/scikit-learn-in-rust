"""Time complete leave-one-out searches on the two fixed model-search splits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import warnings

from workload_curve import cpu_name, engine_orders, measure
from atlas.builds import wrapper_digest
from benchatlas_search import SHORT, data, digest
import numpy as np
import scipy
import sklearn
from sklearn import linear_model
from threadpoolctl import threadpool_limits


GRIDS = {"default": [.1, 1., 10.], "31": np.logspace(-2, 3, 31).tolist(),
         "101": np.logspace(-2, 3, 101).tolist()}
HERE = Path(__file__).resolve().parent


def runner_hash():
    return sha256(b"".join((HERE / name).read_bytes() for name in (
        "benchatlas_press.py", "benchatlas_search.py", "workload_curve.py", "atlas/builds.py"))).hexdigest()


def load(install):
    if not install:
        return linear_model, [sklearn.__version__]
    root = Path(install).resolve()
    sys.path.insert(0, str(root))
    import sklearn_rust as api
    ext = Path(api._native.__file__).resolve()
    if not ext.is_relative_to(root):
        raise ValueError("wrong Rust installation")
    return api, [sha256(ext.read_bytes()).hexdigest(), wrapper_digest(api, check_bytecode=True)]


def worker(cfg):
    api, identity = load(cfg["install"])
    with np.load(cfg["source"]) as src:
        x, y, q, truth = src.values()
    if list(map(digest, (x, y, q, truth))) != cfg["hashes"]:
        raise ValueError("different worker inputs")
    cls = api.RidgeClassifierCV if cfg["name"] == "digits" else api.RidgeCV
    results = {}
    for grid, alphas in GRIDS.items():
        def search():
            model = cls(alphas=alphas).fit(x, y)
            return model, model.predict(q)

        total, (model, prediction) = measure(search, cfg["repeats"], record_cpu=True)
        response, check = measure(lambda: model.predict(q), cfg["repeats"], record_cpu=True)
        np.testing.assert_array_equal(prediction, check)
        results[grid] = dict(total=total, response=response, alpha=float(model.alpha_),
                             best=float(model.best_score_), prediction=prediction.tolist(),
                             scores=model.scores_.ravel().tolist() if cfg["install"] else None)
    return dict(identity=identity, grids=results)


def reference(name, arrays):
    x, y, q, truth = arrays
    cls = linear_model.RidgeClassifierCV if name == "digits" else linear_model.RidgeCV
    for grid, alphas in GRIDS.items():
        fit = cls(alphas=alphas, store_cv_results=True).fit(x, y)
        scores = -fit.cv_results_.reshape(-1, len(alphas)).mean(axis=0)
        pred = fit.predict(q)
        metric = (dict(correct=int((pred == truth).sum())) if name == "digits" else
                  dict(rmse=float(np.sqrt(np.mean((pred - truth)**2)))))
        yield grid, (float(fit.alpha_), scores, pred, metric)


def audit(name, grids, expected):
    for grid, r in grids.items():
        alpha, scores, pred, metric = expected[grid]
        if r["alpha"] != alpha or not abs(r["best"] - max(scores)) <= 1e-9:
            raise ValueError(f"{name}/{grid}: selection differs from reference")
        observed = r.pop("scores")
        if observed is not None:
            np.testing.assert_allclose(observed, scores, rtol=0, atol=1e-9)
            r["max_score_gap"] = float(np.max(abs(scores - observed)))
            r["scores_sha256"] = digest(observed)
        actual = np.asarray(r.pop("prediction"))
        np.testing.assert_allclose(actual, pred, rtol=0, atol=0 if name == "digits" else 1e-9)
        r.update(**metric, prediction_sha256=digest(actual),
                 max_prediction_gap=float(np.max(abs(actual - pred))))


def compare(args, directory, out):
    engines = {"baseline": str(args.baseline.resolve()), "rust": str(args.rust.resolve()),
               "sklearn": None}
    runner = runner_hash()
    hashes, shapes, expected = {}, {}, {}
    for name in SHORT:
        arrays = data(name, None)
        hashes[name] = list(map(digest, arrays))
        shapes[name] = [list(a.shape) for a in arrays]
        np.savez(directory / f"{name}.npz", *arrays)
        expected[name] = dict(reference(name, arrays))
    header = dict(cpu=cpu_name(), host=platform.platform(), threads=1, rounds=6, repeats=3,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  sklearn=sklearn.__version__, runner_sha256=runner, hashes=hashes, shapes=shapes,
                  grids=GRIDS, baseline_revision=args.old_revision, candidate_revision=args.new_revision)
    print(json.dumps(header, allow_nan=False), file=out, flush=True)
    identities = {}
    for name in SHORT:
        orders = engine_orders(engines, header["rounds"], random.Random(42), True)
        for i, order in enumerate(orders, 1):
            results = {}
            for engine in order:
                cfg = dict(install=engines[engine], name=name, hashes=hashes[name],
                           source=str(directory / f"{name}.npz"), repeats=header["repeats"])
                cmd = [sys.executable, "-B", __file__, "--worker", json.dumps(cfg)]
                r = results[engine] = json.loads(subprocess.check_output(cmd, timeout=180))
                if identities.setdefault(engine, r["identity"]) != r["identity"]:
                    raise ValueError("installation changed")
                audit(name, r["grids"], expected[name])
            if identities["baseline"][0] == identities["rust"][0] or runner_hash() != runner:
                raise ValueError("identical wheels or modified runner")
            print(json.dumps(dict(name=name, round=i, results=results), allow_nan=False),
                  file=out, flush=True)
            print(name, i, {e: [round(v["total"]["cpu_median_ms"], 3)
                               for v in r["grids"].values()] for e, r in results.items()},
                  file=sys.stderr, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        if sys.argv[1:2] == ["--worker"]:
            print(json.dumps(worker(json.loads(sys.argv[2])), allow_nan=False))
            sys.exit()
        parser = argparse.ArgumentParser(description=__doc__)
        for option in ("--baseline", "--rust", "--output"):
            parser.add_argument(option, type=Path, required=True)
        parser.add_argument("--old-revision", required=True)
        parser.add_argument("--new-revision", required=True)
        args = parser.parse_args()
        with TemporaryDirectory() as work, args.output.open("x") as out:
            compare(args, Path(work), out)
