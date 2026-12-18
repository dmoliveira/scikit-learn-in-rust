"""Compare installed Python estimators on verified local BenchAtlas datasets."""
import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import random
import subprocess
import sys

# Import before NumPy to pin Rayon, OpenMP and BLAS thread budgets.
from workload_curve import cpu_name, engine_orders

import numpy as np

from atlas import prepared, worker
from atlas.case import check_ridge, quality, raw


DEFAULT_DATASETS = ("cancer", "concrete", "bike", "housing", "bank")
ADAPTERS = {
    "tabular": ("adult", "ames", "ecg", "energy", "thyroid", "shuttle", "veterans", "electricity"),
    "media": ("digits", "mnist", "cifar", "esc", "mol", "arxiv", "beir"),
    "commerce": ("credit", "ieee", "porto", "santander", "olist", "rossmann", "amazon", "m5"),
}
DATASETS = (*prepared.METRICS, *(n for group in ADAPTERS.values() for n in group))


def cases(root, name, models):
    if name in prepared.METRICS:
        yield from prepared.cases(root, name, models)
        return
    import importlib
    group = next(k for k, names in ADAPTERS.items() if name in names)
    loader = getattr(importlib.import_module("atlas." + group), name)
    yield from loader(*raw(root, name))


def settings(case, tol, trees=None):
    kind = case.model
    classify = case.metric not in ("mae", "rmse", "log_rmse", "rmspe", "wrmsse", "load_rmse")
    suffix = "Classifier" if classify else "Regressor"
    method = "predict_proba" if classify else "predict"
    if kind == "extra":
        return "ensemble", "ExtraTrees" + suffix, method, dict(
            n_estimators=trees or 32, max_depth=16, random_state=case.seed)
    if kind == "hist":
        return "ensemble", "HistGradientBoosting" + suffix, method, dict(
            max_iter=40, max_leaf_nodes=15, max_bins=64, l2_regularization=1.,
            early_stopping=False, random_state=case.seed)
    if kind == "isolation":
        return "ensemble", "IsolationForest", "score_samples", dict(
            n_estimators=trees or 64, max_samples=256, bootstrap=True, contamination="auto",
            random_state=case.seed)
    if kind == "cluster":
        return "cluster", "KMeans", "predict", dict(
            n_clusters=10, n_init=1, max_iter=30, random_state=case.seed)
    if kind == "nb":
        return "naive_bayes", "MultinomialNB", "predict_proba", dict(alpha=0.1)
    if kind == "retrieve":
        return "feature_extraction.text", "TfidfTransformer", "retrieve", dict(sublinear_tf=True)
    if kind == "online":
        return "naive_bayes", "GaussianNB", "online", {}
    if kind == "ridge_class":
        return "linear_model", "RidgeClassifier", "predict", dict(alpha=1.)
    if kind == "ridge" or not classify:
        return "linear_model", "Ridge", "predict", dict(alpha=1.)
    if kind != "linear":
        raise ValueError(f"unknown model {kind}")
    return "linear_model", "LogisticRegression", "predict_proba", dict(max_iter=500, tol=tol)


def compare(case, args, rng):
    buffers, nnz = worker.pack(case)
    module, model, method, options = settings(case, args.tol, args.trees)
    shape = [*case.x.shape, case.q.shape[0]]
    config = dict(shape=shape, nnz=nnz, targets=case.y.shape if case.y is not None else None,
                  module=module, estimator=model, options=options, method=method, repeats=args.repeats)
    trials, scores, ridge_errors = [], {}, None
    engines = ["rust", "baseline"] if args.baseline else ["rust", "sklearn"]
    if args.three_way:
        engines.append("sklearn")
    for order in engine_orders(engines, args.rounds, rng, args.rounds >= 4):
        trial, predictions, margins = {}, {}, {}
        for engine in order:
            command = [sys.executable, __file__, "--worker", engine, json.dumps(config)]
            if engine == "baseline":
                command.append(str(args.baseline.resolve()))
            response = subprocess.check_output(command, input=buffers, timeout=600)
            header, payload = response.split(b"\n", 1)
            result = json.loads(header)
            dims = result.pop("output_shape")
            output = np.frombuffer(payload, "<f8", count=int(np.prod(dims))).reshape(dims)
            if "margin_shape" in result:
                margins[engine] = np.frombuffer(payload, "<f8", offset=output.nbytes).reshape(
                    result.pop("margin_shape"))
            digest = sha256(output).hexdigest()
            if engine in scores and digest != scores[engine]["sha256"]:
                raise ValueError(f"{engine} predictions changed across rounds")
            if trials and result.get("extension_sha256") != trials[0][engine].get("extension_sha256"):
                raise ValueError(f"{engine} extension changed across rounds")
            scores[engine] = dict(quality(case, output), sha256=digest)
            predictions[engine] = output
            trial[engine] = result
        trials.append(trial)
        if args.baseline:
            if trial["rust"]["extension_sha256"] == trial["baseline"]["extension_sha256"]:
                raise ValueError("both workers loaded the same extension")
            if (args.check_ridge and model == "Ridge" and not nnz
                    and case.y.ndim == 2 and case.y.shape[1] > 1):
                ridge_errors = check_ridge(case, options["alpha"], predictions)
            elif scores["rust"]["sha256"] != scores["baseline"]["sha256"]:
                raise ValueError(f"{case.name}: {model} outputs changed between builds")
            if model == "KMeans" and any(trial["rust"][k] != trial["baseline"][k]
                                         for k in ("iterations", "inertia", "centers_sha256")):
                raise ValueError(f"{case.name}: Lloyd fit changed between builds")
            if margins:
                np.testing.assert_allclose(margins["rust"], margins["baseline"], rtol=1e-7, atol=1e-7)
    reference = "sklearn" if "sklearn" in engines else "baseline"
    gap = float(np.max(abs(predictions["rust"] - predictions[reference])))
    margin_gap = {k: float(np.max(abs(v - margins["rust"]))) for k, v in margins.items() if k != "rust"}
    return dict(name=case.name, tag=case.tag, seed=case.seed, model=case.model, shape=shape, nnz=nnz,
                sha256=sha256(buffers).hexdigest(), source=case.source, estimator=model, options=options,
                target_shape=config["targets"],
                truth_sha256=sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest(), margin_gap=margin_gap,
                metric=case.metric, naive=case.naive, quality=scores, max_output_gap=gap,
                ridge_errors=ridge_errors, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="local BenchAtlas checkout")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--datasets", nargs="+", choices=DATASETS)
    selection.add_argument("--suite", choices=("prepared", "local"))
    parser.add_argument("--models", nargs="+", choices=("linear", "extra", "hist"),
                        help="override model families for the original eight numeric splits")
    parser.add_argument("--tol", type=float, default=1e-7, help="logistic gradient tolerance")
    parser.add_argument("--trees", type=int, help="override Extra Trees (32) and Isolation Forest (64) size")
    parser.add_argument("--baseline", type=Path, help="previous wheel installed with uv pip --target; "
                        "require identical Rust predictions")
    parser.add_argument("--three-way", action="store_true", help="include scikit-learn with --baseline")
    parser.add_argument("--check-ridge", action="store_true",
                        help="for dense multi-output Ridge, require candidate and sklearn to match "
                             "augmented least squares within 1e-8 instead of exact old/new hashes")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.three_way and not args.baseline:
        parser.error("--three-way needs --baseline")
    if args.check_ridge and not args.three_way:
        parser.error("--check-ridge needs --three-way")
    if args.baseline and not (args.baseline / "sklearn_rust/__init__.py").is_file():
        parser.error("--baseline must contain sklearn_rust")
    if not np.isfinite(args.tol) or args.tol <= 0:
        parser.error("expected a finite positive tolerance")
    if args.trees is not None and args.trees < 1:
        parser.error("--trees must be positive")
    if args.repeats < 1 or (args.rounds != 1 and (args.rounds < 4 or args.rounds % 2)):
        parser.error("use positive repeats and either one round or an even number >= 4")
    names = args.datasets or {"prepared": tuple(prepared.METRICS), "local": DATASETS,
                              None: DEFAULT_DATASETS}[args.suite]
    import scipy
    import sklearn
    rng = random.Random(42)
    scripts = [Path(__file__), Path(__file__).with_name("workload_curve.py"),
               *sorted(Path(__file__).with_name("atlas").glob("*.py"))]
    try:
        pandas = version("pandas")
    except PackageNotFoundError:
        pandas = None
    host = dict(cpu=cpu_name(), host=platform.platform(), threads=1, seed=42,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pandas,
                sklearn=sklearn.__version__, rounds=args.rounds, repeats=args.repeats,
                check_ridge=args.check_ridge,
                runner_sha256=sha256(b"".join(p.read_bytes() for p in scripts)).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as report:
        print(json.dumps(host), file=report)
        for name in names:
            for case in cases(args.root, name, args.models):
                row = compare(case, args, rng)
                print(json.dumps(row, allow_nan=False), file=report, flush=True)
                print(name, case.model, case.tag, case.metric)
                for engine, result in row["quality"].items():
                    runs = [t[engine] for t in row["trials"]]
                    times = [np.median([r[p]["median_ms"] for r in runs]) for p in ("fit", "predict")]
                    peak = max(r[p]["peak_mib"] for r in runs for p in ("fit", "predict"))
                    print(f'  {engine}: {result["score"]:.6f}  fit {times[0]:.3f} ms  '
                          f'predict {times[1]:.3f} ms  peak {peak:.1f} MiB', flush=True)
                    for warning in sorted({w for r in runs for w in r["warnings"]}):
                        print(f"    {warning}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker.run(sys.argv[2], json.loads(sys.argv[3]), *sys.argv[4:])
    else:
        main()
