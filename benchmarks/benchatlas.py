"""Compare installed Python estimators on verified local BenchAtlas datasets."""
import argparse
from hashlib import sha256
from importlib import import_module
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

# Import before NumPy to pin Rayon, OpenMP and BLAS thread budgets.
from workload_curve import cpu_name, engine_orders

import numpy as np

from atlas import prepared, worker
from atlas.builds import check_builds
from atlas.case import check_ridge, quality, raw
from atlas.ridge import sparse_reference
from benchatlas_resume import key as row_key, record_resumable, validate_case_metadata


BENCHMARK_VERSION = 7  # Coordinate the version bump before merging resume support.
DEFAULT_DATASETS = ("cancer", "concrete", "bike", "housing", "bank")
# Only the published 35-dataset screen predates the Taxi split.
ORIGINAL_SCREEN = "d6ef0ff47b596652bea06a0f78a0654c102d28dbea541c5607551fcb5419b693"
ADDED = ("taxi",)
ADAPTERS = {
    "tabular": ("adult", "ames", "ecg", "energy", "thyroid", "shuttle", "veterans", "electricity"),
    "media": ("digits", "mnist", "cifar", "esc", "mol", "arxiv", "beir"),
    "commerce": ("credit", "ieee", "porto", "santander", "olist", "rossmann", "amazon", "m5"),
    "transport": ADDED,
}
DATASETS = (*prepared.METRICS, *(n for group in ADAPTERS.values() for n in group))


def cases(root, name, models):
    if name in prepared.METRICS:
        yield from prepared.cases(root, name, models)
        return
    group = next(k for k, names in ADAPTERS.items() if name in names)
    loader = getattr(import_module("atlas." + group), name)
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


def prepare_case(case, args, frozen=None):
    buffers, nnz = worker.pack(case)
    module, model, method, options = settings(case, args.tol, args.trees)
    shape = [*case.x.shape, case.q.shape[0]]
    identity = dict(name=case.name, model=case.model, tag=case.tag, seed=case.seed,
                    shape=shape, nnz=nnz, metric=case.metric,
                    sha256=sha256(buffers).hexdigest(),
                    truth_sha256=sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest())
    if frozen is not None:
        key = case.name, case.model, case.tag
        if key not in frozen or any(frozen[key][field] != value for field, value in identity.items()):
            raise ValueError(f"{key}: inputs or split differ from the frozen screen")
        for field in ("revision", "hashes", "split"):
            if case.source.get(field) != frozen[key]["source"].get(field):
                raise ValueError(f"{key}: dataset provenance changed: {field}")
    sparse = args.check_ridge and case.name in ("rossmann", "taxi") and model == "Ridge" and nnz
    sklearn_options = options
    if sparse:
        if case.name == "taxi":
            sklearn_options = dict(options, solver="sparse_cg", tol=1e-12, max_iter=2000)
        else:
            sklearn_options = dict(options, solver="lsqr", tol=1e-10)
    config = dict(shape=shape, nnz=nnz, targets=case.y.shape if case.y is not None else None,
                  module=module, estimator=model, options=options, method=method, repeats=args.repeats,
                  profile_csr=args.profile_csr, check_bytecode=args.check_bytecode, record_cpu=True)
    metadata = dict(**identity, source=case.source, estimator=model, options=options,
                    sklearn_options=sklearn_options, target_shape=config["targets"],
                    naive=case.naive, ridge_reference="sparse" if sparse else None)
    if getattr(args, "resumable", False) or getattr(args, "resume_from", None):
        validate_case_metadata(metadata, frozen[row_key(metadata)])
    return buffers, metadata, config, sparse


def compare(case, args, rng, builds, frozen=None):
    buffers, metadata, config, sparse = prepare_case(case, args, frozen)
    model, options, nnz = config["estimator"], config["options"], config["nnz"]
    sklearn_options = metadata["sklearn_options"]
    expected = sparse_reference(case)[0] if sparse else None
    trials, scores, ridge_errors = [], {}, None
    engines = ["rust", "baseline"] if args.baseline else ["rust", "sklearn"]
    if args.three_way:
        engines.append("sklearn")
    for order in engine_orders(engines, args.rounds, rng, args.rounds >= 4):
        trial, predictions, margins = {}, {}, {}
        for engine in order:
            params = dict(config, options=sklearn_options) if engine == "sklearn" else config
            command = [sys.executable]
            if args.check_bytecode:
                command.append("-B")
            command.extend([__file__, "--worker", engine, json.dumps(params)])
            if engine == "baseline":
                command.append(str(args.baseline.resolve()))
            # The historical Cover fit can take minutes per call, including warm-up.
            response = subprocess.check_output(command, input=buffers, timeout=600 * (1 + args.repeats))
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
            scores[engine] = dict(quality(case, output), sha256=digest)
            predictions[engine] = output
            trial[engine] = result
        check_builds(trial, builds, args.wrappers_only)
        trials.append(trial)
        if args.baseline:
            if expected is not None:
                ridge_errors = {key: float(np.max(np.abs(values - expected)))
                                for key, values in predictions.items()}
                if ridge_errors["rust"] > 1e-8 or ridge_errors["sklearn"] > 1e-7:
                    raise ValueError(f"{case.name} failed the independent Ridge check: {ridge_errors}")
            elif (args.check_ridge and model == "Ridge" and not nnz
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
    naive = metadata.pop("naive")
    ridge_reference = metadata.pop("ridge_reference")
    row = dict(**metadata, margin_gap=margin_gap, naive=naive, quality=scores,
               max_output_gap=gap, ridge_errors=ridge_errors,
               ridge_reference=ridge_reference, trials=trials)
    # The three-way gap above compares Rust with scikit-learn. An independent
    # Ridge reference permits changes between Rust builds, so quantify those too.
    if ridge_errors is not None:
        row["max_rust_output_gap"] = float(np.max(abs(predictions["rust"] - predictions["baseline"])))
    return row



def selected_cases(args, names):
    for name in names:
        yield from cases(args.root, name, args.models)


def require_complete_selection(args, frozen, observed):
    if args.suite in ("comparable", "local") and frozen is not None:
        missing = frozen.keys() - set(observed)
        if args.suite == "comparable":
            missing = {key for key in missing if key[0] not in ADDED}
        if missing:
            raise ValueError(f"missing frozen cases: {sorted(missing)}")


def planned_selection(args, names, frozen):
    """Prepare one case at a time, before opening a resumable destination."""
    selection = []
    for case in selected_cases(args, names):
        # There is no exception for Taxi here. All resumable cases must
        # already exist in the frozen screen.
        _, metadata, _, _ = prepare_case(case, args, frozen)
        selection.append(row_key(metadata))
    if not selection or len(selection) != len(set(selection)):
        raise ValueError("resume requires a nonempty, unique frozen selection")
    require_complete_selection(args, frozen, selection)
    return tuple(selection)


def planned_builds(args):
    """Read the two Rust identities in fresh processes before any fit."""
    builds = {}
    for engine in ("rust", "baseline"):
        command = [sys.executable]
        if args.check_bytecode:
            command.append("-B")
        command.extend([__file__, "--identify-worker", engine,
                        json.dumps(args.check_bytecode)])
        if engine == "baseline":
            command.append(str(args.baseline.resolve()))
        result = json.loads(subprocess.check_output(command, timeout=60))
        builds[engine] = result["extension_sha256"], result["wrapper_sha256"]
    # Apply the same rule used by measured workers, including wrappers-only.
    check_builds({engine: dict(zip(("extension_sha256", "wrapper_sha256"), identity,
                                   strict=True))
                  for engine, identity in builds.items()}, builds, args.wrappers_only)
    return builds


def print_row(row):
    print(row["name"], row["model"], row["tag"], row["metric"])
    for engine, result in row["quality"].items():
        runs = [t[engine] for t in row["trials"]]
        times = [np.median([r[p]["median_ms"] for r in runs]) for p in ("fit", "predict")]
        peak = max(r[p]["peak_mib"] for r in runs for p in ("fit", "predict"))
        print(f'  {engine}: {result["score"]:.6f}  fit {times[0]:.3f} ms  '
              f'predict {times[1]:.3f} ms  peak {peak:.1f} MiB', flush=True)
        for warning in sorted({w for r in runs for w in r["warnings"]}):
            print(f"    {warning}", flush=True)


def run_resumable(args, names, screen, frozen, host, check_runner):
    """Compute the plan, then measure only missing cases in exact order."""
    selection = planned_selection(args, names, frozen)
    builds = planned_builds(args)
    host["resume_plan"] = dict(selection=selection, builds=builds, datasets=list(names),
                               models=args.models, suite=args.suite, tol=args.tol, trees=args.trees)

    iterator = iter(selected_cases(args, names))
    position = 0

    def measure(expected, rng, verified_builds):
        nonlocal position
        # Reopen inputs lazily after preflight. Skip completed cases without
        # launching measured workers or consuming their RNG a second time.
        target = selection.index(expected)
        while position <= target:
            case = next(iterator, None)
            if case is None or (case.name, case.model, case.tag) != selection[position]:
                raise ValueError("case selection changed after preflight")
            position += 1
        check_runner()
        return compare(case, args, rng, verified_builds, frozen)

    check_runner()
    prefix = record_resumable(args.output, screen, host, selection, builds, measure,
                              resume_from=args.resume_from,
                              benchmark_version=BENCHMARK_VERSION, on_record=print_row)
    if prefix.remaining and next(iterator, None) is not None:
        raise ValueError("case selection changed after preflight")
    return prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="local BenchAtlas checkout")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--datasets", nargs="+", choices=DATASETS)
    selection.add_argument("--suite", choices=("prepared", "comparable", "local"))
    parser.add_argument("--models", nargs="+", choices=("linear", "extra", "hist"),
                        help="override model families for the original eight numeric splits")
    parser.add_argument("--tol", type=float, default=1e-7, help="logistic gradient tolerance")
    parser.add_argument("--trees", type=int, help="override Extra Trees (32) and Isolation Forest (64) size")
    parser.add_argument("--baseline", type=Path, help="previous wheel installed with uv pip --target; "
                        "require identical Rust predictions")
    parser.add_argument("--three-way", action="store_true", help="include scikit-learn with --baseline")
    parser.add_argument("--wrappers-only", action="store_true",
                        help="require different Python sources over an identical native extension")
    parser.add_argument("--check-ridge", action="store_true",
                        help="check dense multi-output and sparse indicator Ridge against independent solves")
    parser.add_argument("--check-bytecode", action="store_true",
                        help="disable worker cache writes and require checked-hash bytecode for Rust wrappers")
    parser.add_argument("--verify-screen", type=Path,
                        help="require identical inputs and holdout labels to this frozen screen")
    parser.add_argument("--profile-csr", action="store_true",
                        help="also time Rust CSR conversion outside fit and response")
    parser.add_argument("--old-revision", help="source commit of the baseline release wheel")
    parser.add_argument("--new-revision", help="source commit of the candidate release wheel")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resumable", action="store_true",
                        help="record an opt-in, frozen three-engine resume plan")
    resume.add_argument("--resume-from", type=Path,
                        help="validate and copy a prefix made by this same resumable runner")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.three_way and not args.baseline:
        parser.error("--three-way needs --baseline")
    resumable = args.resumable or args.resume_from is not None
    if resumable and not (args.three_way and args.verify_screen and args.old_revision
                          and args.new_revision):
        parser.error("resume requires --three-way, --verify-screen and both revision labels")
    if args.wrappers_only and not args.baseline:
        parser.error("--wrappers-only needs --baseline")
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
                              "comparable": tuple(n for n in DATASETS if n not in ADDED),
                              None: DEFAULT_DATASETS}[args.suite]
    import psutil
    import scipy
    import sklearn
    rng = random.Random(42)
    frozen = None
    screen_digest = None
    screen = None
    if args.verify_screen:
        screen = args.verify_screen.read_bytes()
        _, *recorded = map(json.loads, screen.splitlines())
        frozen = {(r["name"], r["model"], r["tag"]): r for r in recorded}
        if len(frozen) != len(recorded) or not frozen:
            parser.error("--verify-screen requires a single complete screen with unique cases")
        screen_digest = sha256(screen).hexdigest()
    scripts = [Path(__file__), Path(__file__).with_name("workload_curve.py"),
               *sorted(Path(__file__).with_name("atlas").glob("*.py"))]
    if resumable:
        # Resume validation also depends on these two sources. A changed
        # validator is a changed runner for an opt-in recording.
        scripts.extend(Path(__file__).with_name(name) for name in
                       ("benchatlas_resume.py", "benchatlas_report.py"))
    runner_digest = sha256(b"".join(p.read_bytes() for p in scripts)).hexdigest()
    # Read the versions the coordinator actually imports. Distribution
    # metadata can be missing or belong to a different installation.
    def optional_version(name):
        return import_module(name).__version__ if find_spec(name) is not None else None

    host = dict(benchmark_version=BENCHMARK_VERSION, cpu=cpu_name(), host=platform.platform(), threads=1, seed=42,
                cpu_timer="process_time_ns", cpu_resolution_s=time.get_clock_info("process_time").resolution,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=optional_version("pandas"), pyarrow=optional_version("pyarrow"),
                psutil=psutil.__version__, sklearn=sklearn.__version__,
                rounds=args.rounds, repeats=args.repeats,
                check_ridge=args.check_ridge, profile_csr=args.profile_csr, screen_sha256=screen_digest,
                baseline_revision=args.old_revision, candidate_revision=args.new_revision,
                runner_sha256=runner_digest)
    if args.wrappers_only:
        host["wrappers_only"] = True
    if args.check_bytecode:
        host["check_bytecode"] = True
    def check_runner():
        if sha256(b"".join(p.read_bytes() for p in scripts)).hexdigest() != runner_digest:
            raise ValueError("the benchmark runner changed during recording")

    if resumable:
        run_resumable(args, names, screen, frozen, host, check_runner)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        builds = {}
        observed = set()
        with args.output.open("x") as report:
            print(json.dumps(host), file=report, flush=True)
            for case in selected_cases(args, names):
                unrecorded = screen_digest == ORIGINAL_SCREEN and case.name == "taxi"
                row = compare(case, args, rng, builds, None if unrecorded else frozen)
                observed.add((case.name, case.model, case.tag))
                print(json.dumps(row, allow_nan=False), file=report, flush=True)
                print_row(row)
        require_complete_selection(args, frozen, observed)
    check_runner()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker.run(sys.argv[2], json.loads(sys.argv[3]), *sys.argv[4:])
    elif sys.argv[1:2] == ["--identify-worker"]:
        worker.identify(sys.argv[2], json.loads(sys.argv[3]), *sys.argv[4:])
    else:
        main()
