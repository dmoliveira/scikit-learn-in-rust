"""Compare installed Python estimators on local BenchAtlas tabular splits."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import warnings

# Sets the Rayon, OpenMP and BLAS budgets before importing NumPy.
from workload_curve import cpu_name, engine_orders, measure, prepare

import numpy as np
from threadpoolctl import threadpool_limits


DEFAULT_DATASETS = ("cancer", "concrete", "bike", "housing", "bank")
METRICS = {"cancer": "roc_auc", "concrete": "rmse", "bike": "mae", "housing": "rmse",
           "bank": "average_precision", "fraud": "average_precision", "har": "macro_f1",
           "cover": "accuracy"}
MODELS = ("linear", "extra", "hist")


def checked_file(directory, profile, part, ext, hashes):
    path = directory / f"{part}.{ext}"
    data = path.read_bytes()
    hashes[path.name] = sha256(data).hexdigest()
    if hashes[path.name] != profile[part][ext + "_sha256"]:
        raise ValueError(f"{path.name} differs from the BenchAtlas report")
    return data


def load(root, name):
    """Verify the prepared files against the dataset report before fitting."""
    profile = json.loads((root / "docs/datasets" / name / "stats.json").read_bytes())["rust_profile"]
    directory = root / "data/prepared" / name / profile["revision"]
    schema = json.loads((directory / "schema.json").read_bytes())
    columns = [c["name"] for c in schema]
    # Housing has a categorical column after the response.
    if columns.count("target") != 1 or schema[columns.index("target")]["kind"] not in ("float", "integer"):
        raise ValueError(f"{name}: expected one numeric target")
    target = columns.index("target")
    if name == "bike" and columns != [
            "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "target"]:
        raise ValueError("expected Bike Sharing calendar columns only")
    categories = [i for i, c in enumerate(schema) if c["kind"] == "category"]
    numeric = [i for i in range(len(columns)) if i != target and i not in categories]
    parts, hashes = [], {}
    seen = {"ids": set()}
    if name == "har":
        seen["groups"] = set()
    for part in ("train", "test"):
        count = profile[part]["target"]["rows"]
        for ext, previous in seen.items():
            data = checked_file(directory, profile, part, ext, hashes)
            ids = list(map(int, data.splitlines()))
            if (len(ids) != count or not previous.isdisjoint(ids)
                    or (ext == "ids" and len(set(ids)) != count)):
                raise ValueError(f"{name}: invalid or overlapping {ext}")
            if name == "bike" and (any(a >= b for a, b in zip(ids, ids[1:]))
                                   or (previous and ids[0] <= max(previous))):
                raise ValueError("expected Bike Sharing in chronological order")
            previous.update(ids)
        stream = BytesIO(checked_file(directory, profile, part, "csv", hashes))
        if next(csv.reader([stream.readline().decode()])) != columns:
            raise ValueError(f"{name}: CSV header differs from schema")
        rows = np.loadtxt(stream, delimiter=",", dtype=str if categories else float,
                          quotechar='"', comments=None, ndmin=2)
        if rows.shape != (count, len(columns)):
            raise ValueError(f"{name}: unexpected split dimensions")
        parts.append(rows)

    from sklearn.preprocessing import OneHotEncoder
    features, targets = [], []
    for rows in parts:
        values = rows[:, numeric]
        if categories:
            values = np.where(values == "", "nan", values)
        features.append(values.astype(float, copy=False))
        targets.append(rows[:, target].astype(float))
    train, test = features
    missing = np.isnan(train).sum(axis=0) + np.isnan(test).sum(axis=0)
    np.testing.assert_array_equal(missing, [schema[i]["missing"] for i in numeric])
    if missing.any():
        medians = np.nanmedian(train, axis=0)
        for x in features:
            np.copyto(x, medians, where=np.isnan(x))
    if categories:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        train = np.column_stack((train, encoder.fit_transform(parts[0][:, categories])))
        test = np.column_stack((test, encoder.transform(parts[1][:, categories])))
    if not all(np.isfinite(a).all() for a in (train, test, *targets)):
        raise ValueError(f"{name}: non-finite input")
    if name == "fraud" and train[:, columns.index("Time")].max() >= test[:, columns.index("Time")].min():
        raise ValueError("expected a strictly later fraud holdout")
    if name == "cover":
        for x in features:
            if (x.shape[1] != 54 or not np.isin(x[:, 10:], [0, 1]).all()
                    or not (x[:, 10:14].sum(axis=1) == 1).all()
                    or not (x[:, 14:].sum(axis=1) == 1).all()):
                raise ValueError("expected one wilderness area and one soil type per row")
    info = dict(revision=profile["revision"], split=profile["split"], hashes=hashes,
                missing=int(missing.sum()), test_matches=profile["test_rows_matching_training"])
    return train, targets[0], test, targets[1], info


def calendar(x):
    # Commuters on working days and riders on days off have different peaks.
    season, year, month, hour, holiday, weekday, working = x.T
    return np.column_stack((season, year, month, hour + 24 * working, holiday, weekday))


def settings(kind, classify, tol):
    suffix = "Classifier" if classify else "Regressor"
    if kind == "extra":
        return "ExtraTrees" + suffix, dict(n_estimators=32, max_depth=16, random_state=42)
    if kind == "hist":
        return "HistGradientBoosting" + suffix, dict(
            max_iter=40, max_leaf_nodes=15, max_bins=64, l2_regularization=1.,
            early_stopping=False, random_state=42)
    if classify:
        return "LogisticRegression", dict(max_iter=500, tol=tol)
    return "Ridge", dict(alpha=1.)


def worker(engine, config, baseline=None):
    n, width, batch = config["shape"]
    model, options = config["estimator"], config["options"]
    classify = config["classify"]
    if engine == "sklearn":
        if model in ("LogisticRegression", "Ridge"):
            import sklearn.linear_model as api
        else:
            import sklearn.ensemble as api
    else:
        if engine == "baseline":
            sys.path.insert(0, baseline)
        import sklearn_rust as api
        if engine == "baseline" and not Path(api._native.__file__).resolve().is_relative_to(baseline):
            raise ValueError("failed to load the requested baseline")

    def read(shape):
        a = np.empty(shape, dtype=float)
        if sys.stdin.buffer.readinto(a) != a.nbytes:
            raise ValueError("truncated input")
        return a

    x, y, q = read((n, width)), read(n), read((batch, width))
    if classify:
        y = y.astype(np.int64)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        fit, estimator = measure(lambda: getattr(api, model)(**options).fit(x, y), config["repeats"])
        fn = estimator.predict_proba if classify else estimator.predict
        predict, output = measure(lambda: fn(q), config["repeats"])
    if classify:
        np.testing.assert_array_equal(estimator.classes_, np.unique(y))
        if (output.shape != (batch, len(estimator.classes_)) or np.any(output < 0)
                or np.any(output > 1)):
            raise ValueError("invalid probability matrix")
        np.testing.assert_allclose(output.sum(axis=1), 1., rtol=0, atol=1e-12)
    elif output.shape != (batch,):
        raise ValueError("expected one prediction per query")
    result = dict(fit=fit, predict=predict, output=output.tolist(),
                  warnings=sorted({str(w.message).splitlines()[0] for w in caught}))
    if engine != "sklearn":
        result["extension_sha256"] = sha256(Path(api._native.__file__).read_bytes()).hexdigest()
    if model == "LogisticRegression":
        result["iterations"] = int(estimator.n_iter_[0])
    print(json.dumps(result, allow_nan=False))


def score(metric, y, truth, output):
    from sklearn import metrics
    if metric == "rmse":
        return metrics.root_mean_squared_error(truth, output)
    if metric == "mae":
        return metrics.mean_absolute_error(truth, output)
    if metric in ("macro_f1", "accuracy"):
        labels = np.unique(y)[output.argmax(axis=1)]
        if metric == "accuracy":
            return metrics.accuracy_score(truth, labels)
        return metrics.f1_score(truth, labels, average="macro")
    np.testing.assert_array_equal(np.unique(y), [0, 1])
    fn = metrics.roc_auc_score if metric == "roc_auc" else metrics.average_precision_score
    return fn(truth, output[:, 1])


def compare(name, kind, data, args, rng):
    from sklearn.metrics import log_loss
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    x, y, q, truth, source = data
    if kind == "calendar":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        x, q = encoder.fit_transform(calendar(x)), encoder.transform(calendar(q))
    if kind in ("linear", "calendar"):
        scaler = StandardScaler().fit(x)
        x, q = scaler.transform(x), scaler.transform(q)
    inputs, buffers = prepare(name, kind, x, y, q, None)
    metric = METRICS[name]
    classify = metric not in ("rmse", "mae")
    model, options = settings(kind, classify, args.tol)
    config = dict(shape=inputs["shape"], estimator=model, options=options,
                  repeats=args.repeats, classify=classify)
    prior = np.unique(y, return_counts=True)[1] / len(y) if classify else y.mean()
    naive = score(metric, y, truth, np.tile(prior, (len(q), 1) if classify else len(q)))
    trials, quality = [], {}
    reference = "baseline" if args.baseline else "sklearn"
    for order in engine_orders(["rust", reference], args.rounds, rng, args.rounds >= 4):
        trial, predictions = {}, {}
        for engine in order:
            command = [sys.executable, __file__, "--worker", engine, json.dumps(config)]
            if engine == "baseline":
                command.append(str(args.baseline.resolve()))
            result = json.loads(subprocess.check_output(command, input=buffers, timeout=600))
            output = np.asarray(result.pop("output"))
            digest = sha256(output.astype("<f8", copy=False).tobytes()).hexdigest()
            if engine in quality and digest != quality[engine]["sha256"]:
                raise ValueError(f"{engine} predictions changed across rounds")
            if trials and result.get("extension_sha256") != trials[0][engine].get("extension_sha256"):
                raise ValueError(f"{engine} extension changed across rounds")
            quality[engine] = dict(score=score(metric, y, truth, output), sha256=digest)
            if classify:
                quality[engine]["log_loss"] = log_loss(truth, output, labels=np.unique(y))
            if name == "cover":
                quality[engine]["macro_f1"] = score("macro_f1", y, truth, output)
            predictions[engine] = output
            trial[engine] = result
        trials.append(trial)
        if args.baseline:
            if trial["rust"]["extension_sha256"] == trial["baseline"]["extension_sha256"]:
                raise ValueError("both workers loaded the same extension")
            if quality["rust"]["sha256"] != quality["baseline"]["sha256"]:
                raise ValueError(f"{name}: {model} outputs changed between builds")
    gap = float(np.max(abs(predictions["rust"] - predictions[reference])))
    return dict(**inputs, source=source, estimator=model, options=options, metric=metric,
                naive=naive, quality=quality, max_output_gap=gap, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="BenchAtlas checkout with data/prepared")
    parser.add_argument("--datasets", nargs="+", choices=METRICS, default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tol", type=float, default=1e-7, help="logistic gradient tolerance")
    parser.add_argument("--baseline", type=Path, help="compare to a previous wheel installed with "
                        "uv pip install --target DIR instead of sklearn; require identical predictions")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.baseline and not (args.baseline / "sklearn_rust/__init__.py").is_file():
        parser.error("--baseline must contain sklearn_rust")
    if not np.isfinite(args.tol) or args.tol <= 0:
        parser.error("expected a finite positive tolerance")
    if args.repeats < 1 or (args.rounds != 1 and (args.rounds < 4 or args.rounds % 2)):
        parser.error("use positive repeats and either one round or an even number >= 4")
    import scipy
    import sklearn
    rng = random.Random(42)
    host = dict(cpu=cpu_name(), host=platform.platform(), threads=1, seed=42,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, rounds=args.rounds, repeats=args.repeats,
                runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as report:
        print(json.dumps(host), file=report)
        for name in args.datasets:
            data = load(args.root, name)
            kinds = list(args.models)
            if name == "bike" and "linear" in kinds:
                kinds.insert(kinds.index("linear") + 1, "calendar")
            for kind in kinds:
                row = compare(name, kind, data, args, rng)
                print(json.dumps(row, allow_nan=False), file=report, flush=True)
                print(name, kind, row["metric"], f'dummy={row["naive"]:.6f}')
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
        worker(sys.argv[2], json.loads(sys.argv[3]), *sys.argv[4:])
    else:
        main()
