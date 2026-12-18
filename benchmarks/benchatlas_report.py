"""Render a three-way BenchAtlas report from one or more local JSONL files."""
import argparse
from collections import defaultdict
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median


ENGINES = ("baseline", "rust", "sklearn")
LABELS = ("Old Rust", "New Rust", "Python")
LOWER = {"rmse", "mae", "log_rmse", "load_rmse", "rmspe", "wrmsse"}
METRICS = {"average_precision": "AP", "anomaly_ap": "AP", "roc_auc": "ROC AUC",
           "macro_f1": "Macro F1", "c_index": "C-index", "ndcg10": "NDCG@10",
           "load_rmse": "Mean load RMSE", "log_rmse": "Log RMSE", "accuracy": "Accuracy"}


def validate_trial(trial, repeats):
    if set(trial) != set(ENGINES):
        raise ValueError("missing engine measurements")
    for engine, run in trial.items():
        for phase in ("fit", "predict"):
            stats = run[phase]
            calls = stats["trials_ms"]
            if (len(calls) != repeats or not all(isfinite(v) and v > 0 for v in calls)
                    or not isclose(median(calls), stats["median_ms"])):
                raise ValueError(f"inconsistent {engine} {phase} timing")
            start, peak = stats["baseline_mib"], stats["peak_mib"]
            if not (0 < start <= peak and isfinite(peak) and isclose(peak - start, stats["extra_mib"])):
                raise ValueError(f"inconsistent {engine} {phase} RSS")


def validate_quality(row, host, key):
    quality = row["quality"]
    if set(quality) != set(ENGINES):
        raise ValueError("use --three-way with --baseline")
    if not all(isfinite(q["score"]) for q in quality.values()):
        raise ValueError(f"non-finite score for {key}")
    shape = row.get("target_shape") or []
    independent = (host.get("check_ridge") and row["estimator"] == "Ridge" and not row["nnz"]
                   and len(shape) == 2 and shape[1] > 1)
    errors = row.get("ridge_errors")
    if independent:
        if (not isinstance(errors, dict) or set(errors) != set(ENGINES)
                or not all(isfinite(v) and v >= 0 for v in errors.values())
                or max(errors["rust"], errors["sklearn"]) > 1e-8):
            raise ValueError(f"invalid independent Ridge check for {key}")
    elif errors is not None or quality["baseline"] != quality["rust"]:
        raise ValueError(f"different Rust results or unexpected Ridge check for {key}")


def load(paths):
    host, rows, identities = None, [], set()
    forest_inputs = {}
    extensions = {}
    for path in paths:
        with path.open(encoding="utf-8") as f:
            environment = json.loads(next(f))
            if host is not None and environment != host:
                raise ValueError("mixed runner, environment or timing settings")
            host = environment
            for row in map(json.loads, f):
                key = (row["name"], row["model"], row["tag"])
                if row["model"] in ("extra", "isolation"):
                    options = row["options"].copy()
                    trees = options.pop("n_estimators")
                    inputs = (row["shape"], row["sha256"], row["truth_sha256"], options)
                    if forest_inputs.setdefault(key, inputs) != inputs:
                        raise ValueError(f"unmatched forest inputs or settings for {key}")
                    key += (trees,)
                if key in identities:
                    raise ValueError(f"duplicate case {key}")
                identities.add(key)
                validate_quality(row, host, key)
                if len(row["trials"]) != host["rounds"]:
                    raise ValueError(f"missing rounds for {key}")
                for trial in row["trials"]:
                    validate_trial(trial, host["repeats"])
                    if row["estimator"] == "KMeans" and any(
                            trial["baseline"].get(k) != trial["rust"].get(k)
                            for k in ("iterations", "inertia", "centers_sha256")):
                        raise ValueError(f"different Rust Lloyd fits for {key}")
                    for engine in ENGINES[:2]:
                        sha = trial[engine]["extension_sha256"]
                        if extensions.setdefault(engine, sha) != sha:
                            raise ValueError(f"mixed {engine} builds")
                rows.append(row)
    if len(set(extensions.values())) != 2:
        raise ValueError("need two distinct Rust builds")
    return host, rows


def title(row, tag=True):
    model = row["estimator"]
    if row["model"] == "calendar":
        model += " calendar"
    if row["model"] in ("extra", "isolation"):
        model += f" ({row['options']['n_estimators']} trees)"
    if tag and row["tag"]:
        model += " " + row["tag"]
    return row["name"] + " · " + model


def metric(row):
    name = row["metric"]
    return METRICS.get(name, name.upper()) + (" ↓" if name in LOWER else " ↑")


def timing(row, engine, phase):
    return median(t[engine][phase]["median_ms"] for t in row["trials"])


def peak(row, engine, phases=("fit", "predict")):
    return max(t[engine][p]["peak_mib"] for t in row["trials"] for p in phases)


def triplet(fn, fmt):
    return " / ".join(format(fn(e), fmt) for e in ENGINES)


def speed(group, phase):
    return median(timing(r, "baseline", phase) / timing(r, "rust", phase) for r in group)


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[title(row, tag=not row["tag"].startswith(("fold", "seed")))].append(row)
    yield "| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for label, group in groups.items():
        if len(group) > 1:
            label += f" (n={len(group)})"
        quality = triplet(lambda e: mean(r["quality"][e]["score"] for r in group), ".6f")
        fit, predict = [triplet(lambda e: median(timing(r, e, phase) for r in group), ",.3f")
                        for phase in ("fit", "predict")]
        memory = triplet(lambda e: max(peak(r, e) for r in group), ".1f")
        ratios = " / ".join(f"{speed(group, p):.2f}×" for p in ("fit", "predict"))
        yield f"| {label} | {metric(group[0])} | {quality} | {fit} | {predict} | {memory} | {ratios} |"


def spread(row, engine, phase):
    calls = [ms for t in row["trials"] for ms in t[engine][phase]["trials_ms"]]
    return f"{timing(row, engine, phase):,.3f} ({min(calls):,.3f}–{max(calls):,.3f})"


def spreadsheet(rows, stream):
    """One case per engine, keeping seeds and folds separate."""
    table = csv.writer(stream)
    table.writerow(["dataset", "model", "variant", "seed", "train", "features", "queries", "metric",
                    "engine", "score", "log_loss", "fit_ms", "response_ms", "us_per_query",
                    "fit_peak_MiB", "query_peak_MiB", "peak_MiB", "result_sha256",
                    "trees", "adjusted_macro_f1"])
    for row in rows:
        for engine, label in zip(ENGINES, LABELS):
            q = row["quality"][engine]
            response = timing(row, engine, "predict")
            table.writerow([row["name"], row["estimator"], row["tag"] or row["model"], row["seed"],
                            *row["shape"], row["metric"], label, q["score"], q.get("log_loss", ""),
                            timing(row, engine, "fit"), response, 1000 * response / row["shape"][2],
                            peak(row, engine, ["fit"]), peak(row, engine, ["predict"]),
                            peak(row, engine), q["sha256"], row["options"].get("n_estimators", ""),
                            q.get("adjusted_macro_f1", "")])


def render(host, rows, old, new):
    yield "# BenchAtlas: old Rust / new Rust / Python\n"
    yield (f"{len({r['name'] for r in rows})} local datasets, {len(rows)} scored cases. "
           f"Rust `{old}` and `{new}` are release Python extensions. Python means "
           f"scikit-learn {host['sklearn']}. {host['cpu']}, {host['host']}, "
           f"Python {host['python']}, NumPy {host['numpy']}, SciPy {host['scipy']}, "
           f"one thread requested per engine.\n")
    checked = sum(r.get("ridge_errors") is not None for r in rows)
    identical = sum(r["quality"]["baseline"]["sha256"] == r["quality"]["rust"]["sha256"] for r in rows)
    yield ("**Every triple is old Rust / new Rust / Python.** The last column is old Rust time "
           "divided by new Rust time; values below 1 mean a slowdown. Response time covers the "
           "entire query set. RSS is sampled worker memory, including the runtime and inputs; "
           f"it excludes the data-preparation process. Old/new prediction hashes matched in "
           f"{identical} of {len(rows)} cases.\n")
    if checked:
        yield (f"For {checked} dense multi-output Ridge cases, new Rust and scikit-learn each had "
               "to match an independent augmented least-squares solution to 1e-8 absolute error "
               "on every output. See the per-case maximum errors below.\n")
    yield (f"{host['rounds']} round(s) × {host['repeats']} timed calls per engine after a separate "
           "RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, "
           "median times and speedups, maximum sampled RSS. These are local measurements. "
           "Seeds in different libraries do not necessarily produce the same trees.\n")
    yield from summary(rows)
    yield "\n## Checks and task-specific results\n"
    if any("adjusted_macro_f1" in r["quality"]["rust"] for r in rows):
        yield ("For ECG, adjusted decisions divide each probability by the square root of its "
               "class's training count before taking the argmax. This is a scoring diagnostic "
               "outside the timed calls. The main table and log loss use the original probabilities.\n")
    if any(r["model"] == "isolation" for r in rows):
        matched = all(r["options"].get("bootstrap") for r in rows if r["model"] == "isolation")
        yield ("Isolation Forest: " + ("all three engines sampled rows with replacement."
               if matched else "the Rust bindings sampled rows with replacement; scikit-learn "
               "used its default without replacement.") + " Tree draws differ across libraries.\n")
    for r in rows:
        notes = []
        if r.get("naive") is not None:
            notes.append(f"control {r['naive']:.6f}")
        if r.get("margin_gap"):
            notes.append(f"max absolute old/new margin difference {r['margin_gap']['baseline']:.3g}")
        if r.get("ridge_errors"):
            notes.append("max absolute error vs augmented solve " + triplet(lambda e: r["ridge_errors"][e], ".3g"))
        if "reconstruction_mse" in r["source"]:
            notes.append(f"PCA reconstruction MSE {r['source']['reconstruction_mse']:.6f}")
        if "shared_pca_ms" in r["source"]:
            notes.append(f"shared PCA fit and transforms {r['source']['shared_pca_ms']:,.1f} ms (one run)")
        q = r["quality"]
        if "log_loss" in q["rust"]:
            notes.append(f"max absolute new Rust/Python probability gap {r['max_output_gap']:.4g}")
        for key in ("log_loss", "macro_f1", "adjusted_macro_f1", "heating", "cooling",
                    "rolling_min", "rolling_last", "brier"):
            if key in q["rust"]:
                notes.append(key + " " + triplet(lambda e: q[e][key], ".6f"))
        if "iterations" in r["trials"][0]["rust"]:
            notes.append("steps " + triplet(lambda e: r["trials"][0][e]["iterations"], "d"))
        if "inertia" in r["trials"][0]["rust"]:
            notes.append("inertia " + triplet(lambda e: r["trials"][0][e]["inertia"], ".6g"))
        for key in ("by_sex", "recall", "adjusted_recall", "pairs", "closure_errors"):
            if key in q["rust"]:
                notes.append(key + " " + " / ".join(json.dumps(q[e][key]) for e in ENGINES))
        for name, engine in zip(LABELS, ENGINES):
            for warning in sorted({w for t in r["trials"] for w in t[engine]["warnings"]}):
                notes.append(f"**{name}:** {warning}")
        if notes:
            yield f"- {title(r)}: " + "; ".join(notes)
    yield "\n## Individual cases and timing ranges\n"
    yield ("Ranges span all timed calls. The two memory columns are per-phase peaks. "
           "The online case uses summed update and prediction time and one shared replay peak. "
           "The retrieval case includes indexing and ranking. Unsupervised fits receive no labels.\n")
    yield "| Case | Train / query × features | Engine | Score | Fit ms (range) | Response ms (range) | µs/query | Fit MiB | Query MiB |"
    yield "|---|---|---|---:|---:|---:|---:|---:|---:|"
    for row in rows:
        n, p, q = row["shape"]
        for label, e in zip(LABELS, ENGINES):
            yield (f"| {title(row)} | {n:,} / {q:,} × {p:,} | {label} | {row['quality'][e]['score']:.6f} | "
                   f"{spread(row, e, 'fit')} | {spread(row, e, 'predict')} | "
                   f"{1000 * timing(row, e, 'predict') / q:.3f} | {peak(row, e, ['fit']):.1f} | "
                   f"{peak(row, e, ['predict']):.1f} |")
    yield "\n## Data and split notes\n"
    yield ("Controls: training mean or class priors for the original numeric splits, item means "
           "for movies, prevalence for anomaly detection, persistence for electricity, BM25 for "
           "SciFact, historical popularity for Amazon and weekly repetition for M5.\n")
    seen = set()
    for row in rows:
        src = {k: v for k, v in row["source"].items() if k not in ("hashes", "missing")}
        if row["name"] not in seen:
            seen.add(row["name"])
            yield f"- **{row['name']}**: {src.pop('revision')}; {src.pop('split')}. " + ", ".join(
                f"{key}: {value}" for key, value in src.items() if key != "excluded_train")
        if row["name"] == "esc":
            yield f"  - {row['tag']}: {src['excluded_train']} training clips excluded for shared sources."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--old", default="baseline")
    parser.add_argument("--new", default="candidate")
    parser.add_argument("--csv", type=Path, help="also write separate per-case rows to a fresh CSV")
    args = parser.parse_args()
    host, rows = load(args.reports)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as stream:
            spreadsheet(rows, stream)
    print("\n".join(render(host, rows, args.old, args.new)))


if __name__ == "__main__":
    main()
