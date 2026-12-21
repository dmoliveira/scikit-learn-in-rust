"""Render a three-way BenchAtlas report from one or more local JSONL files."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

from atlas.builds import check_builds


ENGINES = ("baseline", "rust", "sklearn")
LABELS = ("Old Rust", "New Rust", "Python")
LOWER = {"rmse", "mae", "log_rmse", "load_rmse", "rmspe", "wrmsse"}
METRICS = {"average_precision": "AP", "anomaly_ap": "AP", "roc_auc": "ROC AUC",
           "macro_f1": "Macro F1", "c_index": "C-index", "ndcg10": "NDCG@10",
           "load_rmse": "Mean load RMSE", "log_rmse": "Log RMSE", "accuracy": "Accuracy"}


def validate_trial(trial, repeats, cpu=False, online=False):
    if set(trial) != set(ENGINES):
        raise ValueError("missing engine measurements")
    for engine, run in trial.items():
        phases = {k: run[k] for k in ("fit", "predict")}
        if "csr_conversion" in run:
            conversion = run["csr_conversion"]
            if engine == "sklearn" or set(conversion) != {"train", "query"}:
                raise ValueError("invalid Rust CSR conversion phases")
            phases.update({f"CSR {k}": v for k, v in conversion.items()})
        for phase, stats in phases.items():
            calls = stats["trials_ms"]
            if (len(calls) != repeats or not all(isfinite(v) and v > 0 for v in calls)
                    or not isclose(median(calls), stats["median_ms"])):
                raise ValueError(f"inconsistent {engine} {phase} timing")
            start, peak = stats["baseline_mib"], stats["peak_mib"]
            if not (0 < start <= peak and isfinite(peak) and isclose(peak - start, stats["extra_mib"])):
                raise ValueError(f"inconsistent {engine} {phase} RSS")
        if cpu:
            if online != ("replay" in run) or (online and any(
                    "cpu_trials_ms" in s or "cpu_median_ms" in s for s in phases.values())):
                raise ValueError(f"inconsistent {engine} CPU scope")
            if online and any(run["fit"][k] != run["predict"][k]
                              for k in ("baseline_mib", "peak_mib", "extra_mib")):
                raise ValueError(f"inconsistent {engine} replay RSS")
            clocks = {"replay": run["replay"]} if online else phases
            for phase, stats in clocks.items():
                times = stats.get("cpu_trials_ms", [])
                if (len(times) != repeats or not all(isfinite(v) and v > 0 for v in times)
                        or not isclose(median(times), stats.get("cpu_median_ms", -1))):
                    raise ValueError(f"inconsistent {engine} {phase} CPU timing")


def validate_quality(row, host, key):
    quality = row["quality"]
    if set(quality) != set(ENGINES):
        raise ValueError("use --three-way with --baseline")
    if not all(isfinite(q["score"]) for q in quality.values()):
        raise ValueError(f"non-finite score for {key}")
    if host.get("benchmark_version", 0) >= 4 and row["estimator"] == "RidgeClassifier":
        gaps = row.get("margin_gap", {})
        if set(gaps) != {"baseline", "sklearn"} or not all(0 <= v <= 1e-7 for v in gaps.values()):
            raise ValueError(f"invalid RidgeClassifier margin comparison for {key}")
    if "seen_coordinates" in host:
        seen, unseen = host["seen_coordinates"], host["unseen_coordinates"]
        if seen + unseen != row["shape"][2] or min(seen, unseen) <= 0 or row["metric"] != "rmse":
            raise ValueError(f"invalid coordinate groups for {key}")
        for q in quality.values():
            total = seen * q["seen_rmse"] ** 2 + unseen * q["unseen_rmse"] ** 2
            if not isclose(total / (seen + unseen), q["score"] ** 2):
                raise ValueError(f"coordinate errors do not recover overall RMSE for {key}")
    shape = row.get("target_shape") or []
    sparse_reference = row.get("ridge_reference") == "sparse"
    independent = host.get("check_ridge") and row["estimator"] == "Ridge" and (
        (sparse_reference and row["name"] in ("rossmann", "taxi") and len(row["nnz"]) == 2 and len(shape) == 1)
        or (not sparse_reference and not row["nnz"] and len(shape) == 2 and shape[1] > 1)
    )
    errors = row.get("ridge_errors")
    if independent:
        if (not isinstance(errors, dict) or set(errors) != set(ENGINES)
                or not all(isfinite(v) and v >= 0 for v in errors.values())
                or errors["rust"] > 1e-8
                or errors["sklearn"] > (1e-7 if sparse_reference else 1e-8)):
            raise ValueError(f"invalid independent Ridge check for {key}")
        if "max_rust_output_gap" in row:
            gap = row["max_rust_output_gap"]
            bound = errors["baseline"] + errors["rust"]
            if not (isfinite(gap) and 0 <= gap and (gap <= bound or isclose(gap, bound))):
                raise ValueError(f"inconsistent Rust prediction gap for {key}")
    elif errors is not None or quality["baseline"] != quality["rust"]:
        raise ValueError(f"different Rust results or unexpected Ridge check for {key}")


def load(paths):
    host, rows, identities = None, [], set()
    forest_inputs = {}
    builds = {}
    for path in paths:
        with path.open(encoding="utf-8") as f:
            environment = json.loads(next(f))
            if host is not None and environment != host:
                raise ValueError("mixed runner, environment or timing settings")
            host = environment
            if host.get("benchmark_version", 0) >= 6 and (
                    host.get("cpu_timer") != "process_time_ns"
                    or not 0 < host.get("cpu_resolution_s", 0) < 1):
                raise ValueError("expected process CPU clock and resolution")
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
                    validate_trial(trial, host["repeats"], "cpu_timer" in host, row["model"] == "online")
                    if row["estimator"] == "LogisticRegression":
                        first = row["trials"][0]
                        if (trial["baseline"]["iterations"] != trial["rust"]["iterations"]
                                or any(trial[e]["iterations"] != first[e]["iterations"] for e in ENGINES)):
                            raise ValueError(f"different logistic iteration counts for {key}")
                    if row["estimator"] == "KMeans" and any(
                            trial["baseline"].get(k) != trial["rust"].get(k)
                            for k in ("iterations", "inertia", "centers_sha256")):
                        raise ValueError(f"different Rust Lloyd fits for {key}")
                    check_builds(trial, builds, host.get("wrappers_only", False),
                                 legacy=host.get("benchmark_version", 0) < 5)
                rows.append(row)
    if not rows:
        raise ValueError("no benchmark cases")
    return host, rows


def verify_replay(host, rows, screen):
    """Require a complete rerun with unchanged inputs, settings and control outputs."""
    if host.get("screen_sha256") != sha256(screen.read_bytes()).hexdigest():
        raise ValueError("recording was not measured against this screen")
    previous, frozen = load([screen])
    for field in ("baseline_revision", "threads", "seed", "rounds", "repeats", "check_ridge",
                  "profile_csr", "sklearn", "python", "numpy", "scipy", "pandas", "pyarrow"):
        if host[field] != previous[field]:
            raise ValueError(f"changed replay setting: {field}")
    # Version 2 sampled RSS but did not record the sampler's version.
    if previous.get("psutil") and host.get("psutil") != previous["psutil"]:
        raise ValueError("changed replay setting: psutil")
    if previous.get("check_bytecode") and not host.get("check_bytecode"):
        raise ValueError("missing replay bytecode check")
    if host.get("benchmark_version", 0) >= 7:
        for field in ("cpu", "host", "cpu_timer", "cpu_resolution_s"):
            if host.get(field) != previous.get(field):
                raise ValueError(f"changed clock comparison setting: {field}")
    cases = {(r["name"], r["model"], r["tag"]): r for r in frozen}
    if len(cases) != len(frozen):
        raise ValueError("expected unique cases in the reference screen")
    for row in rows:
        key = row["name"], row["model"], row["tag"]
        ref = cases.pop(key, None)
        if ref is None:
            raise ValueError(f"unexpected replay case: {key}")
        for field in ("sha256", "truth_sha256", "shape", "target_shape", "nnz", "seed", "metric", "naive",
                      "estimator", "options", "sklearn_options", "ridge_reference"):
            if row[field] != ref[field]:
                raise ValueError(f"{key}: changed {field}")
        # PCA preparation is timed independently. The transformed buffers,
        # reconstruction error and all train-only controls must still match.
        source, original_source = row["source"], ref["source"]
        for field in (source.keys() | original_source.keys()) - {"shared_pca_ms"}:
            if field not in source or field not in original_source or source[field] != original_source[field]:
                raise ValueError(f"{key}: changed dataset {field}")
        for engine in ("baseline", "sklearn"):
            if row["quality"][engine] != ref["quality"][engine]:
                raise ValueError(f"{key}: changed {engine} control results")
            for trial, original in zip(row["trials"], ref["trials"], strict=True):
                for field in ("iterations", "centers_sha256", "inertia", "warnings"):
                    if trial[engine].get(field) != original[engine].get(field):
                        raise ValueError(f"{key}: changed {engine} {field}")
        if host.get("benchmark_version", 0) >= 4:
            for trial, original in zip(row["trials"], ref["trials"], strict=True):
                # The recorder inserts engines in execution order. A different
                # order can change which worker runs under load in a short screen.
                if host["benchmark_version"] >= 7 and list(trial) != list(original):
                    raise ValueError(f"{key}: changed engine order")
                if trial["baseline"]["extension_sha256"] != original["baseline"]["extension_sha256"]:
                    raise ValueError(f"{key}: changed historical Rust extension")
                wrapper = original["baseline"].get("wrapper_sha256")
                if wrapper and trial["baseline"].get("wrapper_sha256") != wrapper:
                    raise ValueError(f"{key}: changed historical Rust wrapper")
                if trial["rust"]["warnings"] != original["rust"]["warnings"]:
                    raise ValueError(f"{key}: changed candidate warnings")
    if cases:
        raise ValueError(f"missing replay cases: {sorted(cases)}")
    return frozen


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


def cpu_time(row, engine, phase):
    return median(t[engine][phase]["cpu_median_ms"] for t in row["trials"])


def peak(row, engine, phases=("fit", "predict")):
    return max(t[engine][p]["peak_mib"] for t in row["trials"] for p in phases)


def typical_rss(row, engine, phase, field):
    return median(t[engine][phase][field] for t in row["trials"])


def phase_memory(rows):
    yield "\n## Memory above the start of each phase\n"
    yield ("MiB, **old Rust / new Rust / Python**. Peak is the largest sampled worker RSS. "
           "Increase is the median of each round’s peak minus its own starting RSS. "
           "Query starts after fitting, so retained memory can reduce the apparent increase. "
           "Short peaks can escape sampling. Online updates and predictions share one replay "
           "and have no separate phase measurements.\n")
    yield "| Case | Fit peak | Fit increase | Query peak | Query increase |"
    yield "|---|---:|---:|---:|---:|"
    for row in rows:
        if row["model"] != "online":
            cells = []
            for phase in ("fit", "predict"):
                cells.append(triplet(lambda e: peak(row, e, [phase]), ".2f"))
                cells.append(triplet(lambda e: typical_rss(row, e, phase, "extra_mib"), ".2f"))
            yield f"| {title(row)} | " + " | ".join(cells) + " |"


def triplet(fn, fmt):
    return " / ".join(format(fn(e), fmt) for e in ENGINES)


def speed(group, phase):
    return median(timing(r, "baseline", phase) / timing(r, "rust", phase) for r in group)


def quality_cost(row, engine):
    score = round(row["quality"][engine]["score"], 6)
    return score if row["metric"] in LOWER else -score


def joint_level(row, other):
    """Require all earlier conditions on the very same case."""
    if quality_cost(row, "rust") > quality_cost(row, other):
        return 0
    if any(timing(row, "rust", p) >= timing(row, other, p) for p in ("fit", "predict")):
        return 1
    return 3 if peak(row, "rust") < peak(row, other) else 2


def joint_counts(rows, other):
    levels = [joint_level(r, other) for r in rows]
    return tuple(sum(level >= k for level in levels) for k in (1, 2, 3))


def repeated_wins(rows, prior):
    yield "\n### Which joint wins repeated?\n"
    yield ("Each screen compares its own candidate with the named reference. "
           "Both means the same dataset, model and variant met all four conditions "
           "in both screens. Timing variation can change membership.\n")
    yield "| Reference | Prior | Current | Both | Prior only | Current only |"
    yield "|---|---:|---:|---:|---:|---:|"
    for other, label in (("sklearn", "scikit-learn"), ("baseline", "Old Rust")):
        before, now = [
            {(r["name"], r["model"], r["tag"]) for r in screen if joint_level(r, other) == 3}
            for screen in (prior, rows)
        ]
        yield (f"| {label} | {len(before)} | {len(now)} | {len(before & now)} | "
               f"{len(before - now)} | {len(now - before)} |")


def clock_gaps(rows, engine, phase):
    """Excess milliseconds for batch cases slower on both clocks."""
    gaps = {}
    for row in rows:
        if row["model"] == "online":
            continue
        elapsed, cpu = (measure(row, "rust", phase) - measure(row, engine, phase)
                        for measure in (timing, cpu_time))
        if elapsed > 0 and cpu > 0:
            gaps[row["name"], row["model"], row["tag"]] = (elapsed, cpu)
    return gaps


def repeated_gaps(rows, prior):
    yield "\n### Which time gaps persisted on both clocks?\n"
    yield ("A gap requires strictly higher elapsed **and** process CPU time for new Rust "
           "on a batch case. Repeated gaps match the dataset, model, variant, phase and "
           "reference across screens. Interleaved replays have no per-phase CPU time. "
           "These counts help prioritize paired measurements; timing variation still matters.\n")
    yield "| Reference | Phase | Prior | Current | Repeated |"
    yield "|---|---|---:|---:|---:|"
    cases = {(r["name"], r["model"], r["tag"]): r for r in rows}
    details = []
    for engine, label in (("sklearn", "scikit-learn"), ("baseline", "Old Rust")):
        for phase, name in (("fit", "Fit"), ("predict", "Response")):
            before = clock_gaps(prior, engine, phase)
            now = clock_gaps(rows, engine, phase)
            both = before.keys() & now.keys()
            yield f"| {label} | {name} | {len(before)} | {len(now)} | {len(both)} |"
            for key in sorted(both, key=lambda k: (-now[k][1], k)):
                times = " | ".join(f"{t:.3f}" for t in (*before[key], *now[key]))
                details.append(f"| {label} | {name} | {title(cases[key])} | {times} |")
    if details:
        yield ("\nAll repeated gaps in milliseconds, sorted by current CPU excess within each "
               "group. Each difference uses that screen’s own candidate and reference.\n")
        yield "| Reference | Phase | Case | Prior elapsed | Prior CPU | Current elapsed | Current CPU |"
        yield "|---|---|---|---:|---:|---:|---:|"
        yield from details


def reuse_wins(rows, other, batches):
    """Equal or better quality and strictly less total time on both clocks."""
    def cost(row, engine, measure):
        # Each median of round medians can have quarter-nanosecond steps.
        # Use integer units so 0.1 + 2 × 0.1 ms ties 0.25 + 2 × 0.025 ms.
        fit, response = (round(measure(row, engine, p) * 4_000_000) for p in ("fit", "predict"))
        return fit + batches * response

    return {(r["name"], r["model"], r["tag"]) for r in rows
            if r["model"] != "online" and quality_cost(r, "rust") <= quality_cost(r, other)
            and all(cost(r, "rust", clock) < cost(r, other, clock) for clock in (timing, cpu_time))}


def reuse_comparisons(rows, prior):
    count = sum(r["model"] != "online" for r in rows)
    if not count:
        return
    yield "\n### What if you reuse the fitted model?\n"
    yield (f"On {count} batch cases, estimate **one fit + N × one full response** from the "
           "recorded medians. Count a case only if new Rust matched or beat the primary "
           "score and the estimated total was strictly lower on both clocks. Repeated means "
           "the same case qualified in both screens. This projection assumes fixed batch size "
           "and cost. It excludes interleaved updates, does not require lower memory and "
           "does not measure sustained throughput or single-row latency.\n")
    yield "| Reference | Full batches | Prior | Current | Repeated |"
    yield "|---|---:|---:|---:|---:|"
    for engine, label in (("sklearn", "scikit-learn"), ("baseline", "Old Rust")):
        for batches in (1, 10, 100):
            before, now = (reuse_wins(screen, engine, batches) for screen in (prior, rows))
            yield f"| {label} | {batches} | {len(before)} | {len(now)} | {len(before & now)} |"


def memory_gaps(rows, other, phase):
    """Positive candidate excess in MiB, before display rounding."""
    def usage(row, engine):
        return peak(row, engine) if phase is None else typical_rss(row, engine, phase, "extra_mib")

    gaps = {}
    for row in rows:
        if phase is not None and row["model"] == "online":
            continue
        delta = usage(row, "rust") - usage(row, other)
        if delta > 0:
            gaps[row["name"], row["model"], row["tag"]] = delta
    return gaps


def repeated_memory(rows, prior):
    yield "\n### Which memory gaps persisted?\n"
    yield ("Count a gap when new Rust used strictly more memory than the reference. "
           "Worker peak is the largest sampled RSS. Fit and query increases subtract each "
           "phase’s own starting RSS and take the median across rounds. They exclude "
           "interleaved updates. The last column counts repeated phase gaps where Rust "
           "also had a **lower worker peak in both screens**. Retained allocations affect "
           "the next phase’s starting RSS, and sampling can miss short peaks.\n")
    yield "| Reference | Measure | Prior | Current | Repeated | Despite lower peaks |"
    yield "|---|---|---:|---:|---:|---:|"
    cases = {(r["name"], r["model"], r["tag"]): r for r in rows}
    details = []
    for engine, label in (("sklearn", "scikit-learn"), ("baseline", "Old Rust")):
        def lower_peak(screen):
            return {(r["name"], r["model"], r["tag"]) for r in screen if peak(r, "rust") < peak(r, engine)}

        lower = lower_peak(prior) & lower_peak(rows)
        for phase, name in ((None, "Worker peak"), ("fit", "Fit increase"), ("predict", "Query increase")):
            before, now = (memory_gaps(screen, engine, phase) for screen in (prior, rows))
            both = before.keys() & now.keys()
            split = len(lower & both) if phase else "—"
            yield f"| {label} | {name} | {len(before)} | {len(now)} | {len(both)} | {split} |"
            for key in sorted(both, key=lambda k: (-now[k], k))[:5]:
                details.append(f"| {label} | {name} | {title(cases[key])} | {before[key]:.3f} | {now[key]:.3f} |")
    if details:
        yield "\nUp to five repeated gaps per group, ranked by current excess in MiB.\n"
        yield "| Reference | Measure | Case | Prior excess | Current excess |"
        yield "|---|---|---|---:|---:|"
        yield from details


def cpu_comparisons(rows):
    batches = [r for r in rows if r["model"] != "online"]
    if not batches:
        return
    yield (f"How often did new Rust use less time on the {len(batches)} batch cases? "
           "Both requires lower elapsed and CPU time on the same case. "
           "Ties count for neither clock. Joint wins above use elapsed time.\n")
    yield "| Reference | Phase | Lower elapsed | Lower CPU | Both |"
    yield "|---|---|---:|---:|---:|"
    for engine, label in (("sklearn", "scikit-learn"), ("baseline", "Old Rust")):
        for phase, name in (("fit", "Fit"), ("predict", "Response")):
            wall, cpu = [{i for i, r in enumerate(batches) if measure(r, "rust", phase) < measure(r, engine, phase)}
                         for measure in (timing, cpu_time)]
            yield f"| {label} | {name} | {len(wall)} | {len(cpu)} | {len(wall & cpu)} |"
    yield "\nCPU times in milliseconds, **old Rust / new Rust / Python**.\n"


def joint_comparisons(rows, groups):
    yield "\n### Which cases met all four conditions?\n"
    yield ("Each column shows **equal or better quality / also faster fit and response / "
           "also lower peak RSS**. All conditions must hold on the same case against "
           "the same reference. Ties count for quality only.\n")
    yield "| Estimator | Cases | vs. scikit-learn | vs. old Rust |"
    yield "|---|---:|---:|---:|"
    estimators = defaultdict(list)
    for row in rows:
        estimators[row["estimator"]].append(row)
    for label, cases in [*groups, *sorted(estimators.items())]:
        counts = [" / ".join(map(str, joint_counts(cases, e))) for e in ("sklearn", "baseline")]
        yield f"| {label} | {len(cases)} | {counts[0]} | {counts[1]} |"


def comparisons(rows, *, joint=False):
    costs = (("Response", lambda r, e: timing(r, e, "predict"), "ms"),
             ("Fit", lambda r, e: timing(r, e, "fit"), "ms"),
             ("Peak worker RSS", peak, "MiB"))
    yield "## How often did new Rust win?\n"
    yield ("Counts are **better / tied / worse** for new Rust. Each case counts once, "
           "including separate folds and seeds. Quality compares the primary score at "
           "six decimal places in the direction shown below. Costs use unrounded values.\n")
    yield "| Cases | Measure | vs. scikit-learn | vs. old Rust |"
    yield "|---|---|---:|---:|"
    groups = [("All", rows)]
    original = [r for r in rows if r["name"] != "taxi"]
    if original and len(original) < len(rows):
        groups.append(("Without Taxi", original))
    for label, group in groups:
        for name, measure, _ in (("Quality", quality_cost, ""), *costs):
            counts = []
            for other in ("sklearn", "baseline"):
                gaps = [measure(r, "rust") - measure(r, other) for r in group]
                counts.append(f"{sum(d < 0 for d in gaps)} / {gaps.count(0)} / {sum(d > 0 for d in gaps)}")
            yield f"| {label} ({len(group)}) | {name} | {counts[0]} | {counts[1]} |"
    if joint:
        yield from joint_comparisons(rows, groups)
    losses = [r for r in rows if quality_cost(r, "rust") > quality_cost(r, "sklearn")]
    if losses:
        yield "\n### Lower quality than scikit-learn\n"
        yield "| Case | Metric | New Rust | scikit-learn |"
        yield "|---|---|---:|---:|"
        for r in losses:
            q = r["quality"]
            yield f"| {title(r)} | {metric(r)} | {q['rust']['score']:.6f} | {q['sklearn']['score']:.6f} |"
    yield "\n### Largest cost gaps behind scikit-learn\n"
    yield ("Up to five cases per measure, ranked by absolute excess for the full workload. "
           "Small differences and single-round results need repeated measurements.\n")
    yield "| Measure | Case | New Rust | scikit-learn | Excess |"
    yield "|---|---|---:|---:|---:|"
    for name, measure, unit in costs:
        pairs = [(r, measure(r, "rust"), measure(r, "sklearn")) for r in rows]
        for r, rust, python in sorted(pairs, key=lambda p: p[2] - p[1])[:5]:
            if rust > python:
                yield (f"| {name} ({unit}) | {title(r)} | {rust:,.3f} | {python:,.3f} | "
                       f"{rust - python:,.3f} |")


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


def spreadsheet(rows, stream, *, phase_rss=False, cpu=False):
    """One case per engine, keeping seeds and folds separate."""
    table = csv.writer(stream)
    housing = any("seen_rmse" in row["quality"]["rust"] for row in rows)
    extra = ["fitted_features", "seen_rmse", "unseen_rmse", "fit_cpu_ms", "response_cpu_ms"] if housing else []
    if phase_rss:
        extra += ["rss_scope", "fit_start_MiB", "fit_extra_MiB", "query_start_MiB", "query_extra_MiB"]
    if cpu:
        extra += ["fit_cpu_ms", "response_cpu_ms", "replay_cpu_ms"]
    table.writerow(["dataset", "model", "variant", "seed", "train", "features", "queries", "metric",
                    "engine", "score", "log_loss", "fit_ms", "response_ms", "us_per_query",
                    "fit_peak_MiB", "query_peak_MiB", "peak_MiB", "result_sha256",
                    "trees", "adjusted_macro_f1", *extra])
    for row in rows:
        for engine, label in zip(ENGINES, LABELS):
            q = row["quality"][engine]
            response = timing(row, engine, "predict")
            values = []
            if housing:
                values = [row["width"], q["seen_rmse"], q["unseen_rmse"]]
                for p in ("fit", "predict"):
                    stats = [t[engine][p] for t in row["trials"]]
                    values.append(median(s["cpu_median_ms"] for s in stats) if "cpu_median_ms" in stats[0] else "")
            peaks = [peak(row, engine, [p]) for p in ("fit", "predict")]
            if phase_rss:
                if row["model"] == "online":
                    peaks = ["", ""]
                    values.extend(["shared_replay", "", "", "", ""])
                else:
                    values.append("per_phase")
                    values.extend(typical_rss(row, engine, p, field)
                                  for p in ("fit", "predict") for field in ("baseline_mib", "extra_mib"))
            if cpu:
                if row["model"] == "online":
                    values.extend(["", "", cpu_time(row, engine, "replay")])
                else:
                    values.extend([cpu_time(row, engine, "fit"), cpu_time(row, engine, "predict"), ""])
            table.writerow([row["name"], row["estimator"], row["tag"] or row["model"], row["seed"],
                            *row["shape"], row["metric"], label, q["score"], q.get("log_loss", ""),
                            timing(row, engine, "fit"), response, 1000 * response / row["shape"][2],
                            *peaks,
                            peak(row, engine), q["sha256"], row["options"].get("n_estimators", ""),
                            q.get("adjusted_macro_f1", ""), *values])


def render(host, rows, old, new, *, prior=None):
    yield "# BenchAtlas: old Rust / new Rust / Python\n"
    builds = ("use different Python wrappers with one identical release extension"
              if host.get("wrappers_only") else "are release Python extensions")
    yield (f"{len({r['name'] for r in rows})} local datasets, {len(rows)} scored cases. "
           f"Rust `{old}` and `{new}` {builds}. Python means "
           f"scikit-learn {host['sklearn']}. {host['cpu']}, {host['host']}, "
            f"Python {host['python']}, NumPy {host['numpy']}, SciPy {host['scipy']}, "
            f"one thread requested per engine.\n")
    version = host.get("benchmark_version", 0)
    if host.get("check_bytecode"):
        yield "Workers disabled bytecode writes and verified checked-hash caches for both Rust wrappers.\n"
    if version >= 3:
        yield from comparisons(rows, joint=version >= 4)
        if version >= 5 and prior is not None:
            yield from repeated_wins(rows, prior)
            if version >= 7:
                yield from repeated_gaps(rows, prior)
            if version >= 8:
                yield from reuse_comparisons(rows, prior)
            if version >= 9:
                yield from repeated_memory(rows, prior)
        yield "\n## All datasets\n"
    reference_count = sum(r.get("ridge_errors") is not None for r in rows)
    sparse_rows = [r for r in rows if r.get("ridge_reference") == "sparse"]
    sparse_count = len(sparse_rows)
    checked = reference_count - sparse_count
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
    if sparse_count:
        yield ("Sparse indicator Ridge used an independent normal-equation solve. New Rust "
               "agreed within 1e-8 and scikit-learn within 1e-7 absolute error. "
               "scikit-learn solver settings: " + "; ".join(
                   f"{r['name']} {r['sklearn_options']['solver']} at tol={r['sklearn_options']['tol']:g}"
                   for r in sparse_rows) + ".\n")
    yield (f"{host['rounds']} round(s) × {host['repeats']} timed calls per engine after a separate "
           "RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, "
           "median times and speedups, maximum sampled RSS. These are local measurements. "
           "Seeds in different libraries do not necessarily produce the same trees.\n")
    yield from summary(rows)
    if version >= 5:
        yield from phase_memory(rows)
    if "cpu_timer" in host:
        yield "\n## Worker CPU time\n"
        yield ("Process CPU time across all worker threads during the same calls, "
               "excluding warm-up. The main table uses elapsed time.\n")
        if version >= 6:
            yield ("The CPU clock brackets the elapsed interval. Its reported resolution is "
                   f"{host['cpu_resolution_s'] * 1e6:g} µs. Very short calls can include appreciable "
                   "clock overhead. CPU time can exceed elapsed time.\n")
            yield from cpu_comparisons(rows)
        yield "| Case | Fit CPU ms | Response CPU ms |"
        yield "|---|---:|---:|"
        for row in rows:
            if row["model"] == "online":
                continue
            times = [triplet(lambda e: cpu_time(row, e, p), ",.3f") for p in ("fit", "predict")]
            yield f"| {title(row)} | {times[0]} | {times[1]} |"
        streams = [row for row in rows if row["model"] == "online"]
        if streams:
            yield "\nThe interleaved streams have one CPU measurement for the entire replay.\n"
            yield "| Case | Replay CPU ms |"
            yield "|---|---:|"
            for row in streams:
                yield f"| {title(row)} | {triplet(lambda e: cpu_time(row, e, 'replay'), ',.3f')} |"
    yield "\n## Checks and task-specific results\n"
    if "seen_coordinates" in host:
        yield (f"Test rows at coordinates present / absent in training: "
               f"{host['seen_coordinates']:,} / {host['unseen_coordinates']:,}. "
               "Shape reports the shared input width before the timed transformations.\n")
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
        if r["name"] == "taxi":
            notes.append(f"training pickup-zone median {r['naive']:.6f} min MAE; "
                         f"pickup zone/hour/weekend median {r['source']['pickup_time_median_mae']:.6f} min")
        elif r.get("naive") is not None:
            notes.append(f"control {r['naive']:.6f}")
        if r.get("margin_gap"):
            notes.append(f"max absolute old/new margin difference {r['margin_gap']['baseline']:.3g}")
        if r.get("ridge_errors"):
            reference = "sparse" if r.get("ridge_reference") == "sparse" else "augmented"
            notes.append(f"max absolute error vs {reference} solve " +
                         triplet(lambda e: r["ridge_errors"][e], ".3g"))
            if "max_rust_output_gap" in r:
                notes.append(f"max absolute old/new prediction difference {r['max_rust_output_gap']:.3g}")
        if "reconstruction_mse" in r["source"]:
            notes.append(f"PCA reconstruction MSE {r['source']['reconstruction_mse']:.6f}")
        if "shared_pca_ms" in r["source"]:
            notes.append(f"shared PCA fit and transforms {r['source']['shared_pca_ms']:,.1f} ms (one run)")
        q = r["quality"]
        if "seen_coordinates" in host:
            notes.append(f"{r['width']} fitted features")
            for group in ("seen", "unseen"):
                notes.append(group + " coordinates RMSE " + triplet(lambda e: q[e][group + "_rmse"], ",.2f"))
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
            memory = (f"shared {peak(row, e):.1f} | —" if version >= 5 and row["model"] == "online"
                      else f"{peak(row, e, ['fit']):.1f} | {peak(row, e, ['predict']):.1f}")
            yield (f"| {title(row)} | {n:,} / {q:,} × {p:,} | {label} | {row['quality'][e]['score']:.6f} | "
                   f"{spread(row, e, 'fit')} | {spread(row, e, 'predict')} | "
                   f"{1000 * timing(row, e, 'predict') / q:.3f} | {memory} |")
    profiled = [r for r in rows if "csr_conversion" in r["trials"][0]["rust"]]
    if profiled:
        yield "\n## CSR conversion in isolation\n"
        yield "Medians of round medians (ms). These calls were measured separately from fit and response.\n"
        yield "| Case | Old Rust train | New Rust train | Old Rust query | New Rust query |"
        yield "|---|---:|---:|---:|---:|"
        for row in profiled:
            conversions = [median(t[e]["csr_conversion"][phase]["median_ms"] for t in row["trials"])
                           for phase in ("train", "query") for e in ENGINES[:2]]
            values = " | ".join(f"{value:,.3f}" for value in conversions)
            yield f"| {title(row)} | {values} |"
    yield "\n## Data and split notes\n"
    yield ("Controls: training mean or class priors for the original numeric splits, item means "
           "for movies, prevalence for anomaly detection, persistence for electricity, BM25 for "
           "SciFact, historical popularity for Amazon and weekly repetition for M5.\n")
    seen = set()
    for row in rows:
        src = {k: v for k, v in row["source"].items() if k not in ("hashes", "missing")}
        if row["name"] not in seen:
            seen.add(row["name"])
            provenance = f"- **{row['name']}**: {src.pop('revision')}; {src.pop('split')}."
            details = ", ".join(f"{key}: {value}" for key, value in src.items() if key != "excluded_train")
            yield f"{provenance} {details}" if details else provenance
        if row["name"] == "esc":
            yield f"  - {row['tag']}: {src['excluded_train']} training clips excluded for shared sources."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--old", help="baseline label; defaults to the recorded source revision")
    parser.add_argument("--new", help="candidate label; defaults to the recorded source revision")
    parser.add_argument("--verify-replay", type=Path,
                        help="check every case, setting and both control results against a prior full screen")
    parser.add_argument("--csv", type=Path, help="also write separate per-case rows to a fresh CSV")
    args = parser.parse_args()
    host, rows = load(args.reports)
    prior = verify_replay(host, rows, args.verify_replay) if args.verify_replay else None
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as stream:
            version = host.get("benchmark_version", 0)
            spreadsheet(rows, stream, phase_rss=version >= 5, cpu=version >= 6)
    old = args.old or host.get("baseline_revision") or "baseline"
    new = args.new or host.get("candidate_revision") or "candidate"
    print("\n".join(render(host, rows, old, new, prior=prior)))


if __name__ == "__main__":
    main()
