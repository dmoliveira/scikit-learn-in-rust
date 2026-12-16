"""Check paired image workers and full-test scores against independent full sorts."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ORACLES = ROOT / "docs/research"
KEYS = ("inputs_sha256", "graph_and_labels_sha256", "correct")
METRICS = ("median_ms", "baseline_mib", "peak_mib", "extra_mib")
BLOCKS = np.array(list(product(range(5), repeat=5)))


def timing(data, n):
    ms = data["trials_ms"]
    if (len(ms) != 3 or min(ms) <= 0 or not np.isfinite(ms).all()
            or np.median(ms) != data["median_ms"]
            or not np.isclose(data["rows_per_second"], n * 1000 / np.median(ms), rtol=1e-12, atol=0)
            or not np.isfinite([data[k] for k in METRICS]).all()
            or not 0 <= data["baseline_mib"] <= data["peak_mib"]
            or not np.isclose(data["peak_mib"] - data["baseline_mib"], data["extra_mib"], rtol=0, atol=1e-10)):
        raise ValueError("invalid trials, throughput or RSS")
    return {k: data[k] for k in METRICS}


def paired(scan, name, train, threads, expected):
    if (scan["seed"], scan["order_seed"], scan["threads"], scan["k"]) != (42, 729, threads, 5):
        raise ValueError("different seed, thread budget or k")
    batches = (32, 256) if train == 60000 else (1, 32, 360, 4096)
    jobs = {(size, name != "digits"): [] for size in batches}
    if name == "digits":
        jobs[360, True] = []  # Fractional negative control.
    for trial in scan["runs"]:
        spec, result = trial["job"], trial["result"]
        size, scaled = spec["queries"], spec["scaled"]
        if ((spec.get("images", "digits"), spec["train"], spec["repeats"]) != (name, train, 3)
                or type(scaled) is not bool or (size, scaled) not in jobs):
            raise ValueError("different input or call budget")
        oracle = expected[name, train, size, scaled]
        if any(result[k] != oracle[k] for k in KEYS):
            raise ValueError(f"input, ordered graph or vote mismatch: {name} {train} {size}")
        jobs[size, scaled].append((trial["round"], trial["build"], timing(result["predict"], size)))
    rows = []
    for (size, scaled), trials in jobs.items():
        ratios = []
        if len(trials) != 20:
            raise ValueError("need ten pairs")
        for i in range(0, 20, 4):
            a, b, c, d = trials[i:i+4]
            r = 1 + i // 2
            if ([a[0], b[0], c[0], d[0]] != [r, r, r+1, r+1]
                    or {a[1], b[1]} != {"baseline", "current"} or (a[1], b[1]) != (d[1], c[1])):
                raise ValueError("missing pair or unbalanced order")
            for left, right in ((a, b), (c, d)):
                before, after = sorted((left, right), key=lambda v: v[1])
                ratios.append(before[2]["median_ms"] / after[2]["median_ms"])
        # All 5^5 ordered resamples, retaining the two opposite-order rounds together.
        draws = np.array(ratios).reshape(5, 2)[BLOCKS].reshape(-1, 10)
        medians = {build: {k: float(np.median([v[k] for _, tag, v in trials if tag == build]))
                           for k in METRICS} for build in ("baseline", "current")}
        rows.append(dict(batch=size, scaled=scaled, workers=medians, wins=sum(r > 1 for r in ratios),
                         median=float(np.median(ratios)),
                         ci95=np.percentile(np.median(draws, axis=1), [2.5, 97.5]).tolist()))
    return rows


def reference(report, name, threads, full, digits):
    """Reference reports contain aggregate scores, not per-query neighbor hashes."""
    case, = report["experiments"]
    small = name == "digits"
    tag, n, test, p = ("digits", 1437, 360, 64) if small else (name + "-knn", 60000, 10000, 784)
    if (report["quick"] or "scikit-learn 1.10.0" not in report["reference"]
            or (case["case"], case["train"], case["test"], case["features"]) != (tag, n, test, p)
            or (case["threads"], case["seed"], case["repeats"]) != (threads, 42, 3)
            or case["model"] != "KNeighborsClassifier" or case["parameters"] != (
                "UCI digits, k = 5, uniform Euclidean vote" if small else
                "Exact Euclidean, k = 5, uniform vote, 256 queries per batch")
            or (case["comparison"]["name"], case["comparison"]["value"]) != ("Label agreement", 1.)):
        raise ValueError("different full reference comparison")
    expected = {"Accuracy": digits["correct"] / 360}
    if not small:
        vote = full[name]["voting"]
        files = {f["url"].split("/")[-1]: f["sha256"] for f in case["dataset"]["files"]}
        if (len(case["dataset"]["files"]) != 4 or files != full[name]["archives"]
                or case["comparison"]["test_counts"] != vote["test_counts"]
                or full[name]["train"] != n or full[name]["distinct_queries"]["queries"] != test
                or full[name]["correct"] != vote["original_correct"]):
            raise ValueError("different IDX archives or label counts")
        expected = {"Accuracy": vote["original_correct"] / test, "Macro F1": vote["macro_f1"],
                    "Balanced accuracy": vote["balanced_accuracy"],
                    **{f"Class {i} errors": v for i, v in enumerate(vote["class_errors"])}}
    scores = {s["name"]: s for s in case["scores"]}
    workers = {}
    for engine in ("rust", "python"):
        for metric, want in expected.items():
            if not np.isclose(scores[metric][engine], want, rtol=0, atol=1e-12):
                raise ValueError(f"{name} {engine} {metric} disagrees with full sort")
        workers[engine] = timing(case[engine]["inference"], test)
    ratio = workers["python"]["median_ms"] / workers["rust"]["median_ms"]
    if not np.isclose(case["inference_ratio"], ratio, rtol=1e-12, atol=0):
        raise ValueError("inconsistent prediction ratio")
    return dict(test=test, correct=round(expected["Accuracy"] * test), workers=workers, python_over_rust=ratio)


def audit(directory, revision, eight):
    sources = {}

    def read(path, archived=False):
        raw = (subprocess.check_output(["git", "--no-pager", "show", f"{revision}:{path}"], cwd=ROOT)
               if revision and archived else path.read_bytes())
        sources[path.name] = sha256(raw).hexdigest()
        return json.loads(raw)

    digits = read(ORACLES / "digits-transfer-5cf0d4b.json")["hosts"]["m5"]["rows"]
    expected = {("digits", 1437, r["batch"], r["divided_by_16"]): r for r in digits}
    for case in read(ORACLES / "pixel-transfer-d23b84d.json")["cases"]:
        for size, result in case["batches"].items():
            expected[case["dataset"], case["train"], int(size), True] = result
    full = {r["dataset"]: r for r in read(ORACLES / "pixel-full-800e0d7.json")["cases"]}
    workers, systems, versions, scans, refs = {}, set(), set(), {}, {}
    threads = (1, 8) if eight else (1,)
    for name in ("digits", "mnist", "fashion-mnist"):
        jobs = [("matched", 1, 1437)]
        if name != "digits":
            jobs.extend(("full", t, 60000) for t in threads)
        for series, t, train in jobs:
            key = f"{name}-{series}-{t}"
            scan = read(directory / f"{key}.json", True)
            systems.add(scan["system"])
            builds = {b["build"]: b["sha256"] for b in scan["builds"]}
            if (len(scan["builds"]) != 2 or set(builds) != {"baseline", "current"}
                    or len(set(builds.values())) != 2
                    or not all(re.fullmatch("[0-9a-f]{64}", value) for value in builds.values())
                    or workers and builds != workers):
                raise ValueError(f"unexpected worker identity for {key}")
            workers = builds
            scans[key] = paired(scan, name, train, t, expected)
        for t in threads:
            key = f"reference-{name}-{t}"
            report = read(directory / f"{key}.json", True)
            systems.add(report["system"])
            versions.add(report["reference"])
            refs[key] = reference(report, name, t, full, expected["digits", 1437, 360, False])
    if len(systems) != 1 or len(versions) != 1:
        raise ValueError("mixed systems or reference versions")
    system = systems.pop()
    libraries = None
    if system.startswith("Linux ") and not eight:
        libs = read(directory / "libraries.json", True)
        if not libs or any(lib["num_threads"] != 1 for lib in libs):
            raise ValueError("expected single-threaded numerical libraries")
        libraries = [{key: lib[key] for key in ("internal_api", "version", "num_threads")} for lib in libs]
    return dict(source=revision or "offline", system=system, versions=versions.pop(), libraries=libraries,
                workers=workers, sha256=sources, checked_processes=sum(map(len, scans.values())) * 20,
                paired=scans, reference=refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing the paired and reference reports")
    parser.add_argument("--revision", help="read that directory from this exact Git revision")
    parser.add_argument("--eight", action="store_true", help="also require eight-thread full reports")
    args = parser.parse_args()
    if args.revision and not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("use a full commit ID")
    print(json.dumps(audit(args.directory, args.revision, args.eight), indent=2, allow_nan=False))
