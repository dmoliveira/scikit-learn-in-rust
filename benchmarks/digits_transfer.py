"""Audit archived paired digits trials using an independent SciPy oracle."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

from workload_curve import image_data, np, oracle

SOURCE = "5cf0d4b43aff4621a0c269190199d8bd10557bb1"
REVISED = "f363c29c1f630550ca145a485f25a8d9b639ef35"
JOBS = [(1, False), (32, False), (360, False), (4096, False), (360, True)]


def expected(inputs, count, scaled):
    x, y, test, truth = inputs
    if scaled:
        x, test = x/16, test/16
    rows = np.arange(count) % len(test)
    q = test[rows]
    ids, distances = oracle(x, q)
    return fingerprint(x, y, q, truth, ids, distances)


def fingerprint(x, y, q, truth, ids, distances):
    """Hash the worker's training rows, query batch, test labels and ordered answers."""
    digest = sha256()
    for values in (x, y, q, truth):
        digest.update(np.ascontiguousarray(values, dtype="<f8"))
    graph = sha256()
    correct = 0
    for indices, ds, target in zip(ids, distances, truth[np.arange(len(q)) % len(truth)], strict=True):
        for j, distance in zip(indices, ds, strict=True):
            graph.update(struct.pack("<Qd", j, distance))
        winner = np.bincount(y[indices], minlength=10).argmax()
        graph.update(struct.pack("<Q", winner))
        correct += int(target == winner)
    return dict(inputs_sha256=digest.hexdigest(), graph_and_labels_sha256=graph.hexdigest(),
                correct=correct)


def interval(ratios):
    # Adjacent rounds reverse the order of the two builds. Keep each such
    # pair intact, and resample the same rounds for raw / fractional ratios.
    rng = np.random.default_rng(42)
    draws = rng.integers(0, 5, size=(2000, 5))
    medians = np.median(ratios.reshape(5, 2)[draws].reshape(2000, 10), axis=1)
    return dict(median=float(np.median(ratios)), ci95=np.percentile(medians, [2.5, 97.5]).tolist())


def audit(scan, reference, known):
    if (scan["seed"], scan["k"], scan["threads"], scan["order_seed"]) != (42, 5, 1, 729):
        raise ValueError("different workload")
    if len({b["sha256"] for b in scan["builds"]}) != 2:
        raise ValueError("expected two distinct worker binaries")
    timings = {job: [{} for _ in range(10)] for job in JOBS}
    for trial in scan["runs"]:
        job, result = trial["job"], trial["result"]
        key = job["queries"], job["scaled"]
        if any(result[k] != v for k, v in known[key].items()):
            raise ValueError(f"input, ordered graph or vote mismatch at {key}")
        ms = result["predict"]["trials_ms"]
        if (job["repeats"] != len(ms) or len(ms) != 7 or min(ms) <= 0 or not np.isfinite(ms).all()
                or np.median(ms) != result["predict"]["median_ms"]):
            raise ValueError("bad timed calls")
        i = trial["round"] - 1
        if not 0 <= i < 10 or trial["build"] in timings[key][i]:
            raise ValueError("invalid or duplicated process round")
        timings[key][i][trial["build"]] = float(np.median(ms))
    rows = []
    for key, rounds in timings.items():
        for a, b in zip(rounds[::2], rounds[1::2], strict=True):
            if set(a) != {"baseline", "current"} or list(a) != list(reversed(b)):
                raise ValueError("missing pair or unbalanced build order")
        ratios = np.array([r["baseline"]/r["current"] for r in rounds])
        rows.append(dict(batch=key[0], divided_by_16=key[1], **known[key],
                         trials=rounds, speedup=interval(ratios)))
    raw, control = timings[360, False], timings[360, True]
    relative = np.array([(r["baseline"]/r["current"])/(c["baseline"]/c["current"])
                         for r, c in zip(raw, control, strict=True)])
    if reference is None:
        return dict(system=scan["system"], rows=rows, raw_relative_to_fractional=interval(relative))
    experiment, = reference["experiments"]
    if ((experiment["case"], experiment["train"], experiment["test"], experiment["threads"],
         experiment["seed"], experiment["repeats"]) != ("digits", 1437, 360, 1, 42, 7)
            or experiment["comparison"] != {"name": "Label agreement", "value": 1.}):
        raise ValueError("unmatched reference run")
    for engine in ("rust", "python"):
        if experiment["scores"][0][engine] != known[360, False]["correct"]/360:
            raise ValueError("unexpected accuracy")
        timing = experiment[engine]["inference"]
        if (len(timing["trials_ms"]) != 7 or np.median(timing["trials_ms"]) != timing["median_ms"]
                or min(timing["trials_ms"]) <= 0 or reference["system"] != scan["system"]):
            raise ValueError("unmatched reference system or prediction timings")
    return dict(system=scan["system"], reference=reference["reference"], rows=rows,
                raw_relative_to_fractional=interval(relative),
                reference_ms={k: experiment[k]["inference"]["median_ms"] for k in ("rust", "python")})


def verify_workers(scans):
    """Check three comparisons form a triangle of exactly three executables."""
    workers = {}
    for host, comparison in [("xeon", ("panel", "revised")), ("xeon-first", ("panel", "first")),
                             ("xeon-kernels", ("first", "revised"))]:
        scan = scans[host]
        if scan["system"] != scans["xeon"]["system"]:
            raise ValueError("expected one host for all three comparisons")
        files = {b["build"]: b["sha256"] for b in scan["builds"]}
        for name, key in zip(comparison, ("baseline", "current"), strict=True):
            if workers.setdefault(name, files[key]) != files[key]:
                raise ValueError(f"inconsistent worker digest: {name}")
    if len(set(workers.values())) != 3:
        raise ValueError("expected three distinct workers")
    return workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, help="offline copy of the archived reports")
    parser.add_argument("--revised", action="store_true", help="audit the later x86-64 comparisons")
    args = parser.parse_args()
    source = REVISED if args.revised else SOURCE
    hashes = {}

    def load(name):
        if args.profiles is None:
            data = subprocess.check_output(["git", "--no-pager", "show", f"{source}:docs/profiles/{name}"])
        else:
            data = (args.profiles / name).read_bytes()
        hashes[name] = sha256(data).hexdigest()
        return json.loads(data)

    inputs = image_data("digits", 1437)
    known = {key: expected(inputs, *key) for key in JOBS}
    names = ("9v74", "xeon", "xeon-first", "xeon-kernels") if args.revised else ("m5", "epyc-pilot")
    scans, results = {}, {}
    for name in names:
        scans[name] = load(f"digits-scan-{name}.json")
        ref = None if name.startswith("xeon-") else load(f"digits-reference-{name}.json")
        results[name] = audit(scans[name], ref, known)
    report = dict(source=source if args.profiles is None else "offline", sha256=hashes, hosts=results)
    if args.revised:
        report["xeon_binaries"] = verify_workers(scans)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
