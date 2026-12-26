"""Verify archived case matches, paired phase trials and native histogram profiles."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from atlas.builds import check_builds
from benchatlas_report import ENGINES, validate_quality, validate_trial


CLUSTER = [("digits", "cluster", f"seed{n}") for n in (42, 43, 44)] + [
    ("mnist", "cluster", "pixels"), ("mnist", "cluster", "PCA32")]
HIST = [(n, "hist", "") for n in ("fraud", "har", "cancer", "concrete", "bike", "housing", "bank")]
DESIGNS = {
    # The initial bounded-copy build preceded its commit. Match its actual
    # wheel to both the deadline and isolated call recordings below.
    "kmeans-query-paired": (CLUSTER, 3, "19ceb163", None),
    # Two partial recordings of the discarded prediction path.
    "prediction-products-interrupted": (CLUSTER[:3], 2, "4d7cb7a8", "386cd9ae"),
    "prediction-products-m1-pilot": (CLUSTER[:4], 5, "4d7cb7a8", "386cd9ae"),
    "prediction-products": (CLUSTER, 5, "4d7cb7a8", "ca9f09df"),
    "histogram-sample": (HIST, 2, "c16985d7", "d2c727f4"),
    "histogram-sample-confirm": ([HIST[4], HIST[3]], 9, "c16985d7", "d2c727f4"),
}


def require(condition, what):
    if not condition:
        raise ValueError(what)


def read(path):
    h, *rows = map(json.loads, path.read_bytes().splitlines())
    return h, rows


def key(row):
    return row["name"], row["model"], row["tag"]


def matched(old, new):
    fields = ("seed", "shape", "target_shape", "nnz", "sha256", "truth_sha256",
              "metric", "estimator", "options")
    return (all(old[k] == new[k] for k in fields)
            and all(old["source"].get(k) == new["source"].get(k) for k in ("revision", "hashes", "split")))


def history(root, frozen):
    prior, rows = read(root / "benchatlas-746357ff/screen.jsonl")
    require(prior["threads"] == 1 and len({key(r) for r in rows}) == len(rows) == 70, "v1 screen")
    common = [r for r in rows if key(r) in frozen and matched(r, frozen[key(r)])]
    differences = {}
    for row in common:
        a, b = row["quality"]["rust"], frozen[key(row)]["quality"]["rust"]
        if a["sha256"] != b["sha256"]:
            differences[key(row)] = b["score"] - a["score"]
    print("Matched v1/v9 cases:", len(common), "datasets:", len({r["name"] for r in common}),
          "identical Rust outputs:", len(common) - len(differences))
    print("Changed Rust outputs (v9 − v1 score):", differences)


def report(path, frozen, screen_hash):
    h, rows = read(path)
    print("\n", path.name, h["cpu"], h["repeats"], "calls")
    expected, calls, old, new = DESIGNS[path.stem]
    require(h["threads"] == 1 and h["rounds"] == 6 and h["screen_sha256"] == screen_hash
            and h["repeats"] == calls and h["check_bytecode"] and h["seed"] == 42,
            "inconsistent phase protocol")
    candidate = h["candidate_revision"]
    require(h["baseline_revision"].startswith(old) and
            (candidate is None if new is None else isinstance(candidate, str) and candidate.startswith(new)),
            "wrong revisions")
    require([key(r) for r in rows] == expected, "wrong cases or order")
    scripts = Path(__file__).parent
    recorder = [scripts / "benchatlas.py", scripts / "workload_curve.py", *sorted((scripts / "atlas").glob("*.py"))]
    require(sha256(b"".join(p.read_bytes() for p in recorder)).hexdigest() == h["runner_sha256"],
            "different phase recorder")
    engines = ENGINES
    builds = {}
    for row in rows:
        label = row["tag"] or row["name"]
        ref = frozen[key(row)]
        require(matched(row, ref) and row["sklearn_options"] == ref["sklearn_options"],
                f"{label}: input or settings")
        trials = row["trials"]
        require(len(trials) == h["rounds"], f"{label}: missing round")
        validate_quality(row, h, key(row))
        for e in engines:
            k = "rust" if e == "baseline" else e
            require(row["quality"][e] == ref["quality"][k], f"{label}: {e} predictions")
        for i, pair in enumerate(trials):
            validate_trial(pair, calls, cpu=True)
            check_builds(pair, builds, False)
            require(i % 2 == 0 or list(pair) == list(reversed(trials[i-1])), f"{label}: order")
            require(all(not t["warnings"] for t in pair.values()), f"{label}: warnings")
            if row["model"] == "cluster":
                for field in ("iterations", "inertia", "centers_sha256"):
                    require(pair["baseline"][field] == pair["rust"][field] == ref["trials"][0]["rust"][field],
                            f"{label}: {field}")
        print(label, "scores", *(f"{row['quality'][e]['score']:.6f}" for e in engines))
        for phase in ("fit", "predict"):
            slow = []
            for field in ("median_ms", "cpu_median_ms"):
                values = [[t[e][phase][field] for t in trials] for e in engines]
                changes = [100*(1-b/a) for a, b in zip(*values[:2], strict=True)]
                slow.append((median(changes), sum(c < 0 for c in changes)))
                print(phase, field, *(f"{median(v):.4f}" for v in values), "savings % min/med/max",
                      *(f"{f(changes):.2f}" for f in (min, median, max)), "slower", slow[-1][1])
            if all(m < -5 for m, _ in slow) and max(n for _, n in slow) >= 5:
                print("REGRESSION", label, phase)
            for field in ("baseline_mib", "peak_mib", "extra_mib"):
                print(phase, field, *(f"{median(t[e][phase][field] for t in trials):.2f}" for e in engines))
        print("worker peak", *(f"{median(max(t[e][p]['peak_mib'] for p in ('fit', 'predict')) for t in trials):.2f}"
                               for e in engines))
    return builds


def responses(root, suffix, names):
    study = root / "histogram-sample.jsonl"
    _, cases = read(study)
    source = {r["name"]: r for r in cases}
    h, rows = read(root / f"histogram-sample-responses{suffix}.jsonl")
    runner = Path(__file__).with_name("benchatlas_responses.py")
    require(h["study_sha256"] == sha256(study.read_bytes()).hexdigest() and
            h["runner_sha256"] == sha256(runner.read_bytes()).hexdigest() and
            h["repeats"] == 31 and h["warmup_per_turn"] == 1 and
            [r["name"] for r in rows] == names, "response protocol")
    for row in rows:
        name, trials = row["name"], row["trials"]
        require(list(map(list, trials)) == list(map(list, source[name]["trials"])), "resident orders")
        for clock in ("elapsed_ns", "cpu_ns"):
            require(all(len(v[clock]) == 31 and min(v[clock]) > 0 for t in trials for v in t.values()),
                    "resident calls")
            values = [[median(t[e][clock])/1e6 for t in trials] for e in ENGINES]
            savings = [100*(1-b/a) for a, b in zip(*values[:2], strict=True)]
            print("resident" + suffix, name, clock, "median ms", *(f"{median(v):.4f}" for v in values),
                  f"saved {median(savings):.2f}%", "slower", sum(v < 0 for v in savings))


def stages(root, builds, frozen, screen_hash):
    inputs = {}
    for phase, wheel, engine in (
        ("kmeans-query-paired", "kmeans-query-stages-released", "baseline"),
        ("kmeans-query-paired", "kmeans-query-stages-candidate", "rust"),
        ("prediction-products", "prediction-stages-prior", "baseline"),
        ("prediction-products", "prediction-stages-revised", "rust"),
    ):
        header, rows = read(root / f"{wheel}.jsonl")
        host, _ = read(root / f"{phase}.jsonl")
        require((header["extension_sha256"], header["wrapper_sha256"]) == builds[phase][engine]
                and header["cpu"] == host["cpu"] and header["screen_sha256"] == screen_hash and header["threads"] == 1
                and header["repeats"] == 7 and [r["rows"] for r in rows] == [1, 32, 10000],
                "stage protocol")
        for row in rows:
            n = row["rows"]
            evidence = row["input_sha256"], row["labels_sha256"]
            require(row["features"] == 784 and inputs.setdefault(n, evidence) == evidence,
                    "stage input or labels")
            for phase in ("public", "resident_search", "owned_copy", "finite_scan"):
                t = row["phases"][phase]
                for prefix in ("", "cpu_"):
                    times = t[prefix + "trials_ms"]
                    require(len(times) == 7 and min(times) >= 0 and median(times) == t[prefix + "median_ms"],
                            "stage timing")
            print(wheel, n, "rows, public CPU ms", row["phases"]["public"]["cpu_median_ms"])
    require(inputs[10000][1] == frozen["mnist", "cluster", "pixels"]["quality"]["rust"]["sha256"],
            "stage full query")


def budget(root, frozen, screen_hash, phase, workflow):
    """Pair deadline and phase measurements by wheel, host, inputs and settings."""
    host, phase_rows = read(root / f"{phase}.jsonl")
    header, rows = read(root / f"{workflow}.jsonl")
    pixels, = [r for r in phase_rows if r["tag"] == "pixels"]
    ref = frozen["mnist", "cluster", "pixels"]
    runner = Path(__file__).with_name("benchatlas_iteration.py")
    require(header["runner_sha256"] == sha256(runner.read_bytes()).hexdigest() and
            header["frozen_sha256"] == screen_hash and header["inputs_sha256"] == ref["sha256"] and
            header["truth_sha256"] == ref["truth_sha256"] and header["options"] == ref["options"] and
            header["shape"] == ref["shape"] and matched(pixels, ref), "deadline workload")
    require(all(header[k] == host[k] for k in ("cpu", "host", "python", "numpy", "scipy", "sklearn"))
            and header["threads"] == 1 and header["rounds"] == 6 and header["budget_ns"] == 4_000_000_000
            and header["seeds"] == list(range(42, 58)) and header["batches"] == [1, 100],
            "deadline protocol")
    require([(r["batches"], r["round"]) for r in rows] ==
            [(n, i) for n in (1, 100) for i in range(1, 7)], "deadline rounds")
    diagnostics, predictions = {}, {}
    engines = {"released": "baseline", "candidate": "rust", "sklearn": "sklearn"}
    for i, row in enumerate(rows):
        require(set(row["order"]) == set(engines) and row["order"] == list(row["results"])
                and (not i % 2 or row["order"] == rows[i-1]["order"][::-1]), "deadline order")
        for engine, run in row["results"].items():
            require(not run["sequence_exhausted"] and run["elapsed_ns"] >= header["budget_ns"]
                    and run["cpu_ns"] > 0 and run["peak_mib"] > 0, "deadline measurement")
            if engine != "sklearn":
                require(all(run["identity"][k] == t[engines[engine]][k] for t in pixels["trials"]
                            for k in ("extension_sha256", "wrapper_sha256")), "deadline wheel")
            else:
                require(run["identity"]["version"] == host["sklearn"], "scikit-learn version")
            previous = cpu = 0
            for seed, trial in enumerate(run["completed"], 42):
                require(trial["seed"] == seed < 58 and previous < trial["elapsed_ns"] < header["budget_ns"]
                        and cpu < trial["cpu_ns"] <= run["cpu_ns"], "seed or completion time")
                previous, cpu = trial["elapsed_ns"], trial["cpu_ns"]
                result = (trial["labels_sha256"], trial["ari"])
                fit = (trial["centers_sha256"], trial["iterations"], trial["inertia"])
                require(predictions.setdefault(seed, result) == result and
                        diagnostics.setdefault((engine == "sklearn", seed), fit) == fit, "changed result")
    require(predictions[42] == (ref["quality"]["rust"]["sha256"], ref["quality"]["rust"]["score"]),
            "different seed 42")
    for n in (1, 100):
        for engine in engines:
            runs = [r["results"][engine] for r in rows if r["batches"] == n]
            print(workflow, n, engine, [len(r["completed"]) for r in runs],
                  "elapsed / CPU s, peak MiB", *(round(median(r[k] for r in runs)/scale, 3)
                  for k, scale in (("elapsed_ns", 1e9), ("cpu_ns", 1e9), ("peak_mib", 1))))


def profiles(root, frozen):
    states = {}
    tests = set()
    for version in ("prior", "sample"):
        header, rows = read(root / f"histogram-{version}-phases.jsonl")
        require(header["runner"] == sha256(Path(__file__).with_name("benchatlas_phases.py").read_bytes()).hexdigest()
                and [r["name"] for r in rows] == ["har", "fraud"] and header["rounds"] == 6
                and header["threads"] == header["warmup"] == 1, "histogram profile identity")
        tests.add(header["test"])
        for r in rows:
            name = r["name"]
            f = frozen[name, "hist", ""]
            require(r["inputs"] == f["sha256"] and r["options"] == f["options"]
                    and states.setdefault(name, r["state"]) == r["state"], f"{name}: fitted state or input")
            pairs = r["bins_and_fit_ms"]
            require(len(pairs) == 6 and all(0 < b < t for b, t in pairs), "phase values")
            shares = [100*b/t for b, t in pairs]
            print(version, name, "binning share %", *(f"{f(shares):.2f}" for f in (min, median, max)))
    require(len(tests) == 2, "same instrumented test executable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("recordings", nargs="*", type=Path)
    args = parser.parse_args()
    path = args.root / "benchatlas-v9/screen.jsonl"
    h, cases = read(path)
    frozen = {key(r): r for r in cases}
    require(h["threads"] == 1 and len(frozen) == len(cases) == 71, "v9 screen")
    history(args.root, frozen)
    profiles(args.root, frozen)
    builds = {}
    screen_hash = sha256(path.read_bytes()).hexdigest()
    for recording in args.recordings or [args.root / f"{name}.jsonl" for name in DESIGNS]:
        builds[recording.stem] = report(recording, frozen, screen_hash)
    if not args.recordings:
        pilot = builds["prediction-products-m1-pilot"]
        require(pilot == builds["prediction-products-interrupted"] and
                pilot["baseline"] == builds["prediction-products"]["baseline"] and
                pilot["rust"] == builds["histogram-sample"]["baseline"] and
                builds["histogram-sample"] == builds["histogram-sample-confirm"], "different wheels across studies")
        responses(args.root, "", ["bike", "concrete", "har", "fraud"])
        responses(args.root, "-confirm", ["bike", "concrete"])
        stages(args.root, builds, frozen, screen_hash)
        budget(args.root, frozen, screen_hash, "kmeans-query-paired", "iteration-budget-paired")
        budget(args.root, frozen, screen_hash, "prediction-products", "prediction-budget-peer")


if __name__ == "__main__":
    main()
