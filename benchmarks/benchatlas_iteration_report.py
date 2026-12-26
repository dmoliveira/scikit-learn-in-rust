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
    # The first two are partial recordings of the discarded prediction path.
    "prediction-products-interrupted": (CLUSTER[:3], 2, "4d7cb7a8", "386cd9ae"),
    "prediction-products-m1-pilot": (CLUSTER[:4], 5, "4d7cb7a8", "386cd9ae"),
    "prediction-products": (CLUSTER, 5, "4d7cb7a8", "ca9f09df"),
    "histogram-sample": (HIST, 2, "c16985d7", "d2c727f4"),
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
    require(h["baseline_revision"].startswith(old) and h["candidate_revision"].startswith(new),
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
    for recording in args.recordings or [args.root / f"{name}.jsonl" for name in DESIGNS]:
        builds[recording.stem] = report(recording, frozen, sha256(path.read_bytes()).hexdigest())
    if not args.recordings:
        pilot = builds["prediction-products-m1-pilot"]
        require(pilot == builds["prediction-products-interrupted"] and
                pilot["baseline"] == builds["prediction-products"]["baseline"] and
                pilot["rust"] == builds["histogram-sample"]["baseline"], "different wheels across studies")


if __name__ == "__main__":
    main()
