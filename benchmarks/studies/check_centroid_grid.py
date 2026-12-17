"""Rebuild sparse centroid inputs and verify the exact-grid comparison offline."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

from check_dbscan import compressed, costs, digest, interval, match


REVISION = "c71316e369020dc22d575d6cf1628f4a1c7d8593"
SOURCES = "4b9676498653a19dfbd41fac39a9e223b4a281d41ea451c6179b14793ce65adb"
ORDER = "cd90442815f832a9fe0ba5c7d25f9b4f73b62b15e752c731679d13f79509a030"
ENGINES = ("direct", "grid", "sklearn", "direct_repeat", "grid_repeat")
PAIRS = (("direct", "grid"), ("sklearn", "grid"), ("sklearn", "direct"),
         ("direct_repeat", "direct"), ("grid_repeat", "grid"))
STAGES = ("fit", "batch", "off_grid", "single")
ROOT = Path(__file__).resolve().parents[2] / "docs/research/centroid-grid-c71316e3"
# Hash the map from each original file name to the SHA-256 of its bytes.
ARCHIVES = {
    "x86_64": "a680fea9e560ded45a724e7aec72c982158a316f4916f5ae029afb614ab6c03c",
    "arm64": "e336b1de39bcf438e11555a59eb8ba6a8938273afc4e2d98d3b324d7e7a5cb25",
    "m5": "5867aadfc3abebee2f090d1eb1af088c5236fb4f7de8ae73fa9df01a10fd8b2e",
}


def reconstruct(width):
    classes = [7, 44, 81, 118, 155, 192, 229, 266]
    train, y, query = [], [], []
    totals = [[0] * width for _ in classes]
    span = (width - 16) // 4
    for block in range(576):
        context = {8 + block % 8: 2}
        for j, v in enumerate([1, 2, 1, 2]):
            context[16 + j * span + (block + j) % span] = v
        for pos in range(8):
            topic = (block + 3 * pos) % 8
            row = {topic: 2 + block % 2, **context}
            if block < 512:
                train.append(row)
                y.append(classes[topic])
                for j, v in row.items():
                    totals[topic][j] += v
            else:
                query.append({} if len(query) % 16 == 15 else row)
    match([y.count(key) for key in classes], [512]*8, "class sizes")
    # Check the sufficient condition for ignoring *all* context terms,
    # including the changed non-integer coordinate. Scale by 512 before
    # subtracting, not after. The remaining eight squared distances are exact.
    for total in totals[1:]:
        match(total[8:], totals[0][8:], "class-independent context")
    means = [v/512 for total in totals for v in total]
    centers = digest(("f8", means, len(classes), width))
    train_buffers = (*compressed(train), ("i8", y))
    controls = [{j: 1/3 if 8 <= j < 16 else v for j, v in row.items()} for row in query]
    match(sum(a != b for a, b in zip(query, controls, strict=True)), 480, "off-grid rows")
    checks = {}
    for name, rows in [("batch", query), ("off_grid", controls), ("single", query[:1])]:
        labels, ties = [], 0
        for row in rows:
            distances = [sum((512 * row.get(j, 0) - u)**2 for j, u in enumerate(total[:8]))
                         for total in totals]
            best = min(distances)
            match(distances.count(best), 1 if row else 8, "nearest classes")
            ties += distances.count(best) > 1
            labels.append(classes[distances.index(best)])
        match(ties, 0 if name == "single" else 32, "all-way ties")
        values = means + [v for row in rows for v in row.values()]
        denominator = max(v.as_integer_ratio()[1] for v in values)
        units = max(map(abs, values)) * denominator
        match(width * (2 * int(units))**2 <= 2**53, name != "off_grid", "exact squares")
        checks[name] = dict(source=digest(*train_buffers, *compressed(rows)),
                            shape=[len(rows), width], nnz=sum(map(len, rows)),
                            decisions=digest(("i8", classes), ("i8", labels)))
    return centers, checks


def environment(report):
    run = report["results"]
    match(report["revision"], REVISION, "measurement checkout")
    match(sha256(json.dumps(report["files"], sort_keys=True).encode()).hexdigest(), SOURCES,
          "measurement sources")
    match(run["treatment"], "8796afd1d62d045a202b5e1761853ccebaa04e09", "candidate")
    match(run["baseline"]["revision"], "8b1845d5d7c8888a80cfe6926ce8ad9001879102", "baseline")
    match(run["baseline"]["neighbors_sha256"],
          "ce82607409aa05c34f9128e78db368ae4e8d26d2d1f1d5342b56d6e457d3760a", "direct scan")
    for key, version in dict(numpy="2.3.5", sklearn="1.10.0", scipy="1.18.1", threads=1).items():
        match(report[key], version, key)
    match(run["psutil"], "7.2.2", "RSS sampler")
    if not report["python"].startswith("3.12.") or not run["rustc"].startswith("rustc 1.100.1 "):
        raise ValueError("different interpreter or compiler")
    if not run["cpu"] or not report["platform"] or not report["pools"]:
        raise ValueError("missing host or thread pools")
    for pool in report["pools"]:
        match(pool["num_threads"], 1, "thread budget")
    binaries = {run["baseline"]["library"], run["library"]}
    if len(binaries) != 2 or not all(re.fullmatch("[0-9a-f]{64}", h) for h in binaries):
        raise ValueError("expected two distinct release libraries")
    if datetime.fromisoformat(run["before"]["utc"]) >= datetime.fromisoformat(run["after"]["utc"]):
        raise ValueError("invalid recording interval")
    for sample in (run["before"], run["after"]):
        if not sample["thermal"] or len(sample["load"]) != 3 or not all(
                0 <= v < math.inf for v in sample["load"]):
            raise ValueError("missing host conditions")
    orders = run["orders"]
    match(sha256(json.dumps(orders).encode()).hexdigest(), ORDER, "seeded schedule")
    for front, back in zip(orders[::2], orders[1::2], strict=True):
        match(front, back[::-1], "reversed pair")
    for slot in zip(*orders, strict=True):
        match(sorted(slot), sorted(ENGINES * 2), "balanced launch slot")
    match(list(run["cases"]), ["128", "2048"], "vocabulary widths")


def crossover(trial, engine, stage):
    """First whole batch where sklearn costs strictly less, using integer ns."""
    def ns(name, operation):
        return round(trial[name][operation]["median_ms"] * 1e6)
    saved = ns("sklearn", "fit") - ns(engine, "fit")
    extra = ns(engine, stage) - ns("sklearn", stage)
    return 0 if saved < 0 else saved // extra + 1 if extra > 0 else None


def check_builds(report, records):
    """Bind each reported extension to the separate environment that built it."""
    run = report["results"]
    match([row["side"] for row in records], ["before", "study"], "release checkouts")
    match([row["library"] for row in records], [run["baseline"]["library"], run["library"]],
          "installed release libraries")
    wheels = {row["wheel"] for row in records}
    if len(wheels) != 2 or not all(re.fullmatch("[0-9a-f]{64}", h) for h in wheels):
        raise ValueError("expected two distinct release wheels")


def published(host):
    names = ["centroid-grid.json", "builds.jsonl"]
    if host != "m5":
        names += ["libraries.json", "toolchain.txt"]
    files = {name: (ROOT / host / name).read_bytes() for name in names}
    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    match(sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), ARCHIVES[host],
          f"{host} published bytes")
    report = json.loads(files["centroid-grid.json"])
    check_builds(report, [json.loads(line) for line in files["builds.jsonl"].splitlines()])
    if host != "m5":
        target = "x86_64-unknown-linux-gnu" if host == "x86_64" else "aarch64-apple-darwin"
        toolchain = files["toolchain.txt"].decode().splitlines()
        match(toolchain[0], report["results"]["rustc"], "compiler")
        if f"host: {target}" not in toolchain or host not in report["platform"]:
            raise ValueError("wrong hardware target")

        def libraries(pools):
            return sorted((v["internal_api"], v.get("version"), v.get("architecture"), v["num_threads"])
                          for v in pools)
        match(libraries(json.loads(files["libraries.json"])), libraries(report["pools"]), "worker pools")
    return report


def check(report):
    environment(report)
    run = report["results"]
    lines = [f"{run['cpu']} · {report['platform']} · {run['rustc']}"]
    for width, case in run["cases"].items():
        centers, checks = reconstruct(int(width))
        match(case["centers"], centers, "class means")
        match(case["checks"], checks, "typed inputs, classes and labels")
        trials = case["trials"]
        for order, trial in zip(run["orders"], trials, strict=True):
            match(list(trial), order, "launch order")
            for worker in trial.values():
                match(list(worker), STAGES, "measurement stages")
                for data in worker.values():
                    costs(data)
        match(list(case["ratios"]), STAGES, "ratio stages")
        for stage in STAGES:
            lines.append(f"{width} {stage}: wall, CPU ms; baseline, peak, growth MiB")
            for engine in ENGINES:
                rows = [trial[engine][stage] for trial in trials]
                times = [median(row["median_ms"] for row in rows),
                         median(median(row["process_cpu_ms"]) for row in rows)]
                rss = [median(row[k] for row in rows) for k in ("baseline_mib", "peak_mib", "extra_mib")]
                lines.append(f"  {engine:14} " + " ".join(f"{v:.3f}" for v in (*times, *rss)))
            ratios = case["ratios"][stage]
            match(sorted(ratios), sorted(f"{a}_over_{b}" for a, b in PAIRS), "comparisons")
            for a, b in PAIRS:
                values = [t[a][stage]["median_ms"] / t[b][stage]["median_ms"] for t in trials]
                lo, hi = interval(values)
                saved = ratios[f"{a}_over_{b}"]
                match(saved["median"], median(values), "paired ratio")
                if not all(type(v) is float and math.isclose(v, expected, rel_tol=1e-12)
                           for v, expected in zip(saved["interval"], [lo, hi], strict=True)):
                    raise ValueError("wrong reversed-pair interval")
                lines.append(f"  {a}/{b}: {median(values):.3f} [{lo:.3f}, {hi:.3f}], "
                             f"denominator faster {sum(v > 1 for v in values)}/10")
            repeat = [t["direct_repeat"][stage]["median_ms"] / t["grid_repeat"][stage]["median_ms"]
                      for t in trials]
            pauses = sum(wall > 2 * cpu for trial in trials for worker in trial.values()
                         for wall, cpu in zip(worker[stage]["trials_ms"],
                                              worker[stage]["process_cpu_ms"], strict=True))
            lines.append(f"  Repeat slots only (descriptive): {median(repeat):.3f}; "
                         f"wall > twice CPU: {pauses}/250 calls")
            if stage != "fit":
                for engine in ("direct", "grid"):
                    switches = [crossover(t, engine, stage) for t in trials]
                    lines.append(f"  First cheaper sklearn batch vs {engine} (None = never): {switches}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", help="fresh report; omit for the three archives")
    parser.add_argument("--builds", type=Path, help="check the original wheel and extension log")
    args = parser.parse_args()
    if args.report:
        host = next((h for h in ARCHIVES if args.report.resolve() == ROOT / h / "centroid-grid.json"), None)
        report = published(host) if host else json.loads(args.report.read_bytes())
        if args.builds:
            check_builds(report, [json.loads(row) for row in args.builds.read_bytes().splitlines()])
        print(check(report))
    else:
        if args.builds:
            parser.error("--builds requires a report")
        bounds = {}
        for host in ARCHIVES:
            report = published(host)
            print(check(report))
            ratio = report["results"]["cases"]["2048"]["ratios"]["batch"]["direct_over_grid"]
            bounds[host] = ratio["interval"][0]
        passed = all(bounds[h] > 1 for h in ("x86_64", "arm64"))
        print("Hosted wide-batch criterion:", "passed" if passed else "not met",
              "(M5 is supplementary)")
