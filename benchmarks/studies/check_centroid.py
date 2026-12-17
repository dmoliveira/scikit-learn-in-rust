"""Reconstruct class totals, integer distances and balanced centroid trials offline."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

from check_dbscan import compressed, costs, digest, interval, match, size


ARCHIVE = Path("docs/research/centroid-a78092bc.json")
ARCHIVE_SHA256 = "0762badeccbd14783825eb26bce35c718ccb6a121588a9c8221efa491a574658"
ENGINES = ("old_dense", "new_dense", "new_csr", "sklearn_dense", "sklearn_csr")
COMPARISONS = (("old_dense", "new_dense"), ("new_dense", "new_csr"),
               ("sklearn_dense", "new_dense"), ("sklearn_csr", "new_csr"))


def reconstruct(width):
    """Sum each document into its class; scale distances by 512² before comparison."""
    train, query, targets = [], [], []
    classes = [7, 44, 81, 118, 155, 192, 229, 266]
    sums = [[0] * width for _ in classes]
    counts = [0] * 8
    # Replay the old running mean separately to check its reported rounding
    # error. Empty slots contribute zero but still increment the count.
    old = [[0.] * width for _ in classes]
    span = (width - 16) // 4
    for group in range(576):
        first = group % 8
        for pos in range(8):
            topic = (first + 3 * pos) % 8
            row = {topic: 2 + group % 2, 8 + first: 2}
            for b in range(4):
                row[16 + b * span + (group + b) % span] = 1 + b % 2
            if group >= 512:
                query.append({} if group % 2 and pos == 7 else row)
                continue
            train.append(row)
            targets.append(classes[topic])
            counts[topic] += 1
            for j, value in row.items():
                sums[topic][j] += value
            means = old[topic]
            for j, value in enumerate(means):
                means[j] = value + (row.get(j, 0) - value) / counts[topic]
    match(counts, [512] * 8, "class sizes")
    norms = [sum(v*v for v in total) for total in sums]
    labels, ties = [], 0
    for row in query:
        # The squared query norm is common to every class.
        distances = [norm - 1024 * sum(total[j] * v for j, v in row.items())
                     for norm, total in zip(norms, sums, strict=True)]
        best = min(distances)
        match(distances.count(best), 1 if row else 8, "nearest classes")
        ties += distances.count(best) > 1
        labels.append(classes[distances.index(best)])
    match(ties, 32, "empty-document ties")
    means = [v / 512 for total in sums for v in total]
    running = [v for row in old for v in row]
    exact = digest(("f8", means, 8, width))
    previous = digest(("f8", running, 8, width))
    error = max(abs(a-b) for a, b in zip(means, running, strict=True))
    if not 0 < error <= 1e-12:
        raise ValueError("old mean outside tolerance or negative control lost")
    buffers = (*compressed(train), ("i8", targets), *compressed(query))
    checks = {}
    for name in ENGINES:
        n = size(buffers) if name.endswith("_csr") else 8 * (4608 * width + 4096)
        historical = name == "old_dense"
        checks[name] = dict(input_bytes=n, centers=previous if historical else exact,
                            max_error=error if historical else 0.)
    return dict(source=digest(*buffers), nnz=[24576, 2880], exact_centers=exact,
                decisions=digest(("i8", classes), ("i8", labels)), checks=checks)


def environment(report):
    run = report["results"]
    match(report["revision"], "a78092bc50c97d501ed5a394313cd2735d16de71", "experiment")
    match(run["treatment"], "335fcf72f7f601e069baee0f134e9d5b446cfff9", "binding")
    match(run["baseline"]["revision"], "0830d656a95b98c1426bcb37fc45a0f353fe06bc", "baseline")
    for record, want in (
        (report, "75425c14789c566993246a3cc216c169505c8ca170dba3f310a2553b03b1fb1c"),
        (run["baseline"], "682457c06bfa4042c7ce8d52ad0d51f59de42243c424a6fa26f2b1231913577a"),
    ):
        match(sha256(json.dumps(record["files"], sort_keys=True).encode()).hexdigest(),
              want, "measurement sources")
    if not report["python"].startswith("3.12."):
        raise ValueError("use Python 3.12")
    for key, value in dict(numpy="2.3.5", sklearn="1.10.0", scipy="1.18.1", threads=1).items():
        match(report[key], value, key)
    match(run["psutil"], "7.2.2", "RSS sampler")
    if not report["pools"]:
        raise ValueError("no worker pools")
    for pool in report["pools"]:
        match(pool["num_threads"], 1, "thread budget")
    libraries = {run["library"], run["baseline"]["library"]}
    if len(libraries) != 2 or not all(re.fullmatch("[0-9a-f]{64}", x) for x in libraries):
        raise ValueError("expected two release builds")
    orders = run["orders"]
    match(len(orders), 10, "rounds")
    match(len({tuple(order) for order in orders}), 10, "distinct orders")
    for front, back in zip(orders[::2], orders[1::2], strict=True):
        match(sorted(front), sorted(ENGINES), "engines")
        match(front, back[::-1], "reversed pair")
    for slot in zip(*orders, strict=True):
        match(dict(Counter(slot)), dict.fromkeys(ENGINES, 2), "slot counts")
    match(sha256(json.dumps(orders).encode()).hexdigest(),
          "16faac9582c9fe4cd9a93124b808d9dbe44973c034dc5cf51b8b29efad015e78", "seed 42")
    match(list(run["cases"]), ["128", "2048"], "widths")


def check(report):
    environment(report)
    run = report["results"]
    lines = [run["cpu"] + " · " + run["rustc"]]
    for name, case in run["cases"].items():
        for key, expected in reconstruct(int(name)).items():
            match(case[key], expected, f"{name}: {key}")
        trials = case["trials"]
        for order, trial in zip(run["orders"], trials, strict=True):
            match(list(trial), order, "launch order")
            for worker in trial.values():
                match(sorted(worker), ["fit", "predict"], "measurement stages")
                for data in worker.values():
                    costs(data)
        match(sorted(case["ratios"]), ["fit", "predict"], "ratio stages")
        for op in ("fit", "predict"):
            lines.append(f"{name} {op}: wall, CPU ms; baseline, peak, growth MiB")
            for engine in ENGINES:
                rows = [t[engine][op] for t in trials]
                wall = median(r["median_ms"] for r in rows)
                cpu = median(median(r["process_cpu_ms"]) for r in rows)
                rss = [median(r[k] for r in rows) for k in ("baseline_mib", "peak_mib", "extra_mib")]
                lines.append(f"  {engine:13} " + " ".join(f"{v:.3f}" for v in (wall, cpu, *rss)))
            ratios = case["ratios"][op]
            match(sorted(ratios), sorted(f"{a}_over_{b}" for a, b in COMPARISONS), "comparisons")
            for a, b in COMPARISONS:
                values = [t[a][op]["median_ms"] / t[b][op]["median_ms"] for t in trials]
                bounds = interval(values)
                saved = ratios[f"{a}_over_{b}"]
                match(saved["median"], median(values), "paired ratio")
                if not all(type(y) is float and math.isclose(x, y, rel_tol=1e-12)
                           for x, y in zip(bounds, saved["interval"], strict=True)):
                    raise ValueError("wrong reversed-pair interval")
                lines.append(f"  {a}/{b}: {median(values):.3f} [{bounds[0]:.3f}, {bounds[1]:.3f}], "
                             f"denominator faster {sum(v > 1 for v in values)}/10")
        # First whole batch for which sklearn's cumulative wall time is
        # strictly lower. Fit savings and prediction costs stay in one round.
        growth = [t["new_dense"]["fit"]["extra_mib"] - t["new_csr"]["fit"]["extra_mib"]
                  for t in trials]
        lo, hi = interval(growth)
        lines.append(f"  Fit growth saved by CSR: {median(growth):.3f} [{lo:.3f}, {hi:.3f}] MiB")
        switches = []
        for t in trials:
            a, b = t["sklearn_csr"], t["new_csr"]
            saved = round(a["fit"]["median_ms"] * 1e6) - round(b["fit"]["median_ms"] * 1e6)
            extra = round(b["predict"]["median_ms"] * 1e6) - round(a["predict"]["median_ms"] * 1e6)
            switches.append(0 if saved < 0 else saved // extra + 1 if extra > 0 else None)
        lines.append(f"  First cheaper sklearn CSR batch per round (None = never): {switches}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=ARCHIVE)
    path = parser.parse_args().report
    raw = path.read_bytes()
    if path.resolve() == ARCHIVE.resolve():
        match(sha256(raw).hexdigest(), ARCHIVE_SHA256, "published bytes")
    print(check(json.loads(raw)))
