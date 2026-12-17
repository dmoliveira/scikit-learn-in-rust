"""Replay the signed DBSCAN report with Python integers and the standard library."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import median, quantiles
from struct import pack


ENGINES = ("old_dense", "new_dense", "old_csr", "new_csr", "sklearn_csr")
CASES = ("axis", "one_hot", "boundary")
ARCHIVE = Path("docs/research/dbscan-c7c81a3d.json")
SHA256 = "7d776f4c35431a3c7fdbbff4491665d7bc9e80ee0b26a596663db05370d9488c"
GAP_REVISION = "9808ff5e4c8989f3743152e0ace7c6cc726ee723"
GAP_SOURCES = "39bee298626506af159d1d89499703543ada9984990272035615ad5c79f58621"
GAP_REPORTS = {
    "x86_64": "9064d6cf02b4fcd17d59ba3546c3b43d04855649c42fa966a1caad440881d652",
    "arm64": "6f83a96c377e6118e217f04b0dd858012dde6c53fd2dd39c31e896a612dcd7a2",
}


def match(actual, expected, name):
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"mismatch in {name}")


def digest(*arrays):
    """Rebuild the typed byte stream of the little-endian 64-bit workers."""
    h = sha256()
    for dtype, values, *shape in arrays:
        shape = tuple(shape) or (len(values),)
        h.update(f"<{dtype}:{shape}:".encode())
        code = {"i4": "i", "i8": "q", "f8": "d"}[dtype]
        h.update(pack(f"<{len(values)}{code}", *values))
    return h.hexdigest()


def compressed(rows):
    columns, data, offsets = [], [], [0]
    for row in rows:
        for j in sorted(row):
            columns.append(j)
            data.append(row[j])
        offsets.append(len(data))
    return ("i4", offsets), ("i4", columns), ("f8", data)


def size(buffers):
    return sum(int(dtype[1:]) * len(values) for dtype, values in buffers)


def candidate_pairs(rows, neighbors, weights):
    """Count projection pairs and expose the error from allowing unit gaps."""
    columns = [set() for _ in range(193)]
    for row in rows:
        for j, v in row.items():
            columns[j].add(v)
    for j, values in enumerate(columns):
        if any(j not in row for row in rows):
            values.add(0)
    axis = max(range(193), key=lambda j: (max(columns[j]) - min(columns[j]), j))
    # Values here are nonnegative integers. Only the pair (1, 2) can
    # cross from <=1 to >1 in a single step. Dropping this exception is
    # equivalent to erroneously permitting a gap equal to the radius.
    cuts = {j for j, values in enumerate(columns) if min(values) <= 1 < max(values)}
    zero_only = {j for j in cuts if 1 not in columns[j]}
    strict = {j for j in cuts if not {1, 2} <= columns[j]}
    summary = []
    for allowed in (set(), zero_only, strict, cuts):
        keys = [min((j for j, v in row.items() if j in allowed and v > 1), default=-1)
                for row in rows]
        projected = [row.get(axis, 0) for row in rows]
        counts = Counter(zip(keys, projected, strict=True))
        pairs = sum(n * sum(counts[key, v+d] for d in (-1, 0, 1))
                    for (key, v), n in counts.items())
        lost = changed = 0
        for i, ids in enumerate(neighbors):
            kept = [j for j in ids if keys[j] == keys[i] and abs(projected[i] - projected[j]) <= 1]
            lost += len(ids) - len(kept)
            changed += (sum(weights[j] for j in kept) >= 3) != (sum(weights[j] for j in ids) >= 3)
        summary.append((pairs, lost, changed))
    return summary


def rebuild(case):
    rows = []
    for k in range(192):
        for last in (0, 0, 1, 2, 5):
            if case == "axis":
                row = {0: 8 * (k + 1), 1: 0}
            elif case == "chain":
                row = {k: 8, (k + 1) % 192: last}
                last = 0
            else:
                row = {k: 8, (k + 1) % 192: int(case == "boundary")}
            rows.append({**row, 192: last})
    weights = [1, 1, 1, -1, 3] * 192
    # Form the full graph using exact integer dot products. No projection,
    # sparse support filter or ordering decisions from either implementation.
    squares = [sum(v*v for v in row.values()) for row in rows]
    neighbors = [[i] for i in range(len(rows))]
    for i, row in enumerate(rows):
        for j in range(i):
            dot = sum(v * rows[j].get(k, 0) for k, v in row.items())
            if squares[i] + squares[j] - 2*dot <= 1:
                neighbors[i].append(j)
                neighbors[j].append(i)
    masses = [sum(weights[j] for j in ids) for ids in neighbors]
    match(masses, [3, 3, 2, 0, 3] * 192, "signed neighborhood masses")
    match(sum(map(len, neighbors)), 2496, "directed edges including self")
    projected, support, strict, unsafe = candidate_pairs(rows, neighbors, weights)
    match(projected[1:], (0, 0), "projection")
    match(support[1:], (0, 0), "zero-only filter")
    match(strict[1:], (0, 0), "strict gap")
    if case == "chain":
        match(unsafe[1:], (2, 1), "unit gap counterexample")
    core = [i for i, mass in enumerate(masses) if mass >= 3]
    labels = [-1] * len(rows)
    count = 0
    for root in core:
        if labels[root] >= 0:
            continue
        labels[root] = count
        todo = [root]
        for i in todo:
            for j in neighbors[i]:
                if labels[j] < 0:
                    labels[j] = count
                    if masses[j] >= 3:
                        todo.append(j)
        count += 1
    selected = [rows[i] for i in core]
    dense = [row.get(j, 0) for row in selected for j in range(193)]
    source, stored = compressed(rows), compressed(selected)
    storage = dict(csr=dict(components=digest(*stored), input_bytes=size(source), output_bytes=size(stored)),
                   dense=dict(components=digest(("f8", dense, len(core), 193)),
                              input_bytes=len(rows)*193*8, output_bytes=len(dense)*8))
    return (digest(*source, ("f8", weights)), storage,
            dict(clusters=count, noise=labels.count(-1), core=len(core),
                 partition=digest(("i8", labels), ("i8", core))),
            f"projection: {projected[0]} pairs; zero-only: {support[0]}; strict gap: {strict[0]}; "
            f"unsafe cut loses {unsafe[1]} edges and changes {unsafe[2]} core flags")


def interval(values):
    # Each block contains one order and its reverse. The 40-tiles at
    # either end interpolate at 2.5% and 97.5% of the sorted medians.
    blocks = list(zip(values[::2], values[1::2], strict=True))
    samples = [median(t for pair in draw for t in pair) for draw in product(blocks, repeat=5)]
    bounds = quantiles(samples, n=40, method="inclusive")
    return [bounds[0], bounds[-1]]


def costs(data):
    for key in ("trials_ms", "process_cpu_ms"):
        values = data[key]
        if len(values) != 5 or any(type(v) is not float or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f"invalid {key}")
    match(data["median_ms"], median(data["trials_ms"]), "worker median")
    start, peak = data["baseline_mib"], data["peak_mib"]
    if type(start) is not float or type(peak) is not float or not 0 < start <= peak < math.inf:
        raise ValueError("invalid resident memory")
    match(data["extra_mib"], peak - start, "RSS growth")


def check(report):
    # The two wheels may differ across hosts, but the study revisions,
    # source hashes and exact launch schedule must match the recorded run.
    raw = ARCHIVE.read_bytes()
    match(sha256(raw).hexdigest(), SHA256, "published bytes")
    original = json.loads(raw)
    run = report["results"]
    if report["revision"] == GAP_REVISION:
        cases = (*CASES, "chain")
        files = json.dumps(report["files"], sort_keys=True).encode()
        match(sha256(files).hexdigest(), GAP_SOURCES, "gap experiment sources")
        match(run["baseline"]["revision"], "e3d55e0aea668782f3a76e1b47048d9f916f6948", "baseline")
        match(run["baseline"]["density_sha256"], original["files"]["src/cluster/density.rs"],
              "previous zero filter")
    else:
        cases = CASES
        for key in ("revision", "files"):
            match(report[key], original[key], key)
        for key in ("revision", "density_sha256"):
            match(run["baseline"][key], original["results"]["baseline"][key], key)
    if not report["python"].startswith("3.12."):
        raise ValueError("use CPython 3.12")
    for key, value in dict(sklearn="1.10.0", numpy="2.3.5", scipy="1.18.1", threads=1).items():
        match(report[key], value, key)
    if not report["pools"] or any(type(p["num_threads"]) is not int or p["num_threads"] != 1
                                  for p in report["pools"]):
        raise ValueError("wrong thread budget")
    match(run["psutil"], "7.2.2", "psutil")
    for key, value in dict(groups=192, shape=[960, 193], nnz=2880, eps=1, min_samples=3).items():
        match(run[key], value, key)
    libraries = (run["library"], run["baseline"]["library"])
    if len(set(libraries)) != 2 or not all(re.fullmatch("[0-9a-f]{64}", h) for h in libraries):
        raise ValueError("expected two extension digests")
    orders = run["orders"]
    match(orders, original["results"]["orders"], "seed 42")
    match(len(orders), 10, "rounds")
    match(len({tuple(o) for o in orders}), 10, "unique orders")
    for front, back in zip(orders[::2], orders[1::2], strict=True):
        match(sorted(front), sorted(ENGINES), "engines")
        match(front, back[::-1], "reverse")
    for slot in zip(*orders, strict=True):
        match(dict(Counter(slot)), dict.fromkeys(ENGINES, 2), "launch positions")
    match(list(run["cases"]), cases, "layouts in measurement order")
    summary = []
    for name, case in run["cases"].items():
        source, storage, partition, pairs_checked = rebuild(name)
        match(case["source"], source, "input and weights")
        match(case["buffers"], storage, "core rows")
        for key, value in partition.items():
            match(run[key], value, key)
        for order, trial in zip(orders, case["trials"], strict=True):
            match(list(trial), order, "worker order")
            for data in trial.values():
                costs(data)
        summary.append(f"{name}: {pairs_checked}")
        summary.append("  wall ms / process CPU ms / baseline, peak, growth MiB")
        for engine in ENGINES:
            records = [trial[engine] for trial in case["trials"]]
            wall = median(r["median_ms"] for r in records)
            cpu = median(median(r["process_cpu_ms"]) for r in records)
            memory = [median(r[k] for r in records) for k in ("baseline_mib", "peak_mib", "extra_mib")]
            summary.append(f"  {engine:12} " + " ".join(f"{v:.3f}" for v in (wall, cpu, *memory)))
        pairs = [("old_dense", "new_dense"), ("old_csr", "new_csr"),
                 ("new_dense", "new_csr"), ("sklearn_csr", "new_csr")]
        match(sorted(case["ratios"]), sorted(f"{a}_over_{b}" for a, b in pairs), "comparisons")
        for a, b in pairs:
            values = [r[a]["median_ms"] / r[b]["median_ms"] for r in case["trials"]]
            saved = case["ratios"][f"{a}_over_{b}"]
            match(saved["median"], median(values), "median ratio")
            bounds = interval(values)
            if not all(type(y) is float and math.isclose(x, y, rel_tol=1e-12)
                       for x, y in zip(bounds, saved["interval"], strict=True)):
                raise ValueError("wrong paired interval")
            summary.append(f"  {a}/{b}: {median(values):.3f} [{bounds[0]:.3f}, {bounds[1]:.3f}], "
                           f"denominator faster in {sum(v > 1 for v in values)}/10")
    return (f"Checked {len(cases)} radius graphs, 576 core rows each, "
            f"{len(cases) * 50} workers and {len(cases) * 8} interval endpoints.\n"
            + "\n".join(summary))


def gap_study():
    """Apply the predeclared decision separately to each of the two original hosts."""
    summaries, passed = [], []
    for arch, expected in GAP_REPORTS.items():
        path = ARCHIVE.parent / f"dbscan-{GAP_REVISION[:8]}" / arch
        raw = (path / "dbscan.json").read_bytes()
        match(sha256(raw).hexdigest(), expected, f"{arch} published bytes")
        report = json.loads(raw)
        match(report["revision"], GAP_REVISION, "measured revision")
        libraries = json.loads((path / "libraries.json").read_bytes())
        fields = ("internal_api", "version", "num_threads", "architecture")
        match([{k: lib.get(k) for k in fields} for lib in libraries], report["pools"], "worker pools")
        run = report["results"]
        compiler = (path / "toolchain.txt").read_text(encoding="utf-8").splitlines()
        match(compiler[0], run["rustc"], "compiler")
        target = "x86_64-unknown-linux-gnu" if arch == "x86_64" else "aarch64-apple-darwin"
        if f"host: {target}" not in compiler or arch not in report["platform"]:
            raise ValueError(f"unexpected {arch} host")
        summaries.append(f"{arch} · {run['cpu']}\n{check(report)}")
        rounds = run["cases"]["boundary"]["trials"]
        ratios = [row["old_csr"]["median_ms"] / row["new_csr"]["median_ms"] for row in rounds]
        passed.append(interval(ratios)[0] > 1)
    decision = "pass" if all(passed) else "stop"
    return "\n".join(summaries + [f"Boundary CSR: both lower bounds > 1 required — {decision}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("report", type=Path, nargs="?", default=ARCHIVE)
    source.add_argument("--gap", action="store_true", help="check the two-host magnitude-gap decision")
    args = parser.parse_args()
    print(gap_study() if args.gap else check(json.loads(args.report.read_bytes())))
