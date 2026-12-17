"""Rebuild the forests in heap order; check splits, paths, PR areas, times and decisions."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

from common import fingerprint, np, threadpool_limits
from rotations import fixtures, rotate
from scipy.special import digamma

METHODS = ("axis", "oblique")
VIEWS = ("original", "rotated")
TASKS = ("boundary", "cloud", "breast_cancer", "novel_digit")


def match(value, expected):
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"{value!r} != {expected!r}")


def close(value, expected):
    if type(value) is not float or not abs(value - expected) <= 1e-12:
        raise ValueError(f"{value!r} != {expected!r} within 1e-12")


def schedule(seed, task, n, width, labeled):
    def stream(k):
        key = np.random.SeedSequence(seed, spawn_key=(task, k))
        return np.random.Generator(np.random.PCG64(key))

    sampler = stream(0)
    rows = np.array([sampler.choice(n, 256, replace=False) for _ in range(16)])
    if labeled:
        axes = stream(1).permuted(np.tile(np.arange(width), (16, 255, 1)), axis=2)[..., :4]
    else:
        axes = stream(1).integers(0, width, size=(16, 255, 1))
    normals = stream(2).standard_normal((*axes.shape, width))
    normals /= np.sqrt(np.sum(normals**2, axis=-1, keepdims=True))
    fractions = stream(3).random((16, 255))
    first = [METHODS[i] for k in stream(4).integers(2, size=5) for i in (k, 1-k)]
    return rows, axes, normals, fractions, first


def split(values, labels, fraction):
    if labels is None:
        low, high = min(values[:, 0]), max(values[:, 0])
        if low == high:
            return None
        return 0, min(low + fraction*(high-low), math.nextafter(high, low))

    # Compare every distinct boundary as a rational number, using integers
    # for the numerators and cross-products. Break exact ties in the same
    # order as the floating-point search: rounded cost, left size, column.
    n, total = len(labels), int(sum(labels))
    best = None
    for col, column in enumerate(values.T.tolist()):
        order = sorted(range(n), key=column.__getitem__)
        hits = 0
        for i, row in enumerate(order[:-1], 1):
            hits += int(labels[row])
            lo, hi = column[row], column[order[i]]
            if lo == hi:
                continue
            j, rest = n-i, total-hits
            a, b = hits*(i-hits), rest*(j-rest)
            num, den = a*j + b*i, i*j
            key = (a/i + b/j, i, col)
            if best is None or num*d < p*den or (num*d == p*den and key < best):
                p, d, best = num, den, key
                mid = (lo+hi)/2
                cut = mid if mid < hi else lo
    return None if best is None else (best[2], cut)


def corrections():
    # Use the pinned digamma rounding for hashes, checked against harmonic sums.
    table = [None]
    for n in range(1, 257):
        value = 2*(digamma(n) + np.euler_gamma - (n-1)/n)
        close(float(value), 2*math.fsum(1/i for i in range(2, n+1)))
        table.append(value)
    return table


def replay(x, y, test, moved, rotation, rows, directions, fractions, depths):
    """Grow by row ID. Both sets of queries travel alongside each training node."""
    size = len(test)
    leaves = np.zeros((2, 16, size), dtype=np.uint16)
    values = np.empty(leaves.shape)
    changes = []
    branches = 0
    dense = directions.ndim == 4
    for i, sample in enumerate(rows):
        margins = np.zeros((2, size, 8))
        queue = [(1, sample, np.arange(size), np.arange(size))]
        for node, ids, q, r in queue:
            depth = node.bit_length()-1
            labels = None if y is None else y[ids]
            choice = None
            if depth < 8 and len(ids) > 1 and (labels is None or np.ptp(labels)):
                vectors = directions[i, node-1]
                z = x[ids] @ vectors.T if dense else x[np.ix_(ids, vectors)]
                choice = split(z, labels, fractions[i, node-1])
            if choice is None:
                result = depth + depths[len(ids)] if y is None else sum(labels)/len(ids)
                for side, group in enumerate((q, r)):
                    leaves[side, i, group] = node
                    values[side, i, group] = result
                continue
            branches += 1
            col, cut = choice
            normal = vectors[col]
            direct = test[q] @ normal if dense else test[q, normal]
            turned = moved[r] @ (normal @ rotation if dense else rotation[normal])
            margins[0, q, depth] = direct - cut
            margins[1, r, depth] = turned - cut
            left, original, transported = z[:, col] <= cut, direct <= cut, turned <= cut
            if left.all() or not left.any():
                raise ValueError("empty training child")
            queue.append((2*node, ids[left], q[original], r[transported]))
            queue.append((2*node+1, ids[~left], q[~original], r[~transported]))
        for row in np.flatnonzero(leaves[0, i] != leaves[1, i]):
            for depth, (a, b) in enumerate(margins[:, row].T):
                if (a <= 0) != (b <= 0):
                    changes.append(dict(tree=i, row=int(row), depth=depth, margin=float(a), moved=float(b)))
                    break
    if not leaves.all():
        raise ValueError("unrouted query")
    scores = values.mean(axis=1)
    if y is None:
        scores = 2**(-scores / depths[256])
    outputs = scores if y is None else scores >= .5
    trace = dict(branches=branches, first_differences=changes, routes_sha256=fingerprint(leaves[0]),
                 transported_sha256=fingerprint(leaves[1]), scores_sha256=fingerprint(scores[0]),
                 changed_outputs=int(sum(outputs[0] != outputs[1])))
    return scores[0], trace


def metrics(truth, scores, labeled):
    if labeled:
        correct = (scores >= .5) == truth
        return {"score": sum(sum(correct[truth == k])/sum(truth == k) for k in (0, 1))/2}
    # Sweep distinct thresholds downwards, admitting ties together.
    groups = {}
    for s, label in zip(scores, truth, strict=True):
        groups.setdefault(s, []).append(int(label))
    seen = hits = 0
    ap = area = 0.
    previous = 1.
    positives = int(sum(truth))
    for s in sorted(groups, reverse=True):
        gain = sum(groups[s])
        hits += gain
        seen += len(groups[s])
        current = hits/seen
        ap += gain*current
        area += gain*(previous + current)/2
        previous = current
    return dict(score=ap/positives, trapezoid_pr_auc=area/positives)


def throughput(fit, n, repeats):
    times = fit["predict_s"]
    match(len(times), repeats)
    for seconds in [fit["fit_s"], *times]:
        if type(seconds) is not float or not 0 < seconds < math.inf:
            raise ValueError("invalid timing")
    rate = n/median(times)
    match(fit["rows_per_s"], rate)
    return rate


def history():
    """Check both reruns against the original, without assigning provenance to the dry run."""
    reference = None
    for suffix, digest in [
        ("1309b8e", "6b8c79c5cca6fbddbf2fa578a2678b7e69503d417251da987c04fe59c19a7ccd"),
        ("preflight", "3e8752cc3eadce54894fbbe6538f195160249dcf9b4c4b148be2d1049f03d2aa"),
        ("89528037", "8c0957ce07e6fe4c67353fd17f8d5b426465388f830a1e1cab064f1c69a0a3e8"),
    ]:
        data = Path(f"docs/research/rotations-{suffix}.json").read_bytes()
        match(sha256(data).hexdigest(), digest)
        archive = json.loads(data)
        trials = archive["results"]["trials"]
        match(len(trials), 32)
        if reference is None:
            reference = trials
        if suffix == "preflight":
            match(sha256(json.dumps(archive["results"]).encode()).hexdigest(), archive["raw_sha256"])
        rates = {k: [] for k in METHODS}
        for row, base in zip(trials, reference, strict=True):
            for field in ("seed", "dataset", "train", "test", "positives", "sha256"):
                match(row[field], base[field])
            for v in VIEWS:
                for m in METHODS:
                    match(row[v][m]["score"], base[v][m]["score"])
                    rate = throughput(row[v][m], row["test"], 5)
                    if row["dataset"] == "novel_digit":
                        rates[m].append(rate)
        print(suffix, "digit throughput ratio", round(median(rates["oblique"])/median(rates["axis"]), 6))
    return reference


def decisions(records, results):
    for name in TASKS[2:]:
        task = results["decisions"][name]
        match(len(task["panels"]), 2)
        passed = []
        for start, panel in zip((42, 50), task["panels"], strict=True):
            rates = {k: [] for k in METHODS}
            gains = {v: [] for v in VIEWS}
            for seed in range(start, start+8):
                for view in VIEWS:
                    a, b = [records[name, seed, view, m] for m in METHODS]
                    gains[view].append(b[0]-a[0])
                    rates["axis"].append(a[1])
                    rates["oblique"].append(b[1])
            ratio = median(rates["oblique"])/median(rates["axis"])
            paired = median(b/a for a, b in zip(*rates.values(), strict=True))
            close(panel["throughput_ratio"], ratio)
            close(panel["median_paired_ratio"], paired)
            for view, values in gains.items():
                close(panel["gains"][view], math.fsum(values)/8)
            passed.append(ratio >= .5 and all(sum(g) > 0 for g in gains.values())
                          and math.fsum(gains["original"] + gains["rotated"]) >= .16)
            match(panel["passed"], passed[-1])
        match(task["proceed"], all(passed))


def check(doc):
    if not re.fullmatch("[0-9a-f]{40}", doc["revision"]):
        raise ValueError("invalid revision")
    paths = ("benchmarks/studies/rotations.py", "benchmarks/studies/common.py",
             "benchmarks/requirements.txt")
    match(doc["files"], {p: sha256(Path(p).read_bytes()).hexdigest() for p in paths})
    for key, expected in [("threads", 1), ("numpy", "2.3.5"), ("scipy", "1.18.1"), ("sklearn", "1.10.0")]:
        match(doc[key], expected)
    for pool in doc["pools"]:
        match(pool["num_threads"], 1)
    results = doc["results"]
    for key, expected in [("trees", 16), ("sample", 256), ("depth", 8)]:
        match(results[key], expected)
    match(len(results["trials"]), 64)
    for original, repeat in zip(history(), results["trials"][:32], strict=True):
        match(repeat["sha256"], original["sha256"])
    depths, records = corrections(), {}
    moves = branches = routes = 0
    for seed in range(42, 58):
        for task, (name, x, y, test, truth) in enumerate(fixtures(seed)):
            match(name, TASKS[task])
            trial = results["trials"][4*(seed-42)+task]
            a, b, rotation = rotate(x, test, seed)
            if np.linalg.norm(rotation.T @ rotation - np.eye(x.shape[1]), np.inf) > 1e-12:
                raise ValueError("non-orthogonal transform")
            plan = schedule(seed, task, *x.shape, y is not None)
            rows, axes, normals, fractions, order = plan
            metadata = dict(dataset=name, seed=seed, train=list(x.shape), test=len(test), first=order,
                            positives=int(sum(truth)), rotation_sha256=fingerprint(rotation),
                            sha256=fingerprint(x, [] if y is None else y, test, truth, a, b),
                            samples_sha256=fingerprint(rows),
                            projections_sha256=fingerprint(axes, normals, fractions))
            for key, expected in metadata.items():
                match(trial[key], expected)
            for view, train, query, moved, q in [("original", x, test, b, rotation),
                                                ("rotated", a, b, test, rotation.T)]:
                for method, vectors in zip(METHODS, (axes, normals), strict=True):
                    fit = trial[view][method]
                    rate = throughput(fit, len(test), 10)
                    scores, trace = replay(train, y, query, moved, q, rows, vectors, fractions, depths)
                    for key, expected in trace.items():
                        match(fit[key], expected)
                    quality = metrics(truth, scores, y is not None)
                    for key, expected in quality.items():
                        close(fit[key], expected)
                    records[name, seed, view, method] = float(quality["score"]), rate
                    moves += len(trace["first_differences"])
                    branches += trace["branches"]
                    routes += 16*len(scores)
    decisions(records, results)
    print(f"{len(records)} forests, {branches} splits, {moves}/{routes} moved routes; "
          "all scores, throughputs and decisions verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        check(json.loads(args.report.read_bytes()))
