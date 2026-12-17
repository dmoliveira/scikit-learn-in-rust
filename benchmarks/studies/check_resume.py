"""Independently reconstruct the three search records, from raw rows to checkpoint bytes."""
import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import median

from common import fingerprint, np, threadpool_limits
import sklearn
from sklearn.metrics import root_mean_squared_error
from sklearn_rust import _native


def encoded(value, *, sort=False):
    return json.dumps(value, sort_keys=sort, allow_nan=False).encode()


def match(value, expected, what):
    if encoded(value, sort=True) != encoded(expected, sort=True):
        raise ValueError(f"mismatch: {what}")


def archive(name, digest):
    raw = Path(f"docs/research/resume-{name}.json").read_bytes()
    match(sha256(raw).hexdigest(), digest, name)
    return json.loads(raw)


def replay():
    """No KFold, ParameterGrid, public estimator wrapper or checkpoint loader."""
    base = Path(sklearn.__file__).parent / "datasets/data"
    x = np.loadtxt(base / "diabetes_data_raw.csv.gz")
    y = np.loadtxt(base / "diabetes_target.csv.gz")
    groups = np.array_split(np.random.RandomState(42).permutation(442), 5)
    folds = [[np.setdiff1d(np.arange(442), g).tolist(), sorted(g.tolist())] for g in groups]
    grid = list(product((0., 1., 10.), (.5, .8), (5, 9, 15)))
    rng = np.random.Generator(np.random.PCG64(42))
    candidates = []
    for idx in rng.choice(18, size=8, replace=False):
        l2, fraction, leaves = grid[idx]
        candidates.append(dict(early_stopping=False, l2_regularization=l2, max_features=fraction,
                               max_iter=50, max_leaf_nodes=leaves))
    plan = dict(x_y=fingerprint(x, y), candidates=candidates, folds=folds, metric="rmse", seed=42)
    positions, history, means = {}, [], []
    for j, params in enumerate(candidates):
        total = 0.
        for k, (train, test) in enumerate(folds):
            seed = int(rng.integers(2**31))
            tree = (50, .1, params["max_leaf_nodes"], None, 20, params["l2_regularization"],
                    params["max_features"], 255, seed)
            model = _native.HistBoost.regressor(x[train], y[train],
                                                (tree, (False, .1, 10, 1e-7)), None)
            match(model.stats()[0], 50, "boosting iterations")
            score = float(root_mean_squared_error(y[test], model.predict(x[test])))
            total += score  # Preserve the original five-term binary64 reduction order.
            history.append([j, k, seed, score])
            positions[len(history)] = rng.bit_generator.state
        means.append(total/5)
    best = min(range(8), key=means.__getitem__)
    return plan, history, positions, means, best


def duration(value):
    if type(value) is not float or not math.isfinite(value) or value <= 0:
        raise ValueError("expected a positive duration")
    return value


def writer(cost, packets):
    expected = [sha256(packets[n]).hexdigest() for n in range(18, 41)]
    match(cost["packet_sha256"], expected, "23 serialized checkpoints")
    modes = ["stream", "buffer"]
    for i, pair in zip(range(10), cost["pairs"], strict=True):
        match(pair["order"], modes if i % 2 == 0 else modes[::-1], "writer order")
        for name in modes:
            duration(pair["seconds"][name])
    for name in modes:
        peak = cost["peak_traced_bytes"][name]
        if type(peak) is not int or peak <= 0:
            raise ValueError("invalid traced peak")


def verify(doc, reference, *, legacy=False):
    plan, history, positions, means, best = reference
    results = doc["results"]
    meta = results["state"]["metadata"]
    match(meta["version"], 1 if legacy else 2, "checkpoint format")
    match(doc["threads"], 1, "thread budget")
    match(meta["python"].split()[0], doc["python"], "Python version")
    for name, version in (("sklearn", "1.10.0"), ("numpy", "2.3.5"), ("scipy", "1.18.1")):
        match(doc[name], version, name)
        if not legacy or name != "scipy":
            match(meta[name], version, name)
    for name, value in plan.items():
        match(meta[name], value, name)
    if not legacy:
        match(meta["threads"], 1, "worker budget")
        for pool in doc["pools"]:
            match(pool["num_threads"], 1, "thread pool")
        for path, value in doc["files"].items():
            match(meta["code"][Path(path).name], value, path)
        for name in ("native", "wrappers"):
            if not re.fullmatch("[0-9a-f]{64}", meta["code"][name]):
                raise ValueError(f"invalid {name} digest")

    states, packets, hashes = {}, {}, {}
    for n in range(17, 41):
        state = dict(metadata=meta, history=history[:n], rng=positions[n])
        states[n] = state
        hashes[n] = sha256(encoded(state, sort=True)).hexdigest()
        packets[n] = encoded(dict(sha256=hashes[n], state=state))
    match(results["state"], states[40], "ordered fold scores and final PCG64 state")
    pairs = [results] if legacy else results["pairs"]
    full = "uninterrupted" if legacy else "full"
    for i, pair in zip(range(1 if legacy else 4), pairs, strict=True):
        if not legacy:
            order = [full, "resumed"] if i % 2 == 0 else ["resumed", full]
            match(pair["order"], order, "execution order")
            match(pair["prefix_bytes"], len(packets[17]), "prefix size")
        match(pair["changed_data"], "data, code, environment or search plan changed", "refusal")
        match(pair["checkpoint_bytes"], len(packets[40]), "final size")
        for name, start, end in ((full, 0, 40), ("interrupted", 0, 17), ("resumed", 17, 40)):
            job = pair[name]
            match([job["skipped"], job["fits"]], [start, end-start], "fit counts")
            match(job["state_sha256"], hashes[end], "worker state")
            if not legacy:
                digest = sha256(encoded(history[:end], sort=True)).hexdigest()
                match(job["history_sha256"], digest, "worker scores")
            if end == 40:
                match(job["means"], means, "candidate means")
                match(job["best"], best, "winning candidate")
            else:
                match("best" in job or "means" in job, False, "premature selection")
            writes = job["checkpoint_write_s"]
            if name == full:
                match(writes, 0., "writes without a checkpoint")
            else:
                duration(writes)
            if not writes < duration(job["elapsed_s"]) <= duration(job["process_s"]):
                raise ValueError("inconsistent worker durations")
    if not legacy:
        saved = len(history) - pairs[0]["resumed"]["fits"]
        match(results["saved_fraction"], saved/len(history), "work saved")
        match(results["enough_work_saved"], 3*saved >= len(history), "work threshold")
    return packets


def check(report):
    historical = archive("8942545", "8e8aaaf10756bd465dd0252c51724ada178cf5a0bdac5476de67dd5815062433")
    streamed = archive("c9a2e9bf", "f66775fe579b8fe71c9edec2ef6c6c39dee0e807d7b8fec2e837d5a24efe04f4")
    files = ["benchmarks/studies/resume.py", "benchmarks/studies/common.py",
             "benchmarks/requirements.txt"]
    match(report["files"], {p: sha256(Path(p).read_bytes()).hexdigest() for p in files}, "sources")
    if not re.fullmatch("[0-9a-f]{40}", report["revision"]):
        raise ValueError("invalid source revision")
    reference = replay()
    verify(historical, reference, legacy=True)
    verify(streamed, reference)
    packets = verify(report, reference)
    results = report["results"]
    writer(results["writer"], packets)
    times = [pair["seconds"] for pair in results["writer"]["pairs"]]
    first, second = [1000*median(row[key] for row in times) for key in ("stream", "buffer")]
    means, best = reference[-2:]
    print(f"Three reports: 40 scores, 27 worker states, 23 packet hashes verified. "
          f"Winner {best} at {means[best]:.6f}; {results['saved_fraction']:.1%} fewer fits. "
          f"Median writes: {first:.3f} → {second:.3f} ms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        check(json.loads(args.report.read_bytes()))
