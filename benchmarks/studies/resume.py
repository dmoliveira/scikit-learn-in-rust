"""Single-writer, fold-granularity checkpoints. No model objects are serialized."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import tracemalloc

from common import fingerprint, np, publish
import scipy
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, ParameterGrid
import sklearn_rust as rust
from sklearn_rust import _native
from threadpoolctl import threadpool_limits

SEED, CANDIDATES, FOLDS = 42, 8, 5
STOP, TOTAL = 17, CANDIDATES * FOLDS


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def plan(x, y):
    generator = np.random.default_rng(SEED)
    grid = list(ParameterGrid(dict(max_leaf_nodes=[5, 9, 15], l2_regularization=[0., 1., 10.],
                                   max_features=[.5, .8], max_iter=[50], early_stopping=[False])))
    indices = generator.choice(len(grid), CANDIDATES, replace=False)
    folds = [[train.tolist(), val.tolist()] for train, val in
             KFold(FOLDS, shuffle=True, random_state=SEED).split(x)]
    package = Path(rust.__file__).parent
    wrappers = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(package.rglob("*.py"))}
    sources = [Path(__file__), Path(__file__).with_name("common.py"),
               Path("benchmarks/requirements.txt")]
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    code.update(wrappers=digest(wrappers),
                native=hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest())
    metadata = dict(version=2, x_y=fingerprint(x, y), code=code, seed=SEED, threads=1,
                    python=sys.version, sklearn=sklearn.__version__,
                    numpy=np.__version__, scipy=scipy.__version__,
                    candidates=[grid[i] for i in indices], folds=folds, metric="rmse")
    return metadata, generator


def save(path, state, *, stream=False):
    packet = dict(sha256=digest(state), state=state)
    # Keep the previous complete file until the next score and RNG position
    # have both reached disk. A killed writer may leave a harmless temp file.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                         mode="w", delete=False) as f:
            temp = Path(f.name)
            if stream:  # Original writer, for the matched cost control below.
                json.dump(packet, f, allow_nan=False)
            else:
                f.write(json.dumps(packet, allow_nan=False))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        temp = None
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate checkpoint field")
    return obj


def load(path, metadata, generator):
    packet = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(packet, dict) or packet.keys() != {"sha256", "state"}:
        raise ValueError("invalid checkpoint envelope")
    state = packet["state"]
    if not isinstance(state, dict) or state.keys() != {"metadata", "history", "rng"}:
        raise ValueError("invalid checkpoint fields")
    if digest(state) != packet["sha256"]:
        raise ValueError("damaged checkpoint")
    # Python considers False, 0 and 0.0 equal. Their JSON types matter
    # for the plan, generator position and recorded indices.
    if digest(state["metadata"]) != digest(metadata):
        raise ValueError("data, code, environment or search plan changed")
    if not isinstance(state["history"], list) or not 1 <= len(state["history"]) <= TOTAL:
        raise ValueError("invalid number of recorded fits")
    for i, item in enumerate(state["history"]):
        expected = [*divmod(i, FOLDS), int(generator.integers(2**31))]
        if (not isinstance(item, list) or len(item) != 4
                or any(type(v) is not int for v in item[:3]) or item[:3] != expected
                or type(item[3]) is not float
                or not math.isfinite(item[3]) or item[3] < 0):
            raise ValueError("inconsistent fold history")
    if digest(generator.bit_generator.state) != digest(state["rng"]):
        raise ValueError("inconsistent random state")
    return state


def search(x, y, path=None, stop_after=None):
    if stop_after is not None and (
            path is None or type(stop_after) is not int or not 1 <= stop_after <= TOTAL):
        raise ValueError("a stop requires a checkpoint and a valid completed-fit count")
    start = perf_counter()
    metadata, generator = plan(x, y)
    if path is not None and path.exists():
        state = load(path, metadata, generator)
        generator.bit_generator.state = state["rng"]
    else:
        state = dict(metadata=metadata, history=[], rng=generator.bit_generator.state)
    history = state["history"]
    skipped = len(history)
    if stop_after is not None and stop_after < skipped:
        raise ValueError("cannot rewind a checkpoint")
    io = 0.
    for i in range(skipped, stop_after or TOTAL):
        candidate, fold = divmod(i, FOLDS)
        train, val = metadata["folds"][fold]
        seed = int(generator.integers(2**31))
        estimator = rust.HistGradientBoostingRegressor(
            random_state=seed, **metadata["candidates"][candidate])
        predict = estimator.fit(x[train], y[train]).predict(x[val])
        score = float(np.sqrt(np.mean((predict - y[val])**2)))
        if not np.isfinite(score):
            raise ArithmeticError("nonfinite score")
        history.append([candidate, fold, seed, score])
        state["rng"] = generator.bit_generator.state
        if path is not None:
            before = perf_counter()
            save(path, state)
            io += perf_counter() - before
    result = dict(skipped=skipped, fits=len(history) - skipped, elapsed_s=perf_counter() - start,
                  checkpoint_write_s=io, state_sha256=digest(state), history_sha256=digest(history))
    if len(history) == TOTAL:
        means = np.array([row[3] for row in history]).reshape(-1, FOLDS).mean(axis=1)
        result.update(best=int(np.argmin(means)), means=means.tolist())
    return result


def worker(*args):
    start = perf_counter()
    raw = subprocess.check_output([sys.executable, "-B", __file__, *args], timeout=90)
    return dict(json.loads(raw), process_s=perf_counter() - start)


def pair(x, y, path, order):
    prefix = worker("--checkpoint", path, "--stop-after", str(STOP))
    if prefix["state_sha256"] != digest(load(path, *plan(x, y))):
        raise AssertionError("saved prefix differs from the interrupted worker")
    before = path.read_bytes()
    changed = x.copy()
    changed[0, 0] += 1.
    try:
        search(changed, y, path)
    except ValueError as exc:
        if "plan changed" not in str(exc) or path.read_bytes() != before:
            raise
        refusal = str(exc)
    else:
        raise AssertionError("accepted a changed dataset")
    results = {}
    for mode in order:
        args = ("--uninterrupted",) if mode == "full" else ("--checkpoint", path)
        results[mode] = worker(*args)
    full, resumed = results["full"], results["resumed"]
    state = load(path, *plan(x, y))
    if (digest(state) != resumed["state_sha256"]
            or prefix["history_sha256"] != digest(state["history"][:STOP])):
        raise AssertionError("the saved history changed")
    for key in ("best", "means", "history_sha256", "state_sha256"):
        if full[key] != resumed[key]:
            raise AssertionError(f"restart changed {key}")
    if (prefix["fits"], resumed["skipped"], resumed["fits"], full["fits"]) != (
            STOP, STOP, TOTAL-STOP, TOTAL):
        raise AssertionError("restart repeated or omitted a fit")
    return dict(order=order, interrupted=prefix, changed_data=refusal, **results,
                prefix_bytes=len(before), checkpoint_bytes=path.stat().st_size), state


def writer_cost(path, state, generator):
    """Replay the 23 writes without fits. Change only how the JSON reaches the file."""
    remaining = []
    for n, row in enumerate(state["history"], 1):
        if row[2] != generator.integers(2**31):
            raise AssertionError("wrong seed in writer replay")
        if n > STOP:
            remaining.append(dict(metadata=state["metadata"], history=state["history"][:n],
                                  rng=generator.bit_generator.state))
    hashes = []
    for checkpoint in remaining:
        save(path, checkpoint, stream=True)
        expected = path.read_bytes()
        save(path, checkpoint)
        if path.read_bytes() != expected:
            raise AssertionError("writer changed checkpoint bytes")
        hashes.append(hashlib.sha256(expected).hexdigest())

    def write_all(mode):
        for checkpoint in remaining:
            save(path, checkpoint, stream=mode == "stream")

    pairs = []
    for i in range(10):
        order = ["stream", "buffer"] if i % 2 == 0 else ["buffer", "stream"]
        times = {}
        for mode in order:
            start = perf_counter()
            write_all(mode)
            times[mode] = perf_counter() - start
        pairs.append(dict(order=order, seconds=times))
    peaks = {}
    for mode in ("stream", "buffer"):
        gc.collect()
        tracemalloc.start()
        try:
            write_all(mode)
            peaks[mode] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return dict(packet_sha256=hashes, pairs=pairs, peak_traced_bytes=peaks)


def experiment():
    """Compare four pairs of full and restarted searches in fresh Python processes."""
    x, y = load_diabetes(return_X_y=True, scaled=False)
    pairs = []
    with tempfile.TemporaryDirectory(dir="target") as directory:
        for i in range(4):
            order = ["full", "resumed"] if i % 2 == 0 else ["resumed", "full"]
            results, state = pair(x, y, Path(directory) / f"{i}.json", order)
            if pairs and pairs[0]["full"]["state_sha256"] != results["full"]["state_sha256"]:
                raise AssertionError("fresh runs disagree")
            pairs.append(results)
        cost = writer_cost(Path(directory) / "writer.json", state, plan(x, y)[1])
    return dict(pairs=pairs, state=state, writer=cost,
                saved_fraction=STOP/TOTAL, enough_work_saved=3*STOP >= TOTAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--output", type=Path, help="run all pairs; write a new report")
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--uninterrupted", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if args.stop_after is not None and (
            args.checkpoint is None or not 0 < args.stop_after <= TOTAL):
        parser.error("--stop-after requires a checkpoint and a valid completed-fit count")
    if args.output is not None:
        publish(experiment, output=args.output)
    else:
        with threadpool_limits(limits=1):
            print(json.dumps(search(*load_diabetes(return_X_y=True, scaled=False),
                                    args.checkpoint, args.stop_after), allow_nan=False))
