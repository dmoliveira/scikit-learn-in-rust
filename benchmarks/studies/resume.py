"""Single-writer, fold-granularity checkpoints. No model objects are serialized."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

from common import fingerprint, np, publish
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, ParameterGrid
import sklearn_rust as rust
from sklearn_rust import _native
from threadpoolctl import threadpool_limits

SEED, CANDIDATES, FOLDS = 42, 8, 5


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def plan(x, y):
    generator = np.random.default_rng(SEED)
    grid = list(ParameterGrid(dict(max_leaf_nodes=[5, 9, 15], l2_regularization=[0., 1., 10.],
                                   max_features=[.5, .8], max_iter=[50], early_stopping=[False])))
    indices = generator.choice(len(grid), CANDIDATES, replace=False)
    folds = [[train.tolist(), val.tolist()] for train, val in
             KFold(FOLDS, shuffle=True, random_state=SEED).split(x)]
    sources = [Path(__file__), Path(__file__).with_name("common.py"), Path(_native.__file__),
               *sorted(Path(rust.__file__).parent.glob("*.py"))]
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    metadata = dict(version=1, x_y=fingerprint(x, y), code=digest(code), seed=SEED,
                    python=sys.version, sklearn=sklearn.__version__, numpy=np.__version__,
                    candidates=[grid[i] for i in indices], folds=folds, metric="rmse")
    return metadata, generator


def save(path, state):
    packet = dict(sha256=digest(state), state=state)
    # Keep the previous complete file until the next score and RNG position
    # have both reached disk. A killed writer may leave a harmless temp file.
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(packet, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load(path, metadata, generator):
    packet = json.loads(path.read_text())
    state = packet["state"]
    if digest(state) != packet["sha256"]:
        raise ValueError("damaged checkpoint")
    if state["metadata"] != metadata:
        raise ValueError("data, code, environment or search plan changed")
    if len(state["history"]) > CANDIDATES * FOLDS:
        raise ValueError("too many recorded fits")
    for i, item in enumerate(state["history"]):
        expected = [*divmod(i, FOLDS), int(generator.integers(2**31))]
        if item[:3] != expected or len(item) != 4 or not np.isfinite(item[3]):
            raise ValueError("inconsistent fold history")
    if generator.bit_generator.state != state["rng"]:
        raise ValueError("inconsistent random state")
    return state


def search(x, y, path=None, stop_after=None):
    start = perf_counter()
    metadata, generator = plan(x, y)
    if path is not None and path.exists():
        state = load(path, metadata, generator)
        generator.bit_generator.state = state["rng"]
    else:
        state = dict(metadata=metadata, history=[], rng=generator.bit_generator.state)
    history = state["history"]
    skipped = len(history)
    io = 0.
    for i in range(skipped, stop_after or CANDIDATES * FOLDS):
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
                  checkpoint_write_s=io, state_sha256=digest(state))
    if len(history) == CANDIDATES * FOLDS:
        means = np.array([row[3] for row in history]).reshape(-1, FOLDS).mean(axis=1)
        result.update(best=int(np.argmin(means)), means=means.tolist())
    return result


def experiment():
    x, y = load_diabetes(return_X_y=True, scaled=False)
    with tempfile.TemporaryDirectory(dir="target") as directory:
        path = Path(directory) / "search.json"
        command = [sys.executable, "-B", __file__]

        def worker(*args):
            start = perf_counter()
            result = json.loads(subprocess.check_output([*command, *args], timeout=90))
            return dict(result, process_s=perf_counter() - start)

        complete = worker("--uninterrupted")
        first = worker("--checkpoint", str(path), "--stop-after", "17")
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
        resumed = worker("--checkpoint", str(path))
        for key in ("best", "means", "state_sha256"):
            if complete[key] != resumed[key]:
                raise AssertionError(f"restart changed {key}")
        if resumed["skipped"] != 17 or resumed["fits"] + first["fits"] != complete["fits"]:
            raise AssertionError("restart repeated or omitted a fit")
        state = json.loads(path.read_text())["state"]
        return dict(uninterrupted=complete, interrupted=first, changed_data=refusal,
                    resumed=resumed, checkpoint_bytes=path.stat().st_size, state=state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--uninterrupted", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if args.stop_after is not None and (
            args.checkpoint is None or not 0 < args.stop_after <= CANDIDATES * FOLDS):
        parser.error("--stop-after requires a checkpoint and a valid completed-fit count")
    if args.checkpoint is None and not args.uninterrupted:
        publish(experiment)
    else:
        with threadpool_limits(limits=1):
            print(json.dumps(search(*load_diabetes(return_X_y=True, scaled=False),
                                    args.checkpoint, args.stop_after), allow_nan=False))
