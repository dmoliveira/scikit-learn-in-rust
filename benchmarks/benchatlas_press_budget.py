"""How many resampled Ridge searches, refits and held-out scores fit in four seconds?"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time
import warnings

from benchatlas_press import GRIDS, cpu_name, data, digest, engine_orders, load, runner_hash
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits


BUDGET = 4_000_000_000
TRAIN = 18_000


def trial(api, arrays, seed):
    x, y, q, truth = arrays
    rows = np.random.default_rng(seed).permutation(len(x))[:TRAIN]
    fit = api.RidgeCV(alphas=GRIDS["101"]).fit(x[rows], y[rows])
    rmse = np.sqrt(np.mean((fit.predict(q) - truth)**2))
    return float(fit.alpha_), float(fit.best_score_), float(rmse)


def run(cfg):
    api, identity = load(cfg["install"])
    arrays = data("regression", None)
    if list(map(digest, arrays)) != cfg["hashes"]:
        raise ValueError("different regression split")
    trial(api, arrays, 41)
    records = []
    cpu, start = time.process_time_ns(), time.perf_counter_ns()
    while time.perf_counter_ns() - start < BUDGET:
        seed = 42 + len(records)
        quality = trial(api, arrays, seed)
        elapsed = time.perf_counter_ns() - start
        if elapsed >= BUDGET:
            break
        records.append([seed, elapsed, time.process_time_ns() - cpu, *quality])
    elapsed, used = time.perf_counter_ns() - start, time.process_time_ns() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(identity=identity, completed=records, elapsed_ns=elapsed, cpu_ns=used,
                peak_mib=peak / (2**20 if sys.platform == "darwin" else 2**10))


def compare(args, out):
    engines = {"baseline": str(args.baseline.resolve()), "rust": str(args.rust.resolve()), "sklearn": None}
    arrays = data("regression", None)
    hashes = list(map(digest, arrays))
    header = dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  threads=1, rounds=6, train=TRAIN, hashes=hashes, budget_ns=BUDGET, grid=GRIDS["101"],
                  script=sha256(Path(__file__).read_bytes()).hexdigest(), runner_sha256=runner_hash())
    print(json.dumps(header), file=out, flush=True)
    builds, rounds = {}, []
    for i, order in enumerate(engine_orders(engines, 6, random.Random(42), True), 1):
        results = {}
        for e in order:
            cfg = dict(install=engines[e], hashes=hashes)
            cmd = [sys.executable, "-B", __file__, "--worker", json.dumps(cfg)]
            r = results[e] = json.loads(subprocess.check_output(cmd, timeout=100))
            if builds.setdefault(e, r["identity"]) != r["identity"] or not r["completed"]:
                raise ValueError("changed wheel or empty run")
        if builds["baseline"][0] == builds["rust"][0]:
            raise ValueError("identical Rust workers")
        rounds.append(dict(round=i, results=results))
        print(i, {e: len(t["completed"]) for e, t in results.items()}, file=sys.stderr, flush=True)
    # Validate even the extra seeds only reached by the fastest engine.
    api, _ = load(None)
    reference = {}
    for row in rounds:
        for result in row["results"].values():
            for seed, _, _, alpha, score, rmse in result["completed"]:
                if seed not in reference:
                    reference[seed] = trial(api, arrays, seed)
                a, s, r = reference[seed]
                if alpha != a or not max(abs(score-s), abs(rmse-r)) <= 1e-9:
                    raise ValueError(f"reference mismatch at seed {seed}")
        print(json.dumps(row, allow_nan=False), file=out, flush=True)
    print(json.dumps(dict(reference=list(reference.values())), allow_nan=False), file=out)


if __name__ == "__main__":
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        if sys.argv[1:2] == ["--worker"]:
            print(json.dumps(run(json.loads(sys.argv[2])), allow_nan=False))
            sys.exit()
        parser = argparse.ArgumentParser(description=__doc__)
        for option in ("--baseline", "--rust", "--output"):
            parser.add_argument(option, type=Path, required=True)
        args = parser.parse_args()
        with args.output.open("x") as out:
            compare(args, out)
