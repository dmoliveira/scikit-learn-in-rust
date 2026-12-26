"""Confirm short standalone prediction timings after the 31-penalty searches."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import warnings

from benchatlas_press import GRIDS, SHORT, cpu_name, data, digest, engine_orders, load, measure, runner_hash
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits


CALLS = 100
REPEATS = 9


def run(cfg):
    api, identity = load(cfg["install"])
    x, y, q, truth = data(cfg["name"], None)
    if list(map(digest, (x, y, q, truth))) != cfg["hashes"]:
        raise ValueError("different worker inputs")
    cls = api.RidgeCV if cfg["name"] == "regression" else api.RidgeClassifierCV
    model = cls(alphas=GRIDS["31"]).fit(x, y)

    def predict():
        for _ in range(CALLS):
            prediction = model.predict(q)
        return prediction

    stats, pred = measure(predict, REPEATS, record_cpu=True)
    return dict(identity=identity, timing=stats, alpha=float(model.alpha_), prediction_sha256=digest(pred))


def compare(args, out):
    header, *rows = map(json.loads, args.paired.read_bytes().splitlines())
    cpu = cpu_name()
    if cpu != header["cpu"] or GRIDS["31"] != header["grids"]["31"]:
        raise ValueError("run on the same host with the same penalties")
    engines = {"baseline": args.baseline.resolve(), "rust": args.rust.resolve()}
    h = dict(cpu=cpu, host=platform.platform(), python=platform.python_version(),
             numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
             threads=1, hashes=header["hashes"], rounds=6, repeats=REPEATS, calls=CALLS,
             script=sha256(Path(__file__).read_bytes()).hexdigest(), runner_sha256=runner_hash(),
             paired_sha256=sha256(args.paired.read_bytes()).hexdigest())
    print(json.dumps(h), file=out, flush=True)
    for name in SHORT:
        reference = next(r["results"] for r in rows if r["name"] == name)
        for i, order in enumerate(engine_orders(engines, 6, random.Random(42), True), 1):
            results = {}
            for e in order:
                cfg = dict(install=str(engines[e]), name=name, hashes=h["hashes"][name])
                cmd = [sys.executable, "-B", __file__, "--worker", json.dumps(cfg)]
                r = results[e] = json.loads(subprocess.check_output(cmd, timeout=120))
                expected = reference[e]["grids"]["31"]
                if (r["identity"] != reference[e]["identity"] or r["alpha"] != expected["alpha"]
                        or r["prediction_sha256"] != expected["prediction_sha256"]):
                    raise ValueError("different wheel, penalty or predictions")
            print(json.dumps(dict(name=name, round=i, results=results), allow_nan=False),
                  file=out, flush=True)
            print(name, i, {k: v["timing"]["cpu_median_ms"] for k, v in results.items()},
                  file=sys.stderr, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        if sys.argv[1:2] == ["--worker"]:
            print(json.dumps(run(json.loads(sys.argv[2])), allow_nan=False))
            sys.exit()
        parser = argparse.ArgumentParser(description=__doc__)
        for option in ("--baseline", "--rust", "--paired", "--output"):
            parser.add_argument(option, type=Path, required=True)
        args = parser.parse_args()
        with args.output.open("x") as out:
            compare(args, out)
