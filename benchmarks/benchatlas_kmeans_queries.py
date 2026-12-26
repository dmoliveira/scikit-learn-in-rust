"""Profile MNIST pixel input copying separately from resident K-means search."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

# Set the thread budget before importing NumPy.
from benchatlas import cases, cpu_name, worker
from atlas.builds import wrapper_digest
from benchatlas_iteration import FROZEN, digest
from workload_curve import measure
import numpy as np
import sklearn_rust
from sklearn_rust._base import _features
from threadpoolctl import threadpool_limits


def profile(case, frozen, output):
    query = case.q
    start = np.random.default_rng(case.seed).choice(
        len(case.x), frozen["options"]["n_clusters"], replace=False)
    model = sklearn_rust.KMeans(**frozen["options"], init=case.x[start]).fit(case.x)
    native = model._fitted()
    for count in (1, 32, len(query)):
        rows = query[:count]
        # The finite scan is an isolated diagnostic. The native search
        # normally detects nonfinite rows through their winning distances.
        stages = {
            "public": lambda: model.predict(rows),
            "finite_scan": lambda: np.isfinite(rows).all(),
            "owned_copy": lambda: _features(rows),
        }
        phases = {}
        for stage, call in stages.items():
            phases[stage], value = measure(call, 7, record_cpu=True)
            del value
        # Allocate the full native input only after sampling the public call.
        owned = _features(rows)
        phases["resident_search"], labels = measure(lambda: native.predict(owned), 7, record_cpu=True)
        if count == len(query) and digest(labels) != frozen["quality"]["rust"]["sha256"]:
            raise ValueError("native labels differ from the recorded MNIST case")
        np.testing.assert_array_equal(labels, model.predict(rows))
        record = dict(rows=count, features=rows.shape[1], input_sha256=sha256(rows.tobytes()).hexdigest(),
                      labels_sha256=digest(labels), phases=phases)
        print(json.dumps(record, allow_nan=False), file=output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    screen = FROZEN.read_bytes()
    frozen, = (r for r in map(json.loads, screen.splitlines()[1:])
               if r["name"] == "mnist" and r["tag"] == "pixels")
    with args.output.open("x") as out, threadpool_limits(limits=1):
        header = dict(cpu=cpu_name(), threads=1, repeats=7, screen_sha256=sha256(screen).hexdigest(),
                      extension_sha256=sha256(Path(sklearn_rust._native.__file__).read_bytes()).hexdigest(),
                      wrapper_sha256=wrapper_digest(sklearn_rust, check_bytecode=True))
        print(json.dumps(header), file=out)
        case = next(cases(args.atlas, "mnist", None))
        payload, _ = worker.pack(case)
        if sha256(payload).hexdigest() != frozen["sha256"]:
            raise ValueError("MNIST inputs have changed")
        del payload
        profile(case, frozen, out)


if __name__ == "__main__":
    main()
