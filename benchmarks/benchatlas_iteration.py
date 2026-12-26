"""Measure complete MNIST K-means trials under a fixed elapsed deadline."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time
import warnings

# Import the recorder before NumPy to set the one-thread environment.
from benchatlas import cases, cpu_name, engine_orders, settings, worker
from atlas.builds import wrapper_digest
import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits


ROUNDS = 6
BUDGET_NS = 4_000_000_000
BATCHES = (1, 100)
SEEDS = tuple(range(42, 58))
FROZEN = (Path(__file__).resolve().parents[1]
          / "docs/research/benchatlas-v9/screen.jsonl")


def digest(values):
    return sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def worker_run(config):
    if config["install"] is None:
        from sklearn.cluster import KMeans
        identity = {"version": version("scikit-learn")}
    else:
        install = Path(config["install"])
        sys.path.insert(0, str(install))
        import sklearn_rust
        native = Path(sklearn_rust._native.__file__).resolve()
        if not native.is_relative_to(install):
            raise ValueError("did not load the requested Rust wheel")
        KMeans = sklearn_rust.KMeans
        identity = dict(version=version("scikit-learn-in-rust"),
                        extension_sha256=sha256(native.read_bytes()).hexdigest(),
                        wrapper_sha256=wrapper_digest(sklearn_rust, check_bytecode=True))

    stream = sys.stdin.buffer
    truth = np.frombuffer(stream.read(config["shape"][2]), dtype=np.uint8)
    x, _, query = worker.unpack(stream, config)
    options = config["options"]
    starts = [x[np.random.default_rng(seed).choice(
        len(x), options["n_clusters"], replace=False)] for seed in SEEDS]

    def fit(seed, start):
        return KMeans(**dict(options, init=start, random_state=seed)).fit(x)

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        anchor = fit(SEEDS[0], starts[0]).predict(query)
        if digest(anchor) != config["anchor_sha256"]:
            raise ValueError("warm-up predictions differ from the frozen MNIST case")
        del anchor
        records = []
        cpu_start = time.process_time_ns()
        start = time.perf_counter_ns()
        deadline = start + BUDGET_NS
        for seed, centers in zip(SEEDS, starts):
            if time.perf_counter_ns() >= deadline:
                break
            model = fit(seed, centers)
            elapsed = time.perf_counter_ns() - start
            for _ in range(config["batches"]):
                if elapsed >= BUDGET_NS:
                    break
                labels = model.predict(query)
                elapsed = time.perf_counter_ns() - start
            if elapsed >= BUDGET_NS:
                break
            records.append((seed, elapsed, time.process_time_ns() - cpu_start,
                            labels, model.cluster_centers_, float(model.inertia_),
                            int(model.n_iter_)))
            del model
        elapsed_ns = time.perf_counter_ns() - start
        cpu_ns = time.process_time_ns() - cpu_start
        # Darwin reports bytes; Linux and the other supported Unix hosts use KiB.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mib = rss / (2**20 if sys.platform == "darwin" else 2**10)
        completed = [
            dict(seed=seed, elapsed_ns=wall, cpu_ns=cpu, labels_sha256=digest(labels),
                 centers_sha256=digest(centers), inertia=inertia, iterations=steps,
                 ari=adjusted_rand_score(truth, labels))
            for seed, wall, cpu, labels, centers, inertia, steps in records
        ]
    return dict(identity=identity, elapsed_ns=elapsed_ns, cpu_ns=cpu_ns,
                peak_mib=peak_mib, sequence_exhausted=len(records) == len(SEEDS),
                completed=completed)


def compare(args):
    frozen_bytes = FROZEN.read_bytes()
    _, *rows = map(json.loads, frozen_bytes.splitlines())
    frozen, = (row for row in rows if row["name"] == "mnist" and row["tag"] == "pixels")
    with threadpool_limits(limits=1):
        case = next(cases(args.atlas, "mnist", None))
        inputs, sizes = worker.pack(case)
    input_digest = sha256(inputs).hexdigest()
    if (sizes or input_digest != frozen["sha256"]
            or digest(case.truth) != frozen["truth_sha256"]
            or [*case.x.shape, len(case.q)] != frozen["shape"]):
        raise ValueError("input or holdout differs from the frozen MNIST case")
    _, _, _, options = settings(case, 1e-4)
    if options != frozen["options"]:
        raise ValueError("K-means settings differ from the frozen case")
    payload = case.truth.astype(np.uint8, copy=False).tobytes() + inputs
    del inputs, case

    engines = {"released": args.baseline.resolve(), "sklearn": None}
    if args.candidate is not None:
        engines["candidate"] = args.candidate.resolve()
    metadata = dict(
        dataset="MNIST pixels", shape=frozen["shape"], inputs_sha256=input_digest,
        truth_sha256=frozen["truth_sha256"], frozen_sha256=sha256(frozen_bytes).hexdigest(),
        options=options, seeds=SEEDS, rounds=ROUNDS, batches=BATCHES, budget_ns=BUDGET_NS,
        cpu=cpu_name(), host=platform.platform(), threads=1, python=platform.python_version(),
        numpy=np.__version__, scipy=version("scipy"), sklearn=version("scikit-learn"),
        runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    identities, diagnostics = {}, {}
    rng = random.Random(42)
    with args.output.open("x") as stream:
        print(json.dumps(metadata), file=stream, flush=True)
        for batches in BATCHES:
            for round_number, order in enumerate(engine_orders(engines, ROUNDS, rng, True), 1):
                results = {}
                for engine in order:
                    install = engines[engine]
                    archived = "sklearn" if engine == "sklearn" else "rust"
                    config = dict(install=str(install) if install else None,
                                  shape=frozen["shape"], nnz=[], targets=None,
                                  options=options, batches=batches,
                                  anchor_sha256=frozen["quality"][archived]["sha256"])
                    command = [sys.executable, "-B", __file__, "--worker", json.dumps(config)]
                    run = json.loads(subprocess.check_output(command, input=payload, timeout=180))
                    if identities.setdefault(engine, run["identity"]) != run["identity"]:
                        raise ValueError(f"{engine} installation changed")
                    for trial in run["completed"]:
                        # The deadline may admit different prefixes; compare every
                        # common seed, even if it completed in different rounds.
                        key = "sklearn" if engine == "sklearn" else "rust", trial["seed"]
                        fit = tuple(trial[k] for k in (
                            "labels_sha256", "centers_sha256", "inertia", "iterations"))
                        if diagnostics.setdefault(key, fit) != fit:
                            raise ValueError(f"changed fit or prediction: {engine} seed {key[1]}")
                    results[engine] = run
                record = dict(batches=batches, round=round_number, order=order, results=results)
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                print(f"{batches:>3} batches, round {round_number}: "
                      + ", ".join(f"{e}={len(r['completed'])}" for e, r in results.items()),
                      flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(worker_run(json.loads(sys.argv[2])), allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
