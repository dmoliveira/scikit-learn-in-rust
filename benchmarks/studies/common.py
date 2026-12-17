"""Small, single-threaded studies. Run scripts from the repository root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        x = np.ascontiguousarray(a)
        if x.dtype.hasobject:
            raise TypeError("hash only numeric buffers")
        digest.update(f"{x.dtype.str}:{x.shape}:".encode())
        digest.update(x.tobytes())
    return digest.hexdigest()


def sources_at(revision, dependencies):
    sources = [Path(__file__), Path(sys.argv[0]), Path("benchmarks/requirements.txt"),
               *map(Path, dependencies)]
    files = {}
    for source in sources:
        path = source.resolve().relative_to(Path.cwd())
        expected = subprocess.check_output(
            ["git", "--no-pager", "show", f"{revision}:{path}"], timeout=15)
        if expected != path.read_bytes():
            raise ValueError(f"uncommitted experiment input: {path}")
        files[str(path)] = hashlib.sha256(expected).hexdigest()
    return files


def publish(experiment, *dependencies, output=None):
    if output is None:
        parser = argparse.ArgumentParser(description=experiment.__doc__)
        parser.add_argument("--output", type=Path, required=True, help="new JSON file")
        output = parser.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    if sys.version_info[:2] != (3, 12) or (
            np.__version__, scipy.__version__, sklearn.__version__) != ("2.3.5", "1.18.1", "1.10.0"):
        raise SystemExit("Use Python 3.12 and benchmarks/requirements.txt")
    revision = subprocess.check_output(
        ["git", "--no-pager", "rev-parse", "HEAD"], text=True, timeout=10).strip()
    files = sources_at(revision, dependencies)
    with threadpool_limits(limits=1):
        results = experiment()
        pools = [{k: pool.get(k) for k in ("internal_api", "version", "num_threads", "architecture")}
                 for pool in threadpool_info()]
    if any(pool["num_threads"] != 1 for pool in pools):
        raise ValueError("thread budget exceeded")
    if sources_at(revision, dependencies) != files:
        raise ValueError("experiment inputs changed during the run")
    report = dict(revision=revision, files=files, threads=1, pools=pools,
                  platform=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  results=results)
    payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
    with output.open("x", encoding="utf-8") as fd:
        fd.write(payload)
    print(output, hashlib.sha256(output.read_bytes()).hexdigest())
