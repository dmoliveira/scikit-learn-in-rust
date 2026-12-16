"""Small, single-threaded studies. Run scripts from the repository root."""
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
from threadpoolctl import threadpool_limits


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        x = np.ascontiguousarray(a)
        if x.dtype.hasobject:
            raise TypeError("hash only numeric buffers")
        digest.update(f"{x.dtype.str}:{x.shape}:".encode())
        digest.update(x.tobytes())
    return digest.hexdigest()


def publish(experiment, *dependencies):
    sources = [Path(__file__), Path(sys.argv[0]), *map(Path, dependencies)]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    files = {}
    for source in sources:
        path = source.resolve().relative_to(Path.cwd())
        expected = subprocess.check_output(["git", "show", f"{revision}:{path}"])
        if expected != path.read_bytes():
            raise ValueError(f"uncommitted experiment input: {path}")
        files[str(path)] = hashlib.sha256(expected).hexdigest()
    with threadpool_limits(limits=1):
        results = experiment()
    print(json.dumps(dict(revision=revision, files=files, threads=1,
                          platform=platform.platform(), python=platform.python_version(),
                          numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                          results=results), allow_nan=False, indent=2))
