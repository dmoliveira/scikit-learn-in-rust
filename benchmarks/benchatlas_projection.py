"""Freeze the MNIST PCA control across hosts with different numerical libraries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import benchatlas
from atlas import media
from benchatlas_iteration import FROZEN, digest
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save", type=Path)
    group.add_argument("--use", type=Path)
    args, extra = parser.parse_known_args()
    frozen, = (r for r in map(json.loads, FROZEN.read_bytes().splitlines()[1:])
               if r["name"] == "mnist" and r["tag"] == "PCA32")
    if args.save:
        if extra:
            parser.error("pass recorder arguments only with --use")
        _, case = benchatlas.cases(args.atlas, "mnist", None)
        if (sha256(benchatlas.worker.pack(case)[0]).hexdigest() != frozen["sha256"]
                or digest(case.truth) != frozen["truth_sha256"]):
            raise ValueError("projected inputs differ from v9")
        with args.save.open("xb") as out:
            np.savez(out, train=case.x, query=case.q)
        return

    original = media.mnist

    def pinned(path, info):
        pixels = next(original(path, info))
        yield pixels
        with np.load(args.use, allow_pickle=False) as saved:
            train, query = saved["train"], saved["query"]
        source = dict(info, projection_sha256=sha256(args.use.read_bytes()).hexdigest())
        yield media.Case("mnist", "cluster", "ari", train, None, query, pixels.truth,
                         source, tag="PCA32")

    # Only the coordinator creates cases. All workers use the unmodified
    # public recorder and must pass its frozen input and provenance checks.
    media.mnist = pinned
    sys.argv = [sys.argv[0], str(args.atlas), "--datasets", "digits", "mnist",
                "--verify-screen", str(FROZEN), *extra]
    benchatlas.main()


if __name__ == "__main__":
    main()
