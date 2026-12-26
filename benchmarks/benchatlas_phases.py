"""Measure native binning inside a full fit, retaining only timings and digests."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from benchatlas import cases, cpu_name, settings, worker
from benchatlas_iteration import FROZEN, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--test", type=Path, required=True, help="release library test executable")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = {r["name"]: r for r in map(json.loads, FROZEN.read_bytes().splitlines()[1:])
              if r["model"] == "hist"}
    with TemporaryDirectory() as work, args.output.open("x") as out:
        train, state = (Path(work) / name for name in ("train", "state"))
        print(json.dumps(dict(cpu=cpu_name(), threads=1, warmup=1, rounds=6,
                              test=sha256(args.test.read_bytes()).hexdigest(),
                              runner=sha256(Path(__file__).read_bytes()).hexdigest())), file=out)
        for name in ("har", "fraud"):
            case, = cases(args.atlas, name, ["hist"])
            payload, sparse = worker.pack(case)
            record = frozen[name]
            if (sparse or sha256(payload).hexdigest() != record["sha256"]
                    or digest(case.truth) != record["truth_sha256"]
                    or settings(case, 1e-4)[-1] != record["options"]):
                raise ValueError("changed screen case")
            train.write_bytes(payload[:8 * (case.x.size + case.y.size)])
            env = dict(os.environ, BENCHATLAS_TRAIN=str(train), BENCHATLAS_STATE=str(state),
                       BENCHATLAS_WIDTH=str(case.x.shape[1]))
            command = [str(args.test.resolve()), "--ignored", "--nocapture", "profile_histogram_fit"]
            result = subprocess.check_output(command, text=True, env=env, timeout=900)
            pairs = [list(map(float, s[7:].split(","))) for s in result.splitlines()
                     if s.startswith("phases=")]
            if len(pairs) != 6 or not all(0 < b < total for b, total in pairs):
                raise ValueError("expected six paired phase times")
            print(json.dumps(dict(name=name, inputs=record["sha256"], options=record["options"],
                                  state=sha256(state.read_bytes()).hexdigest(),
                                  bins_and_fit_ms=pairs)), file=out, flush=True)
            state.unlink()


if __name__ == "__main__":
    main()
