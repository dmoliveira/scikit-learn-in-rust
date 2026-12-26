"""Time only native histogram preparation on verified training partitions."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from benchatlas import cases, cpu_name, worker
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--test", type=Path, required=True, help="release Rust library test binary")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    screen = Path("docs/research/benchatlas-v9/screen.jsonl")
    frozen = {r["name"]: r for r in map(json.loads, screen.read_bytes().splitlines()[1:])
              if r["model"] == "hist"}
    with TemporaryDirectory() as work, args.output.open("x") as out:
        print(json.dumps(dict(cpu=cpu_name(), test=sha256(args.test.read_bytes()).hexdigest(),
                              bins=64, seed=42, threads=1, warmup=1)), file=out)
        for name in ("har", "fraud"):
            case, = cases(args.atlas, name, ["hist"])
            if sha256(worker.pack(case)[0]).hexdigest() != frozen[name]["sha256"]:
                raise ValueError("changed screen inputs")
            matrix = Path(work) / "matrix"
            matrix.write_bytes(np.asarray(case.x, dtype="<f8").tobytes())
            env = dict(os.environ, BENCHATLAS_MATRIX=str(matrix), BENCHATLAS_WIDTH=str(case.x.shape[1]))
            command = [str(args.test.resolve()), "--ignored", "--nocapture", "profile_training_bins"]
            result = subprocess.check_output(command, text=True, env=env, timeout=300)
            values = [float(s[7:]) for s in result.splitlines() if s.startswith("bin_ms=")]
            if len(values) != 6:
                raise ValueError("expected six native timings")
            print(json.dumps(dict(dataset=name, inputs=frozen[name]["sha256"],
                                  elapsed_ms=values)), file=out, flush=True)


if __name__ == "__main__":
    main()
