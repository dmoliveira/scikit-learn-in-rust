"""Check every displayed frame against pinned Python, independently of Rust SVG generation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import sklearn
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge, RidgeCV
from threadpoolctl import threadpool_limits

ARCHIVE = Path("docs/research/notebook-anchors.json")


def ridge():
    x = np.arange(6.)[:, None]
    keep = np.arange(6) != 4
    for step in range(15):
        y = x[:, 0] + 1
        y[4] += step / 2
        fitted = Ridge(alpha=1.).fit(x, y).predict(x)[4]
        held = Ridge(alpha=1.).fit(x[keep], y[keep]).predict(x)[4]
        cv = RidgeCV(alphas=[1.], store_cv_results=True).fit(x, y)
        np.testing.assert_allclose(np.ravel(cv.cv_results_[4])[0], (y[4] - held)**2, atol=1e-10, rtol=0)
        yield [f"{y[4]:.1f}", f"{fitted:.2f}", f"{held:.2f}"], (
            f"Sensor 5 read {y[4]:.1f}. Ridge predicts {fitted:.2f} with this reading and {held:.2f} without it.")


def variance():
    for n in range(5000, 100001, 5000):
        bit = np.arange(n) % 2
        x = np.column_stack((1e12 + bit, 2 * bit))
        a, b = [VarianceThreshold(.4).fit(z) for z in (x, np.asfortranarray(x))]

        def describe(fit):
            return f"{fit.variances_[0]:.6f} ({'keep' if fit.get_support()[0] else 'drop'} A)"

        yield [str(n), f"{a.variances_[0]:.6f}", f"{b.variances_[0]:.6f}"], (
            f"At {n} rows and cutoff 0.4, row-major variance is {describe(a)} "
            f"and column-major variance is {describe(b)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if (sklearn.__version__, np.__version__) != ("1.10.0", "2.3.5"):
        raise SystemExit("Install benchmarks/requirements.txt")
    books = {}
    for name, reference in [("ridge-cv", ridge), ("variance-layout", variance)]:
        source = (Path("notebooks") / f"{name}.ipynb").read_bytes()
        frames = json.loads((Path("target/notebooks") / f"{name}.json").read_text())["frames"]
        rows = []
        for i, ((row, expected), (summary, _)) in enumerate(zip(reference(), frames, strict=True)):
            if summary != expected:
                raise ValueError(f"{name} frame {i}: {summary!r} != {expected!r}")
            rows.append(dict(values=row, summary=summary))
        books[name] = dict(sha256=hashlib.sha256(source).hexdigest(), rows=rows)
        print(f"{name}: {len(rows)} checked frames")
    if args.record:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "notebooks", "src",
                        "benchmarks/notebook_anchors.py"], check=True)
        ARCHIVE.write_text(json.dumps(dict(revision=revision, books=books), indent=2) + "\n")
    elif books != json.loads(ARCHIVE.read_text())["books"]:
        raise ValueError("notebook archive differs from independently computed values")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
