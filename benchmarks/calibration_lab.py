"""Fit on three disjoint partitions or replay the archived margins exactly."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy.special import expit
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_digits
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BINS = [1, 2, 5, 10, 20]
ROOT = Path(__file__).resolve().parents[1]
TOYS = {"opposite": ([.1, .9], [0, .9], .81, -np.log(.1)),
        "perfect": ([1., 0.], [0, 0], 0, 0),
        "constant": ([.25, .25], [.25, .25], .3125, -np.log(.25 * .75) / 2)}


class Margins(ClassifierMixin, BaseEstimator):
    """Pass the recorded decision scores through without fitting another model."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, X):
        return X[:, 0]

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


def groups_for(p, count, quantiles=False):
    edges = np.linspace(0, 1, count + 1)[1:-1]
    if quantiles:
        # Use integer ranks to avoid a rounded-up integral percentile.
        edges = np.sort(p)[(np.arange(1, count) * len(p) - 1) // count]
    return np.searchsorted(edges, p, side="left")


def gap(y, p, count, quantiles):
    groups = groups_for(p, count, quantiles)
    return sum(mask.mean() * abs(p[mask].mean() - y[mask].mean())
               for mask in (groups == i for i in np.unique(groups)))


def scores(y, p):
    return dict(width=[gap(y, p, n, False) for n in BINS],
                frequency=[gap(y, p, n, True) for n in BINS],
                log_loss=log_loss(y, p), brier=brier_score_loss(y, p))


def check_scores(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError("missing or unexpected score")
    for name, value in expected.items():
        if np.shape(actual[name]) != np.shape(value):
            raise ValueError(f"wrong shape for {name}")
        np.testing.assert_allclose(actual[name], value, atol=1e-13 if name == "log_loss" else 1e-14,
                                   rtol=0, equal_nan=False, err_msg=name)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def experiment(archive):
    x, labels = load_digits(return_X_y=True)
    y = (labels >= 5).astype(int)
    train, other = train_test_split(np.arange(len(y)), test_size=.4, random_state=42, stratify=y)
    cal, test = train_test_split(other, test_size=.5, random_state=43, stratify=y[other])
    partitions = (train, cal, test)
    np.testing.assert_array_equal(np.sort(np.concatenate(partitions)), np.arange(len(y)))
    split = dict(digits_sha256=sha(x.astype("<f8").tobytes() + labels.astype("u1").tobytes()),
                 seeds=[42, 43], sizes=list(map(len, partitions)),
                 row_ids_sha256=[sha(ids.astype("<i8").tobytes()) for ids in partitions])
    if archive is not None:
        if split != archive["split"]:
            raise ValueError("dataset or partition changed")
        inputs = archive["inputs"]
        for name, ids in (("calibration", cal), ("test", test)):
            np.testing.assert_array_equal(inputs[name]["y"], y[ids])
        return split, inputs, test

    model = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=500))
    model.fit(x[train], y[train])

    def sample(ids):
        # Deliberate overconfidence: double margins, retaining the label order.
        return dict(y=y[ids].tolist(), score=(2 * model.decision_function(x[ids])).tolist())

    return split, dict(calibration=sample(cal), test=sample(test)), test


def compare(inputs, test, result):
    if set(result) != TOYS.keys() | {"raw", "sigmoid", "isotonic"}:
        raise ValueError("expected three controls and three held-out forecasts")
    fit = np.array(inputs["calibration"]["score"])[:, None]
    labels = np.array(inputs["calibration"]["y"])
    query = np.array(inputs["test"]["score"])[:, None]
    base = FrozenEstimator(Margins().fit(fit, labels))
    controls = {}
    for name, row in result.items():
        p = np.array(row.pop("p"))
        if name in TOYS:
            truth = np.array([1, 0])
            expected_p, expected_gaps, brier, loss = TOYS[name]
            np.testing.assert_array_equal(p, expected_p)
            for key in ("width", "frequency"):
                np.testing.assert_allclose(row[key][:2], expected_gaps, atol=1e-14, rtol=0)
            np.testing.assert_allclose([row["brier"], row["log_loss"]], [brier, loss], atol=1e-14, rtol=0)
        else:
            truth = np.array(inputs["test"]["y"])
            if name == "raw":
                reference = expit(query[:, 0])
            else:
                # Expose only decision_function: interpolating between probabilities
                # instead of margins would change the isotonic experiment.
                model = CalibratedClassifierCV(base, method=name, n_jobs=1).fit(fit, labels)
                np.testing.assert_array_equal(model.classes_, [0, 1])
                reference = model.predict_proba(query)[:, 1]
            np.testing.assert_allclose(p, reference, rtol=0, atol=1e-8 if name == "sigmoid" else 1e-14,
                                       strict=True, equal_nan=False)
            # Compare bin membership separately: nearby floats need not share a bin.
            moves = []
            for k in BINS:
                for i in np.flatnonzero(groups_for(p, k) != groups_for(reference, k)):
                    moves.append(dict(bins=k, row=int(test[i]), label=int(truth[i]),
                                      rust=p[i].hex(), sklearn=reference[i].hex()))
            errors = ((p == 0) & (truth == 1)) | ((p == 1) & (truth == 0))
            controls[name] = dict(scores=scores(truth, reference), max_gap=float(max(abs(p - reference))),
                                  width_changes=moves, extreme_errors=test[errors].tolist())
        check_scores(row, scores(truth, p))
    return controls


def git(*args):
    return subprocess.check_output(["git", "--no-pager", *args], cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path, help="save inputs, paired scores and row-level bin changes")
    mode.add_argument("--replay", type=Path, help="use saved margins instead of fitting the base classifier")
    args = parser.parse_args()
    for pin in (ROOT / "benchmarks/requirements.txt").read_text().splitlines():
        package, expected = pin.split("==")
        if version(package) != expected:
            raise SystemExit(f"install benchmarks/requirements.txt: expected {pin}")
    revision = git("rev-parse", "HEAD")

    def committed():
        if args.record and (git("rev-parse", "HEAD") != revision or
                            git("status", "--porcelain", "--", "src", "benchmarks", "Cargo.toml", "Cargo.lock")):
            raise SystemExit("commit the tested sources before recording")

    committed()
    archive = json.loads(args.replay.read_bytes()) if args.replay else None
    split, inputs, test = experiment(archive)
    payload = json.dumps(inputs, allow_nan=False).encode()
    if archive is not None and (archive["payload_sha256"] != sha(payload) or archive["bins"] != BINS
                                or archive["reference"] != sklearn.__version__ or archive["numpy"] != np.__version__):
        raise ValueError("changed margins, bin settings or reference")
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "sklearn-bench",
                    "--example", "calibration_lab"], check=True, cwd=ROOT)
    worker = ROOT / os.environ.get("CARGO_TARGET_DIR", "target") / "release/examples/calibration_lab"
    result = json.loads(subprocess.check_output([worker], input=payload, timeout=30))
    controls = compare(inputs, test, result)
    if archive is not None:
        if result.keys() != archive["results"].keys() or controls.keys() != archive["controls"].keys():
            raise ValueError("unexpected forecast names")
        for name, row in result.items():
            check_scores(row, archive["results"][name])
        for name, row in controls.items():
            saved = archive["controls"][name]
            check_scores(row["scores"], saved["scores"])
            np.testing.assert_allclose(row["max_gap"], saved["max_gap"], atol=1e-14, rtol=0, equal_nan=False)
            for key in ("width_changes", "extreme_errors"):
                if row[key] != saved[key]:
                    raise ValueError(f"changed {name} {key}")
        print("Replayed", sha(payload), "· 6 forecasts · 72 Rust scores · 3 reference predictions per row")
        return
    report = dict(revision=revision, runner_sha256=sha(Path(__file__).read_bytes()),
                  worker_sha256=sha(worker.read_bytes()), python=platform.python_version(),
                  reference=sklearn.__version__, numpy=np.__version__, split=split,
                  bins=BINS, results=result, controls=controls, payload_sha256=sha(payload), inputs=inputs)
    committed()
    if args.record:
        with args.record.open("x") as output:
            print(json.dumps(report, indent=2, allow_nan=False), file=output)
    else:
        del report["inputs"]
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
