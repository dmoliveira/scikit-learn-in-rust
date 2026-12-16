"""Independent binary score checks; Rust maps never see test labels during fit."""
import hashlib
import json
import subprocess

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BINS = [1, 2, 5, 10, 20]


def gap(y, p, count, quantiles):
    edges = np.linspace(0, 1, count + 1)[1:-1]
    if quantiles:
        # Use integer ranks to avoid a rounded-up integral percentile.
        edges = np.sort(p)[(np.arange(1, count) * len(y) - 1) // count]
    groups = np.searchsorted(edges, p, side="left")
    return sum(mask.mean() * abs(p[mask].mean() - y[mask].mean())
               for mask in (groups == i for i in np.unique(groups)))


def main():
    if sklearn.__version__ != "1.10.0":
        raise RuntimeError("Install benchmarks/requirements.txt")
    x, labels = load_digits(return_X_y=True)
    y = (labels >= 5).astype(int)
    train, other = train_test_split(np.arange(len(y)), test_size=.4, random_state=42, stratify=y)
    cal, test = train_test_split(other, test_size=.5, random_state=43, stratify=y[other])
    model = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=500))
    model.fit(x[train], y[train])

    def sample(ids):
        # Deliberate overconfidence: double margins, retaining the label order.
        return dict(y=y[ids].tolist(), score=(2 * model.decision_function(x[ids])).tolist())

    payload = json.dumps(dict(calibration=sample(cal), test=sample(test)), allow_nan=False).encode()
    result = json.loads(subprocess.check_output(["target/release/examples/calibration_lab"],
                                                input=payload, timeout=30))
    toys = {"opposite": ([.1, .9], [0, .9], .81),
            "perfect": ([1., 0.], [0, 0], 0),
            "constant": ([.25, .25], [.25, .25], .3125)}
    for name, row in result.items():
        p = np.array(row.pop("p"))
        if name in toys:
            truth = np.array([1, 0])
            expected_p, expected_gaps, brier = toys[name]
            np.testing.assert_array_equal(p, expected_p)
            np.testing.assert_allclose(row["width"][:2], expected_gaps, atol=1e-14)
            np.testing.assert_allclose(row["brier"], brier, atol=1e-14)
        else:
            truth = y[test]
        for column in ("width", "frequency"):
            expected = [gap(truth, p, n, column == "frequency") for n in BINS]
            np.testing.assert_allclose(row[column], expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(row["log_loss"], log_loss(truth, p), atol=1e-13, rtol=0)
        np.testing.assert_allclose(row["brier"], brier_score_loss(truth, p), atol=1e-14, rtol=0)
    print(json.dumps(dict(bins=BINS, results=result, reference=sklearn.__version__,
                          sizes=list(map(len, (train, cal, test))),
                          payload_sha256=hashlib.sha256(payload).hexdigest(),
                          revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
