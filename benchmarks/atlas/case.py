"""Shared contract for a scored split, independently of how it was loaded."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass
class Case:
    name: str
    model: str
    metric: str
    x: object
    y: np.ndarray | None
    q: object
    truth: np.ndarray
    source: dict
    tag: str = ""
    seed: int = 42
    # Optional task-specific diagnostics; stays in the coordinator.
    evaluate: Callable | None = None
    naive: float | None = None


def raw(root: Path, name: str):
    """Check the single pinned archive before parsing it, without extracting to disk."""
    folder, = (root / "data/raw" / name).glob("*/receipt.json")
    receipt = json.loads(folder.read_bytes())
    file, = receipt["files"]
    path = folder.parent / Path(file["path"]).name
    if (receipt["id"] != name or receipt["revision"] != folder.parent.name
            or path.stat().st_size != file["bytes"]):
        raise ValueError(f"{name}: inconsistent local receipt")
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != file["sha256"]:
        raise ValueError(f"{name}: archive differs from the BenchAtlas receipt")
    return path, dict(revision=receipt["revision"], hashes={path.name: file["sha256"]})


def standardize(x, q):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), scaler.transform(q)


def score(metric, y, truth, output):
    from sklearn import metrics
    if metric in ("rmse", "log_rmse"):
        return metrics.root_mean_squared_error(truth, output)
    if metric == "mae":
        return metrics.mean_absolute_error(truth, output)
    if metric == "rmspe":
        mask = truth > 0
        return np.sqrt(np.mean((output[mask] / truth[mask] - 1) ** 2))
    if metric == "ari":
        return metrics.adjusted_rand_score(truth, output)
    if metric == "anomaly_ap":
        return metrics.average_precision_score(truth, output)
    if metric in ("macro_f1", "accuracy"):
        labels = np.unique(y)[output.argmax(axis=1)] if output.ndim == 2 else output
        if metric == "accuracy":
            return metrics.accuracy_score(truth, labels)
        return metrics.f1_score(truth, labels, average="macro")
    np.testing.assert_array_equal(np.unique(y), [0, 1])
    if metric == "roc_auc":
        return metrics.roc_auc_score(truth, output[:, 1])
    if metric == "average_precision":
        return metrics.average_precision_score(truth, output[:, 1])
    if metric == "gini":
        # Competition tie break: original order for equal predictions.
        def area(order):
            return np.cumsum(truth[order]).mean() - (len(truth) + 1) * truth.mean() / 2
        return area(np.argsort(-output[:, 1], kind="stable")) / area(np.argsort(-truth, kind="stable"))
    raise ValueError(f"unknown metric {metric}")


def quality(case, output):
    from sklearn import metrics
    y, truth = case.y, case.truth
    result = case.evaluate(output) if case.evaluate else {}
    if "score" not in result:
        result["score"] = score(case.metric, y, truth, output)
    if output.ndim == 2 and case.metric in ("roc_auc", "accuracy", "macro_f1",
                                             "average_precision", "gini"):
        result["log_loss"] = metrics.log_loss(truth, output, labels=np.unique(y))
    if case.name == "cover":
        result["macro_f1"] = score("macro_f1", y, truth, output)
    if case.name == "ecg":
        pred = np.unique(y)[output.argmax(axis=1)]
        result["recall"] = metrics.recall_score(truth, pred, average=None).tolist()
    return result
