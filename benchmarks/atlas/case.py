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
    receipts = list((root / "data/raw" / name).glob("*/receipt.json"))
    if len(receipts) != 1:
        raise ValueError(f"{name}: expected one local receipt below {root / 'data/raw' / name}")
    folder, = receipts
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


def check_ridge(case, alpha, predictions):
    """Compare the dense multi-output solver with an independent augmented least squares fit."""
    x, y = case.x, case.y
    center, offset = x.mean(axis=0), y.mean(axis=0)
    p = x.shape[1]
    a = np.vstack((x - center, np.sqrt(alpha) * np.eye(p)))
    b = np.vstack((y - offset, np.zeros((p, y.shape[1]))))
    coef, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank != p:
        raise ValueError("rank-deficient augmented ridge reference")
    expected = (case.q - center) @ coef + offset
    errors = {}
    for engine, actual in predictions.items():
        if actual.shape != expected.shape:
            raise ValueError("wrong multi-output prediction shape")
        errors[engine] = float(np.max(abs(actual - expected)))
        if engine != "baseline" and not errors[engine] <= 1e-8:
            raise ValueError(f"{case.name}: {engine} failed the augmented Ridge check: {errors[engine]}")
    return errors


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
        # Compare decisions on the same forest votes. The prior is estimated
        # from the training beats alone; log loss uses the original votes.
        labels, counts = np.unique(y, return_counts=True)
        pred = labels[output.argmax(axis=1)]
        adjusted = labels[(output / np.sqrt(counts)).argmax(axis=1)]
        result["recall"] = metrics.recall_score(truth, pred, labels=labels, average=None).tolist()
        result["adjusted_recall"] = metrics.recall_score(
            truth, adjusted, labels=labels, average=None).tolist()
        result["adjusted_macro_f1"] = metrics.f1_score(truth, adjusted, average="macro")
    return result
