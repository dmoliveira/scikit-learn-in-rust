"""Record small, direct checks of the Rust bindings against the pinned Python models.

Run from the repository root. The output includes the actual inputs and both
response vectors, so a reviewer can audit the reported max absolute differences.
"""
import argparse
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys
from datetime import datetime, timezone
from functools import partial

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

import bayes_counts
import empty_documents
import epsilon_tube
import linear_margins
import mlp_restart
import ridge_crossfit
import ridge_slopes
import ridge_weights
import search_weights
import sparse_readings
import support_columns

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "benchmarks/requirements.txt"
WORDS = ("TfidfVectorizer", "CountVectorizer")


def git(*args):
    return subprocess.check_output(["git", "--no-pager", *args], cwd=ROOT, text=True).strip()


def load_bindings():
    """Use the build from this checkout, even if another wheel is installed."""
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "sklearn-rust-python"],
                   cwd=ROOT, env={**os.environ, "PYO3_PYTHON": sys.executable}, check=True)
    target = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
    library = target / "release" / {"darwin": "lib_native.dylib", "win32": "_native.dll"}.get(
        sys.platform, "lib_native.so")
    name = "sklearn_rust._native"
    loader = importlib.machinery.ExtensionFileLoader(name, str(library.resolve()))
    spec = importlib.util.spec_from_loader(name, loader)
    native = importlib.util.module_from_spec(spec)
    sys.modules[name] = native
    loader.exec_module(native)
    sys.path.insert(0, str(ROOT / "python"))
    return importlib.import_module("sklearn_rust")


def array(x):
    # JSON null is a missing numeric value, never an implicit sparse zero.
    return np.asarray(x, dtype=float)


def sparse_response(model, query, *learned):
    # A dense equality alone can hide an explicit zero or a lost row.
    result = model.transform(query)
    if getattr(result, "format", None) != "csr":
        raise AssertionError("expected CSR output")
    return [model.get_feature_names_out(), *learned, result.indptr, result.indices, result.toarray()]


INVALID = {
    "RidgeClassifier": ("fit", "two weights for six rows"),
    "RidgeClassifierCV": ("fit", "a missing reading before consuming the split"),
    "SimpleImputer": ("transform", "one column after fitting two"),
    "MissingIndicator": ("transform", "a new gap in a previously complete column"),
    "OneHotEncoder": ("transform", "unseen categories with handle_unknown=error"),
    "LogisticRegression": ("fit", "only one class"),
    "TfidfVectorizer": ("fit", "empty vocabulary"),
    "CountVectorizer": ("fit", "empty vocabulary"),
    "NearestCentroid": ("predict", "one column after fitting two"),
    "OneClassSVM": ("predict", "a missing zero-weight kernel column after reload"),
    "SVR": ("predict", "a missing kernel column after reloading an empty tube"),
    "NuSVR": ("fit", "zero total weight for both sides of the tube"),
    "TruncatedSVD": ("fit", "four components from three columns"),
    "RandomForestClassifier": ("fit", "five labels for six rows"),
    "RidgeCV": ("fit", "zero penalty in leave-one-out"),
    "TargetEncoder": ("fit_transform", "two targets for six rows"),
    "MiniBatchKMeans": ("partial_fit", "one initial row for two clusters"),
    "MLPClassifier": ("partial_fit", "unseen class 99 after reload"),
    "MLPRegressor": ("partial_fit", "two features after reloading a one-feature fit"),
    **dict.fromkeys(bayes_counts.MODELS, ("partial_fit", "all-zero weights after reload")),
    **dict.fromkeys(linear_margins.MODELS, ("fit", "all-zero sample weights")),
    **dict.fromkeys(search_weights.MODELS, ("fit", "two weights for six search rows")),
}


def invalid_call(api, name, data):
    """Resolve the operation and complete every prerequisite outside the exception handler."""
    stage, _ = INVALID[name]
    if name == support_columns.MODEL:
        return support_columns.invalid_call(api, data)
    if name == epsilon_tube.MODEL:
        return epsilon_tube.invalid_call(api, data)
    if name in bayes_counts.MODELS:
        return bayes_counts.update_call(bayes_counts.restored(api, data), data)
    if name in mlp_restart.MODELS:
        return mlp_restart.invalid_call(api, data)
    if name in linear_margins.MODELS:
        return linear_margins.fit_call(linear_margins.estimator(api, name, data), data)
    if name in search_weights.MODELS:
        return search_weights.fit_call(api, data, "sample_weight")
    if name in WORDS:
        model = api(name, sparse_output=True) if api.rust else api(name)
        return partial(model.fit, data["x"])
    model = api(name, **data.get("options", {}))
    if name == "NearestCentroid":
        model.fit(csr_matrix(data["x"], dtype=float), data["y"])
        return partial(model.predict, csr_matrix(data["query"], dtype=float))
    if name == "MissingIndicator":
        x, query = sparse_readings.matrices(data)
        model.fit(x)
        return partial(model.transform, query)
    x = array(data["x"])
    if stage == "transform":
        model.fit(x)
        return partial(model.transform, array(data["query"]))
    method = getattr(model, stage)
    if "y" not in data:
        return partial(method, x)
    options = {"sample_weight": data["weights"]} if "weights" in data else {}
    return partial(method, x, np.asarray(data["y"]), **options)


def rejection(api, name, data):
    if data.get("one_shot"):
        folds = data["options"]["cv"]
        iterator = iter(folds)
        data = dict(data, options=dict(data["options"], cv=iterator))
    call = invalid_call(api, name, data)
    try:
        call()
    except ValueError as exc:
        if data.get("one_shot") and list(iterator) != folds:
            raise AssertionError("fit consumed the validation split before rejecting the input") from exc
        return f"{type(exc).__name__}: {exc}"
    return None


def responses(api, name, data):
    x, q = data["x"], data.get("query")
    options = data.get("options", {})
    if name in linear_margins.MODELS:
        return linear_margins.responses(api, name, data)
    if "last_row_weights" in data:
        fits = []
        for weight in data.pop("last_row_weights"):
            if weight == "drop":
                changes = {key: data[key][:-1] for key in ("x", "y", "weights")}
            else:
                changes = {"weights": [*data["weights"][:-1], float(weight)]}
            fits.extend(responses(api, name, {**data, **changes}))
        return fits
    if name in WORDS:
        model = api(name, sparse_output=True) if api.rust else api(name)
        model.fit(x)
        if name == "CountVectorizer":
            return sparse_response(model, q)
        return sparse_response(model, q, model.idf_)
    x = array(x)
    q = array(q) if q is not None else None
    if data.get("csr"):
        x, q = csr_matrix(x), csr_matrix(q)
    if name == "tabular":
        model = api("Pipeline", steps=[
            ("fill", api("SimpleImputer", strategy="median")),
            ("encode", api("OneHotEncoder", handle_unknown="ignore")),
            ("predict", api("LogisticRegression", tol=1e-10, max_iter=500)),
        ]).fit(x, data["y"])
        return [model.classes_, model.predict(q), model.predict_proba(q)]
    model = api(name, **options)
    if name == "OneHotEncoder":
        return sparse_response(model.fit(x), q)
    if name == "SimpleImputer":
        return [model.fit(x).transform(q)]
    if name == "TruncatedSVD":
        model.fit(x)
        # Removing the arbitrary sign also handles a rotated basis of the same subspace.
        z = model.transform(q)
        return [model.singular_values_, z @ z.T]
    if name == "TargetEncoder":
        train = model.fit_transform(x, array(data["y"]))
        return [train, model.transform(q)]
    if name == "MiniBatchKMeans":
        model.partial_fit(x)
        if "next" in data:
            restored = pickle.loads(pickle.dumps(model))
            np.testing.assert_array_equal(restored.predict(q), model.predict(q))
            for fit in (model, restored):
                fit.partial_fit(csr_matrix(data["next"], dtype=float), sample_weight=data["weights"])
            np.testing.assert_array_equal(restored.cluster_centers_, model.cluster_centers_)
            np.testing.assert_array_equal(restored.predict(q), model.predict(q))
            model = restored
        return [model.n_steps_, model.predict(q), model.cluster_centers_]
    model.fit(x, np.asarray(data["y"]), sample_weight=data.get("weights"))
    if name == "RidgeCV":
        return [model.alpha_, model.predict(q), model.cv_results_]
    if name == "RidgeClassifier":
        return [model.classes_, model.predict(q), model.decision_function(q)]
    return [model.classes_, model.predict(q), model.predict_proba(q)]


MODULES = {
    "RidgeClassifier": "linear_model", "RidgeCV": "linear_model",
    "RidgeClassifierCV": "linear_model",
    "SimpleImputer": "impute", "OneHotEncoder": "preprocessing",
    "MissingIndicator": "impute", "StandardScaler": "preprocessing",
    "LogisticRegression": "linear_model", "TfidfVectorizer": "feature_extraction",
    "CountVectorizer": "feature_extraction", "NearestCentroid": "neighbors",
    "TruncatedSVD": "decomposition", "RandomForestClassifier": "ensemble",
    "TargetEncoder": "preprocessing", "MiniBatchKMeans": "cluster",
    "Pipeline": "pipeline",
    "OneClassSVM": "svm", **dict.fromkeys(epsilon_tube.MODELS, "svm"),
    **dict.fromkeys(bayes_counts.MODELS, "naive_bayes"),
    **dict.fromkeys(linear_margins.MODELS, "svm"),
    **dict.fromkeys(mlp_restart.MODELS, "neural_network"),
    **dict.fromkeys(search_weights.MODELS, "model_selection"),
}


class API:
    def __init__(self, rust=None):
        self.rust = rust

    def __call__(self, name, **options):
        module = "feature_extraction.text" if name in WORDS else MODULES[name]
        source = self.rust or importlib.import_module(f"sklearn.{module}")
        return getattr(source, name)(**options)


def cases():
    x = [[-2, 0], [-1, 1], [-1, 0], [1, 1], [2, 0], [3, 1]]
    y = [3, 3, 3, 41, 41, 41]
    query = [[-2, 0], [1, 1], [2, 1]]
    xy = dict(x=x, y=y, query=query)
    margins = "fit → classes, predict, decision_function"
    yield "RidgeClassifier", margins, 1e-10, xy, ridge_weights.fixture(), {**xy, "weights": [1, 2]}
    missing = [[None, 0], [2, 1], [1, 1], [0, None], [0, 0], [3, 1]]
    fill = dict(x=missing, query=[[None, 1], [0, None]], options={"strategy": "median"})
    yield "SimpleImputer", "fit → transform", 1e-14, fill, {
        **fill, "x": [[None, None], [0, None], [2, None]],
        "options": {"keep_empty_features": True}}, {**fill, "query": [[1]]}
    readings = sparse_readings.fixture()
    yield "MissingIndicator", "fit → flag columns, CSC offsets, indices and mask", 0, dict(
        csr=True, x=[[1, None, 0], [0, 2, None]], query=[[2, None, 3], [0, 4, 0]],
        options={"features": "all"}), readings, {
        **readings, "query": [[None, -3, 0, 0], *readings["query"][1:]]}
    encoded = dict(x=x, query=query)
    unseen = dict(x=x, query=[[99, 0], [2, 5]], options={"handle_unknown": "ignore"})
    yield "OneHotEncoder", "fit → names, CSR offsets, indices and transform", 0, encoded, unseen, {
        **unseen, "options": {"handle_unknown": "error"}}
    logistic = dict(**xy, options=dict(tol=1e-10, max_iter=500))
    predict = "fit → classes, predict, predict_proba"
    yield "LogisticRegression", predict, 1e-6, logistic, {
        **logistic, "csr": True, "weights": [1, 0, 1, 2, 3, 1]}, {**logistic, "y": [3] * 6}
    text = dict(x=["red sky", "blue sky", "red rain", "rain"], query=["blue sky", "red"])
    yield "TfidfVectorizer", "fit → vocabulary, IDF, CSR offsets, indices and transform", 1e-12, text, {
        **text, "query": ["rain rain sky", "", "unknown"]}, {**text, "x": ["", "a"]}
    docs = empty_documents.fixture()
    yield "CountVectorizer", "fit → vocabulary, CSR offsets, indices and counts", 0, dict(
        x=docs["x"][:3], query=["blue blue", "red blue"]), dict(
        x=docs["x"], query=docs["query"]), dict(x=["!", "a", ""])
    means = dict(csr=True, x=empty_documents.counts(docs["x"]), y=docs["y"])
    yield "NearestCentroid", "fit → reload → classes, means and labels", 0, dict(
        **means, query=[[0, 0], [.75, .5], [0, 1], [1, 0]]), empty_documents.boundary(), dict(
        **means, query=[[0]])
    svd = dict(x=[[1, 0, 3], [0, 1, 0], [2, 0, 1], [0, 2, 4]],
               query=[[1, 1, 0], [2, 1, 1]], options=dict(n_components=2, random_state=42))
    yield "TruncatedSVD", "fit → singular values, transformed Gram matrix", 1e-9, svd, {
        **svd, "csr": True}, {**svd, "options": {"n_components": 4}}
    forest = dict(**xy, options=dict(bootstrap=False, n_estimators=5, max_features=1.0,
                                     random_state=42))
    yield "RandomForestClassifier", predict, 1e-12, forest, {
        **forest, "x": [[-2, 0], [None, 1], [-1, 0], [1, 1], [2, 0], [3, 1]],
        "query": [[None, 0], [2, 1]]}, {**forest, "y": y[:-1]}
    cv = dict(x=x, y=[1., 4., 2., 3., 7., 8.], query=query,
              options=dict(alphas=[.1, 1., 10.], store_cv_results=True))
    yield "RidgeCV", "leave-one-out → alpha, predict, deleted losses", 1e-9, cv, {
        **cv, "weights": [1, 2, 1, 0.5, 2, 1]}, {**cv, "options": {"alphas": [0.]}}
    target = dict(x=[[1], [2], [1], [2], [1], [2]], y=cv["y"], query=[[1], [2]],
                  options=dict(cv=3, smooth=0., shuffle=False, target_type="continuous"))
    yield "TargetEncoder", "cross-fit training rows → transform", 1e-12, target, {
        **target, "x": [[1], [1], [2], [2], [3], [3]], "query": [[4], [2]]}, {
        **target, "y": [1., 2.]}
    batches = dict(x=x, query=query, options=dict(n_clusters=2, init=[[-2., 0.], [2., 0.]],
                                                n_init=1, random_state=42, reassignment_ratio=0.))
    yield "MiniBatchKMeans", "partial_fit → steps, predict, centers", 1e-12, batches, {
        **batches, "csr": True, "next": [[0, 0], [-3, 1], [3, 2]], "weights": [0., 2., 1.]}, {
        **batches, "x": [[1, 1]]}


def vector(parts):
    return np.concatenate([np.atleast_1d(part).astype(float).ravel() for part in parts])


def output_labels(name, case, parts, features):
    """Attach units and indices to the flattened rows while their shapes are known."""
    def matrix(title, values, rows="query", columns=None, first=1):
        return [f"{title} · {rows} {i+first}, {columns[j] if columns is not None else f'feature {j+1}'}"
                for i, j in np.ndindex(values.shape)]

    if case == "invalid":
        return [f"ValueError at {INVALID[name][0]} (1 = yes)"]
    if name in (*WORDS, "OneHotEncoder"):
        offsets, indices, values = parts[-3:]
        return ([f"IDF · {word}" for word in features] if name == "TfidfVectorizer" else []) + [
            *[f"CSR offset {i}" for i in range(len(offsets))],
            *[f"Stored column · entry {i+1}" for i in range(len(indices))],
            *matrix("Transform", values, columns=features)]
    if name == "SimpleImputer":
        return matrix("Imputed", parts[0])
    if name in ("TruncatedSVD", "text"):
        z = parts[-1]
        values = [f"Singular value {i+1}" for i in range(len(parts[0]))] if len(parts) == 2 else []
        return values + matrix("Gram", z, columns=[f"query {i+1}" for i in range(len(z))])
    if name == "RidgeCV":
        return ["Selected α", *[f"Prediction · query {i+1}" for i in range(len(parts[1]))],
                *matrix("Deleted loss", parts[2], "training row", ["α 0.1", "α 1", "α 10"])]
    if name == "TargetEncoder":
        return matrix("Cross-fit", parts[0], "training row") + matrix("Full fit", parts[1])
    if name == "MiniBatchKMeans":
        return ["Steps", *[f"Cluster · query {i+1}" for i in range(len(parts[1]))],
                *matrix("Center", parts[2], "cluster", first=0)]
    if name == "LinearSVR":
        return [f"{loss} · {field}" for loss in linear_margins.LOSSES
                for field in ["Slope", *(f"Prediction · query {i+1}" for i in range(len(parts[1])))]]
    classes, labels, scores = parts
    ids = classes[-1:] if scores.ndim == 1 else classes
    title = "Margin" if name in ("RidgeClassifier", "LinearSVC") else "Probability"
    return [*[f"Class {i+1}" for i in range(len(classes))],
            *[f"Label · query {i+1}" for i in range(len(labels))],
            *matrix(title, scores.reshape(len(labels), -1), columns=[f"class {c}" for c in ids])]


def encode_fixture(data):
    inputs = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return inputs, hashlib.sha256(inputs.encode()).hexdigest()


def measure(rust, name, case, data, operation, tolerance, *, reason=None):
    inputs, digest = encode_fixture(data)
    representation = "CSR" if data.get("csr") else "dense"
    if name in (*WORDS, "text", "documents"):
        representation = "documents → CSR"
    if data.get("layouts") == ["dense", "CSR"]:
        representation = "dense and CSR"
    if name == support_columns.GRID or name in epsilon_tube.GRIDS:
        representation = "CSR linear" if data["kernel"] == "linear" else "dense precomputed"
    if name in (support_columns.MODEL, *epsilon_tube.MODELS) and data["options"]["kernel"] == "precomputed":
        representation = "dense precomputed"
    if name in ("tabular", "boundary"):
        representation = "dense → CSR"
    models = {"tabular": ["SimpleImputer", "OneHotEncoder", "LogisticRegression"],
              "boundary": ["OneHotEncoder", "LinearSVC"],
              "text": ["TfidfVectorizer", "TruncatedSVD"],
              "documents": ["CountVectorizer", "NearestCentroid"],
              "readings": ["SimpleImputer", "StandardScaler", "RidgeClassifier"],
              "crossfit": ["TargetEncoder", "RidgeClassifier"],
              support_columns.GRID: ["Pipeline", support_columns.MODEL],
              **{grid: ["GridSearchCV", "Pipeline", model]
                 for grid, model in epsilon_tube.GRIDS.items()}}.get(name, [name])
    projection = data.get("csr") and name in ("SimpleImputer", "MissingIndicator")
    if projection and case != "invalid":
        representation = "CSR → CSC"
    if name == "readings":
        representation = "CSR → CSC → CSR"
    if name in search_weights.MODELS and "storage" in data:
        representation = "uint8 and float64 COO → CSR"
    details = {}
    if case == "invalid":
        stage, condition = INVALID[name]
        tolerance = 0
        operation = f"{stage} → reject {condition} (ValueError)"
        details["rejection"] = dict(stage=stage, condition=condition)
    pairs = []
    labels = None
    for api in (API(rust), API()):
        # Each call receives an independent copy, including initializer arrays.
        fixture = json.loads(inputs)
        if case == "invalid":
            message = rejection(api, name, fixture)
            details["rejection"]["rust" if api.rust else "reference"] = message
            values = [int(message is not None)]
        elif projection or name in (*bayes_counts.MODELS, *mlp_restart.MODELS, *search_weights.MODELS,
                                     "boundary", "crossfit", "readings", "NearestCentroid", "documents",
                                     "RidgeClassifierCV", support_columns.MODEL, support_columns.GRID,
                                     *epsilon_tube.MODELS, *epsilon_tube.GRIDS):
            if name in epsilon_tube.MODELS or name in epsilon_tube.GRIDS:
                names, values = epsilon_tube.responses(api, fixture, tolerance, epsilon_tube.GRIDS.get(name, name))
            elif name in (support_columns.MODEL, support_columns.GRID):
                names, values = support_columns.responses(api, fixture)
            elif name in search_weights.MODELS:
                names, values = search_weights.responses(api, fixture, tolerance)
            elif name in bayes_counts.MODELS:
                names, values = bayes_counts.responses(api, fixture, tolerance)
            elif name in mlp_restart.MODELS:
                names, values = mlp_restart.responses(api, fixture, tolerance)
            elif name == "boundary":
                names, values = linear_margins.pipeline(api, fixture)
            elif projection:
                names, values = sparse_readings.projection(api, name, fixture)
            elif name == "readings":
                names, values = sparse_readings.pipeline(api, fixture, tolerance)
            elif name in ("NearestCentroid", "documents"):
                names, values = empty_documents.responses(api, fixture)
            elif name == "RidgeClassifierCV":
                names, values = ridge_slopes.responses(api, fixture, tolerance)
            else:
                names, values = ridge_crossfit.responses(api, fixture, tolerance)
            if labels is not None and labels != names:
                raise ValueError(f"mismatched output labels: {name}")
            labels = names
        elif name == "text":
            tfidf = api("TfidfVectorizer", sparse_output=True) if api.rust else api("TfidfVectorizer")
            model = api("Pipeline", steps=[("tfidf", tfidf), ("svd", api(
                "TruncatedSVD", n_components=2, random_state=42))])
            z = model.fit(fixture["x"]).transform(fixture["query"])
            values = [z @ z.T]
        else:
            values = responses(api, name, fixture)
        pairs.append(values)
    a, b = pairs
    features = None
    if name in (*WORDS, "OneHotEncoder") and case != "invalid":
        features = b.pop(0)
        np.testing.assert_array_equal(a.pop(0), features)
    if case == "invalid" and b != [1]:
        raise ValueError(f"invalid fixture accepted by the reference: {name}")
    if [np.shape(v) for v in a] != [np.shape(v) for v in b]:
        raise ValueError(f"output shape mismatch: {name} {case}")
    if case == "stochastic":
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        for classes, predictions, probabilities in (a, b):
            if not np.isin(predictions, classes).all() or np.any(probabilities < 0):
                raise ValueError("invalid forest votes")
            np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-12, rtol=0)
    actual, reference = vector(a), vector(b)
    if "last_row_weights" in data:
        # Compare each estimator independently with rational arithmetic.
        _, exact = ridge_weights.exact(data)
        labels = []
        for i, weight in enumerate(data["last_row_weights"]):
            for values in a, b:
                for j in (3*i, 3*i+1):
                    np.testing.assert_array_equal(values[j], exact[j])
            names = output_labels(name, case, b[3*i:3*i+3], features)
            labels.extend(f"{weight} · {label}" for label in names)
        for result in actual, reference:
            np.testing.assert_allclose(result, vector(exact), atol=tolerance, rtol=0)
    elif labels is None:
        labels = output_labels(name, case, b, features)
    if len(set(labels)) != len(labels) or len(labels) != len(reference):
        raise ValueError(f"ambiguous output labels: {name} {case}")
    if name == "crossfit":
        continuous = np.array(["Predict 41" not in label for label in labels])
        np.testing.assert_allclose(actual[continuous], reference[continuous], rtol=0, atol=tolerance)
    if name == "boundary":
        for key in data["tolerances"]:
            continuous = np.array([s.startswith(f"tol {key} · ") and "Predict sky" not in s for s in labels])
            np.testing.assert_allclose(actual[continuous], reference[continuous], rtol=0, atol=float(key))
    gap = float(np.max(np.abs(actual - reference)))
    return dict(models=[f"{MODULES[m]}.{m}" for m in models], case=case,
                operation=operation, **details,
                representation=representation, fixture=inputs,
                fixture_sha256=digest, outputs=labels,
                tolerance=tolerance, observed=gap,
                reason=reason if gap > tolerance else None,
                rust=actual.tolist(), reference=reference.tolist())


def run(rust, selected=None):
    def compare(name, case, data, operation, tolerance, **kwargs):
        if selected is None or selected == encode_fixture(data)[1]:
            yield measure(rust, name, case, data, operation, tolerance, **kwargs)

    for name, operation, tolerance, *fixtures in cases():
        for case, data in zip(("ordinary", "difficult", "invalid"), fixtures, strict=True):
            label = operation
            if name == "MiniBatchKMeans" and "next" in data:
                label = "partial_fit → reload → weighted update → steps, predict, centers"
            reason = None
            if name == "NearestCentroid" and case == "difficult":
                reason = ("The CSR reference divides before summing. The class-99 mean becomes "
                          "0.3125 instead of 1/3. Query 0.16 changes label from 7 to 99. "
                          "The gap of 92 is the difference between class IDs.")
            yield from compare(name, case, data, label, tolerance, reason=reason)
    yield from compare("tabular", "pipeline", dict(
        x=[[None, 1], [0, 1], [1, 1], [2, 0], [2, None], [2, 1]],
        y=[3, 3, 3, 41, 41, 41], query=[[2, 0], [0, None], [99, 1]]),
        "median → ignore unknowns → logistic labels and probabilities", 1e-6)
    yield from compare("text", "pipeline", dict(
        x=["red sky", "blue sky", "red rain", "rain", "blue sky blue"],
        query=["blue sky", "red rain", "unknown"]),
        "TF-IDF → rank-2 SVD → transformed Gram matrix", 1e-9)
    yield from compare("RandomForestClassifier", "stochastic", dict(
        x=[[i, i % 3] for i in range(12)], y=[3, 3, 41, 3, 3, 41, 41, 3, 41, 3, 41, 41],
        query=[[2, 1], [5, 1], [8, 2]], options=dict(n_estimators=7, random_state=42)),
        "bootstrap fit → classes, labels, probabilities", 1e-12,
        reason="Seed 42 controls each implementation separately; bootstrap and feature draws are not aligned.")
    yield from compare("RidgeClassifier", "difficult", dict(
        **ridge_weights.fixture(), last_row_weights=ridge_weights.WEIGHTS),
        "drop or reweight the last row → classes, labels, margins vs exact arithmetic", 1e-10)
    yield from compare("crossfit", "pipeline", ridge_crossfit.fixture(),
        "binary target means → ridge margins and positive decisions around α = 1", 1e-12,
        reason="Cross-fitted training values agree exactly. At the zero boundary a rounded ridge "
               "intercept can change the strict margin > 0 decision. A gap of 1 means a changed label.")
    yield from compare("SimpleImputer", "difficult", dict(
        csr=True, x=[[0, None, 0, None], [2, 0, 4, None], [0, 2, None, None]],
        query=[[None, 0, None, 12]], options=dict(strategy="mean", add_indicator=True)),
        "mean → fills, flags, CSC offsets, indices and transform", 1e-14)
    yield from compare("SimpleImputer", "difficult", dict(
        **sparse_readings.fixture(), options=dict(strategy="median", add_indicator=True)),
        "median → fills, flags, CSC offsets, indices and transform", 0)
    yield from compare("readings", "pipeline", sparse_readings.pipeline_fixture(),
        "median with or without flags → scale → reload → ridge margins and labels", 1e-12)
    yield from compare("documents", "pipeline", empty_documents.fixture(),
        "word counts with or without a blank document → reload → class means and labels", 0)
    for name, case, data, operation, reason in bayes_counts.cases():
        yield from compare(name, case, data, operation, 1e-14, reason=reason)
    for name, case, data, operation, reason in mlp_restart.cases():
        yield from compare(name, case, data, operation, 1e-12, reason=reason)
    for name, case, data, operation in linear_margins.cases():
        yield from compare(name, case, data, operation, 1e-14)
    yield from compare("boundary", "pipeline", linear_margins.fixture(), linear_margins.BOUNDARY, 1e-4,
        reason="Both grids select the same penalty. Where the exact margin is zero, the fitted "
               "margins can have opposite signs. A gap of 1 means a changed label.")
    for name, case, data, operation, tolerance, reason in search_weights.cases():
        yield from compare(name, case, data, operation, tolerance, reason=reason)
    for case, data in ridge_slopes.cases():
        yield from compare("RidgeClassifierCV", case, data, ridge_slopes.OPERATION, 1e-14)
    for name, case, data, operation, reason in support_columns.cases():
        yield from compare(name, case, data, operation, 0, reason=reason)
    for experiments in (epsilon_tube.cases, epsilon_tube.nu_cases):
        for name, case, data, operation, tolerance, reason in experiments():
            yield from compare(name, case, data, operation, tolerance, reason=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path, help="new archive path; requires committed sources")
    mode.add_argument("--fixture", help="replay one exact fixture SHA-256 and print both outputs")
    args = parser.parse_args()
    for pin in PIN.read_text().splitlines():
        package, expected = pin.split("==")
        if importlib.metadata.version(package) != expected:
            raise SystemExit(f"install benchmarks/requirements.txt: expected {pin}")
    paths = ["src", "bindings", "python", "Cargo.toml", "Cargo.lock", "benchmarks/fixtures",
             "benchmarks/operations.py", "benchmarks/ridge_weights.py", "benchmarks/ridge_crossfit.py",
             "benchmarks/sparse_readings.py", "benchmarks/empty_documents.py",
             "benchmarks/bayes_counts.py", "benchmarks/mlp_restart.py", "benchmarks/linear_margins.py",
             "benchmarks/search_weights.py", "benchmarks/ridge_slopes.py", "benchmarks/support_columns.py",
             "benchmarks/epsilon_tube.py", "benchmarks/requirements.txt"]
    revision = git("rev-parse", "HEAD")
    if args.record and git("status", "--porcelain", "--", *paths):
        raise SystemExit("commit the tested sources before recording a revision")
    with threadpool_limits(limits=1):
        records = list(run(load_bindings(), args.fixture))
    if args.fixture is not None:
        if len(records) != 1:
            raise SystemExit("expected exactly one matching fixture at this revision")
        row, = records
        if "rejection" in row:
            print(row["rejection"])
        for label, actual, expected in zip(row["outputs"], row["rust"], row["reference"], strict=True):
            print(f"{label}: Rust {actual!r} · Python {expected!r}")
    failures = 0
    for row in records:
        failed = row["observed"] > row["tolerance"] and not row["reason"]
        failures += failed
        print(", ".join(row["models"]), row["case"], f'{row["observed"]:.5g}',
              "FAIL" if failed else row["reason"] or "ok")
    if args.record:
        if git("rev-parse", "HEAD") != revision or git("status", "--porcelain", "--", *paths):
            raise SystemExit("tested sources changed during recording")
        compiler = subprocess.check_output(["rustc", "--version"], text=True).strip()
        report = dict(format=3, revision=revision, date=datetime.now(timezone.utc).date().isoformat(),
                      reference_version=importlib.metadata.version("scikit-learn"),
                      runtime=f"{compiler} · Python {platform.python_version()} · numpy {np.__version__} · "
                              f"{platform.system()} {platform.machine()} · release, serde",
                      records=records)
        with args.record.open("x") as output:
            output.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    if failures:
        raise SystemExit(f"{failures} unexpected differences")


if __name__ == "__main__":
    main()
