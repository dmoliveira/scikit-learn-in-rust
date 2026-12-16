"""Run the pinned estimator check suite; preserve every failure and skip by reason."""
from collections import Counter, defaultdict
import json
import platform
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn import decomposition, impute, linear_model, pipeline, preprocessing
from sklearn.feature_extraction import text
from sklearn.utils import get_tags
from sklearn.utils.estimator_checks import check_estimator
import sklearn_rust as r


def pipelines(reference=False):
    pipe = pipeline.Pipeline if reference else r.Pipeline
    numeric = preprocessing if reference else r
    linear = linear_model if reference else r
    fill = impute.SimpleImputer() if reference else r.SimpleImputer()
    vector = text.TfidfVectorizer() if reference else r.TfidfVectorizer(sparse_output=True)
    svd = decomposition.TruncatedSVD if reference else r.TruncatedSVD
    yield "tabular", pipe([
        ("fill", fill), ("encode", numeric.OneHotEncoder(handle_unknown="ignore")),
        ("logit", linear.LogisticRegression())])
    yield "text", pipe([("vector", vector), ("svd", svd(random_state=42))])
    yield "scaled_ridge", pipe([("scale", numeric.StandardScaler()), ("ridge", linear.RidgeClassifier())])


def reason(pipeline, check):
    name = check["check_name"]
    if check["status"] == "skipped":
        return str(check["exception"])
    if pipeline == "text":
        if "set_output" in str(check["exception"]):
            return "The vectorizer cannot configure set_output."
        if "sparse" in name:
            return "Numeric sparse input instead of documents; rejection lacks a sparse diagnostic."
        return "Generic numeric matrix or array-like input; TF-IDF requires an iterable of strings."
    if name in ("check_estimators_overwrite_params", "check_dont_overwrite_parameters"):
        return "Fitting updates the supplied steps in place."
    if "sparse" in name:
        return "Dense first step; error does not identify the unsupported sparse representation."
    return {
        "check_n_features_in_after_fitting": "Width validation does not name the estimator and expected width.",
        "check_complex_data": "Casting complex input to real drops the imaginary part.",
        "check_estimators_empty_data_messages": "Empty input diagnostic differs.",
        "check_estimators_nan_inf": "NaN/inf handling or diagnostic does not satisfy the input tag.",
        "check_classifiers_regression_target": "Continuous target rejection has a different message.",
        "check_supervised_y_2d": "Requires a 1-D target instead of flattening a single column with a warning.",
        "check_fit2d_1sample": "Single-row validation message differs.",
        "check_fit1d": "1-D input raises a native conversion error instead of a reshape diagnostic.",
        "check_fit2d_predict1d": "1-D input raises a native conversion error instead of a reshape diagnostic.",
    }.get(name, f"Unclassified: {type(check['exception']).__name__}")


def audit(reference):
    reports = {}
    for name, model in pipelines(reference):
        raw = get_tags(model).input_tags
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", sklearn.exceptions.SkipTestWarning)
            checks = check_estimator(model, on_fail=None, on_skip=None)
        outcomes = defaultdict(list)
        for check in checks:
            status = check["status"]
            if status != "passed":
                outcomes[f"{status}: {reason(name, check)}"].append(check["check_name"])
        reports[name] = dict(
            inputs={key: getattr(raw, key) for key in ("string", "two_d_array", "sparse", "allow_nan")},
            applicability=[str(w.message) for w in notices
                           if issubclass(w.category, sklearn.exceptions.SkipTestWarning)],
            summary=Counter(c["status"] for c in checks), reasons=outcomes,
            checks=[[c["check_name"], c["status"]] for c in checks],
        )
    return reports


def main():
    if sklearn.__version__ != "1.10.0":
        raise SystemExit("use benchmarks/requirements.txt")
    report = dict(reference=sklearn.__version__, numpy=np.__version__, python=platform.python_version(),
                  revision=subprocess.check_output(["git", "--no-pager", "rev-parse", "HEAD"], text=True).strip(),
                  pipelines=audit(False), reference_pipelines=audit(True))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
