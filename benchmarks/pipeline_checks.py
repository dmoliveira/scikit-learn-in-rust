"""Run the pinned estimator check suite; preserve every failure and skip by reason."""
from collections import Counter, defaultdict
import json
import subprocess
import warnings

import sklearn
from sklearn.utils.estimator_checks import check_estimator
import sklearn_rust as r


def pipelines():
    yield "tabular", r.Pipeline([
        ("fill", r.SimpleImputer()), ("encode", r.OneHotEncoder(handle_unknown="ignore")),
        ("logit", r.LogisticRegression())])
    yield "text", r.Pipeline([
        ("vector", r.TfidfVectorizer(sparse_output=True)),
        ("svd", r.TruncatedSVD(random_state=42))])
    yield "scaled_ridge", r.Pipeline([("scale", r.StandardScaler()), ("ridge", r.RidgeClassifier())])


def reason(pipeline, check):
    name = check["check_name"]
    if check["status"] == "skipped":
        return str(check["exception"])
    if "sparse" in name:
        return "Dense first step; error does not identify the unsupported sparse representation."
    if pipeline == "text":
        return "Generic numeric matrix or array-like input; TF-IDF requires an iterable of strings."
    return {
        "check_estimators_overwrite_params": "Pipeline fits its supplied step objects in place.",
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


def main():
    if sklearn.__version__ != "1.10.0":
        raise SystemExit("use benchmarks/requirements.txt")
    report = dict(reference=sklearn.__version__, pipelines={},
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    for name, model in pipelines():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            checks = check_estimator(model, on_fail=None, on_skip=None)
        outcomes = defaultdict(list)
        for check in checks:
            status = check["status"]
            if status != "passed":
                outcomes[f"{status}: {reason(name, check)}"].append(check["check_name"])
        report["pipelines"][name] = dict(summary=Counter(c["status"] for c in checks), reasons=outcomes)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
