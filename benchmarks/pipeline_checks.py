"""Record both sides of the pinned pipeline checks, including interrupted suites."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import warnings

import numpy as np
import sklearn
from sklearn import decomposition, impute, linear_model, pipeline, preprocessing
from sklearn.feature_extraction import text
from sklearn.utils import get_tags
from sklearn.utils.estimator_checks import check_estimator
from threadpoolctl import threadpool_limits

from operations import PIN, git, load_bindings


def pipelines(r, reference):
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


def diagnostic(error):
    # The same check can fail for different reasons. Keep its actual message,
    # replacing only process-specific addresses in estimator representations.
    return re.sub(r" at 0x[0-9a-fA-F]+>", ">", f"{type(error).__name__}: {error}")


def audit(r, reference):
    reports = {}
    for name, model in pipelines(r, reference):
        raw = get_tags(model).input_tags
        checks, outcomes = [], defaultdict(list)
        interrupted = None

        def collect(*, check_name, status, exception, **_):
            checks.append([check_name, status])
            if status != "passed":
                outcomes[f"{status}: {diagnostic(exception)}"].append(check_name)

        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", sklearn.exceptions.SkipTestWarning)
            # An inconsistent transform/tag pair stops the generator itself.
            # Preserve the completed prefix and continue with the other pilots.
            try:
                check_estimator(model, on_fail=None, on_skip=None, callback=collect)
            except RuntimeError as error:
                if "transformer_tags" not in str(error):
                    raise
                interrupted = diagnostic(error)
        reports[name] = dict(
            inputs={key: getattr(raw, key) for key in ("string", "two_d_array", "sparse", "allow_nan")},
            applicability=[str(w.message) for w in notices
                           if issubclass(w.category, sklearn.exceptions.SkipTestWarning)],
            interrupted=interrupted, summary=Counter(status for _, status in checks),
            reasons=outcomes, checks=checks,
        )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="write a new archive from committed sources")
    args = parser.parse_args()
    for pin in PIN.read_text().splitlines():
        package, expected = pin.split("==")
        if version(package) != expected:
            raise SystemExit(f"install benchmarks/requirements.txt: expected {pin}")
    revision = git("rev-parse", "HEAD")
    paths = ["src", "bindings", "python", "Cargo.toml", "Cargo.lock", "benchmarks"]
    if args.record and git("status", "--porcelain", "--", *paths):
        raise SystemExit("commit the tested sources before recording a revision")
    r = load_bindings()
    with threadpool_limits(limits=1):
        bindings = audit(r, False)
        controls = audit(r, True)
    report = dict(reference=sklearn.__version__, numpy=np.__version__, python=platform.python_version(),
                  revision=revision, runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  extension_sha256=sha256(Path(r._native.__file__).read_bytes()).hexdigest(),
                  pipelines=bindings, reference_pipelines=controls)
    if args.record:
        if git("rev-parse", "HEAD") != revision or git("status", "--porcelain", "--", *paths):
            raise SystemExit("tested sources changed during recording")
        with args.record.open("x") as output:
            print(json.dumps(report, indent=2, allow_nan=False), file=output)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    if any(item["interrupted"] for group in (bindings, controls) for item in group.values()):
        raise SystemExit("incomplete pipeline checks: see interrupted in the report")


if __name__ == "__main__":
    main()
