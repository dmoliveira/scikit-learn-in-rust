"""Compare packed automatic folds with reference indices and explicit fits."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import tracemalloc
import warnings

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

import sklearn_rust as rust
from sklearn_rust.calibration import _calibration_folds
from sklearn_rust.ensemble import _stack_partition
from sklearn_rust.model_selection import _kfold_splits, _stratified_test_folds


def checked_splits(n, y, k):
    try:
        return _kfold_splits(n, k, y, stratified=True)
    except ValueError:
        return None


def small_cases():
    n = 7
    x = np.arange(n)[:, None]
    stats = Counter()
    for labels in product((17, 2, 11), repeat=n):
        y = np.array(labels)
        keys, codes = np.unique(y, return_inverse=True)
        codes = codes.astype(np.uintp)
        for k in range(2, n+1):
            case = " ".join(map(str, (k, len(keys), *codes))) + "\n"
            plan = checked_splits(n, y, k)
            try:
                ref = list(StratifiedKFold(k).split(x, y))
            except ValueError:
                assert plan is None and max(Counter(labels).values()) < k
                stats["rejected"] += 1
                yield case, None
                continue
            assert len(plan) == k and plan.index_bytes == n
            assert _stack_partition(plan, n) is plan
            stats["admitted"] += 1
            expected = [[a.tolist(), b.tolist()] for a, b in ref]
            signed = []
            for index in range(-k-1, k+1):
                try:
                    a, b = plan[index]
                except IndexError:
                    assert index in (-k-1, k)
                    signed.append(k)
                    continue
                f = index % k
                assert -k <= index < k
                assert [a.tolist(), b.tolist()] == expected[f]
                assert x[:, 0][plan.training_mask(f)].tolist() == expected[f][0]
                signed.append(f)
                a.fill(-1)
                b.fill(-1)
            assert [[a.tolist(), b.tolist()] for a, b in plan] == expected
            stats["requests"] += len(signed)
            stats["pairs"] += len(plan)
            # Calibration stops if a *training* side omits a class, even
            # when every row is held out once. Compare both fit schedules.
            survives = all(set(y[train]) == set(labels) for train, _ in ref)
            for ensemble in (True, False):
                try:
                    splits = _calibration_folds(k, x, y, None, codes, len(keys), ensemble)
                except ValueError as err:
                    assert not survives and "every class" in str(err)
                    stats["coverage_rejections"] += 1
                else:
                    assert survives and splits.index_bytes == n
                    assert [[a.tolist(), b.tolist()] for a, b in splits] == expected
                    stats["coverage_ok"] += 1
            # Predict exact recovery independently of the Lean word casts
            # and owner scan. Reversing a singleton changes nothing.
            exact = []
            for left, right in product((False, True), repeat=2):
                same = all((not left or len(a) == 1) and (not right or len(b) == 1)
                           for a, b in ref)
                exact.append(sum(1 << w for w in range(4) if same and k <= 2**w))
            yield case, [expected, signed, survives, exact]
    print("seven-row plans", dict(stats))


def compare(lean):
    cases = list(small_cases())
    if lean:
        output = subprocess.run(["lake", "env", "lean", "--run", str(Path(__file__).with_suffix(".lean"))],
                                input="".join(line for line, _ in cases), text=True, stdout=subprocess.PIPE,
                                check=True, timeout=150)
        for (case, expected), line in zip(cases, output.stdout.splitlines(), strict=True):
            assert json.loads(line) == expected, (case, expected, line)
        print(f"Lean matched {len(cases):,} plans and {16*sum(v is not None for _, v in cases):,} "
              "width and orientation combinations")


class Record(BaseEstimator):
    def fit(self, X, y):
        self.held = X.copy()
        return self


def outputs(x, y, q, k, cv):
    for cls, opts in [(rust.GridSearchCV, {}),
                      (rust.RandomizedSearchCV, dict(n_iter=3, random_state=59))]:
        search = cls(rust.RidgeClassifier(), {"alpha": [.1, .2, 1., 3.]}, cv=cv, **opts).fit(x, y)
        yield "fold_scores", np.stack([search.cv_results_[f"split{j}_test_score"] for j in range(k)])
        yield "winners", np.array(search.best_index_)
        yield "refit_labels", search.predict(q)

    rfe = rust.RFECV(rust.RidgeClassifier(), cv=cv).fit(x, y)
    for j in range(k):
        for field in ("ranking", "support", "test_score"):
            yield "elimination", rfe.cv_results_[f"split{j}_{field}"]
    yield "refit_labels", rfe.predict(q)
    for direction in ("forward", "backward"):
        selector = rust.SequentialFeatureSelector(rust.RidgeClassifier(), direction=direction, cv=cv)
        yield "selected", selector.fit(x, y).support_

    threshold = rust.TunedThresholdClassifierCV(rust.RidgeClassifier(), cv=cv,
                                               thresholds=[.3, -.2, .7, -.2], store_cv_results=True)
    threshold.fit(x, y)
    yield "curve", threshold.cv_results_["scores"]
    yield "cutoff", np.array(threshold.best_threshold_)
    yield "refit_labels", threshold.predict(q)

    # Query columns must follow the exact training order of the base.
    distances = np.abs(x[:, :1] - x[:, 0])
    queries = np.abs(q[:, :1] - x[:, 0])
    base = KNeighborsClassifier(3, metric="precomputed")
    for ensemble, method in product((True, False), ("sigmoid", "isotonic")):
        model = rust.CalibratedClassifierCV(base, method=method, ensemble=ensemble, cv=cv)
        model.fit(distances, y)
        if ensemble and cv == k:
            plans = [columns[0] for _, columns in model._response_inputs]
            assert len(plans) == k and all(p is plans[0] for p in plans)
            assert plans[0].index_bytes == len(y)
        yield "calibration", model.predict_proba(queries)

    stack = rust.StackingClassifier([("dist", base), ("features", rust.RidgeClassifier())],
                                    Record(), cv=cv, n_jobs=2 if cv == k else 1).fit(distances, y)
    yield "stack_held", stack.final_estimator_.held
    yield "stack_query", stack.transform(queries)


def consumers():
    rng = np.random.default_rng(513)
    stats = Counter()
    for minority, k, trial in product((2, 3, 7), (2, 3, 5, 7), range(4)):
        n = 17 + trial
        x, q = rng.normal(size=(n, 4)), rng.normal(size=(13, 4))
        y = rng.permutation([73] * (n-minority) + [11] * minority)
        ref = list(StratifiedKFold(k).split(x, y))
        for (name, a), (key, b) in zip(outputs(x, y, q, k, k), outputs(x, y, q, k, ref), strict=True):
            assert name == key and a.dtype == b.dtype and np.array_equal(a, b), (minority, k, trial, name)
            stats[name] += a.size
        stats["plans"] += 1
    print("explicit vs automatic fits", dict(stats))


def memory():
    for n, k in [(8192, 5), (8192, 128), (32768, 256)]:
        y = np.arange(n) % 31

        def eager():
            rows = np.arange(n)
            ids = _stratified_test_folds(y, k)
            return [(rows[ids != f], rows[ids == f]) for f in range(k)]

        def measure(make):
            tracemalloc.start()
            plan = make()
            live, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            digest = hashlib.blake2b(digest_size=8)
            emitted = 0
            for a, b in plan:
                digest.update(a)
                digest.update(b)
                emitted += a.nbytes + b.nbytes
            assert emitted == np.dtype(np.intp).itemsize * n * k
            return digest.hexdigest(), getattr(plan, "index_bytes", emitted), live, peak

        old = measure(eager)
        new = measure(lambda: checked_splits(n, y, k))
        assert old[0] == new[0] and new[1] == n
        print(n, k, old[0], "retained index bytes / traced live / traced peak:", old[1:], "->", new[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true")
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        compare(args.lean)
        consumers()
        memory()
