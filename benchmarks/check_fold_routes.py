"""Check raw label routing, stateful shuffles, cross-fitted cells and CV winners."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn.model_selection import check_cv, KFold, StratifiedKFold
from sklearn.preprocessing import TargetEncoder as Reference

from sklearn_rust import GridSearchCV, KNeighborsClassifier, RandomizedSearchCV, TargetEncoder
from sklearn_rust.preprocessing import _target_folds
from check_target_streams import same_state


def pair_cases():
    rng, reference, tape = (np.random.RandomState(73) for _ in range(3))
    for state in (rng, reference, tape):
        state.randn()  # preserve the cached second variate across every call
    good = rejected = draws = 0
    for labels in product((2**100 + 1, 7, 2**100), repeat=6):
        y = np.unique(labels, return_inverse=True)[1].astype(float)
        counts = list(Counter(labels).values())  # first encounter, not sorted key order
        for k, first, second in product(range(2, 7), range(2), range(2)):
            bounds, answers, returns = [], [], []
            for by_class in (first, second):
                sizes = counts if by_class else [len(labels)]
                valid = max(sizes) >= k
                if valid:
                    for size in sizes:
                        for i in range(size - 1, 0, -1):
                            bounds.append(i)
                            returns.append(tape.randint(i + 1))
                try:
                    kind = "multiclass" if by_class else "continuous"
                    ids = _target_folds(y, k, kind, True, rng, plain_binary=False)
                except ValueError:
                    assert not valid
                    answers.append(None)
                    rejected += 1
                else:
                    assert valid
                    cls = StratifiedKFold if by_class else KFold
                    splitter = cls(k, shuffle=True, random_state=reference)
                    for f, (train, test) in enumerate(splitter.split(y, y)):
                        assert np.array_equal(np.flatnonzero(ids == f), test)
                        assert np.array_equal(np.flatnonzero(ids != f), train)
                    answers.append(ids.tolist())
                    good += 1
                assert same_state(rng, reference) and same_state(rng, tape)
            draws += len(returns)
            fields = (len(labels), k, first, second, *labels, *returns)
            yield " ".join(map(str, fields)) + "\n", [*answers, bounds]
    print(f"paired calls: {good:,} assignments, {rejected:,} rejections, {draws:,} bounded draws")


def replay(lean):
    requests, expected = [], []
    for line, answer in pair_cases():
        if lean:
            requests.append(line)
            expected.append(answer)
    if lean:
        result = subprocess.run(["lake", "env", "lean", "--run", str(Path(__file__).with_suffix(".lean"))],
                                input="".join(requests), text=True, stdout=subprocess.PIPE,
                                check=True, timeout=120)
        for case, line, want in zip(requests, result.stdout.splitlines(), expected, strict=True):
            assert json.loads(line) == want, (case, line, want)
        print(f"Lean matched {len(expected):,} pairs including both calls' request bounds")


def axes():
    # All axes are strictly increasing. Require class identity even for
    # adjoining 101-bit integers and a one-unit step above the signed limit.
    for keys, dtype in [
        ((0, 1), int), ((0, 1), object), ((False, True), object),
        ((0., 1.), object), (("a", "z"), object), ((2**100, 2**100 + 1), object),
        ((2**63, 2**63 + 1), np.uint64), ((2**63, 2**63 + 1), object),
        ((0., 1.e32), np.float32), ((-1.e32, 0.), np.float64),
    ]:
        yield np.array(keys, dtype=dtype)


def literal(x, y, smooth, folds):
    # Use the original float values or 0/1 class positions. In particular,
    # the reference computes its float32 prior in the input precision.
    values = [Fraction(float(v)) for v in y]
    held, full = (np.empty(x.shape) for _ in range(2))
    rows = np.arange(len(x))
    def fill(output, train, test):
        prior = sum(values[i] for i in train) / len(train)
        for c, column in enumerate(x.T):
            for i in test:
                group = [values[j] for j in train if column[i] == column[j]]
                output[i, c] = (sum(group) + smooth * prior) / (len(group) + smooth) if group else prior

    for train, test in folds:
        fill(held, train, test)
    fill(full, rows, rows)
    return held, full


def target_cases():
    stats = Counter()
    worst = 0.
    for keys in (*axes(), np.array([.25, .75]), np.array([.25, .75], dtype=object)):
        kinds = ("binary", "auto") if keys.dtype.kind != "O" else ("binary",)
        for kind, n in product(kinds, (4, 7, 10, 17, 22)):
            i = np.arange(n)
            x = np.column_stack((i % 3, i, i * 0))
            y = keys[(i % 5 > 1).astype(int)]
            for k, smooth, mode in product(sorted({2, (n + 1) // 2, n}), (0., 2.),
                                           ("ordered", "seed", "shared")):
                opts = dict(cv=k, target_type=kind, smooth=smooth, shuffle=mode != "ordered")
                stream, control, replay_rng = (np.random.RandomState(73) for _ in range(3))
                seed = 73 if mode == "seed" else None
                actual = TargetEncoder(**opts, random_state=stream if mode == "shared" else seed)
                ref = Reference(**opts, random_state=control if mode == "shared" else seed)
                plan = check_cv(k, y, classifier=True, shuffle=mode != "ordered",
                                random_state=replay_rng if mode == "shared" else seed)
                continuous = kind == "auto" and keys.dtype.kind == "f"
                for _ in range(2):
                    stats["calls"] += 1
                    try:
                        folds = list(plan.split(x, y))
                    except ValueError:
                        folds = None
                    try:
                        reference = ref.fit_transform(x, y)
                    except ValueError:
                        assert folds is None
                    else:
                        assert folds is not None
                        assert ref.target_type_ == ("continuous" if continuous else "binary")
                    assert same_state(control, replay_rng)
                    try:
                        got = actual.fit_transform(x, y)
                    except ValueError:
                        got = None
                    stats["state_errors"] += int(not same_state(stream, control))
                    if folds is None or got is None:
                        stats["mutual_rejections" if folds is got else "gate_errors"] += 1
                        continue
                    stats["cells"] += 2 * got.size
                    stats["axis_errors"] += int(actual.target_type_ != ref.target_type_ or
                                                not np.array_equal(actual.classes_, ref.classes_))
                    held, full = literal(x, y if continuous else y == keys[1], int(smooth), folds)
                    for name, values, other, exact in (("held", got, reference, held),
                                                       ("map", actual.transform(x), ref.transform(x), full)):
                        if not np.allclose(other, exact, rtol=1e-12, atol=0):
                            assert continuous and y.dtype == np.float32
                            assert np.allclose(other, exact, rtol=2*np.finfo(np.float32).eps, atol=0)
                            stats[f"float32_{name}_differences"] += 1
                        with np.errstate(over="ignore"):
                            ulps = np.max(np.abs(values - exact) / np.spacing(np.abs(exact)))
                        worst = max(worst, ulps)
                        stats[f"{name}_errors"] += int(not ulps <= 4)
    print("target fits", dict(stats), f"worst {worst:g} ulps")
    return stats


def predict(bits, train, test, width):
    # At powers of two there are no distance ties. A tied class vote
    # selects the smaller key, independently of the order of the neighbors.
    def vote(i):
        rows = sorted(train, key=lambda j: abs(2**int(j) - 2**int(i)))[:width]
        return int(2 * sum(bits[j] for j in rows) > width)
    return np.array([vote(i) for i in test])


def search_cases():
    stats = Counter()
    rows = np.arange(6)
    x = (2. ** rows)[:, None]
    for bits in product((0, 1), repeat=len(rows)):
        if len(set(bits)) != 2:
            continue
        for keys, k in product(axes(), (2, 3, 5)):
            y = keys[list(bits)]
            try:
                folds = list(check_cv(k, y, classifier=True).split(x, y))
            except ValueError:
                folds = None
            widths = [1, 2, 3]
            if folds is not None:
                scores = np.array([[np.mean(predict(bits, a, b, w) == np.array(bits)[b])
                                    for a, b in folds] for w in widths])
                best = scores.mean(axis=1).argmax()
                labels = keys[predict(bits, rows, rows, widths[best])]
            for cls, opts in ((GridSearchCV, {}), (RandomizedSearchCV, dict(n_iter=3, random_state=29))):
                model = cls(KNeighborsClassifier(), {"n_neighbors": widths}, cv=k, **opts)
                stats["calls"] += 1
                try:
                    model.fit(x, y)
                except ValueError:
                    stats["mutual_rejections" if folds is None else "gate_errors"] += 1
                    continue
                if folds is None:
                    stats["gate_errors"] += 1
                    continue
                actual = np.column_stack([model.cv_results_[f"split{f}_test_score"] for f in range(k)])
                stats["scores"] += actual.size
                stats["score_errors"] += int(not np.array_equal(actual, scores))
                stats["winner_errors"] += int(model.best_params_["n_neighbors"] != widths[best])
                stats["prediction_errors"] += int(model.predict(x).tolist() != labels.tolist())
    print("search fits", dict(stats))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true", help="replay draw tapes in Lean too")
    args = parser.parse_args()
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.filterwarnings("ignore", message="The least populated class")
        warnings.filterwarnings("ignore", message=r"`TargetEncoder.shuffle`", category=FutureWarning)
        replay(args.lean)
        results = target_cases() + search_cases()
    assert not {name: value for name, value in results.items() if name.endswith("_errors") and value}
