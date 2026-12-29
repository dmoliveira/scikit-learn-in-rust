"""Model selection, hyperparameter search, and decision threshold tuning."""
import ast
import copy
import itertools
import math
import numbers
import operator
import sys
import traceback
import warnings
from bisect import bisect_right
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from time import perf_counter
from typing import Any, Generic, Literal, Protocol, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native, metrics
from ._base import (_array, _Classifier, _csr_rows, _Estimator, _estimator_type_of, _fresh_estimator,
                    _integer, _label_array, _not_fitted, _pairwise_input_of, _seed, _tags_of)
from ._members import _workers
from ._row_types import _Rows
from ._search_params import _row_count, _SearchParams, _take_rows


def _class_target(y):
    """Whether ``check_cv`` would stratify: a binary or multiclass target."""
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        return False
    return not (y.dtype.kind == "f" and np.any(y != np.round(y)))


def _stratified_test_folds(y, k):
    _, first, inverse = np.unique(y, return_index=True, return_inverse=True)
    _, order = np.unique(first, return_inverse=True)
    codes = order[inverse.ravel()]
    counts = np.bincount(codes)
    if np.all(counts < k):
        raise ValueError(f"n_splits={k} cannot be greater than the number of members in each class.")
    if counts.min() < k:
        warnings.warn(
            f"The least populated class in y has only {counts.min()} members, which is less than n_splits={k}.",
            UserWarning,
        )
    ranked = np.sort(codes)
    allocation = np.array([np.bincount(ranked[i::k], minlength=len(counts)) for i in range(k)])
    folds = np.empty(len(codes), dtype=np.intp)
    for c in range(len(counts)):
        folds[codes == c] = np.arange(k).repeat(allocation[:, c])
    return folds


def _kfold_splits(n, cv, y=None, stratified=False):
    k = _integer(cv, "cv", 2)
    if k > n:
        raise ValueError(
            f"Cannot have number of splits n_splits={k} greater than the number of samples: n_samples={n}."
        )
    if stratified and y is not None:
        y = _label_array(y)
        if _class_target(y):
            all_idx = np.arange(n)
            folds = _stratified_test_folds(y.ravel(), k)
            return [(all_idx[folds != f], all_idx[folds == f]) for f in range(k)]
    # Each candidate gets a new traversal; no training arrays live in the plan.
    return _native.PlainFolds(n, k)


def _split_source(cv, x, y, groups):
    """Call a splitter only once, before feature conversion or label encoding."""
    if not isinstance(cv, str) and hasattr(cv, "split"):
        if groups is None:
            return cv.split(x, y)
        n = x.shape[0] if hasattr(x, "shape") else len(x)
        if np.shape(groups) != (n,):
            raise ValueError("Expected one group per row")
        return cv.split(x, y, groups=groups)
    if groups is not None:
        raise ValueError("groups requires a cv splitter with a split method")
    if isinstance(cv, str) or not isinstance(cv, Iterable):
        raise ValueError(f"Expected cv as an integer, cross-validation object or an iterable. Got {cv!r}.")
    return cv


def _split_pairs(cv, x, y, groups):
    for pair in _split_source(cv, x, y, groups):
        try:
            train, test = pair
        except (ValueError, TypeError) as exc:
            raise ValueError("Expected (train, test) index pairs") from exc
        yield train, test


def _cv_splits(cv, x, y=None, classifier=False, *, groups=None):
    """Reuse external folds across fits without retaining the splitter's buffers."""
    if cv is None:
        cv = 5
    n = x.shape[0] if hasattr(x, "shape") else len(x)
    if isinstance(cv, numbers.Integral) and groups is None:
        return _kfold_splits(n, cv, y=y, stratified=classifier)

    def snapshot(rows):
        # One owned array per side, preserving compact masks and narrow indices.
        rows = np.array(rows, copy=True)
        if rows.dtype.kind == "b" and rows.shape == (n,) and rows.any():
            return rows
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size:
            raise ValueError("Expected nonempty integer row indices or one boolean per row")
        if rows.min() < 0 or rows.max() >= n:
            raise ValueError("Split indices out of range")
        return rows

    # Finish both copies before requesting another pair, even the final
    # next() call that lets a generator clean up its work arrays.
    splits = [(snapshot(a), snapshot(b)) for a, b in _split_pairs(cv, x, y, groups)]
    if not splits:
        raise ValueError("Expected at least one validation split")
    return splits


def _row_indices(rows, n):
    rows = np.asarray(rows)
    if rows.dtype.kind == "b" and rows.shape == (n,):
        rows = np.flatnonzero(rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size:
        raise ValueError("Expected nonempty integer row indices or one boolean per row")
    # Common splitter output is signed intp. A view avoids an extra copy;
    # negative indices become out of range in the native bounds check.
    if rows.dtype == np.intp:
        return rows.view(np.uintp)
    if rows.dtype.itemsize > np.dtype(np.uintp).itemsize and (rows.min() < 0 or rows.max() >= n):
        raise ValueError("Split indices out of range")
    return rows.astype(np.uintp, copy=False)


def _native_cv(cv, x, y, groups, *, default=5):
    """Keep integer plans compact; snapshot generator buffers one split at a time."""
    if cv is None:
        cv = default
    if groups is None:
        if cv is None:
            return None  # Ridge leave-one-out
        if isinstance(cv, numbers.Integral):
            return _integer(cv, "cv", 2)
    pairs = _split_pairs(cv, x, y, groups)
    n = x.shape[0] if hasattr(x, "shape") else len(x)
    return _native.Splits((_row_indices(a, n), _row_indices(b, n)) for a, b in pairs)


def _parameter_columns(candidates):
    """A missing key in one grid is a mask, not that estimator's default."""
    columns = {}
    for i, params in enumerate(candidates):
        for key, value in params.items():
            columns.setdefault(key, []).append((i, value))
    for key, entries in columns.items():
        # Strings can have different lengths. A sequence or estimator is
        # one setting, not another axis or a model to clone for reporting.
        dtype = object
        try:
            values = np.asarray([value for _, value in entries])
        except ValueError:
            pass  # ragged sequences
        else:
            if values.ndim == 1 and values.dtype.kind != "U":
                dtype = values.dtype
        column = np.ma.masked_all(len(candidates), dtype=dtype)
        for i, value in entries:
            column[i] = value
        yield f"param_{key}", column


def _search_ranks(scores):
    # Match the reference's sentinel and minimum-rank ties, including
    # floating-point rounding and infinite scores mixed with failed fits.
    if np.isnan(scores).all():
        return np.ones(len(scores), dtype=np.int32)
    comparable = np.nan_to_num(scores, nan=np.nanmin(scores) - 1)
    order = np.argsort(-comparable, kind="stable")
    ranked = comparable[order]
    first = np.r_[True, ranked[1:] != ranked[:-1]]
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.maximum.accumulate(np.where(first, np.arange(1, len(scores) + 1), 0))
    return ranks


def _indexable(value):
    # One dtype for an entire Python table can round wide IDs or turn
    # numeric categories into strings before the encoder sees a single row.
    if isinstance(value, (list, tuple)) or hasattr(value, "iloc"):
        return value
    return np.asarray(value)


def _search_input(X, y):
    x = X if hasattr(X, "tocsr") else _indexable(X)
    n, targets = _row_count(x), _row_count(y)
    if n is None or (y is not None and targets is None):
        raise TypeError("Expected at least one dimension for X and y")
    if y is not None and targets != n:
        raise ValueError("X and y have inconsistent numbers of samples")
    return x


def _search_splits(cv, x, y, *, classifier, groups):
    """Give the splitter the original sparse format, then slice CSR rows across fits."""
    splits = _cv_splits(cv, x, y, classifier=classifier, groups=groups)
    return (_csr_rows(x) if hasattr(x, "tocsr") else x), splits


def _with_target(method, x, y, params=None):
    """An unsupervised fit or score may only take X."""
    if not params:
        return method(x) if y is None else method(x, y)
    return method(x, **params) if y is None else method(x, y, **params)


def _fold_indices(est, x, train, test):
    """Pairwise columns identify training samples in the same order as the targets."""
    if not _pairwise_input_of(est):
        return train, test
    if isinstance(x, (list, tuple)):
        square = all(_row_count(row) == len(x) for row in x)
    else:
        square = x.ndim == 2 and x.shape[0] == x.shape[1]
    if not square:
        raise ValueError("Expected a square pairwise matrix")
    return np.ix_(train, train), np.ix_(test, train)


_Scoring = str | Callable[..., float] | None
_PREDICTION_METRICS = {
    "accuracy": metrics.accuracy_score,
    "balanced_accuracy": metrics.balanced_accuracy_score,
    "matthews_corrcoef": metrics.matthews_corrcoef,
    **{name + suffix: partial(metric, average=average)
       for name, metric in (("precision", metrics.precision_score), ("recall", metrics.recall_score),
                            ("f1", metrics.f1_score))
       for average, suffix in (("binary", ""), ("macro", "_macro"), ("micro", "_micro"),
                               ("weighted", "_weighted"))},
    "r2": metrics.r2_score,
    "explained_variance": metrics.explained_variance_score,
    "neg_mean_absolute_error": metrics.mean_absolute_error,
    "neg_mean_squared_error": metrics.mean_squared_error,
    "neg_root_mean_squared_error": metrics.root_mean_squared_error,
    "neg_mean_absolute_percentage_error": metrics.mean_absolute_percentage_error,
    "neg_mean_poisson_deviance": metrics.mean_poisson_deviance,
    "neg_mean_gamma_deviance": metrics.mean_gamma_deviance,
}
_RANKING_METRICS: dict[str, Callable[..., float]] = {
    "average_precision": metrics.average_precision_score,
    "roc_auc": metrics.roc_auc_score,
}
_PROBABILITY_LOSSES = {
    "neg_log_loss": metrics.log_loss,
    "neg_brier_score": metrics.brier_score_loss,
}


def _estimator_score(estimator, X, y=None, **params):
    return _with_target(estimator.score, X, y, params)


def _prediction_score(metric, sign, estimator, X, y, *, sample_weight=None):
    return sign * metric(y, estimator.predict(X), sample_weight=sample_weight)


def _probability_score(metric, estimator, X, y, *, sample_weight=None):
    if _estimator_type_of(estimator) != "classifier" or not callable(getattr(estimator, "predict_proba", None)):
        raise ValueError("Probability losses require a classifier with predict_proba")
    classes = _label_array(estimator.classes_)
    if classes.ndim != 1 or len(classes) < 2:
        raise ValueError("Expected at least two fitted classes for a single target")
    p = np.asarray(estimator.predict_proba(X))
    if p.ndim != 2 or p.shape[1] != len(classes):
        raise ValueError("Expected one probability column per fitted class")
    # A validation fold need not contain every fitted class. Preserve the
    # column mapping even for classifiers that expose a custom class order.
    order = np.argsort(classes)
    if not np.array_equal(order, np.arange(len(classes))):
        classes, p = classes[order], p[:, order]
    return -metric(y, p, labels=classes, sample_weight=sample_weight)


def _ranking_score(metric, estimator, X, y, *, sample_weight=None):
    classes = _label_array(getattr(estimator, "classes_", []))
    if _estimator_type_of(estimator) != "classifier" or classes.shape != (2,):
        raise ValueError("Ranking scores require a fitted binary classifier")
    # AP's default positive label is 1, even when it is classes_[0].
    if metric is metrics.average_precision_score:
        pos = metrics._positive_index(classes, 1)
    else:
        pos = int(classes[1] > classes[0])
    for method in ("decision_function", "predict_proba"):
        if callable(getattr(estimator, method, None)):
            response = _ThresholdClassifier._scores(estimator, X, method, pos)
            return metric(y, response, sample_weight=sample_weight)
    raise AttributeError("Ranking scores require decision_function or predict_proba")


def _search_scorer(scoring, estimator):
    if scoring is None:
        if not hasattr(estimator, "score"):
            raise TypeError("With scoring=None the estimator must provide a score method")
        return _estimator_score
    if callable(scoring):
        return scoring
    if isinstance(scoring, str) and scoring in _RANKING_METRICS:
        return partial(_ranking_score, _RANKING_METRICS[scoring])
    if isinstance(scoring, str) and scoring in _PROBABILITY_LOSSES:
        return partial(_probability_score, _PROBABILITY_LOSSES[scoring])
    if not isinstance(scoring, str) or scoring not in _PREDICTION_METRICS:
        raise ValueError("Expected scoring=None, a scalar scorer or one of "
                         + ", ".join((*_PREDICTION_METRICS, *_RANKING_METRICS, *_PROBABILITY_LOSSES)))
    return partial(_prediction_score, _PREDICTION_METRICS[scoring], -1 if scoring.startswith("neg_") else 1)


def _score_value(scorer, est, x, y, params, *, error_score="raise"):
    try:
        result = scorer(est, x, **params) if y is None else scorer(est, x, y, **params)
    except Exception:
        if error_score == "raise":
            raise
        warnings.warn(f"Scoring failed. The score on this partition will be set to "
                      f"{error_score}. Details:\n{traceback.format_exc()}",
                      UserWarning, stacklevel=2)
        return float(error_score)
    if isinstance(result, np.ndarray) and result.size == 1:
        result = result.item()
    if not isinstance(result, numbers.Real):
        raise ValueError("A search scorer must return a single real number")
    return float(result)


def _private_search_copy(value: Any) -> Any:
    """Deep-copy fold data, including mutable objects in pandas object cells."""
    memo: dict[int, Any] = {}
    result = copy.deepcopy(value, memo)
    seen: set[int] = set()

    def repair(item: Any) -> None:
        # Structured array iteration produces transient np.void scalars; walk
        # their object fields before tracking identities, which can be reused.
        if isinstance(item, np.void) and item.dtype.hasobject:
            for name in item.dtype.names or ():
                repair(item[name])
            return
        if item is None or isinstance(item, (str, bytes, int, float, bool, np.generic)):
            return
        key = id(item)
        if key in seen:
            return
        seen.add(key)
        # pandas deliberately leaves nested Python objects shared in a deep
        # frame/series copy. Copy object cells without importing pandas.
        if (hasattr(item, "iat")
                and any(cls.__module__.startswith("pandas.") for cls in type(item).__mro__)):
            cloned = memo.get(key)
            if cloned is None:
                return
            if item.ndim == 1 and item.dtype == np.dtype("O"):
                for i in range(len(item)):
                    cell = item.iat[i]
                    cloned.iat[i] = copy.deepcopy(cell, memo)
                    repair(cell)
            elif item.ndim == 2:
                for j, dtype in enumerate(item.dtypes):
                    if dtype == np.dtype("O"):
                        for i in range(len(item)):
                            cell = item.iat[i, j]
                            cloned.iat[i, j] = copy.deepcopy(cell, memo)
                            repair(cell)
            return
        if isinstance(item, dict):
            for key, val in item.items():
                repair(key)
                repair(val)
        elif isinstance(item, (list, tuple)):
            for val in item:
                repair(val)
        elif isinstance(item, np.ndarray) and item.dtype.hasobject:
            for val in item.flat:
                repair(val)

    repair(value)
    return result


def _fit_score(est, x, y, train, test, routed, scorer, return_train, error_score, *, isolate=False):
    start = perf_counter()
    fit_idx, score_idx = _fold_indices(est, x, train, test)
    x_train, y_train, fit_params = _take_rows(x, fit_idx), _take_rows(y, train), routed.fit(train)
    if isolate:
        x_train, y_train, fit_params = _private_search_copy((x_train, y_train, fit_params))
    try:
        _with_target(est.fit, x_train, y_train, fit_params)
    except Exception:
        if error_score == "raise":
            raise
        failed = float(error_score)
        return failed, failed if return_train else None, perf_counter() - start, 0., traceback.format_exc()
    if not return_train:
        del x_train, y_train  # By default the two feature copies need not coexist.
    x_test, y_test, score_params = _take_rows(x, score_idx), _take_rows(y, test), routed.score(test)
    if isolate:
        x_test, y_test, score_params = _private_search_copy((x_test, y_test, score_params))
    fitted = perf_counter()
    score = _score_value(scorer, est, x_test, y_test, score_params, error_score=error_score)
    elapsed = perf_counter() - fitted
    # Match the reference: score_time covers only the held-out score.
    train_params = routed.score(train) if return_train else None
    if isolate and train_params is not None:
        train_params = _private_search_copy(train_params)
    training = (_score_value(scorer, est, x_train, y_train, train_params, error_score=error_score)
                if return_train else None)
    return score, training, fitted - start, elapsed, None


def _report_fit_failures(errors, total, error_score):
    if not errors:
        return
    summary = "\n".join(f"{count} fits failed with the following error:\n{error}"
                        for error, count in Counter(errors).items())
    if len(errors) == total:
        raise ValueError(f"\nAll the {total} fits failed. It is very likely that your model "
                         f"is misconfigured. Set error_score='raise' to debug.\n{summary}")
    try:
        from sklearn.exceptions import FitFailedWarning  # type: ignore[import-untyped]
    except ImportError:
        FitFailedWarning = RuntimeWarning
    warnings.warn(f"\n{len(errors)} fits failed out of a total of {total}. Their scores "
                  f"will be set to {error_score}.\n{summary}", FitFailedWarning, stacklevel=3)


def _search_ordered(func, tasks, workers, window=None):
    """Keep a bounded window of jobs and yield results in declaration order."""
    if workers <= 1:
        yield from map(func, tasks)
        return
    from concurrent.futures import ThreadPoolExecutor

    window = workers if window is None else window
    if window < 1:
        raise ValueError("pre_dispatch must select at least one task")
    tasks = iter(tasks)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(func, task) for task in itertools.islice(tasks, window))
        while pending:
            result = pending.popleft().result()
            task = next(tasks, None)
            if task is not None:
                pending.append(pool.submit(func, task))
            yield result


_DISPATCH_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _dispatch_expression(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        result = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        result = -_dispatch_expression(node.operand)
    elif isinstance(node, ast.BinOp) and type(node.op) in _DISPATCH_OPERATORS:
        left, right = _dispatch_expression(node.left), _dispatch_expression(node.right)
        if (isinstance(node.op, ast.Pow) and left != 0 and abs(left) != 1
                and right * math.log(abs(left)) > math.log(1_000_000) + 1e-12):
            raise ValueError("pre_dispatch expression exceeds the numeric limit")
        result = _DISPATCH_OPERATORS[type(node.op)](left, right)
    else:
        raise ValueError("unsupported pre_dispatch expression")
    if not isinstance(result, (int, float)) or not math.isfinite(result) or abs(result) > 1_000_000:
        raise ValueError("pre_dispatch expression exceeds the numeric limit")
    return result


def _dispatch_window(value, workers, total):
    if not isinstance(value, (numbers.Integral, str)):
        raise ValueError("pre_dispatch must be an integer or string")
    if workers <= 1:
        return 1
    if isinstance(value, str):
        if value == "all":
            return total
        expression = value.replace("n_jobs", str(workers))
        if len(expression) > 30:
            raise ValueError("pre_dispatch expression is too long")
        try:
            count = int(_dispatch_expression(ast.parse(expression, mode="eval").body))
        except (TypeError, ValueError, OverflowError, ZeroDivisionError, SyntaxError) as exc:
            raise ValueError("invalid pre_dispatch expression") from exc
    else:
        count = int(value)
    if count < 1 or count > sys.maxsize:
        raise ValueError("pre_dispatch must select at least one representable task")
    return min(count, total)


def _search_verbosity(value):
    if not isinstance(value, (bool, np.bool_, int, np.integer)) or value < 0:
        raise ValueError("verbose must be a nonnegative integer or boolean")
    return int(value)


def _search_duration(seconds):
    if sys.platform.startswith("win"):
        seconds = max(0., seconds - .1)
    return f"{seconds / 60:4.1f}min" if seconds > 60 else f" {seconds:5.1f}s"


_Model = TypeVar("_Model")
_Grid = TypeVar("_Grid", bound="GridSearchCV[Any]")
_Random = TypeVar("_Random", bound="RandomizedSearchCV[Any]")
_Space = Mapping[str, Any] | Iterable[Mapping[str, Any]]
_Input = TypeVar("_Input", contravariant=True)
_Output = TypeVar("_Output", covariant=True)


# Each delegated method is optional. Infer its input and result separately
# from the winning estimator, including estimators outside this package.
class _Winner(Protocol[_Output]):
    def _refitted(self) -> _Output: ...
    def _response(self, name: str) -> Any: ...


class _Classes(Protocol[_Output]):
    @property
    def classes_(self) -> _Output: ...


class _Response(Protocol[_Input, _Output]):
    def __call__(self, X: _Input) -> _Output: ...


class _Predict(Protocol[_Input, _Output]):
    def predict(self, X: _Input, /) -> _Output: ...


class _Proba(Protocol[_Input, _Output]):
    def predict_proba(self, X: _Input, /) -> _Output: ...


class _LogProba(Protocol[_Input, _Output]):
    def predict_log_proba(self, X: _Input, /) -> _Output: ...


class _Decision(Protocol[_Input, _Output]):
    def decision_function(self, X: _Input, /) -> _Output: ...


class _BaseSearchCV(_Estimator, Generic[_Model]):
    estimator: _Model
    scoring: _Scoring = None  # Also the default for earlier pickles.
    return_train_score: bool = False
    error_score: float | Literal["raise"] = np.nan  # Also the default for earlier pickles.
    n_jobs: int | np.integer[Any] | None = None  # Also the default for earlier pickles.
    verbose: int | np.integer[Any] | np.bool_ = 0  # Also the default for earlier pickles.
    pre_dispatch: int | np.integer[Any] | str = "2*n_jobs"  # Also the default for earlier pickles.
    scorer_: Callable[..., float]
    multimetric_: bool
    refit: bool
    best_estimator_: _Model
    best_params_: dict[str, Any]
    best_index_: int
    best_score_: float
    n_splits_: int
    refit_time_: float
    cv_results_: dict[str, Any]

    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)
    _pairwise_input = property(lambda self: _pairwise_input_of(self.estimator))
    _estimator_type = property(lambda self: _estimator_type_of(self.estimator))
    _params: tuple[str, ...] = ("estimator", "cv", "refit")

    def _candidate(self, params):
        # A grid may replace a whole pipeline step. Keep the user's original
        # objects in the results, but fit fresh steps in every fold and refit.
        return _fresh_estimator(self.estimator).set_params(**_fresh_estimator(params))

    def _evaluate(self, x, y, candidates, splits, routed, scorer, workers, verbose, window):
        scores = np.empty((len(candidates), len(splits)))
        train_scores = np.empty_like(scores) if self.return_train_score else None
        # Ordered results allow timing storage to be reused one candidate at a time.
        times = np.empty((2, len(splits)))
        means = np.empty((2, len(candidates)))
        stds = np.empty_like(means)
        fit_errors = []

        def evaluate(task):
            i, j, params, train, test = task
            model = self._candidate(params)
            if verbose > 1:
                progress = f" {j + 1}/{len(splits)}" if verbose > 2 else ""
                if verbose > 9:
                    progress += f"; {i + 1}/{len(candidates)}"
                prefix = f"[CV{progress}]"
                description = ", ".join(f"{key}={params[key]}" for key in sorted(params))
                if verbose > 9:
                    start = f"{prefix} START {description}"
                    sys.stdout.write(start + "." * (80 - len(start)) + "\n")
            result = _fit_score(model, x, y, train, test, routed, scorer,
                                self.return_train_score, self.error_score, isolate=workers > 1)
            if verbose > 1:
                score, training, fit_time, score_time, _ = result
                details = description + (";" if description else "")
                if verbose > 2:
                    score_text = (f"(train={training:.3f}, test={score:.3f})"
                                  if self.return_train_score else f"{score:.3f}")
                    details += f", score={score_text}"
                details += f" total time={_search_duration(fit_time + score_time)}"
                end = f"{prefix} END "
                sys.stdout.write(end + "." * (80 - len(end) - len(details)) + details + "\n")
            return i, j, result

        tasks = ((i, j, params, train, test) for i, params in enumerate(candidates)
                 for j, (train, test) in enumerate(splits))
        limit = min(workers, len(candidates) * len(splits))
        for i, j, (score, training, fit_time, score_time, fit_error) in _search_ordered(
                evaluate, tasks, limit, window):
            scores[i, j], times[0, j], times[1, j] = score, fit_time, score_time
            if fit_error is not None:
                fit_errors.append(fit_error)
            if train_scores is not None:
                train_scores[i, j] = training
            if j + 1 == len(splits):
                means[:, i] = times.mean(axis=1)
                stds[:, i] = times.std(axis=1)
        _report_fit_failures(fit_errors, len(candidates) * len(splits), self.error_score)
        results = dict(_parameter_columns(candidates))
        results["params"] = candidates
        for i, key in enumerate(("fit_time", "score_time")):
            results[f"mean_{key}"] = means[i]
            results[f"std_{key}"] = stds[i]
        for name, matrix in (("test", scores), ("train", train_scores)):
            if matrix is None:
                continue
            for j, values in enumerate(matrix.T):
                results[f"split{j}_{name}_score"] = values
            average = matrix.mean(axis=1)
            if not np.isfinite(average).all():
                warnings.warn(f"One or more of the {name} scores are non-finite: {average}",
                              UserWarning, stacklevel=4)
            results[f"mean_{name}_score"] = average
            results[f"std_{name}_score"] = matrix.std(axis=1)
            if name == "test":
                results["rank_test_score"] = _search_ranks(average)
        return results, len(splits)

    def _run_search(self, X, y, candidates, groups, fit_params):
        verbose = _search_verbosity(self.verbose)
        if not isinstance(self.pre_dispatch, (numbers.Integral, str)):
            raise ValueError("pre_dispatch must be an integer or string")
        if not isinstance(self.return_train_score, (bool, np.bool_)):
            raise ValueError("return_train_score must be a boolean")
        if not (isinstance(self.error_score, numbers.Real)
                or (isinstance(self.error_score, str) and self.error_score == "raise")):
            raise ValueError("error_score must be a real number or 'raise'")
        workers = _workers(self.n_jobs)
        classifier = self._estimator_type == "classifier"
        y = None if y is None else _indexable(y)
        x = _search_input(X, y)
        scorer = _search_scorer(self.scoring, self.estimator)
        weight_target = getattr(self.estimator, "score") if self.scoring is None else scorer
        routed = _SearchParams(weight_target, fit_params, _row_count(x))
        params = list(candidates)
        if not params:
            raise ValueError("Expected at least one candidate")
        x, splits = _search_splits(self.cv, x, y, classifier=classifier, groups=groups)
        if verbose:
            print(f"Fitting {len(splits)} folds for each of {len(params)} candidates, "
                  f"totalling {len(splits) * len(params)} fits")
        window = _dispatch_window(self.pre_dispatch, workers, len(splits) * len(params))
        results, count = self._evaluate(x, y, params, splits, routed, scorer, workers, verbose, window)
        del splits  # Release explicit fold snapshots before refitting.
        # Select from the reported ranks, including the all-undefined tie.
        best = int(results["rank_test_score"].argmin())
        # Publish results only once the requested full-data fit succeeds.
        if self.refit:
            model = self._candidate(params[best])
            start = perf_counter()
            _with_target(model.fit, x, y, routed.full)
            self.refit_time_ = perf_counter() - start
            self.best_estimator_ = model
        else:
            self.__dict__.pop("best_estimator_", None)
            self.__dict__.pop("refit_time_", None)
        self.scorer_ = scorer
        self.multimetric_ = False
        self.n_splits_ = count
        self.cv_results_ = results
        self.best_index_ = best
        self.best_params_ = params[best]
        self.best_score_ = results["mean_test_score"][best]
        return self

    def _refitted(self) -> _Model:
        if not self.refit:
            raise AttributeError("Prediction and scoring are unavailable with refit=False")
        if not hasattr(self, "best_estimator_"):
            raise _not_fitted()
        return self.best_estimator_

    @property
    def classes_(self: _Winner[_Classes[_Output]]) -> _Output:
        return self._refitted().classes_

    # Like Pipeline, search delegates the input width instead of storing it.
    @property
    def n_features_in_(self) -> int:  # type: ignore[override]
        return getattr(self._refitted(), "n_features_in_")

    @property
    def feature_names_in_(self) -> NDArray[np.object_]:
        return getattr(self._refitted(), "feature_names_in_")

    def _response(self, name):
        # Before fit the template determines availability, but calls must
        # always resolve the latest refit, even for a saved bound method.
        if not self.refit:
            raise AttributeError(f"{name} is unavailable with refit=False")
        getattr(getattr(self, "best_estimator_", self.estimator), name)

        @self._response_name(name)
        def response(X):
            return getattr(self._refitted(), name)(X)
        return response

    @property
    def predict(self: _Winner[_Predict[_Input, _Output]]) -> _Response[_Input, _Output]:
        return self._response("predict")

    @property
    def predict_proba(self: _Winner[_Proba[_Input, _Output]]) -> _Response[_Input, _Output]:
        return self._response("predict_proba")

    @property
    def predict_log_proba(self: _Winner[_LogProba[_Input, _Output]]) -> _Response[_Input, _Output]:
        return self._response("predict_log_proba")

    @property
    def decision_function(self: _Winner[_Decision[_Input, _Output]]) -> _Response[_Input, _Output]:
        return self._response("decision_function")

    def score(self, X: _Rows, y: ArrayLike | None = None) -> float:
        """Apply the fitted selection rule to the refitted winner."""
        return _score_value(getattr(self, "scorer_", _estimator_score), self._refitted(), X, y, {})


def _parameter_space(space, *, distributions=False):
    """Check all blocks before starting any fits or consuming random draws."""
    grids = [space] if isinstance(space, Mapping) else list(space)
    if not grids:
        raise ValueError("Expected a nonempty parameter space")
    finite = True
    for grid in grids:
        if not isinstance(grid, Mapping):
            raise TypeError("Expected a parameter dictionary or list of dictionaries")
        for key, values in grid.items():
            if distributions and hasattr(values, "rvs"):
                finite = False
            elif isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray)):
                expected = "a sequence or distribution" if distributions else "a sequence"
                raise TypeError(f"Expected {expected} for {key}")
            elif getattr(values, "ndim", 1) != 1 or not len(values):
                raise ValueError(f"Expected a nonempty one-dimensional sequence for {key}")
    return grids, finite


def _grid_candidates(space):
    grids, _ = _parameter_space(space)
    for grid in grids:
        keys = sorted(grid)
        for values in itertools.product(*(grid[key] for key in keys)):
            yield dict(zip(keys, values))


class GridSearchCV(_BaseSearchCV[_Model]):
    """Exhaustive search, maximizing one score.

    The default runs folds serially; ``n_jobs`` bounds concurrent thread jobs.
    Parallel folds copy their inputs and fit arguments before calling a fresh
    estimator. Custom copy hooks and global state may still share objects.
    ``verbose`` reports cross-validation progress; parallel messages can
    appear in a different order from the results table.
    ``pre_dispatch`` bounds outstanding parallel tasks; ``"all"`` queues
    every candidate/fold task.
    """
    _params = ("estimator", "param_grid", "scoring", "cv", "refit", "return_train_score", "n_jobs",
               "error_score", "verbose", "pre_dispatch")

    def __init__(self, estimator: _Model, param_grid: _Space, *, scoring: _Scoring = None,
                 cv: Any = None, refit: bool = True, return_train_score: bool = False,
                 n_jobs: int | np.integer[Any] | None = None, error_score: float | Literal["raise"] = np.nan,
                 verbose: int | np.integer[Any] | np.bool_ = 0,
                 pre_dispatch: int | np.integer[Any] | str = "2*n_jobs"):
        self.estimator = estimator
        self.param_grid = param_grid
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.error_score = error_score
        self.verbose = verbose
        self.pre_dispatch = pre_dispatch
        self.return_train_score = return_train_score
        self.cv = cv
        self.refit = refit

    def fit(self: _Grid, X: _Rows, y: ArrayLike | None = None, *,
            groups: ArrayLike | None = None, **fit_params: Any) -> _Grid:
        """Split row-aligned fit arguments with X. Pass groups only to the splitter."""
        return self._run_search(X, y, _grid_candidates(self.param_grid), groups, fit_params)


def _sample_positions(size, count, random_state):
    if random_state is not None and not isinstance(random_state, np.random.RandomState):
        return _native.sample_parameter_indices(size, count, _seed(random_state))
    # Match the regimes in src/mt19937/sampling.rs, but take draws directly
    # from a shared NumPy stream. Even one extra seed draw changes later fits.
    if count == size:
        return range(size)
    rng = np.random if random_state is None else random_state
    fraction = count / size
    if fraction <= .01:
        # Track distinct positions in draw order without expanding the grid.
        seen = {}
        while len(seen) < count:
            seen[rng.randint(size)] = None
        return seen
    if fraction >= .99:
        positions = list(range(count))
        for i in range(count, size):
            j = rng.randint(i + 1)
            if j < count:
                positions[j] = i
        return positions
    return rng.permutation(size)[:count]


def _parameter_samples(space, n_iter, random_state):
    """Decode just the sampled grid positions, or draw distributions with replacement."""
    grids, finite = _parameter_space(space, distributions=True)

    if not finite:
        # Distributions may draw more than once. Share the stream across
        # the block choice, sorted keys and every call to rvs.
        rng = np.random.mtrand._rand if random_state is None else random_state
        if not isinstance(rng, np.random.RandomState):
            rng = np.random.RandomState(_seed(rng))
        blocks = [sorted(grid.items()) for grid in grids]
        for _ in range(n_iter):
            block = blocks[rng.randint(len(blocks))]
            yield {k: v.rvs(random_state=rng) if hasattr(v, "rvs")
                   else v[rng.randint(len(v))] for k, v in block}
        return

    # Each dictionary contributes one contiguous block of the Cartesian product.
    # In sorted key order the last parameter varies fastest, like ParameterGrid.
    offsets = [0]
    blocks = []
    for grid in grids:
        blocks.append(sorted(grid.items(), reverse=True))
        offsets.append(offsets[-1] + math.prod(len(v) for v in grid.values()))
    size = offsets[-1]
    if n_iter > size:
        warnings.warn(f"The total space of parameters {size} is smaller than n_iter={n_iter}. "
                      f"Running {size} iterations. For exhaustive searches, use GridSearchCV.",
                      UserWarning, stacklevel=4)
    for position in _sample_positions(size, min(size, n_iter), random_state):
        block = bisect_right(offsets, position) - 1
        index = position - offsets[block]
        sample = {}
        for key, values in blocks[block]:
            index, digit = divmod(index, len(values))
            sample[key] = values[digit]
        yield sample


class RandomizedSearchCV(_BaseSearchCV[_Model]):
    """Sample finite grid positions once each, or draw with replacement for ``rvs`` values.

    ``n_jobs`` bounds concurrent thread jobs. Parallel folds copy their inputs
    and fit arguments; custom copy hooks and global state may still share objects.
    ``verbose`` reports cross-validation progress; parallel messages can
    appear in a different order from the results table.
    ``pre_dispatch`` bounds outstanding parallel tasks; ``"all"`` queues
    every candidate/fold task.
    """
    _params = ("estimator", "param_distributions", "n_iter", "scoring", "cv", "refit",
               "random_state", "return_train_score", "n_jobs", "error_score", "verbose", "pre_dispatch")

    def __init__(self, estimator: _Model, param_distributions: _Space, *,
                 n_iter: int | np.integer[Any] = 10, scoring: _Scoring = None,
                 cv: Any = None, refit: bool = True,
                 random_state: int | np.integer[Any] | np.random.RandomState | None = None,
                 return_train_score: bool = False, n_jobs: int | np.integer[Any] | None = None,
                 error_score: float | Literal["raise"] = np.nan,
                 verbose: int | np.integer[Any] | np.bool_ = 0,
                 pre_dispatch: int | np.integer[Any] | str = "2*n_jobs"):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.error_score = error_score
        self.verbose = verbose
        self.pre_dispatch = pre_dispatch
        self.return_train_score = return_train_score
        self.cv = cv
        self.refit = refit
        self.random_state = random_state

    def fit(self: _Random, X: _Rows, y: ArrayLike | None = None, *,
            groups: ArrayLike | None = None, **fit_params: Any) -> _Random:
        """Split row-aligned fit arguments with X. Pass groups only to the splitter."""
        candidates = _parameter_samples(self.param_distributions, _integer(self.n_iter, "n_iter", 1),
                                        self.random_state)
        return self._run_search(X, y, candidates, groups, fit_params)


class _ThresholdClassifier(_Classifier):
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)
    _pairwise_input = property(lambda self: _pairwise_input_of(self.estimator))

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    @property
    def _delegate(self):
        if not hasattr(self, "estimator_"):
            raise _not_fitted()
        return self.estimator_

    @property
    def classes_(self):
        return self._delegate.classes_

    @property
    def n_features_in_(self):
        return self._delegate.n_features_in_

    def _response(self, name):
        getattr(getattr(self, "estimator_", self.estimator), name)

        @self._response_name(name)
        def response(X):
            return getattr(self._delegate, name)(X)
        return response

    @property
    def predict_proba(self):
        return self._response("predict_proba")

    @property
    def predict_log_proba(self):
        return self._response("predict_log_proba")

    @property
    def decision_function(self):
        return self._response("decision_function")

    def _response_method(self, model):
        method = self.response_method
        if method == "auto":
            method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
        if method not in ("predict_proba", "decision_function"):
            raise ValueError("Expected response_method='auto', 'predict_proba' or 'decision_function'")
        if not hasattr(model, method):
            raise AttributeError(f"{type(model).__name__} has no {method}")
        return method

    @staticmethod
    def _scores(model, X, method, pos=1):
        if method == "predict_proba":
            return model.predict_proba(X)[:, pos]
        margin = model.decision_function(X)
        return margin if pos == 1 else -margin

    def _cutoff_scores(self, model, X, method, pos=1):
        # A Python float cutoff can round down to a float16/32 response.
        # Widen once per fold so tuning and prediction use the same boundary.
        scores = np.asarray(self._scores(model, X, method, pos))
        if scores.dtype.kind == "f" and scores.dtype.itemsize < 8:
            return scores.astype(np.float64)
        return scores


class FixedThresholdClassifier(_ThresholdClassifier):
    """Threshold a binary probability (default 0.5) or signed margin (default 0)."""
    _params = ("estimator", "threshold", "pos_label", "response_method")

    def __init__(self, estimator, *, threshold="auto", pos_label=None, response_method="auto"):
        self.estimator = estimator
        self.threshold = threshold
        self.pos_label = pos_label
        self.response_method = response_method

    @property
    def _delegate(self):
        # A fitted classifier may also be wrapped directly, without refitting.
        return getattr(self, "estimator_", self.estimator)

    def _positive(self, classes):
        if len(classes) != 2:
            raise ValueError("FixedThresholdClassifier supports binary classification only")
        if self.pos_label is None:
            return 1
        matches = np.flatnonzero(classes == self.pos_label)
        if not len(matches):
            raise ValueError(f"pos_label={self.pos_label!r} is not a valid label: {classes.tolist()!r}")
        return int(matches[0])

    def _rule(self, model):
        method = self._response_method(model)
        if self.threshold == "auto":
            return method, 0.5 if method == "predict_proba" else 0.
        if not isinstance(self.threshold, numbers.Real):
            raise ValueError("Expected a real threshold or 'auto'")
        return method, self.threshold

    def fit(self, X, y, **fit_params):
        classes, _ = self._labels(y)
        self._positive(classes)
        model = _fresh_estimator(self.estimator).fit(X, y, **fit_params)
        _, threshold = self._rule(model)
        positive = self._positive(model.classes_)
        self.estimator_ = model
        self.pos_label_ = model.classes_[positive]
        self.best_threshold_ = threshold
        return self

    def predict(self, X):
        if not hasattr(self, "classes_"):
            raise _not_fitted()
        pos = self._positive(self.classes_)
        method, threshold = self._rule(self._delegate)
        scores = self._cutoff_scores(self._delegate, X, method, pos)
        return np.where(scores >= threshold, self.classes_[pos], self.classes_[1 - pos])


# Every finite binary64 score is an integer multiple of 2**-1074.
_CUTOFF_SCALE = 1 << 1074


def _add_cutoff_scores(total, scores):
    if isinstance(total, np.ndarray):
        # Keep the usual floating-point mean for the bounded built-in metrics.
        total += scores
        return
    # Signed validation scores can cancel after a large or overflowing prefix.
    for i, value in enumerate(scores):
        numerator, denominator = value.as_integer_ratio()
        total[i] += numerator << (_CUTOFF_SCALE.bit_length() - denominator.bit_length())


def _common_units(*values):
    """Express binary64 inputs as integers over their largest denominator."""
    ratios = [value.as_integer_ratio() for value in values]
    scale = max(d for _, d in ratios)  # All denominators are powers of two.
    return [n * (scale // d) for n, d in ratios], scale


def _cutoff_grid(lo, hi, count):
    lo, hi = float(lo), float(hi)
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError("Expected finite responses for threshold tuning")
    if math.isfinite(hi - lo):
        # linspace replaces the final step with hi even if that step overflows.
        with np.errstate(over="ignore", under="ignore"):
            if np.isclose(lo, hi):
                raise ValueError("Cannot optimize the decision threshold with constant predictions")
            return np.linspace(lo, hi, count)
    # The endpoints are finite but their difference is not representable.
    (a, b), scale = _common_units(lo, hi)
    steps = count - 1
    return np.fromiter((((steps - i) * a + i * b) / (steps * scale) for i in range(count)),
                       float, count=count)


def _interpolate_cutoffs(grid, knots, scores):
    """Extend endpoint scores and round each interior score just once."""
    if np.array_equal(grid, knots) and np.all(knots[1:] > knots[:-1]):
        return scores
    # Equality selects the last occurrence of a repeated knot.
    right = knots.searchsorted(grid, side="right")
    left = np.maximum(right - 1, 0)
    right = np.minimum(right, len(knots) - 1)
    values = scores[left]
    between = (grid > knots[left]) & (values != scores[right])
    for i in np.flatnonzero(between):
        lo, hi = left[i], right[i]
        # Even a finite rounded slope can erase a small winning score.
        # The common coordinate scale cancels in the weighted average.
        (a, t, b), _ = _common_units(knots[lo], grid[i], knots[hi])
        (x, y), scale = _common_units(scores[lo], scores[hi])
        values[i] = ((b - t) * x + (t - a) * y) / ((b - a) * scale)
    return values


class TunedThresholdClassifierCV(_ThresholdClassifier):
    """Tune a probability or margin cutoff by averaging validation fold scores.

    Explicit thresholds are scored in the supplied order; the first maximum
    wins a tie. An integer requests interpolated, fold-specific grids.
    Set store_cv_results=True to retain the thresholds and their mean scores.
    Use cv="prefit", refit=False to tune a fitted model on a separate holdout.
    """
    _params = ("estimator", "scoring", "response_method", "thresholds", "cv", "refit", "store_cv_results")

    def __init__(self, estimator, *, scoring="balanced_accuracy", response_method="auto",
                 thresholds=100, cv=None, refit=True, store_cv_results=False):
        self.estimator = estimator
        self.scoring = scoring
        self.response_method = response_method
        self.thresholds = thresholds
        self.cv = cv
        self.refit = refit
        self.store_cv_results = store_cv_results

    def _score_fn(self, positive):
        if callable(self.scoring):
            return self.scoring
        if self.scoring in ("accuracy", "balanced_accuracy", "matthews_corrcoef"):
            return _PREDICTION_METRICS[self.scoring]
        if self.scoring == "f1":
            return lambda yt, yp: metrics.f1_score(yt, yp, pos_label=positive)
        raise ValueError(f"Unsupported scoring: {self.scoring}")

    def fit(self, X, y, *, groups=None):
        y_arr = np.asarray(y)
        classes, _ = self._labels(y_arr)
        if not isinstance(self.store_cv_results, (bool, np.bool_)):
            raise ValueError("store_cv_results must be a boolean")
        x = _search_input(X, y_arr)
        if isinstance(self.cv, str) and self.cv == "prefit":
            if self.refit:
                raise ValueError("When cv='prefit', refit cannot be True.")
            if groups is not None:
                raise ValueError("groups requires a cv splitter with a split method")
            if not hasattr(self.estimator, "classes_"):
                raise _not_fitted()
            known = np.asarray(self.estimator.classes_)
            if known.shape != (2,) or not classes.size or not np.isin(classes, known).all():
                raise ValueError("Expected holdout labels from the fitted binary classifier")
            classes = known
            splits = [(None, slice(None))]
        else:
            if len(classes) != 2:
                raise ValueError("TunedThresholdClassifierCV supports binary classification only")
            x, splits = _search_splits(self.cv, x, y_arr, classifier=True, groups=groups)
            if not self.refit and len(splits) > 1:
                raise ValueError("When cv has several folds, refit cannot be False.")
        method = self._response_method(self.estimator)
        score_fn = self._score_fn(classes[1])
        custom = callable(self.scoring)
        automatic = isinstance(self.thresholds, numbers.Integral)
        if automatic:
            count = _integer(self.thresholds, "thresholds", 2)
            curves = []
        else:
            grid = np.array(self.thresholds, dtype=np.float64, copy=True)
            if grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all():
                raise ValueError("Expected at least two finite thresholds")
            count = len(grid)
        total = [0] * count if custom else np.zeros(count)

        # Unlike stacking, holdouts may omit rows or reuse them across folds.
        for train, test in splits:
            if train is None:
                m, held_x = self.estimator, x
            else:
                fit_idx, score_idx = _fold_indices(self.estimator, x, train, test)
                m = _fresh_estimator(self.estimator).fit(_take_rows(x, fit_idx), y_arr[train])
                if len(m.classes_) != 2:
                    raise ValueError("Each training fold must contain both classes")
                held_x = _take_rows(x, score_idx)
            response = self._cutoff_scores(m, held_x, method)
            if automatic:
                grid = _cutoff_grid(response.min(), response.max(), count)
            held_out = y_arr[test]
            scores = np.empty(count)
            if custom:
                response = response.copy()
            for i, t in enumerate(grid):
                predicted = np.where(response >= t, m.classes_[1], m.classes_[0])
                value = score_fn(held_out.copy() if custom else held_out, predicted)
                if custom and (np.ndim(value) or not math.isfinite(value)):
                    raise ValueError("Expected one finite validation score per threshold")
                # A callback can return the same scalar buffer on every call.
                scores[i] = value
            if automatic:
                curves.append((grid, scores))
            else:
                # Explicit cutoffs are already aligned. Interpolating them
                # would assume increasing order and corrupt descending grids.
                _add_cutoff_scores(total, scores)

        if automatic:
            grid = _cutoff_grid(min(g[0] for g, _ in curves), max(g[-1] for g, _ in curves), count)
            for knots, scores in curves:
                _add_cutoff_scores(total, _interpolate_cutoffs(grid, knots, scores))
        if custom:
            divisor = len(splits) * _CUTOFF_SCALE
            mean = np.fromiter((value / divisor for value in total), float, count=count)
        else:
            mean = total / len(splits)
        best = np.argmax(mean)
        results = {"thresholds": grid.copy(), "scores": mean} if self.store_cv_results else None
        self.estimator_ = _fresh_estimator(self.estimator).fit(x, y_arr) if self.refit else m
        # A learned cutoff is meaningful only on the scale used to tune it.
        self._fitted_response = method
        self.best_threshold_ = float(grid[best])
        self.best_score_ = float(mean[best])
        if results is None:
            self.__dict__.pop("cv_results_", None)
        else:
            self.cv_results_ = results
        return self

    def predict(self, X):
        pos_score = self._cutoff_scores(self._delegate, X, self._fitted_response)
        return np.where(pos_score >= self.best_threshold_, self.classes_[1], self.classes_[0])
