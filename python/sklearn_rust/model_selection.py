"""Model selection, hyperparameter search, and decision threshold tuning."""
import itertools
import math
import numbers
import operator
import warnings
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from time import perf_counter
from typing import Any, Generic, Protocol, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _Classifier, _class_target, _csr_rows, _Estimator, _estimator_type_of,
                    _fresh_estimator, _integer, _label_array, _label_pair, _not_fitted,
                    _same_labels, _seed, _tags_of)
from ._row_types import _Rows
from ._search_params import _row_count, _SearchParams, _take_rows
from .frozen import _isolate_frozen
from .pipeline import _pairwise_input_of


def _stratified_test_folds(y, k, *, rng=None):
    # Group rows once. A stable sort puts the first occurrence of each
    # class at the head of its run, even when label order differs.
    rows = np.argsort(y, kind="stable")
    ranked = y[rows]
    bounds = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1, len(rows)]
    counts = np.diff(bounds)
    if np.all(counts < k):
        raise ValueError(f"n_splits={k} cannot be greater than the number of members in each class.")
    if counts.min() < k:
        warnings.warn(
            f"The least populated class in y has only {counts.min()} members, which is less than n_splits={k}.",
            UserWarning,
        )
    # Visit runs by first occurrence. Deal cyclically across class
    # boundaries, sorting the IDs within each run before any shuffle.
    # Only this class's allocation is needed, not a k-by-classes table.
    folds = np.empty(len(rows), dtype=np.intp)
    offset = 0
    for c in np.argsort(rows[bounds[:-1]]):
        indices = rows[bounds[c]:bounds[c + 1]]
        assigned = np.arange(offset, offset + len(indices), dtype=np.intp)
        assigned %= k
        assigned.sort()
        if rng is not None:
            rng.shuffle(assigned)
        folds[indices] = assigned
        offset += len(indices)
    return folds


class _StratifiedFolds(Sequence):
    """Replay automatic folds from one immutable validation ID per row."""

    def __init__(self, y, count):
        # Every position is assigned, so the largest ID is count - 1.
        # In particular, 256 folds still fit in one byte per row.
        self._ids = _stratified_test_folds(y, count).astype(np.min_scalar_type(count - 1))
        self._ids.flags.writeable = False
        self._count = count

    @property
    def index_bytes(self):
        return self._ids.nbytes

    def __len__(self):
        return self._count

    def training_mask(self, fold):
        return self._ids != fold

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        fold = operator.index(index)
        if fold < 0:
            fold += self._count
        if not 0 <= fold < self._count:
            raise IndexError("fold index out of range")
        train = self.training_mask(fold)
        # Each consumer owns both arrays, including concurrent stack members.
        return np.flatnonzero(train), np.flatnonzero(~train)


def _kfold_splits(n, cv, y=None, stratified=False):
    k = _integer(cv, "cv", 2)
    if k > n:
        raise ValueError(
            f"Cannot have number of splits n_splits={k} greater than the number of samples: n_samples={n}."
        )
    if stratified and y is not None:
        y = _label_array(y)
        if _class_target(y):
            if y.size != n:
                raise ValueError("Expected one target per row")
            return _StratifiedFolds(y.ravel(), k)
    # Each candidate gets a new traversal; no training arrays live in the plan.
    return _native.PlainFolds(n, k)


def _split_source(cv, x, y, groups):
    """Call a splitter only once with the original feature and target representations."""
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


def _split_pairs(cv, x, y, groups, *, native=False):
    for pair in _split_source(cv, x, y, groups):
        try:
            # Unpacking an iterator requests a third item to check its length.
            # Either that call or the second yield can overwrite a previous
            # side. Copy at each yield, before advancing even the inner iterator.
            # For ordinary containers only, Splits can borrow both sides until
            # it copies them into Rust, before requesting the next pair.
            if not native or type(pair) not in (tuple, list, np.ndarray):
                pair = (np.array(rows, copy=True) for rows in pair)
            train, test = pair
        except (ValueError, TypeError) as exc:
            raise ValueError("Expected (train, test) index pairs") from exc
        yield train, test


def _cv_splits(cv, x, y=None, classifier=False, *, groups=None, class_codes=None):
    """Reuse external folds across fits without retaining the splitter's buffers."""
    if cv is None:
        cv = 5
    if isinstance(cv, numbers.Integral) and groups is None:
        n = x.shape[0] if hasattr(x, "shape") else len(x)
        # Class-only wrappers already established a discrete vocabulary.
        # Searches and selectors must instead infer the route on raw y.
        if class_codes is not None:
            return _kfold_splits(n, cv, y=class_codes, stratified=True)
        return _kfold_splits(n, cv, y=y, stratified=classifier)
    return list(_checked_pairs(cv, x, y, groups))


def _checked_pairs(cv, x, y, groups):
    """Yield each owned external pair as soon as both sides pass the row checks."""
    n = x.shape[0] if hasattr(x, "shape") else len(x)

    def checked(rows):
        # The snapshot preserves compact masks and narrow indices.
        if rows.dtype.kind == "b" and rows.shape == (n,) and rows.any():
            return rows
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size:
            raise ValueError("Expected nonempty integer row indices or one boolean per row")
        if rows.min() < 0 or rows.max() >= n:
            raise ValueError("Split indices out of range")
        return rows

    empty = True
    for a, b in _split_pairs(cv, x, y, groups):
        empty = False
        yield checked(a), checked(b)
    if empty:
        raise ValueError("Expected at least one validation split")


def _row_indices(rows, n):
    rows = np.asarray(rows)
    if rows.dtype.kind == "b" and rows.shape == (n,):
        rows = np.flatnonzero(rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size:
        raise ValueError("Expected nonempty integer row indices or one boolean per row")
    # Common splitter output is signed intp. A view avoids an extra copy;
    # negative indices become out of range in the native bounds check.
    if rows.dtype == np.intp and rows.flags.aligned:
        return rows.view(np.uintp)
    if rows.dtype.itemsize > np.dtype(np.uintp).itemsize and (rows.min() < 0 or rows.max() >= n):
        raise ValueError("Split indices out of range")
    # An offset byte buffer is valid NumPy input but not an aligned Rust view.
    return rows.astype(np.uintp, copy=not rows.flags.aligned)


def _cv_value(value):
    # Even a scalar option (e.g. a tolerance) can be a writable NumPy
    # view. Preserve its type for the native argument checks.
    return value.copy(order="K") if isinstance(value, np.ndarray) else value


def _native_cv(cv, x, y, groups, *buffers, default=5):
    """Return the plan and solver arrays as they were before splitting.

    Native Input already owns its dense or CSR data. NumPy responses,
    weights and raw covariance inputs may still be views of caller storage.
    Only external plans run Python between conversion and the native fit.
    """
    if cv is None:
        cv = default
    if groups is None:
        if cv is None:
            return None, *buffers  # Ridge leave-one-out
        if isinstance(cv, numbers.Integral):
            return _integer(cv, "cv", 2), *buffers
    owned = tuple(_cv_value(a) for a in buffers)
    pairs = _split_pairs(cv, x, y, groups, native=True)
    n = x.shape[0] if hasattr(x, "shape") else len(x)
    plan = _native.Splits((_row_indices(a, n), _row_indices(b, n)) for a, b in pairs)
    return plan, *owned


def _parameter_dtype(entries):
    """Use a numeric column only for like scalar settings with a lossless type."""
    first = entries[0][1]
    kind = type(first)
    if any(type(value) is not kind for _, value in entries):
        # Even 1 and 1.0 can mean a count and a fraction respectively.
        return object
    if kind is int:
        # Inference can choose float64 for Python ints spanning both ranges.
        if all(-(2**63) <= value < 2**63 for _, value in entries):
            return np.int64
        if all(0 <= value < 2**64 for _, value in entries):
            return np.uint64
        return object
    if kind in (bool, float, complex):
        return kind
    if isinstance(first, np.generic) and first.dtype.kind in "biufc" and first.dtype.type is kind:
        return first.dtype
    # A string, array (even 0-D), sequence or estimator is one opaque cell.
    return object


def _parameter_columns(candidates):
    """A missing key in one grid is a mask, not that estimator's default."""
    columns = {}
    for i, params in enumerate(candidates):
        for key, value in params.items():
            columns.setdefault(key, []).append((i, value))
    for key, entries in columns.items():
        # Write the payload and presence bit separately. Assigning through
        # MaskedArray would consume a supplied setting's own mask.
        data = np.empty(len(candidates), dtype=_parameter_dtype(entries))
        missing = np.ones(len(candidates), dtype=bool)
        for i, value in entries:
            data[i] = value
            missing[i] = False
        yield f"param_{key}", np.ma.MaskedArray(data, mask=missing, copy=False)


def _search_ranks(scores):
    # Equal scores share the first position of the tie. NaNs sort last
    # and form one group even when every candidate has undefined scores.
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    first = np.r_[True, (ranked[1:] != ranked[:-1])
                  & ~(np.isnan(ranked[1:]) & np.isnan(ranked[:-1]))]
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


def _search_splits(cv, x, y, *, classifier=False, groups, class_codes=None):
    """Give the splitter the original sparse format, then slice CSR rows across fits."""
    splits = _cv_splits(cv, x, y, classifier=classifier, groups=groups, class_codes=class_codes)
    return (_csr_rows(x) if hasattr(x, "tocsr") else x), splits


def _with_target(method, x, y, params=None):
    """An unsupervised fit or score may only take X."""
    if not params:
        return method(x) if y is None else method(x, y)
    return method(x, **params) if y is None else method(x, y, **params)


def _fold_indices(est, x, train, test):
    if not _pairwise_input_of(est):
        return train, test
    return _pairwise_indices(x, train, test)


def _pairwise_indices(x, train, test):
    """Pairwise columns identify training samples in the same order as the targets."""
    if isinstance(x, (list, tuple)):
        square = all(_row_count(row) == len(x) for row in x)
    else:
        square = x.ndim == 2 and x.shape[0] == x.shape[1]
    if not square:
        raise ValueError("Expected a square pairwise matrix")
    return np.ix_(train, train), np.ix_(test, train)


def _fit_score(est, x, y, train, test, routed):
    start = perf_counter()
    fit_idx, score_idx = _fold_indices(est, x, train, test)
    _with_target(est.fit, _take_rows(x, fit_idx), _take_rows(y, train), routed.fit(train))
    # Count both row selections in fit time, but gather validation rows
    # after fit so the two feature copies do not have to coexist.
    x_test, y_test = _take_rows(x, score_idx), _take_rows(y, test)
    score_params = routed.score(test)
    fitted = perf_counter()
    score = float(_with_target(est.score, x_test, y_test, score_params))
    return score, fitted - start, perf_counter() - fitted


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
        model = _fresh_estimator(self.estimator, _isolate_frozen)
        return model.set_params(**_fresh_estimator(params, _isolate_frozen))

    def _evaluate(self, x, y, candidates, splits, routed):
        scores = np.empty((len(candidates), len(splits)))
        # Only scores need a column per fold. Reuse timing storage per row.
        times = np.empty((2, len(splits)))
        means = np.empty((2, len(candidates)))
        stds = np.empty_like(means)
        for i, params in enumerate(candidates):
            for j, (train, test) in enumerate(splits):
                scores[i, j], times[0, j], times[1, j] = _fit_score(
                    self._candidate(params), x, y, train, test, routed)
            means[:, i] = times.mean(axis=1)
            stds[:, i] = times.std(axis=1)
        results = dict(_parameter_columns(candidates))
        results["params"] = candidates
        for i, key in enumerate(("fit_time", "score_time")):
            results[f"mean_{key}"] = means[i]
            results[f"std_{key}"] = stds[i]
        for j, values in enumerate(scores.T):
            results[f"split{j}_test_score"] = values
        average = scores.mean(axis=1)
        if not np.isfinite(average).all():
            warnings.warn(f"One or more of the test scores are non-finite: {average}",
                          UserWarning, stacklevel=4)
        results["mean_test_score"] = average
        results["std_test_score"] = scores.std(axis=1)
        results["rank_test_score"] = _search_ranks(average)
        return results, len(splits)

    def _run_search(self, X, y, candidates, groups, fit_params):
        classifier = self._estimator_type == "classifier"
        y = None if y is None else _indexable(y)
        x = _search_input(X, y)
        routed = _SearchParams(self.estimator, fit_params, _row_count(x))
        params = list(candidates)
        if not params:
            raise ValueError("Expected at least one candidate")
        x, splits = _search_splits(self.cv, x, y, classifier=classifier, groups=groups)
        results, count = self._evaluate(x, y, params, splits, routed)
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
        return _with_target(getattr(self._refitted(), "score"), X, y)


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
    """Exhaustive search over specified parameter values for an estimator."""
    _params = ("estimator", "param_grid", "cv", "refit")

    def __init__(self, estimator: _Model, param_grid: _Space, *, cv: Any = None, refit: bool = True):
        self.estimator = estimator
        self.param_grid = param_grid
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
            # The next key may use the same distribution and scratch array.
            # Capture each draw before advancing; finite choices are templates.
            yield {k: _fresh_estimator(v.rvs(random_state=rng), _isolate_frozen) if hasattr(v, "rvs")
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
    """Sample finite grid positions once each, or draw with replacement if any value has ``rvs``."""
    _params = ("estimator", "param_distributions", "n_iter", "cv", "refit", "random_state")

    def __init__(self, estimator: _Model, param_distributions: _Space, *,
                 n_iter: int | np.integer[Any] = 10, cv: Any = None, refit: bool = True,
                 random_state: int | np.integer[Any] | np.random.RandomState | None = None):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.cv = cv
        self.refit = refit
        self.random_state = random_state

    def fit(self: _Random, X: _Rows, y: ArrayLike | None = None, *,
            groups: ArrayLike | None = None, **fit_params: Any) -> _Random:
        """Split row-aligned fit arguments with X. Pass groups only to the splitter."""
        candidates = _parameter_samples(self.param_distributions, _integer(self.n_iter, "n_iter", 1),
                                        self.random_state)
        return self._run_search(X, y, candidates, groups, fit_params)


def _threshold_column(fitted, classes):
    """Find the position of classes[1] and check its opposite, in either order."""
    if _same_labels(fitted, classes):
        return 1
    if _same_labels(fitted, classes[::-1]):
        return 0
    raise ValueError("Expected both fitted classes to match the binary target labels")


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
        return _label_array(self._delegate.classes_)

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
    def _scores(model, X, method, pos):
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        values = np.asarray(getattr(model, method)(X))
        if values.dtype.kind not in "biuf":
            raise ValueError("Expected real classifier responses")
        if method == "predict_proba":
            if values.shape != (rows, 2):
                raise ValueError("Expected two probability responses per row")
            values = values[:, pos]
        # Compare on the grid's scale in both fit and predict. With float32
        # responses NumPy can round a Python float cutoff down to a tie.
        scores = _array(values)
        if scores.shape != (rows,) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite positive-class response per row")
        return -scores if method == "decision_function" and pos == 0 else scores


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
        if classes.shape != (2,) or classes[0] == classes[1]:
            raise ValueError("FixedThresholdClassifier supports binary classification only")
        if self.pos_label is None:
            return 1
        labels, positive = _label_pair(classes, _label_array(self.pos_label))
        matches = np.flatnonzero(labels == positive)
        if positive.ndim or len(matches) != 1:
            raise ValueError(f"pos_label={self.pos_label!r} is not a valid label: {classes.tolist()!r}")
        return int(matches[0])

    def _rule(self, model):
        method = self._response_method(model)
        if self.threshold == "auto":
            return method, 0.5 if method == "predict_proba" else 0.
        if not isinstance(self.threshold, numbers.Real) or not math.isfinite(self.threshold):
            raise ValueError("Expected a finite real threshold or 'auto'")
        return method, self.threshold

    def fit(self, X, y, **fit_params):
        classes, _ = self._labels(y)
        self._positive(classes)
        model = _fresh_estimator(self.estimator).fit(X, y, **fit_params)
        _, threshold = self._rule(model)
        fitted = _label_array(model.classes_)
        _threshold_column(fitted, classes)
        positive = self._positive(fitted)
        self.estimator_ = model
        self.pos_label_ = fitted[positive]
        self.best_threshold_ = threshold
        return self

    def predict(self, X):
        if not hasattr(self, "classes_"):
            raise _not_fitted()
        classes = self.classes_.copy()
        pos = self._positive(classes)
        method, threshold = self._rule(self._delegate)
        scores = self._scores(self._delegate, X, method, pos)
        return classes[np.where(scores >= threshold, pos, 1 - pos)]


def _score_cutoffs(score, grid, actual, response, fitted, pos):
    # A scorer can mutate its inputs, call the classifier again (overwriting
    # its work buffer), or return a view of the same scalar on every call.
    response = response.copy()
    scores = np.empty_like(grid)
    for i, t in enumerate(grid):
        # Choosing between two scalar labels directly can promote wide IDs.
        predicted = fitted[np.where(response >= t, pos, 1 - pos)]
        value = score(actual.copy(), predicted)
        if np.ndim(value) or not math.isfinite(value):
            raise ValueError("Expected one finite validation score per threshold")
        scores[i] = value
    return scores


def _cutoff_counts(metric, grid, positive, response):
    """Score all cutoffs from two sorted response lists, in caller order."""
    neg, pos = response[~positive], response[positive]
    neg.sort()
    pos.sort()
    # Only scores strictly below the cutoff are predicted negative. A
    # response equal to the cutoff stays positive, including an entire tie.
    tn = neg.searchsorted(grid, side="left")
    tp = pos.size - pos.searchsorted(grid, side="left")
    if metric == "f1":
        predicted = tp + (neg.size - tn)
        return 2. * tp / np.maximum(pos.size + predicted, 1)
    if metric == "balanced_accuracy" and neg.size and pos.size:
        return (tn / neg.size + tp / pos.size) / 2.
    # With just one supported class its recall is also the accuracy.
    return (tn + tp) / response.size


def _cutoff_grid(lo, hi, count):
    if math.isfinite(float(hi) - float(lo)):
        # Even a finite span can overflow at step * (count - 1). NumPy
        # replaces this last location with the supplied endpoint.
        with np.errstate(over="ignore", under="ignore"):
            if np.isclose(lo, hi):
                raise ValueError("Cannot optimize the decision threshold with constant predictions")
            return np.linspace(lo, hi, count)
    # Opposite finite margins can have an unrepresentable difference.
    # Round each location only after adding the offset to the start.
    start = Fraction(float(lo))
    step = (Fraction(float(hi)) - start) / (count - 1)
    return np.fromiter((start + i * step for i in range(count)), float, count=count)


def _interpolate_cutoffs(grid, knots, scores):
    """Extend the end scores and interpolate between distinct neighbors."""
    if np.array_equal(grid, knots) and np.all(knots[1:] > knots[:-1]):
        return scores
    # np.interp can silently use a zero slope from overflow in dx or
    # underflow in dy/dx. Check the intermediate arithmetic as well.
    try:
        with np.errstate(all="raise"):
            np.divide(np.diff(scores), np.diff(knots))
            values = np.interp(grid, knots, scores)
        if np.isfinite(values).all():
            return values
    except FloatingPointError:
        pass

    values = np.empty_like(grid)
    for i, j in enumerate(knots.searchsorted(grid, side="right")):
        if j == 0:
            values[i] = scores[0]
        elif j == len(knots) or grid[i] == knots[j - 1]:
            values[i] = scores[j - 1]
        else:
            a, b = map(Fraction, knots[j - 1:j + 1])
            x, y = map(Fraction, scores[j - 1:j + 1])
            values[i] = x + (y - x) * (Fraction(grid[i]) - a) / (b - a)
    return values


class _CutoffMean:
    """One running total per cutoff, after any fold interpolation."""
    # Every finite binary64 score is an integral multiple of 2**-1074.
    _unit = 1 << 1074

    def __init__(self, count, custom):
        self._total = [0] * count if custom else np.zeros(count)

    def add(self, scores):
        if isinstance(self._total, np.ndarray):
            # Built-in classification scores are bounded by zero and one.
            self._total += scores
        else:
            # Callbacks can return arbitrary signed scores. Keep even a
            # subnormal contribution through overflow and cancellation,
            # without storing every fold or calling a scorer twice.
            for i, value in enumerate(scores):
                num, den = value.as_integer_ratio()
                self._total[i] += num * (self._unit // den)

    def mean(self, folds):
        if isinstance(self._total, np.ndarray):
            return self._total / folds
        divisor = folds * self._unit
        return np.fromiter((v / divisor for v in self._total), float, count=len(self._total))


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

    def fit(self, X, y, *, groups=None):
        y_arr = _label_array(y)
        classes, codes = self._labels(y_arr)
        base, cv, refit, store = self.estimator, self.cv, self.refit, self.store_cv_results
        scoring = self.scoring
        if not callable(scoring) and scoring not in ("accuracy", "balanced_accuracy", "f1"):
            raise ValueError(f"Unsupported scoring: {scoring}")
        if not isinstance(store, (bool, np.bool_)):
            raise ValueError("store_cv_results must be a boolean")
        x = _search_input(X, y_arr)
        prefit = isinstance(cv, str) and cv == "prefit"
        if prefit:
            if refit:
                raise ValueError("When cv='prefit', refit cannot be True.")
            if groups is not None:
                raise ValueError("groups requires a cv splitter with a split method")
            if not hasattr(base, "classes_"):
                raise _not_fitted()
            known = _label_array(base.classes_).copy()
            observed, labels = _label_pair(classes, known)
            if (known.shape != (2,) or known[0] == known[1] or not classes.size
                    or not np.isin(observed, labels).all()):
                raise ValueError("Expected holdout labels from the fitted binary classifier")
            # The holdout may contain only one label or list both in a
            # different order. The prefit model defines the positive key.
            positive = (observed == labels[1])[codes]
            classes = known
        else:
            if len(classes) != 2:
                raise ValueError("TunedThresholdClassifierCV supports binary classification only")
            positive = codes == 1
        method = self._response_method(base)
        automatic = isinstance(self.thresholds, numbers.Integral)
        if automatic:
            count = _integer(self.thresholds, "thresholds", 2)
            curves = []
        else:
            grid = np.array(self.thresholds, dtype=np.float64, copy=True)
            if grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all():
                raise ValueError("Expected at least two finite thresholds")
            count = len(grid)
        total = _CutoffMean(count, callable(scoring))

        # Capture the whole plan before advancing a user-supplied splitter.
        if prefit:
            splits = [(None, slice(None))]
        else:
            x, splits = _search_splits(cv, x, y_arr, class_codes=codes, groups=groups)
            if not refit and len(splits) > 1:
                raise ValueError("When cv has several folds, refit cannot be False.")

        # Unlike stacking, holdouts may omit rows or reuse them across folds.
        for train, test in splits:
            if train is None:
                m, held_x = base, x
            else:
                fit_idx, score_idx = _fold_indices(base, x, train, test)
                m = _fresh_estimator(base).fit(_take_rows(x, fit_idx), y_arr[train])
                held_x = _take_rows(x, score_idx)
            fitted = _label_array(m.classes_).copy()
            pos = _threshold_column(fitted, classes)
            response = self._scores(m, held_x, method, pos)
            if automatic:
                grid = _cutoff_grid(response.min(), response.max(), count)
            if callable(scoring):
                scores = _score_cutoffs(scoring, grid, y_arr[test], response, fitted, pos)
            else:
                scores = _cutoff_counts(scoring, grid, positive[test], response)
            if automatic:
                curves.append((grid, scores))
            else:
                # Explicit cutoffs are already aligned. Interpolating them
                # would assume increasing order and corrupt descending grids.
                total.add(scores)

        if automatic:
            grid = _cutoff_grid(min(g[0] for g, _ in curves), max(g[-1] for g, _ in curves), count)
            for knots, scores in curves:
                total.add(_interpolate_cutoffs(grid, knots, scores))
        mean = total.mean(len(splits))
        best = np.argmax(mean)
        results = {"thresholds": grid, "scores": mean} if store else None
        model = _fresh_estimator(base).fit(x, y_arr) if refit else m
        _threshold_column(_label_array(model.classes_), classes)
        self.estimator_ = model
        # A learned cutoff is meaningful only on the scale used to tune it.
        self._fitted_response = method
        self._fitted_classes = classes
        self.best_threshold_ = float(grid[best])
        self.best_score_ = float(mean[best])
        if results is None:
            self.__dict__.pop("cv_results_", None)
        else:
            self.cv_results_ = results
        return self

    def predict(self, X):
        fitted = self.classes_.copy()
        pos = _threshold_column(fitted, self._fitted_classes)
        scores = self._scores(self._delegate, X, self._fitted_response, pos)
        return fitted[np.where(scores >= self.best_threshold_, pos, 1 - pos)]
