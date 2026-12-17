"""Member validation and ordered work across independent estimators."""
from numbers import Integral
import os
from time import perf_counter

import numpy as np

from ._base import _fresh_estimator, _input_names, _not_fitted, _tags_of, _Transformer
from .frozen import _isolate_frozen


def _member_jobs(n_jobs):
    jobs = 1 if n_jobs is None else n_jobs
    if not isinstance(jobs, Integral) or jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer or None")
    jobs = int(jobs)  # CPU arithmetic can exceed a NumPy scalar's range.
    if jobs < 0:
        jobs = max(1, (os.cpu_count() or 1) + 1 + jobs)
    return jobs


def _ordered_map(function, items, n_jobs, *, count=None):
    """Bound concurrent calls and collect results in input order."""
    jobs = min(_member_jobs(n_jobs), len(items) if count is None else count)
    if jobs <= 1:
        return [function(item) for item in items]
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    # Executor.map eagerly queues the entire iterable on Python 3.10.
    # Keep one extra job per worker ready, even for a quadratic stream of pairs.
    results = []
    pending = deque()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for item in items:
            if len(pending) == 2 * jobs:
                results.append(pending.popleft().result())
            pending.append(pool.submit(function, item))
        while pending:
            results.append(pending.popleft().result())
    return results


def _fresh_member(estimator):
    # A later template edit must not retarget an already fitted member
    # or change the meaning of its saved response columns.
    return _fresh_estimator(estimator, _isolate_frozen)


class _NamedEstimators(dict):
    """Support both mapping and attribute lookup without importing sklearn."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class _EnsembleMembers(_Transformer):
    @property
    def named_estimators(self):
        return _NamedEstimators(self.estimators)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        try:
            inputs = [_tags_of(est).input_tags for _, est in self.estimators if est != "drop"]
        except (AttributeError, TypeError, ValueError):
            return tags  # Invalid member configurations are diagnosed at fit.
        tags.input_tags.sparse = all(t.sparse for t in inputs)
        tags.input_tags.allow_nan = all(t.allow_nan for t in inputs)
        return tags

    def _validate_members(self):
        if not isinstance(self.estimators, (list, tuple)) or not self.estimators:
            raise ValueError("Expected a nonempty list of (name, estimator) pairs")
        active = []
        names = set()
        for item in self.estimators:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Expected a (name, estimator) pair")
            name, est = item
            if not isinstance(name, str) or "__" in name or name in names or name in self._params:
                raise ValueError(f"Duplicate or invalid estimator name: {name!r}")
            names.add(name)
            if est != "drop":
                active.append((name, est))
        if not active:
            raise ValueError("At least one estimator must be active")
        return active

    def _map_members(self, active, train, label):
        def run(item):
            start = perf_counter()
            result = train(*item)
            if self.verbose:
                print(f"[{label}] {item[0]}: {perf_counter() - start:.3f}s")
            return result

        return _ordered_map(run, active, self.n_jobs)

    def _store_members(self, active, fitted):
        named = self.named_estimators
        names = None
        for (name, _), model in zip(active, fitted):
            named[name] = model
            names = getattr(model, "feature_names_in_", names)
        self.estimators_, self.named_estimators_ = list(fitted), named
        if names is None:
            self.__dict__.pop("feature_names_in_", None)
        else:
            self.feature_names_in_ = names

    def _member_inputs(self, input_features):
        fitted = getattr(self, "feature_names_in_", None)
        if fitted is not None:
            if input_features is not None and not np.array_equal(input_features, fitted):
                raise ValueError("input_features does not match feature_names_in_")
            input_features = fitted
        return _input_names(self.n_features_in_, input_features)

    def _members(self):
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        return self.estimators_
