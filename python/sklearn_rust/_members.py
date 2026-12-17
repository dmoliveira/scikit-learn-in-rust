"""Private branch and member inputs, cloning and bounded ensemble training."""
from copy import deepcopy
from numbers import Integral
import os
from time import perf_counter

import numpy as np

from ._base import (_class_positions, _fresh_estimator, _input_names, _label_array, _not_fitted,
                    _tags_of, _Transformer)
from .frozen import _isolate_frozen


def _is_drop(est):
    return isinstance(est, str) and est == "drop"


def _member_input(value):
    """Give in-place pipelines a private batch, preserving sparse and named inputs."""
    if isinstance(value, np.ndarray):
        return value.copy(order="K")
    if isinstance(value, (list, tuple, dict)):
        return deepcopy(value)
    return value.copy() if hasattr(value, "copy") else value


def _fresh_member(estimator):
    # A later template edit must not retarget an already fitted member
    # or change the meaning of its saved response columns.
    return _fresh_estimator(estimator, _isolate_frozen)


def _fit_member(estimator, x, y, sample_weight=None):
    params = {} if sample_weight is None else {"sample_weight": _member_input(sample_weight)}
    return _fresh_member(estimator).fit(_member_input(x), _member_input(y), **params)


def _original_labels(model, classes):
    """Resolve a frozen output once, before seeing any prediction batch."""
    from .pipeline import _frozen_output

    if classes is None or not _frozen_output(model):
        return False
    # A model frozen outside the ensemble usually returns original labels.
    # A previously fitted ensemble member can instead return codes. Require
    # a full permutation: one hard prediction may belong to both domains.
    reported = _label_array(getattr(model, "classes_", None))
    try:
        _class_positions(reported, classes)
    except ValueError:
        _class_positions(reported, np.arange(len(classes)))
        return False
    return True


class _NamedEstimators(dict):
    """Support both mapping and attribute lookup without importing sklearn."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class _EnsembleMembers(_Transformer):
    _named_collection = "estimators"

    @property
    def named_estimators(self):
        return _NamedEstimators(self.estimators)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        try:
            inputs = [_tags_of(est).input_tags for _, est in self.estimators if not _is_drop(est)]
        except (AttributeError, TypeError, ValueError):
            return tags  # Invalid member configurations are diagnosed at fit.
        tags.input_tags.sparse = all(t.sparse for t in inputs)
        tags.input_tags.allow_nan = all(t.allow_nan for t in inputs)
        return tags

    def _validate_members(self):
        if not isinstance(self.estimators, (list, tuple)) or not self.estimators:
            raise ValueError("Expected a nonempty list of (name, estimator) pairs")
        # Keep the validated slots, including drops. A member or splitter
        # callback can change the caller's list before the fit finishes.
        named = _NamedEstimators()
        active = []
        for item in self.estimators:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Expected a (name, estimator) pair")
            name, est = item
            if not isinstance(name, str) or "__" in name or name in named or name in self._params:
                raise ValueError(f"Duplicate or invalid estimator name: {name!r}")
            named[name] = est
            if not _is_drop(est):
                active.append((name, est))
        if not active:
            raise ValueError("At least one estimator must be active")
        return named, active

    def _map_members(self, active, train, label):
        jobs = 1 if self.n_jobs is None else self.n_jobs
        if not isinstance(jobs, Integral) or jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer or None")
        jobs = int(jobs)  # CPU arithmetic can exceed a NumPy scalar's range.
        if jobs < 0:
            jobs = max(1, (os.cpu_count() or 1) + 1 + jobs)

        def run(item):
            start = perf_counter()
            try:
                result = train(*item)
            except StopIteration as exc:
                # A callback failure must not terminate the result iterator.
                raise RuntimeError(f"Estimator {item[0]!r} raised StopIteration") from exc
            if self.verbose:
                print(f"[{label}] {item[0]}: {perf_counter() - start:.3f}s")
            return result

        # Native fits release the GIL. Map preserves declaration order even
        # when the slowest member finishes last. Commit only after all succeed.
        if jobs == 1 or len(active) == 1:
            return [run(item) for item in active]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(jobs, len(active))) as pool:
            return list(pool.map(run, active))

    def _store_members(self, named, active, fitted):
        names = None
        for (name, _), model in zip(active, fitted, strict=True):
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
