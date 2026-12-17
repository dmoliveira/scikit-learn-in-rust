"""Pipeline and FeatureUnion estimators."""
import copy
from numbers import Integral, Real
import sys
from typing import Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._base import (_checked_steps, _Estimator, _estimator_type_of, _feature_block, _fit_transform,
                    _input_names, _not_fitted, _parameter_parts,
                    _stack_blocks, _stack_names, _tags_of, _Transformer, _transform_names,
                    _wrapped_is_fitted)
from ._members import _fresh_member, _member_input
from .frozen import _frozen
from ._sparse import logical_entries


_PipelineT = TypeVar("_PipelineT", bound="Pipeline")


def _is_pipeline(estimator):
    reference = getattr(sys.modules.get("sklearn.pipeline"), "Pipeline", ())
    return isinstance(estimator, (Pipeline, reference))


def _frozen_output(estimator):
    """Only a frozen final predictor keeps its own fitted vocabulary."""
    while _is_pipeline(estimator) and estimator.steps:
        estimator = estimator.steps[-1][1]
    return _frozen(estimator)


def _first_active(estimator):
    """Find the input consumer even through a nested passthrough pipeline."""
    if not _is_pipeline(estimator):
        return estimator
    for _, step in estimator.steps:
        if step is not None and step != "passthrough":
            active = _first_active(step)
            if active is not None:
                return active
    return None


def _pairwise_input_of(estimator: Any) -> bool:
    """Do the columns refer to the rows being split for this fit?"""
    step = _first_active(estimator)
    if isinstance(step, _Estimator):
        return step._pairwise_input
    # An upstream frozen wrapper forwards its payload's original training
    # tag. Even a square query batch still uses all the external references.
    if _frozen(step) or not hasattr(step, "__sklearn_tags__"):
        return False
    return step.__sklearn_tags__().input_tags.pairwise


def _final_method(method):
    """Expose only supported calls, retaining the method name used by scorers."""
    name = method.__name__

    def get(self):
        if not self.steps:
            raise AttributeError(f"An empty pipeline has no {name}")
        final = self.steps[-1][1]
        if name in ("transform", "fit_transform") and (
            final in (None, "passthrough") or hasattr(final, "transform")
        ):
            # Without a combined call we can fit, then transform.
            return method.__get__(self)
        if not hasattr(final, name):
            raise AttributeError(f"The final estimator has no {name}")
        return method.__get__(self)

    return property(get, doc=method.__doc__)


class Pipeline(_Estimator):
    """Apply transforms and a final estimator in sequence.

    Pass fit arguments to a named step, e.g. ``ridge__sample_weight=w``.
    A separate ``score(..., sample_weight=v)`` weights only the final score.
    """
    _params = ("steps",)
    _named_collection = "steps"

    def __init__(self, steps):
        self.steps = steps

    @property
    def _estimator_type(self):
        return _estimator_type_of(self.steps[-1][1]) if self.steps else None

    @property
    def _pairwise_input(self):
        return _pairwise_input_of(self)

    @property
    def _removes_nan(self):
        return any(getattr(step, "_removes_nan", False) for _, step in self.steps)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        steps = [step for _, step in self.steps if step is not None and step != "passthrough"]
        inputs = [_tags_of(step).input_tags for step in steps]
        tags.input_tags.sparse = all(t.sparse for t in inputs)
        if inputs:
            # The vectorizer consumes documents even if its output is CSR.
            tags.input_tags.string = inputs[0].string
            tags.input_tags.dict = inputs[0].dict
            tags.input_tags.two_d_array = inputs[0].two_d_array
            tags.input_tags.three_d_array = inputs[0].three_d_array
            # A scaler can preserve NaNs. Only stop checking at a step that
            # actually removes them, including a nested imputation pipeline.
            for step, capabilities in zip(steps, inputs):
                tags.input_tags.allow_nan = capabilities.allow_nan
                if not capabilities.allow_nan or getattr(step, "_removes_nan", False):
                    break
        final = self.steps[-1][1] if self.steps else None
        if final is not None and final != "passthrough":
            last = _tags_of(final)
            tags.target_tags.multi_output = last.target_tags.multi_output
            tags.transformer_tags = copy.deepcopy(last.transformer_tags)
            tags.classifier_tags = copy.deepcopy(last.classifier_tags)
            tags.regressor_tags = copy.deepcopy(last.regressor_tags)
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        for _, step in reversed(self.steps):
            if step is not None and step != "passthrough":
                return _wrapped_is_fitted(step)
        return True

    @property
    def classes_(self):
        """Labels in the final classifier's probability-column order."""
        if not self.steps:
            raise AttributeError("Empty pipeline has no classes_")
        return self.steps[-1][1].classes_

    # Unlike estimators that use _store, a pipeline delegates its width and cannot set it.
    @property
    def n_features_in_(self) -> int:  # type: ignore[override]
        """Input width before the first transformation."""
        return _first_active(self).n_features_in_

    @property
    def feature_names_in_(self):
        return _first_active(self).feature_names_in_

    @property
    def named_steps(self):
        return dict(self.steps)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Pass each step's output names to the next transformer."""
        names = input_features
        for name, step in self.steps:
            if step is not None and step != "passthrough":
                names = _transform_names(name, step, names)
        if names is None:
            raise ValueError("Provide input_features for an all-passthrough pipeline")
        return np.asarray(names, dtype=object)

    def _route_fit_params(self, fit_params):
        if not self.steps:
            raise ValueError("Cannot fit an empty pipeline")
        steps = dict(_checked_steps(self.steps, self._params))
        routed = {name: {} for name in steps}
        for key, value in fit_params.items():
            name, param = _parameter_parts(key, steps)
            if not param:
                raise ValueError(f"Use step__parameter for fit arguments, got {key!r}")
            if name not in steps or steps[name] in (None, "passthrough"):
                raise ValueError(f"Unknown or disabled step for {key!r}")
            routed[name][param] = value
        # Validate nested destinations before an outer prefix can be refitted.
        for name, params in routed.items():
            if params and isinstance(steps[name], Pipeline):
                steps[name]._route_fit_params(params)
        return routed

    def _fit_transform_steps(self, X, y, fit_params):
        routed = self._route_fit_params(fit_params)
        Xt = X
        for name, step in self.steps[:-1]:
            if step is None or step == "passthrough":
                continue
            Xt = _fit_transform(step, Xt, y, **routed[name])
        return Xt, routed[self.steps[-1][0]]

    def fit(self: _PipelineT, X: Any, y: Any = None, **fit_params: Any) -> _PipelineT:
        Xt, params = self._fit_transform_steps(X, y, fit_params)
        final = self.steps[-1][1]
        if final is not None and final != "passthrough":
            final.fit(Xt, y, **params)
        return self

    def _transform_prefix(self, X):
        Xt = X
        for _, step in self.steps[:-1]:
            if step is None or step == "passthrough":
                continue
            Xt = step.transform(Xt)
        return Xt

    @_final_method
    def predict(self, X):
        return self.steps[-1][1].predict(self._transform_prefix(X))

    @_final_method
    def predict_proba(self, X):
        return self.steps[-1][1].predict_proba(self._transform_prefix(X))

    @_final_method
    def predict_log_proba(self, X):
        return self.steps[-1][1].predict_log_proba(self._transform_prefix(X))

    @_final_method
    def decision_function(self, X):
        return self.steps[-1][1].decision_function(self._transform_prefix(X))

    @_final_method
    def transform(self, X):
        Xt = self._transform_prefix(X)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else final.transform(Xt)

    @_final_method
    def fit_transform(self, X, y=None, **fit_params):
        Xt, params = self._fit_transform_steps(X, y, fit_params)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else _fit_transform(final, Xt, y, **params)

    @_final_method
    def score(self, X, y=None, sample_weight=None):
        params = {} if sample_weight is None else {"sample_weight": sample_weight}
        return self.steps[-1][1].score(self._transform_prefix(X), y, **params)


def _integer_weight(block, weight):
    """Keep the usual product dtype if it fits; never multiply in a wrapping dtype."""
    values = block.data if hasattr(block, "tocsr") else block
    factor = int(weight)
    low, high = int(values.min(initial=0)), int(values.max(initial=0))
    first, last = sorted((low * factor, high * factor))
    dtype = np.result_type(block.dtype, weight)
    if dtype.kind == "b":
        return block * weight
    if (dtype.kind not in "iu" or min(first, factor) < np.iinfo(dtype).min
            or max(last, factor) > np.iinfo(dtype).max):
        dtype = np.dtype(np.int64 if last < 2**63 else np.uint64)
    limits = np.iinfo(dtype)
    if first < limits.min or last > limits.max:
        raise ValueError("Weighted feature exceeds 64-bit integer storage")
    if limits.min <= min(low, factor) and max(high, factor) <= limits.max:
        return block.astype(dtype, copy=False) * dtype.type(factor)
    # An operand may be outside the result type, e.g. uint64(2**63)
    # multiplied by -1. Only the *product* has to fit.
    products = np.fromiter((int(v) * factor for v in values.flat), dtype, values.size)
    if not hasattr(block, "tocsr"):
        return products.reshape(block.shape)
    result = block.copy()
    result.data = products
    return result


class FeatureUnion(_Transformer):
    """Concatenate weighted branches, using CSR when any branch is sparse.

    Inspect ``transformer_list_`` for the independently fitted branches.
    Training fixes each branch's output width, including zero-width outputs.
    """
    _params = ("transformer_list", "transformer_weights", "verbose_feature_names_out")
    _named_collection = "transformer_list"
    verbose_feature_names_out = True

    def __init__(self, transformer_list, *, transformer_weights=None, verbose_feature_names_out=True):
        self.transformer_list = transformer_list
        self.transformer_weights = transformer_weights
        self.verbose_feature_names_out = verbose_feature_names_out

    def _active_branches(self):
        if hasattr(self, "_union_steps"):
            return self._union_steps
        if not hasattr(self, "transformer_list_"):
            raise _not_fitted()
        # Older records stored weights and widths separately.
        return [(name, trans, self._widths[name], self._weights.get(name))
                for name, trans in self.transformer_list_ if name in self._widths]

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Concatenate branch names, prefixing each with its branch by default."""
        blocks = []
        input_features = _member_input(input_features)
        verbose = bool(self.verbose_feature_names_out)
        for name, trans, width, _ in self._active_branches():
            if trans == "passthrough":
                out = _input_names(width, input_features)
            else:
                out = _transform_names(name, trans, _member_input(input_features), width)
            blocks.append((name, out))
        return _stack_names(blocks, verbose)

    @staticmethod
    def _capture(block, weight):
        # A second callback can overwrite the first one's scratch array.
        if weight is None:
            return block.copy()
        if hasattr(block, "tocsr"):
            # Reduce before weighting: separately scaling two cancelling
            # contributions can overflow even when their total is tiny.
            block = logical_entries(block, allow_nan=True).tocsr()
        if block.dtype.kind in "biu" and isinstance(weight, Integral):
            return _integer_weight(block, weight)
        return block * weight

    def _fit(self, X, y, *, combined):
        steps = _checked_steps(self.transformer_list, self._params)
        weights = dict(self.transformer_weights or {})
        if not weights.keys() <= {name for name, _ in steps}:
            raise ValueError("Unknown transformer name in transformer_weights")
        if any(not isinstance(w, Real) for w in weights.values()):
            raise ValueError("Expected a scalar weight per transformer")
        X, y = _member_input(X), _member_input(y)
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        fitted, active, blocks = [], [], []
        input_width = None
        for name, trans in steps:
            if trans in (None, "drop"):
                fitted.append((name, trans))
                continue
            if trans == "passthrough":
                block = _feature_block(X, name, rows)
                if input_width is None:
                    input_width = block.shape[1]
            else:
                trans = _fresh_member(trans)
                branch, target = _member_input(X), _member_input(y)
                if combined:
                    out = _fit_transform(trans, branch, target)
                else:
                    # A supervised fit need not support cross-fitting on
                    # these rows. Measure the fitted transform one at a time.
                    trans.fit(branch, target)
                    out = trans.transform(branch)
                block = _feature_block(out, name, rows)
                if input_width is None:
                    input_width = getattr(trans, "n_features_in_", None)
            fitted.append((name, trans))
            active.append((name, trans, block.shape[1], weights.get(name)))
            if combined:
                blocks.append((name, self._capture(block, weights.get(name))))
        result = _stack_blocks(blocks, rows) if combined else self
        # Text and dictionary inputs may have no original matrix width.
        if input_width is None:
            self.__dict__.pop("n_features_in_", None)
        else:
            self.n_features_in_ = input_width
        self.transformer_list_ = fitted
        self._union_steps = tuple(active)
        return result

    def fit(self, X, y=None):
        return self._fit(X, y, combined=False)

    def transform(self, X):
        X = _member_input(X)
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        blocks = []
        for name, trans, width, weight in self._active_branches():
            out = X if trans == "passthrough" else trans.transform(_member_input(X))
            blocks.append((name, self._capture(_feature_block(out, name, rows, width), weight)))
        return _stack_blocks(blocks, rows)

    def fit_transform(self, X, y=None):
        return self._fit(X, y, combined=True)
