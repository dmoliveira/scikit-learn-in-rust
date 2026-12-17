"""Pipeline and FeatureUnion estimators."""
import copy
from numbers import Integral
from typing import Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._base import (_Estimator, _estimator_type_of, _feature_block, _fit_transform,
                    _input_names, _integer_storage, _not_fitted, _pairwise_input_of, _sparse_branch,
                    _stack_blocks, _stack_names, _tags_of, _Transformer, _transform_names,
                    _wrapped_is_fitted)


_PipelineT = TypeVar("_PipelineT", bound="Pipeline")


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

    def __init__(self, steps):
        self.steps = steps

    @property
    def _estimator_type(self):
        return _estimator_type_of(self.steps[-1][1]) if self.steps else None

    def _first_active(self):
        return next((step for _, step in self.steps if step not in (None, "passthrough")), None)

    @property
    def _pairwise_input(self):
        return _pairwise_input_of(self._first_active())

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
            tags.input_tags.two_d_array = inputs[0].two_d_array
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
        return self._first_active().n_features_in_

    @property
    def feature_names_in_(self):
        return self._first_active().feature_names_in_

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
        routed = {}
        for name, _ in self.steps:
            if (not isinstance(name, str) or not name or "__" in name
                    or name in self._params or name in routed):
                raise ValueError(f"Invalid or duplicate step name: {name!r}")
            routed[name] = {}
        steps = self.named_steps
        for key, value in fit_params.items():
            name, _, param = key.partition("__")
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


def _weight_block(name, block, weight):
    if block.dtype.kind not in "biu" or isinstance(weight, bool):
        return block * weight
    floating = isinstance(weight, (float, np.floating)) and weight.is_integer()
    if not floating and not isinstance(weight, Integral):
        return block * weight

    sparse = hasattr(block, "tocsr")
    data = block.data if sparse else block
    factor = int(weight)
    lo, hi = int(data.min(initial=0)), int(data.max(initial=0))
    preferred = np.result_type(block.dtype, weight)
    if floating:
        # A weight such as 2.0 requests floating output but the product
        # is still an integer. Widen when it could lose low bits.
        if sparse and preferred.itemsize < 4:
            preferred = np.dtype(np.float32)
        peak = max(-lo, hi) * abs(factor)
        if peak <= 2**(np.finfo(preferred).nmant + 1):
            return block * preferred.type(weight)
        if peak <= 2**53:
            return block * np.float64(weight)
    else:
        # NumPy can multiply in the original narrow dtype, or even promote
        # mixed signed and unsigned integers to float before multiplying.
        limits = (lo, hi, factor, lo * factor, hi * factor)
        for dtype in (preferred, np.dtype(np.int64), np.dtype(np.uint64)):
            if dtype.kind not in "iu":
                continue
            bounds = np.iinfo(dtype)
            if bounds.min <= min(limits) and max(limits) <= bounds.max:
                return block.astype(dtype, copy=False) * factor

    dtype = np.promote_types(preferred, np.float64) if floating else np.dtype(np.int64)
    products = _integer_storage(data.astype(object) * factor, dtype, f"Branch {name!r}")
    if not sparse:
        return products
    result = block.copy()
    result.data = products
    return result


class FeatureUnion(_Transformer):
    """Concatenate weighted branches, using CSR when any branch is sparse."""
    _params = ("transformer_list", "transformer_weights", "verbose_feature_names_out")
    verbose_feature_names_out = True

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = all(_sparse_branch(step) for _, step in self.transformer_list
                                     if step is not None)
        return tags

    def __init__(self, transformer_list, *, transformer_weights=None, verbose_feature_names_out=True):
        self.transformer_list = transformer_list
        self.transformer_weights = transformer_weights
        self.verbose_feature_names_out = verbose_feature_names_out

    def _active_branches(self):
        return ((name, trans) for name, trans in self.transformer_list if trans not in (None, "drop"))

    def _record_width(self, X):
        # A union of text or dictionary vectorizers may have no input width.
        self.__dict__.pop("n_features_in_", None)
        for _, trans in self._active_branches():
            if trans == "passthrough":
                self.n_features_in_ = _feature_block(X).shape[1]
                return
            if hasattr(trans, "n_features_in_"):
                self.n_features_in_ = trans.n_features_in_
                return

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Concatenate branch names, prefixing each with its branch by default."""
        blocks = []
        for name, trans in self._active_branches():
            if trans == "passthrough":
                if not hasattr(self, "n_features_in_"):
                    raise _not_fitted()
                out = _input_names(self.n_features_in_, input_features)
            else:
                out = _transform_names(name, trans, input_features)
            blocks.append((name, out))
        return _stack_names(blocks, bool(self.verbose_feature_names_out))

    def _weighted(self, name, arr):
        if self.transformer_weights and name in self.transformer_weights:
            return _weight_block(name, arr, self.transformer_weights[name])
        return arr

    def fit(self, X, y=None):
        for _, trans in self._active_branches():
            if trans != "passthrough":
                trans.fit(X, y)
        self._record_width(X)
        return self

    def _combine(self, X, apply):
        blocks = []
        names = []
        for name, trans in self._active_branches():
            out = X if trans == "passthrough" else apply(trans)
            names.append(name)
            blocks.append(self._weighted(name, _feature_block(out)))
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        return _stack_blocks(blocks, rows, names)

    def transform(self, X):
        return self._combine(X, lambda trans: trans.transform(X))

    def fit_transform(self, X, y=None):
        result = self._combine(X, lambda trans: _fit_transform(trans, X, y))
        self._record_width(X)
        return result
