"""Pipeline and FeatureUnion estimators."""
import copy
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from ._base import (_Estimator, _estimator_type_of, _feature_block, _fit_transform, _pairwise_input_of,
                    _stack_blocks, _tags_of, _Transformer, _wrapped_is_fitted)
from .impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer


_PipelineT = TypeVar("_PipelineT", bound="Pipeline")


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

    @property
    def _pairwise_input(self):
        return _pairwise_input_of(self.steps[0][1]) if self.steps else False

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        steps = [step for _, step in self.steps if step is not None and step != "passthrough"]
        inputs = [_tags_of(step).input_tags for step in steps]
        tags.input_tags.sparse = all(t.sparse for t in inputs)
        if inputs:
            # A sparse *output* from a text vectorizer says nothing about raw documents.
            tags.input_tags.string = inputs[0].string
            tags.input_tags.two_d_array = inputs[0].two_d_array
            # Only require support through the step which removes missing values.
            imputers = (SimpleImputer, IterativeImputer, KNNImputer, MissingIndicator)
            for step, capabilities in zip(steps, inputs):
                tags.input_tags.allow_nan = capabilities.allow_nan
                if not capabilities.allow_nan or isinstance(step, imputers):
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
        if not self.steps:
            raise AttributeError("Empty pipeline has no n_features_in_")
        return self.steps[0][1].n_features_in_

    @property
    def feature_names_in_(self):
        if not self.steps:
            raise AttributeError("Empty pipeline has no feature_names_in_")
        return self.steps[0][1].feature_names_in_

    @property
    def named_steps(self):
        return dict(self.steps)

    def _fit_transform_steps(self, X, y, fit_params):
        if not self.steps:
            raise ValueError("Cannot fit an empty pipeline")
        routed = {}
        for name, step in self.steps:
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

    def _response(self, name):
        if not self.steps or not hasattr(self.steps[-1][1], name):
            raise AttributeError(f"The final estimator has no {name}")
        return lambda X: getattr(self.steps[-1][1], name)(self._transform_prefix(X))

    @property
    def predict(self):
        return self._response("predict")

    @property
    def predict_proba(self):
        return self._response("predict_proba")

    @property
    def predict_log_proba(self):
        return self._response("predict_log_proba")

    @property
    def decision_function(self):
        return self._response("decision_function")

    def _require_transform(self):
        if not self.steps:
            raise AttributeError("An empty pipeline cannot transform")
        final = self.steps[-1][1]
        if final not in (None, "passthrough") and not hasattr(final, "transform"):
            raise AttributeError("The final estimator has no transform")

    @property
    def transform(self):
        self._require_transform()
        return self._transform

    def _transform(self, X):
        Xt = self._transform_prefix(X)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else final.transform(Xt)

    @property
    def fit_transform(self):
        if not self.steps or not hasattr(self.steps[-1][1], "fit_transform"):
            self._require_transform()
        return self._fit_transform

    def _fit_transform(self, X, y=None, **fit_params):
        Xt, params = self._fit_transform_steps(X, y, fit_params)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else _fit_transform(final, Xt, y, **params)

    def get_feature_names_out(self, input_features: Any = None) -> NDArray[np.object_]:
        """Propagate names through fitted steps. Never invent names for a lost layout."""
        names = input_features
        for label, step in self.steps:
            if step in (None, "passthrough"):
                continue
            if not hasattr(step, "get_feature_names_out"):
                raise AttributeError(f"Step {label!r} does not provide get_feature_names_out")
            names = step.get_feature_names_out(names)
        if names is None:
            raise ValueError("Provide input_features for an all-passthrough pipeline")
        return np.asarray(names, dtype=object)

    @property
    def score(self):
        if not self.steps or not hasattr(self.steps[-1][1], "score"):
            raise AttributeError("The final estimator has no score")
        return self._score

    def _score(self, X, y=None, sample_weight=None):
        params = {} if sample_weight is None else {"sample_weight": sample_weight}
        return self.steps[-1][1].score(self._transform_prefix(X), y, **params)


class FeatureUnion(_Transformer):
    """Concatenate weighted branches, using CSR when any branch is sparse."""
    _params = ("transformer_list", "transformer_weights")

    def __init__(self, transformer_list, *, transformer_weights=None):
        self.transformer_list = transformer_list
        self.transformer_weights = transformer_weights

    def _weighted(self, name, arr):
        if self.transformer_weights and name in self.transformer_weights:
            return arr * self.transformer_weights[name]
        return arr

    def fit(self, X, y=None):
        for _, trans in self.transformer_list:
            if trans not in (None, "drop"):
                trans.fit(X, y)
        return self

    def _combine(self, X, apply):
        blocks = []
        for name, trans in self.transformer_list:
            if trans in (None, "drop"):
                continue
            blocks.append(self._weighted(name, _feature_block(apply(trans))))
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        return _stack_blocks(blocks, rows)

    def transform(self, X):
        return self._combine(X, lambda trans: trans.transform(X))

    def fit_transform(self, X, y=None):
        return self._combine(X, lambda trans: _fit_transform(trans, X, y))
