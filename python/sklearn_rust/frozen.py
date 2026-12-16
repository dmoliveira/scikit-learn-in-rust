"""Wrap an already-fitted estimator so fit is a no-op."""
import copy

from ._base import (_Estimator, _estimator_type_of, _not_fitted, _pairwise_input_of,
                    _tags_of, _wrapped_is_fitted)


class FrozenEstimator(_Estimator):
    """Keep the original fitted estimator across clones and subsequent fits.

    Use ``transform`` or ``predict`` directly. Combined training methods
    would overwrite the state shared by all users of the frozen estimator.
    """
    _estimator_type = property(lambda self: _estimator_type_of(self.estimator))
    _pairwise_input = property(lambda self: _pairwise_input_of(self.estimator))
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y=None, *args, **fit_params):
        if not self.__sklearn_is_fitted__():
            raise _not_fitted()
        return self

    def get_params(self, deep=True):
        return {"estimator": self.estimator}

    def set_params(self, **params):
        if params.keys() - {"estimator"}:
            raise ValueError("Cannot tune parameters of a frozen estimator")
        if params.get("estimator") is not None:
            self.estimator = params["estimator"]
        return self

    def __sklearn_clone__(self):
        return self

    def __sklearn_tags__(self):
        return copy.deepcopy(_tags_of(self.estimator))

    def __sklearn_is_fitted__(self) -> bool:
        return _wrapped_is_fitted(self.estimator)

    def __getattr__(self, name):
        if name in ("fit_transform", "fit_predict"):
            raise AttributeError(f"{name} is unavailable for frozen estimators")
        return getattr(object.__getattribute__(self, "estimator"), name)
