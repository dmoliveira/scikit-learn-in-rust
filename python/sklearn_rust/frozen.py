"""Wrap an already-fitted estimator so fit is a no-op."""
import copy
import sys

from ._base import _Estimator, _estimator_type_of, _not_fitted, _tags_of, _wrapped_is_fitted


def _frozen(estimator):
    # An upstream wrapper necessarily has its module loaded already.
    reference = getattr(sys.modules.get("sklearn.frozen"), "FrozenEstimator", ())
    return isinstance(estimator, (FrozenEstimator, reference))


def _isolate_frozen(value):
    """Give a search its own editable wrapper, sharing the trained payload."""
    if _frozen(value):
        return copy.copy(value)
    # An external clone hook may have cloned an entire composition itself.
    # Follow constructor fields only, stopping at the first frozen wrapper.
    if type(value) in (list, tuple):
        items = [_isolate_frozen(item) for item in value]
        return value if all(a is b for a, b in zip(items, value)) else type(value)(items)
    if type(value) is dict:
        items = {k: _isolate_frozen(v) for k, v in value.items()}
        return value if all(items[k] is v for k, v in value.items()) else items
    if not isinstance(value, type) and hasattr(value, "get_params") and hasattr(value, "set_params"):
        updates = {k: new for k, v in value.get_params(deep=False).items()
                   if (new := _isolate_frozen(v)) is not v}
        if updates:
            return copy.copy(value).set_params(**updates)
    return value


class FrozenEstimator(_Estimator):
    """Keep the original fitted estimator across clones and subsequent fits.

    Use ``transform`` or ``predict`` directly. Combined training methods
    would overwrite the state shared by all users of the frozen estimator.
    """
    _estimator_type = property(lambda self: _estimator_type_of(self.estimator))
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
        tags = copy.deepcopy(_tags_of(self.estimator))
        # A new split selects query rows, never the original fitted columns.
        tags.input_tags.pairwise = False
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        return _wrapped_is_fitted(self.estimator)

    def __getattr__(self, name):
        if name in ("fit_transform", "fit_predict"):
            raise AttributeError(f"{name} is unavailable for frozen estimators")
        return getattr(object.__getattribute__(self, "estimator"), name)
