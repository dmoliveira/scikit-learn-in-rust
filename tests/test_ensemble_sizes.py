import sys

import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust


@pytest.mark.parametrize("estimator", [
    rust.RandomForestClassifier,
    rust.RandomForestRegressor,
    rust.ExtraTreesClassifier,
    rust.ExtraTreesRegressor,
    rust.GradientBoostingClassifier,
    rust.GradientBoostingRegressor,
])
def test_oversized_ensemble_refit_preserves_model(estimator):
    x = [[0.], [1.], [2.]]
    y = [0, 1, 2]
    fit = estimator(n_estimators=3, random_state=9).fit(x, y)
    predicted = fit.predict(x)
    leaves = fit.apply(x)
    with pytest.raises(ValueError, match="n_estimators requires too many trees"):
        fit.set_params(n_estimators=sys.maxsize // 8 + 1).fit(x, y)
    assert fit.n_features_in_ == 1
    assert_array_equal(fit.predict(x), predicted)
    assert_array_equal(fit.apply(x), leaves)
