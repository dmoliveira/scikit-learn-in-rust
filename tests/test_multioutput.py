"""Independent target fits share training rows and keep their own label spaces."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import linear_model, multioutput, neighbors
from sklearn.pipeline import Pipeline

import sklearn_rust as rust


X = np.zeros((4, 1))
LABELS = np.array([[0, 1], [0, 1], [0, 1], [1, 0]])
TARGETS = np.array([[0., 0.], [0., 1.], [0., 2.], [10., 3.]])
WEIGHTS = np.array([0., 0., 1., 3.])


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array, sparse.csc_matrix])
def test_weights_change_each_output_on_constant_features(storage):
    x, query = storage(X), storage(X[:1])
    # The intercept is the weighted mean. For classification the final row
    # now outweighs all previous rows and reverses both majorities.
    for wrapper, base in [(rust, rust), (multioutput, linear_model)]:
        reg = wrapper.MultiOutputRegressor(base.Ridge()).fit(x, TARGETS)
        clf = wrapper.MultiOutputClassifier(base.RidgeClassifier()).fit(x, LABELS)
        assert_array_equal(reg.predict(query), [[2.5, 1.5]])
        assert_array_equal(clf.predict(query), [[0, 1]])
        reg.fit(x, TARGETS, sample_weight=WEIGHTS)
        clf.fit(x, LABELS, WEIGHTS)
        assert_array_equal(reg.predict(query), [[7.5, 2.75]])
        assert_array_equal(clf.predict(query), [[1, 0]])


@pytest.mark.parametrize("name,base,y", [
    ("MultiOutputRegressor", neighbors.KNeighborsRegressor, TARGETS),
    ("MultiOutputClassifier", neighbors.KNeighborsClassifier, LABELS),
])
def test_unsupported_weights_leave_the_old_models_available(name, base, y):
    for module in (rust, multioutput):
        model = getattr(module, name)(base(1)).fit(X, y)
        previous = tuple(model.estimators_)
        with pytest.raises(ValueError, match="does not support sample weights"):
            model.fit(X, y, sample_weight=WEIGHTS)
        assert tuple(model.estimators_) == previous


def test_named_fit_parameters_reach_each_pipeline_without_fitting_the_template():
    template = Pipeline([("line", linear_model.Ridge())])
    x = np.arange(4.)[:, None]
    model = rust.MultiOutputRegressor(template).fit(x, TARGETS, line__sample_weight=WEIGHTS)
    expected = multioutput.MultiOutputRegressor(template).fit(x, TARGETS, line__sample_weight=WEIGHTS)
    assert not hasattr(template["line"], "coef_")
    assert_allclose(model.predict(x), expected.predict(x), atol=1e-14, rtol=0)
    before = model.predict(x)
    with pytest.raises(ValueError):
        model.fit(x, -TARGETS, line__sample_weight=WEIGHTS[:-1])
    assert_array_equal(model.predict(x), before)
