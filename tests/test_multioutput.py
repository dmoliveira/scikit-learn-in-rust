"""Independent target fits share training rows and keep their own label spaces."""
from threading import Barrier, get_ident

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import linear_model, multioutput, neighbors
from sklearn.base import clone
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


@pytest.mark.parametrize("jobs", [2, np.int8(-2)])
def test_fit_and_predict_overlap_without_reordering_the_targets(monkeypatch, jobs):
    monkeypatch.setattr("os.cpu_count", lambda: 3)
    workers = set()
    first_two = Barrier(2, timeout=10)

    class Traced(rust.Ridge):
        def meet(self):
            workers.add(get_ident())
            if self.column_ in (3., 1.):
                first_two.wait()

        def fit(self, X, y):
            self.column_ = y[0]
            self.meet()
            return super().fit(X, y)

        def predict(self, X):
            self.meet()
            return super().predict(X)

    y = np.tile([3., 1., 4., 2.], (len(X), 1))
    model = rust.MultiOutputRegressor(Traced(), n_jobs=jobs).fit(X, y)
    assert len(workers) == 2
    assert_array_equal([m.column_ for m in model.estimators_], y[0])
    workers.clear()
    assert_array_equal(model.predict(X), y)
    assert len(workers) == 2


def test_parallel_class_sets_match_serial_fits_and_survive_a_failed_worker():
    x = sparse.csr_array(np.arange(8.)[:, None])
    y = np.column_stack([np.arange(8) % 3, 10 - np.arange(8) % 2])
    weights = np.arange(1., 9.)
    base = rust.LogisticRegression()
    ref = multioutput.MultiOutputClassifier(base).fit(x, y, sample_weight=weights)
    model = rust.MultiOutputClassifier(base, n_jobs=2).fit(x, y, sample_weight=weights)
    assert clone(model).get_params()["n_jobs"] == 2
    assert_array_equal(model.predict(x), ref.predict(x))
    for actual, expected in zip(model.classes_, ref.classes_, strict=True):
        assert_array_equal(actual, expected)
    for actual, expected in zip(model.predict_proba(x), ref.predict_proba(x), strict=True):
        assert_array_equal(actual, expected)
    previous = model.estimators_, model.classes_
    with pytest.raises(ValueError):
        model.fit(x, np.column_stack([y[:, 0] + 5, np.zeros(len(y))]))
    assert model.estimators_ is previous[0] and model.classes_ is previous[1]
    assert_array_equal(model.predict(x), ref.predict(x))


@pytest.mark.parametrize("jobs", [0, 1.5, "2"])
def test_invalid_worker_counts_fail_even_with_one_output(jobs):
    for module in (rust, multioutput):
        with pytest.raises(ValueError, match="n_jobs"):
            module.MultiOutputRegressor(rust.Ridge(), n_jobs=jobs).fit(X, TARGETS[:, :1])
