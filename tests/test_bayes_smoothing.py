"""Compare the requested and effective scalar count smoothing after a restart."""
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import naive_bayes
from sklearn.base import clone

import sklearn_rust as rust


MODELS = ["BernoulliNB", "CategoricalNB", "ComplementNB", "MultinomialNB"]


@pytest.mark.parametrize("name,options", [
    ("ComplementNB", {}),
    ("ComplementNB", {"norm": True}),
    ("MultinomialNB", {"class_prior": [1., 1.]}),
])
def test_predict_compares_scores_before_normalizing_a_fractional_word(name, options, restore):
    x, y = np.eye(2), ["rose", "goal"]
    query = np.array([[2.**-100, 0.], [0., 2.**-100], [0., 0.]])
    ref = getattr(naive_bayes, name)(**options).fit(x, y)
    model = restore(getattr(rust, name)(**options).fit(sparse.csr_array(x), y))
    expected = ref.predict(query)
    assert_array_equal(expected, ["rose", "goal", "goal"])
    for rows in (query, sparse.csc_matrix(query)):
        logs = model.predict_log_proba(rows)
        assert_array_equal(logs[:, 0], logs[:, 1])
        assert_array_equal(model.predict(rows), expected)
        assert model.score(rows, expected) == 1.


@pytest.mark.parametrize("name", ["BernoulliNB", "CategoricalNB", "MultinomialNB"])
def test_equal_likelihoods_keep_the_largest_fitted_prior(name):
    # The one observed outcome is certain for every class. The last two
    # priors tie one step above the rest, so the penultimate label wins.
    y = np.arange(8) * 5 + 7
    prior = [np.nextafter(1., 0.)] * 6 + [1., 1.]
    x = np.ones((len(y), 1))
    model = getattr(rust, name)(alpha=0., class_prior=prior).fit(x, y)
    model.set_params(class_prior=None)
    assert_array_equal(model.predict(x[:1]), [y[-2]])


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("alpha", [0., 1e-12, 1e-10])
def test_force_alpha_floor_is_fitted_not_a_constructor_change(name, alpha):
    # Every class has at least one hit and one miss in each column.
    x = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [0, 1]])
    y = [41, 41, 7, 7, 41, 7]
    q = np.array([[1, 1], [0, 1], [0, 0]])
    batch = x if name == "CategoricalNB" else sparse.csr_array(x)
    model = getattr(rust, name)(alpha=alpha, force_alpha=False)
    reference = getattr(naive_bayes, name)(alpha=alpha, force_alpha=False)
    assert clone(model).get_params() == reference.get_params()
    for est in (model, reference):
        with warnings.catch_warnings(record=True) as calls:
            warnings.simplefilter("always")
            est.partial_fit(batch, y, classes=[7, 41])
        assert len(calls) == int(alpha < 1e-10)
        if calls:
            assert calls[0].category is UserWarning and "1.0e-10" in str(calls[0].message)
        assert est.alpha == alpha
        est.set_params(force_alpha=True)
    model = pickle.loads(pickle.dumps(model))
    for stage in ("reloaded", "updated"):
        if stage == "updated":
            for est in (model, reference):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    est.partial_fit(x[:2], [7, 41])
        assert_array_equal(model.class_count_, reference.class_count_)
        if name != "CategoricalNB":
            assert_array_equal(model.feature_count_, reference.feature_count_)
            assert_allclose(model.feature_log_prob_, reference.feature_log_prob_, rtol=0, atol=1e-14)
        assert_allclose(model.predict_log_proba(q), reference.predict_log_proba(q), rtol=0, atol=1e-13)
        assert_array_equal(model.predict(q), reference.predict(q))


def test_a_tiny_pseudocount_can_reverse_a_large_prior():
    x = sparse.csr_matrix([[1, 0], [0, 1]])
    for cls in (naive_bayes.MultinomialNB, rust.MultinomialNB):
        model = cls(alpha=1e-12, force_alpha=False, class_prior=[1, 1e11])
        with pytest.warns(UserWarning, match="force_alpha"):
            model.fit(x, [7, 41])
        model.set_params(force_alpha=True)
        resumed = pickle.loads(pickle.dumps(model))
        assert resumed.alpha == 1e-12
        assert_array_equal(resumed.predict(x), [41, 41])
        assert_allclose(resumed.predict_proba(x)[0, 0], (1 + 1e-10) / (11 + 1e-10))
        resumed.partial_fit(x, [7, 41])
        assert_array_equal(resumed.predict(x), [7, 41])
        assert_allclose(resumed.predict_proba(x)[0, 0], (2 + 1e-12) / (2.1 + 1e-12))
        # Keep the floor instead and the tenth copy is the first win.
        with pytest.warns(UserWarning):
            for n in range(1, 12):
                floored = cls(alpha=1e-12, force_alpha=False, class_prior=[1, 1e11])
                assert floored.fit(n * x, [7, 41]).predict(x[:1])[0] == (7 if n >= 10 else 41)


@pytest.mark.parametrize("name", MODELS)
def test_a_zero_count_is_not_an_impossible_fit(name):
    # Class 41 never saw word 0. For Bernoulli, neither word is mandatory.
    x = np.array([[1, 0], [0, 1], [0, 0], [0, 1]])
    y = [7, 7, 41, 41]
    q = np.array([[0, 1], [0, 0], [1, 0]])
    if name != "CategoricalNB":
        x = sparse.csr_matrix(x)
        # A positive count times an infinite complement weight is undefined.
        q = sparse.csr_matrix(q[:2] if name == "ComplementNB" else q)
    with np.errstate(divide="ignore"):
        model = getattr(rust, name)(alpha=0).fit(x, y)
        reference = getattr(naive_bayes, name)(alpha=0).fit(x, y)
        loaded = pickle.loads(pickle.dumps(model))
        if name != "CategoricalNB":
            assert_allclose(loaded.feature_log_prob_, reference.feature_log_prob_, atol=1e-14)
        assert_allclose(loaded.predict_log_proba(q), reference.predict_log_proba(q), atol=1e-14)
        assert_array_equal(loaded.predict(q), reference.predict(q))
    if name != "CategoricalNB":
        assert_array_equal(loaded.predict(q.toarray()), loaded.predict(q))


@pytest.mark.parametrize("name", MODELS)
def test_a_bad_smoothing_update_preserves_the_last_fit(name):
    x, y = [[1, 0], [0, 1]], [7, 41]
    model = getattr(rust, name)().fit(x, y)
    before = model.predict_proba(x)
    for alpha, force in [(-1e-12, False), (np.nan, False), (np.inf, True), (1, "off"), (1, 0)]:
        model.set_params(alpha=alpha, force_alpha=force)
        for op in (model.fit, model.partial_fit):
            with pytest.raises(ValueError, match="alpha"):
                op(x, y)
            assert_array_equal(model.class_count_, [1, 1])
            assert_array_equal(model.predict_proba(x), before)
    with pytest.warns(UserWarning, match="force_alpha"):
        model.set_params(alpha=0, force_alpha=np.bool_(False)).partial_fit(x, y)
    assert_array_equal(model.class_count_, [2, 2])


def test_unsmoothed_certain_terms_are_constraints_even_for_implicit_zeros():
    x = np.array([[1, 0], [0, 1]])
    model = rust.BernoulliNB(alpha=0).fit(x, [41, 7])
    for q in (x, sparse.csr_matrix(x)):
        assert_array_equal(model.predict_proba(q), [[0., 1.], [1., 0.]])
    for q in ([[1, 1]], sparse.csr_array((1, 2))):
        with pytest.raises(ValueError, match="no class"):
            model.predict_proba(q)
    with pytest.raises(ValueError, match="infinite complement scores"):
        rust.ComplementNB(alpha=0).fit(x, [41, 7]).predict(x)


@pytest.mark.parametrize("name", MODELS)
def test_a_pre_floor_fit_can_resume_without_new_constructor_keys(name):
    x, y = [[1, 1], [0, 1]], [41, 7]
    cls = getattr(rust, name)
    model = cls(alpha=.25).fit(x, y)
    for key in ("force_alpha", "class_prior"):
        delattr(model, key)
    if name == "ComplementNB":
        del model.fit_prior
    resumed = pickle.loads(pickle.dumps(model))
    assert resumed.get_params() == cls(alpha=.25).get_params()
    resumed.partial_fit(x, y)
    assert_array_equal(resumed.predict_proba(x), cls(alpha=.25).fit(x + x, y + y).predict_proba(x))
