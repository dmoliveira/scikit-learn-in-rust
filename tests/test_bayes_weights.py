"""Weighted class and feature counts, including updates after a restart."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import naive_bayes
from sklearn.base import clone
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.utils import get_tags

import sklearn_rust as rust


MODELS = ["BernoulliNB", "MultinomialNB", "ComplementNB", "CategoricalNB"]
X = np.array([[1, 0], [0, 1], [0, 0], [2, 1]])
Y = [7, 41, 7, 99]
WEIGHTS = [.25, 2., .5, 0.]


def _compare(model, ref, query):
    assert_array_equal(model.classes_, ref.classes_)
    assert_array_equal(model.class_count_, ref.class_count_)
    assert_allclose(model.class_log_prior_, ref.class_log_prior_, atol=1e-13, rtol=0)
    if isinstance(model, rust.CategoricalNB):
        assert_array_equal(model.n_categories_, ref.n_categories_)
    else:
        assert_array_equal(model.feature_count_, ref.feature_count_)
        assert_allclose(model.feature_log_prob_, ref.feature_log_prob_, atol=1e-12, rtol=0)
    assert_allclose(model.predict_log_proba(query), ref.predict_log_proba(query), atol=1e-10, rtol=0)
    assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=1e-10, rtol=0)
    assert_array_equal(model.predict(query), ref.predict(query))


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("prior", [None, [.15, .8, .05]])
def test_fractional_counts_zero_mass_class_and_next_sparse_update(name, prior, restore):
    # Keep stored zeros as well as implicit ones in the first batch.
    rows = sparse.csr_matrix(([1., 0., 1., 0., 2., 1.], [0, 1, 1, 0, 0, 1], [0, 2, 3, 4, 6]),
                             shape=X.shape)
    if name == "CategoricalNB":
        rows = X
    model = getattr(rust, name)(class_prior=prior)
    ref = getattr(naive_bayes, name)(class_prior=prior)
    weights = np.array(WEIGHTS[::-1])[::-1]
    model.partial_fit(rows, Y, [99, 41, 7], weights)
    ref.partial_fit(X, Y, classes=[99, 41, 7], sample_weight=weights)
    assert_array_equal(model.class_count_, [.75, 2., 0.])
    _compare(model, ref, X)
    _compare(clone(model).fit(X, Y, sample_weight=WEIGHTS), ref, rows)

    saved = restore(model)
    _compare(saved, ref, rows)
    later = np.array([[1, 1], [0, 1], [1, 0]])
    update = later if name == "CategoricalNB" else sparse.csc_array(later)
    for est, batch in [(saved, update), (ref, later)]:
        est.set_params(alpha=.5, class_prior=None).partial_fit(batch, [99, 7, 41], sample_weight=.5)
    _compare(saved, ref, X)
    assert_array_equal(saved.class_count_, [1.25, 2.5, .5])
    assert_array_equal(model.class_count_, [.75, 2., 0.])


@pytest.mark.parametrize("name", MODELS)
def test_integer_weights_repeat_rows_with_a_fixed_vocabulary(name):
    x = np.vstack((X, [[2, 0]]))
    y = np.array(Y + [99])
    w = np.array([3, 1, 2, 0, 2])
    opts = {"norm": True} if name == "ComplementNB" else {"fit_prior": False}
    weighted = getattr(rust, name)(**opts).fit(x, y, w)
    repeated = getattr(naive_bayes, name)(**opts).fit(x.repeat(w, axis=0), y.repeat(w))
    _compare(weighted, repeated, X)


@pytest.mark.parametrize("norm", [False, True])
def test_other_classes_keep_their_weight_after_a_dominant_batch(norm, restore):
    model = rust.ComplementNB(norm=norm, alpha=0.)
    x = sparse.csr_array([[1., 1.], [1., 2.], [1., 2.]])
    model.fit(x, [41, 7, 99], sample_weight=[2.**60, .25, .25])
    query = sparse.csc_array(np.eye(2))
    # Outside class 41: (.5, 1.) initially, then (1.5, 1.). The other
    # classes have identical counts, so 7 wins any tie between them.
    assert_array_equal(model.predict(query), [41, 7])
    saved = restore(model)
    saved.partial_fit(sparse.csr_array([[2., 0.], [2., 0.]]), [7, 99], sample_weight=.25)
    assert_array_equal(saved.predict(query), [7, 41])
    assert_array_equal(model.predict(query), [41, 7])
    expected = -np.log(np.array([1.5, 1.]) / 2.5)
    if norm:
        expected /= expected.sum()
    assert_allclose(saved.feature_log_prob_[1], expected, atol=1e-14, rtol=0.)


def test_normalized_complement_ties_use_the_fitted_setting_after_reload(restore):
    # The weighted first class contains one token and the second is empty.
    # The reported prior cannot break a tie in multiclass ComplementNB.
    train = sparse.csr_array([[0., 2.], [0., 0.]])
    model = rust.ComplementNB(norm=True, class_prior=[0., 1.]).fit(train, [7, 41], [.5, 2.])
    saved = restore(model.set_params(norm=False))
    levels = np.array([0., 3., 7., 1e100, np.finfo(float).max])
    equal = np.column_stack((levels, levels))
    for query in (equal, sparse.csc_array(equal)):
        assert_array_equal(saved.predict(query), np.full(len(levels), 7))
        assert_array_equal(saved.predict_proba(query), np.full(equal.shape, .5))
    saved.partial_fit([[0., 0.]], [41])
    assert_array_equal(saved.feature_count_, model.feature_count_)
    assert_array_equal(saved.predict([[3., 3.]]), [41])
    assert_array_equal(model.predict([[3., 3.]]), [7])


def test_equal_stored_counts_need_not_make_a_constant_query():
    model = rust.ComplementNB(norm=True, alpha=0.).fit(
        [[1, 2, 1], [3, 1, 1], [1, 1, 4]], [7, 41, 99], sample_weight=[.5, 1., 2.])
    rows = sparse.csr_array(([1., 1., 1., 0., 1., 0.], [0, 1, 0, 1, 2, 2], [0, 2, 5, 6]),
                            shape=(3, 3))
    assert_array_equal(model.predict(rows), [41, 99, 7])
    assert_array_equal(model.predict_proba(rows), model.predict_proba(rows.toarray()))


@pytest.mark.parametrize("name", MODELS)
def test_invalid_weight_never_replaces_the_last_fit(name):
    model = getattr(rust, name)().fit(X, Y, sample_weight=.25)
    before = model._model.__reduce__()[1]
    for bad in (0., -1., [0., 0., 0., 0.], [1., -1., 1., 1.], [1., 1., np.nan, 0.],
                [1., 1., np.inf, 0.], [1e308, 1e308, 1., 1.], [1., 1.], np.ones((4, 1))):
        for method in (model.fit, model.partial_fit):
            with pytest.raises(ValueError, match="weight"):
                method(X, Y, sample_weight=bad)
            assert model._model.__reduce__()[1] == before
    model.partial_fit(X, Y)
    assert_array_equal(model.class_count_, [2.5, 1.25, 1.25])


def test_a_zero_weight_code_can_reverse_a_prediction():
    for lib in (rust, naive_bayes):
        short = lib.CategoricalNB().fit([[0], [1]], [7, 41], sample_weight=[1, 3])
        wide = lib.CategoricalNB().fit([[0], [1], [3]], [7, 41, 7], sample_weight=[1, 3, 0])
        assert_array_equal(short.class_count_, wide.class_count_)
        assert_array_equal(short.predict([[0]]), [7])
        assert_array_equal(wide.predict([[0]]), [41])
        assert_allclose(short.predict_proba([[0]])[0, 0], 10 / 19, rtol=1e-14)
        assert_allclose(wide.predict_proba([[0]])[0, 0], 14 / 29, rtol=1e-14)
        again = pickle.loads(pickle.dumps(wide)).partial_fit([[0]], [7], sample_weight=.5)
        assert_array_equal(again.n_categories_, [1])
        assert_allclose(again.predict_proba([[0]])[0, 0], 35 / 57, rtol=1e-14)


def test_category_weights_can_remove_a_class_but_cannot_make_codes_fractional():
    model = rust.CategoricalNB().fit(X, Y, sample_weight=[0., 1., 0., 0.])
    tags = get_tags(model).input_tags
    assert tags.categorical and not tags.sparse
    assert_array_equal(model.predict(X), [41] * len(X))
    for rows, reason in [(sparse.csr_array(X), "sparse"), (X / 2, "integer categories")]:
        for op in (model.fit, model.partial_fit):
            with pytest.raises(ValueError, match=reason):
                op(rows, Y, sample_weight=WEIGHTS)
        with pytest.raises(ValueError, match=reason):
            model.predict(rows)
    assert_array_equal(model.class_count_, [0., 1., 0.])


@pytest.mark.parametrize("name", MODELS)
def test_only_refitting_can_change_the_weighted_feature_width(name):
    model = getattr(rust, name)().fit(X, Y, sample_weight=WEIGHTS)
    narrow = X[:, :1]
    with pytest.raises(ValueError, match="expecting 2 features"):
        model.partial_fit(narrow, Y, sample_weight=WEIGHTS)
    with pytest.raises(ValueError, match="expecting 2 features"):
        model.predict(narrow)
    with pytest.raises(ValueError, match="Complex"):
        model.fit(X + 1j, Y, sample_weight=WEIGHTS)
    assert_array_equal(model.class_count_, [.75, 2., 0.])
    assert model.fit(narrow, Y, sample_weight=WEIGHTS).n_features_in_ == 1


def test_binarize_before_weighting_even_on_a_wide_sparse_table():
    x = sparse.csr_array(([2., 1., 2.], ([0, 1, 2], [0, 0, 0])), shape=(4, 1024))
    y, w = [7, 7, 41, 41], [.25, .75, .75, .25]
    opts = dict(alpha=.5, binarize=1.)
    model = rust.BernoulliNB(**opts).fit(x, y, sample_weight=w)
    ref = naive_bayes.BernoulliNB(**opts).fit(x, y, sample_weight=w)
    _compare(model, ref, x)
    assert_allclose(model.predict_proba(x)[:, 0], [3/8, 5/8, 3/8, 5/8], atol=1e-11, rtol=0)


def test_only_the_classifier_receives_document_weights():
    docs = ["rose rose", "goal", "", "cloud"]
    queries = ["cloud", "rose", "goal", "new"]
    pipe = rust.Pipeline([("words", rust.CountVectorizer(sparse_output=True)),
                          ("nb", rust.MultinomialNB())])
    ref = Pipeline([("words", CountVectorizer()), ("nb", naive_bayes.MultinomialNB())])
    model = clone(pipe).set_params(nb__alpha=.5).fit(docs, Y, nb__sample_weight=WEIGHTS)
    ref.set_params(nb__alpha=.5).fit(docs, Y, nb__sample_weight=WEIGHTS)
    saved = pickle.loads(pickle.dumps(model))
    assert_array_equal(saved.named_steps["words"].get_feature_names_out(), ["cloud", "goal", "rose"])
    assert_array_equal(saved.named_steps["nb"].feature_count_, [[0., 0., .5], [0., 2., 0.], [0., 0., 0.]])
    assert_allclose(saved.predict_proba(queries), ref.predict_proba(queries), atol=1e-13)
    assert saved.score(queries, Y, sample_weight=WEIGHTS) == ref.score(queries, Y, sample_weight=WEIGHTS)
