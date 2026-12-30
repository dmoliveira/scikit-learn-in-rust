"""Compare the individual binary responses as well as the decoded labels."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.linear_model import RidgeClassifier
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from sklearn.utils import get_tags

import sklearn_rust as sr


X = np.array([[1, 3], [1, 2], [-1, 3], [-2, 0], [0, 2], [3, -2]])
Y = np.array([10, 10, 20, 20, 30, 30])


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix, sparse.coo_array])
@pytest.mark.parametrize("margin", [False, True])
def test_rest_two_indicators_are_independent_after_reload(storage, margin, restore):
    x = sparse.csr_array([[-1.], [1.], [-2.], [2.]])
    y = storage([[0, 1], [1, 1], [1, 0], [1, 1]])
    base = sr.RidgeClassifier() if margin else sr.DummyClassifier(strategy="prior")
    model = sr.OneVsRestClassifier(base, n_jobs=2)
    assert not hasattr(model, "multilabel_") and not hasattr(model, "n_classes_")
    assert get_tags(model).target_tags == get_tags(OneVsRestClassifier(base)).target_tags
    ref = OneVsRestClassifier(base).fit(x, y)
    model = restore(model.fit(x, y))
    assert_array_equal(model.classes_, [0, 1])
    assert model.multilabel_ and model.n_classes_ == len(model.estimators_) == 2
    weights = [2., 3., 5., 7.]
    if margin:
        assert not hasattr(model, "predict_proba")
        assert_allclose(model.decision_function(x), ref.decision_function(x))
        assert model.decision_function(x).shape == (4, 2)
    else:
        assert not hasattr(model, "decision_function")
        assert_array_equal(model.predict_proba(x), np.full((4, 2), .75))
        assert model.score(x, y, weights) == 10 / 17
    actual, expected = model.predict(x), ref.predict(x)
    assert sparse.issparse(actual) == sparse.issparse(y)
    if sparse.issparse(y):
        assert actual.format == "csr"
        actual, expected = actual.toarray(), expected.toarray()
    assert_array_equal(actual, expected)
    assert model.score(x, y, weights) == pytest.approx(ref.score(x, y, sample_weight=weights))
    for target in (expected, sparse.csc_array(expected)):
        assert model.score(x, target, weights) == 1.
    for invalid in (np.zeros((3, 2)), np.zeros((4, 0)), [[0, 1], [1, 0], [0, 1], [2, 0]]):
        with pytest.raises(ValueError):
            model.fit(x, invalid)
        with pytest.raises(ValueError):
            model.score(x, invalid)
    assert model.multilabel_
    model.fit(x, np.array([1, 2, 1, 2])[:, None])
    assert not model.multilabel_ and model.n_classes_ == 2
    assert model.predict(x).shape == (4,) and len(model.estimators_) == 1
    del model._multilabel, model._sparse_output  # Previously saved wrapper.
    assert not model.multilabel_ and model.predict(x).shape == (4,)


def test_rest_sparse_constants_ties_and_implicit_zeros(capsys):
    x = np.array([[-1.], [1.]])
    y = sparse.csc_array(([0., 1., 1., 1.], [0, 1, 0, 1], [0, 2, 4, 4]), shape=(2, 3))
    model = sr.OneVsRestClassifier(sr.RidgeClassifier(), verbose=1).fit(x, y)
    assert capsys.readouterr().err.count("fitted class") == 3
    assert_array_equal(model.decision_function([[0.]]), [[0., 1., 0.]])
    assert_array_equal(model.predict([[0.]]).toarray(), [[0, 1, 0]])
    assert model.score(x, y) == 1. and y.nnz == 4
    model.set_params(estimator=sr.DummyClassifier(strategy="prior")).fit(x, y)
    assert_array_equal(model.predict_proba(x), [[.5, 1., 0.]] * 2)
    assert_array_equal(model.predict(x).toarray(), [[0, 1, 0]] * 2)
    for value in (-1, 2, .5, np.inf, np.nan, 1j):
        with pytest.raises(ValueError, match="indicator"):
            model.fit(x, sparse.csr_matrix([[1, 0], [value, 1]]))
    duplicated = sparse.coo_matrix((np.array([1, 1], dtype=np.uint8), ([0, 0], [1, 1])), shape=(2, 3))
    with pytest.raises(ValueError, match="indicator"):
        model.fit(x, duplicated)
    assert model.score(x, y) == .5


def test_rest_sparse_indicators_stay_sparse_when_every_label_is_absent():
    n, k = 1 << 15, 1 << 12
    x = np.zeros((n, 1))
    y = sparse.csr_matrix((n, k), dtype=bool)
    model = sr.OneVsRestClassifier(sr.RidgeClassifier()).fit(x, y)
    assert model.predict(x).nnz == 0
    assert model.score(x, y) == 1.


@pytest.mark.parametrize("jobs", [None, 2])
@pytest.mark.parametrize("constant", [0, 1, None])
def test_binary_rest_uses_one_member_and_complement_probabilities(constant, jobs, capsys):
    base = (sr.DummyClassifier(strategy="prior") if constant is None else
            sr.DummyClassifier(strategy="constant", constant=constant))
    q = X[::2]
    model = sr.OneVsRestClassifier(base, n_jobs=jobs, verbose=True).fit(X[:4], Y[:4])
    assert capsys.readouterr().err.count("fitted class 1 of 1") == 1
    ref = OneVsRestClassifier(base).fit(X[:4], Y[:4])
    assert len(model.estimators_) == len(ref.estimators_) == 1
    assert_array_equal(model.predict_proba(q), ref.predict_proba(q))
    assert_array_equal(model.predict_proba(q).sum(axis=1), np.ones(len(q)))
    assert_array_equal(model.predict(q), ref.predict(q))
    assert_array_equal(model.predict(q), np.full(len(q), 20 if constant == 1 else 10))


def test_rest_retains_first_maximum_and_sorted_margin_columns():
    tied = sr.OneVsRestClassifier(sr.DummyClassifier(strategy="prior")).fit(X, Y)
    assert_array_equal(tied.predict(X), np.full(len(X), 10))
    assert_allclose(tied.predict_proba(X), np.full((len(X), 3), 1/3))
    for rows in (4, 6):
        model = sr.OneVsRestClassifier(sr.RidgeClassifier(), n_jobs=2)
        assert hasattr(model, "decision_function") and not hasattr(model, "predict_proba")
        model.fit(X[:rows], Y[:rows])
        ref = OneVsRestClassifier(sr.RidgeClassifier()).fit(X[:rows], Y[:rows])
        assert_array_equal(model.classes_, ref.classes_)
        assert_allclose(model.decision_function(X), ref.decision_function(X))
        assert model.decision_function(X).shape == ((6,) if rows == 4 else (6, 3))
        assert model.decision_function.__name__ == "decision_function"
        model.set_params(estimator=sr.KNeighborsClassifier(1))
        assert hasattr(model, "decision_function") and not hasattr(model, "predict_proba")
        model.fit(X, Y)
        assert hasattr(model, "predict_proba") and not hasattr(model, "decision_function")


@pytest.mark.parametrize("search", [sr.GridSearchCV, sr.RandomizedSearchCV])
@pytest.mark.parametrize("metric", ["roc_auc", "average_precision"])
@pytest.mark.parametrize("errors", [{}, {"error_score": "raise"}])
@pytest.mark.parametrize("margin", [True, False])
def test_rest_ranking_search_uses_available_response(search, metric, errors, margin):
    # Average precision uses label 1 even when it is the smaller of the two.
    x, y = np.array([[-1.], [-1.], [1.], [1.]]), [1, 1, 20, 20]
    wrapper = sr.OneVsRestClassifier(sr.RidgeClassifier() if margin else sr.KNeighborsClassifier(1))
    options = dict(n_iter=1, random_state=42) if search is sr.RandomizedSearchCV else {}
    fitted = search(wrapper, {}, cv=2, scoring=metric, **errors, **options).fit(x, y)
    assert fitted.best_score_ == 1.
    for model in (wrapper, fitted.best_estimator_):
        assert hasattr(model, "decision_function") == margin
        assert hasattr(model, "predict_proba") != margin


def test_rest_constant_fold_and_binary_zero_margin():
    model = sr.OneVsRestClassifier(sr.RidgeClassifier()).fit(X, np.full(len(Y), 42))
    assert_array_equal(model.predict(X[:1]), [42])
    assert_array_equal(model.predict_proba(X[:1]), [[1.]])
    model.fit([[-1.], [1.]], [10, 30])
    assert_array_equal(model.decision_function([[0.]]), [0.])
    assert_array_equal(model.predict([[0.]]), [10])


@pytest.mark.parametrize("base", [sr.RidgeClassifier, RidgeClassifier])
def test_pairwise_cycle_matches_each_margin_and_the_winning_label(base):
    q = [[0., 0.], [4., 0.], [-1., 2.]]
    model = sr.OneVsOneClassifier(base()).fit(X, Y)
    ref = OneVsOneClassifier(base()).fit(X, Y)
    assert_array_equal(model.classes_, [10, 20, 30])
    for actual, expected in zip(model.estimators_, ref.estimators_, strict=True):
        assert_array_equal(actual.predict(q), expected.predict(q))
        assert_allclose(actual.decision_function(q), expected.decision_function(q), atol=1e-13)
    # The (10,20), (10,30), (20,30) winners are 10, 30, 20 respectively.
    assert_array_equal([m.predict(q)[0] for m in model.estimators_], [0, 1, 0])
    assert model.predict(q)[0] == 30
    assert_array_equal(model.predict(q), ref.predict(q))
    assert_allclose(model.decision_function(q), ref.decision_function(q), atol=1e-13)


@pytest.mark.parametrize("base", [sr.RidgeClassifier(), sr.LogisticRegression(),
                                  sr.KNeighborsClassifier(n_neighbors=3)])
@pytest.mark.parametrize("binary", [True, False])
def test_pairwise_decisions_use_margins_then_probabilities(base, binary):
    x = np.arange(6)[:, None]
    y = np.array(["z", "z", "a", "a", "b", "b"])
    if binary:
        x, y = x[:4], y[:4]
    q = [[0.], [3.], [5.]]
    model = sr.OneVsOneClassifier(base).fit(x, y)
    ref = OneVsOneClassifier(base).fit(x, y)
    assert_array_equal(model.predict(q), ref.predict(q))
    scores = model.decision_function(q)
    assert scores.shape == ((3,) if binary else (3, 3))
    assert_allclose(scores, ref.decision_function(q), atol=1e-13)
    if binary and isinstance(base, sr.KNeighborsClassifier):
        # Class z loses the second vote despite P(z) = 1/3 > 0.
        assert_allclose(scores[:2], [1. + 2./15., 1./12.])
        assert_array_equal(model.predict(q)[:2], ["z", "a"])


def test_equal_cycle_and_strict_vote_lead():
    class Pair:
        def __init__(self, column):
            self.column = column

        def decision_function(self, x):
            return x[:, self.column]

        def predict(self, x):
            return self.decision_function(x) > 0

    model = sr.OneVsOneClassifier(sr.RidgeClassifier()).fit(np.eye(3), [30, 10, 20])
    model.estimators_ = [Pair(i) for i in range(3)]
    # A perfectly balanced cycle, then a huge (20,30) margin against a 2-vote leader.
    q = [[1., -1., 1.], [-1., -1., 1e200]]
    scores = model.decision_function(q)
    assert_array_equal(scores[0], [1., 1., 1.])
    assert scores[1, 0] > scores[1, 2]
    assert_array_equal(model.predict(q), [10, 10])


@pytest.mark.parametrize("jobs", [None, 2])
@pytest.mark.parametrize("kernel", ["linear", "precomputed"])
def test_pairwise_columns_follow_training_order_only_for_gram_matrices(jobs, kernel):
    # Both inputs are square. Only the estimator tag identifies a Gram matrix.
    x = np.eye(3)[[2, 0, 1]]
    y = [30, 10, 20]
    q = np.eye(3)[[2, 0]]
    pairwise = kernel == "precomputed"
    train, query = (x @ x.T, q @ x.T) if pairwise else (x, q)
    model = sr.OneVsOneClassifier(sr.SVC(kernel=kernel), n_jobs=jobs).fit(train, y)
    ref = OneVsOneClassifier(sr.SVC(kernel=kernel)).fit(train, y)
    assert model.__sklearn_tags__().input_tags.pairwise == pairwise
    if pairwise:
        assert [a.tolist() for a in model.pairwise_indices_] == [[1, 2], [0, 1], [0, 2]]
        with pytest.raises(ValueError, match="square"):
            model.fit(train[:, :2], y)
    else:
        assert model.pairwise_indices_ is None
    assert_allclose(model.decision_function(query), ref.decision_function(query))
    assert_array_equal(model.predict(query), [30, 10])
    assert_array_equal(model.predict(query), ref.predict(query))


def test_pairwise_search_slices_both_fold_and_pair_columns():
    x = np.eye(3)[[0, 2, 1, 2, 1, 0]]
    model = sr.OneVsOneClassifier(sr.SVC(kernel="precomputed"), n_jobs=2)
    search = sr.GridSearchCV(model, {}, cv=2, error_score="raise").fit(x @ x.T, [10, 30, 20, 30, 20, 10])
    assert search.best_score_ == 1.
    assert_array_equal(search.predict(x.T), [10, 20, 30])


def test_rejected_single_class_keeps_previous_pairs():
    model = sr.OneVsOneClassifier(sr.RidgeClassifier()).fit(X, Y)
    before = model.predict(X)
    with pytest.raises(ValueError, match="class"):
        model.fit(X, np.zeros(len(Y)))
    assert_array_equal(model.predict(X), before)


def _bit_scores(model, query):
    return np.column_stack([
        bit.decision_function(query) if hasattr(bit, "decision_function")
        else bit.predict_proba(query)[:, 1] for bit in model.estimators_
    ])


def _nearest(model, scores):
    # Independent small oracle: a single classes-by-bits difference per row.
    return model.classes_[[np.sum((model.code_book_ - row)**2, axis=1).argmin() for row in scores]]


def test_shared_large_margin_leaves_the_other_bit_decisive():
    model = sr.OutputCodeClassifier(sr.RidgeClassifier(), code_size=.75, random_state=14)
    model.fit(np.eye(3), [10, 20, 30])
    assert_array_equal(model.code_book_, [[1, 1], [1, -1], [-1, 1]])
    q = np.array([[2e9 - 4., 1e9, 0.]])
    first, second = _bit_scores(model, q)[0]
    assert first > 1e8 and second < 0.
    # The second word wins on the only bit that differs from each rival.
    assert_array_equal(model.predict(q), [20])


def test_nearest_word_uses_continuous_margins_of_the_actual_book():
    model = sr.OutputCodeClassifier(sr.RidgeClassifier(), random_state=0).fit(X, Y)
    q = [[4., 0.], [0., 0.], [-2., 1.]]
    nearest = _nearest(model, _bit_scores(model, q))
    assert nearest[0] == 30
    assert_array_equal(model.predict(q), nearest)


@pytest.mark.parametrize("base", [sr.RidgeClassifier(), sr.LogisticRegression(),
                                  sr.KNeighborsClassifier(n_neighbors=3)])
@pytest.mark.parametrize("size,seed", [(.5, 1), (1.5, 0), (2., 13)])
def test_seeded_code_words_responses_and_decoding(base, size, seed):
    labels = np.array(["z", "z", "a", "a", "b", "b"])
    options = dict(code_size=size, random_state=seed)
    model = sr.OutputCodeClassifier(base, **options).fit(X, labels)
    ref = OutputCodeClassifier(base, **options).fit(X, labels)
    assert_array_equal(model.classes_, ref.classes_)
    assert model.code_book_.shape == (3, int(3 * size))
    assert_array_equal(model.code_book_, ref.code_book_)
    if size == .5:
        assert_array_equal(model.code_book_[0], model.code_book_[2])
    q = np.array([[4., 0.], [1., -3.], [-2., 2.], [0., 0.]])
    scores = _bit_scores(model, q)
    assert_allclose(scores, _bit_scores(ref, q), atol=1e-13)
    assert_array_equal(model.predict(q), _nearest(model, scores))
    assert_array_equal(model.predict(q), ref.predict(q))


def test_probability_words_keep_constant_bits_and_the_first_exact_tie():
    x = np.zeros((4, 1))
    model = sr.OutputCodeClassifier(sr.DummyClassifier(), random_state=0).fit(x, [8, 1, 8, 5])
    assert_array_equal(model.code_book_, [[1, 1, 1, 1], [0, 1, 0, 1], [1, 0, 1, 1]])
    scores = _bit_scores(model, [[0.]])
    assert_array_equal(scores, [[.75, .5, .75, 1.]])
    assert_array_equal(np.sum((model.code_book_ - scores)**2, axis=1), [3/8, 11/8, 3/8])
    assert_array_equal(model.predict([[0.]]), [1])


def test_output_code_advances_a_supplied_random_state_by_one_book_per_fit():
    stream = np.random.RandomState(617)
    control = np.random.RandomState(617)
    model = sr.OutputCodeClassifier(sr.RidgeClassifier(), random_state=stream)
    for _ in range(2):
        model.fit(X, Y)
        expected = np.where(control.uniform(size=(3, 4)) > .5, 1., -1.)
        assert_array_equal(model.code_book_, expected)
    assert stream.uniform() == control.uniform()


@pytest.mark.parametrize("size", [0., -.5, .1, np.nan, np.inf])
def test_output_code_rejects_unusable_width_without_replacing_a_fit(size):
    model = sr.OutputCodeClassifier(sr.RidgeClassifier(), random_state=0).fit(X, Y)
    before = model.predict(X)
    with pytest.raises(ValueError):
        model.set_params(code_size=size).fit(X, Y)
    assert_array_equal(model.predict(X), before)
