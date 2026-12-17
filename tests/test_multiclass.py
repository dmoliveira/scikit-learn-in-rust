"""Compare the individual binary responses as well as the decoded labels."""
import inspect
from itertools import count
import pickle
from threading import Barrier, get_ident

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import cross_val_score
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils import get_tags

import sklearn_rust as sr


X = np.array([[1, 3], [1, 2], [-1, 3], [-2, 0], [0, 2], [3, -2]])
Y = np.array([10, 10, 20, 20, 30, 30])


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array])
@pytest.mark.parametrize("strategy", [sr.OneVsRestClassifier, sr.OneVsOneClassifier, sr.OutputCodeClassifier])
def test_in_place_scaling_is_private_to_each_binary_fit_and_response(strategy, storage):
    def fit(x, copy):
        scale = sr.StandardScaler(copy=copy, with_mean=not sparse.issparse(x))
        base = sr.Pipeline([("scale", scale), ("model", sr.LogisticRegression())])
        opts = dict(random_state=2, code_size=4.) if strategy is sr.OutputCodeClassifier else {}
        return strategy(base, **opts).fit(x, Y)

    train = storage(X.astype(float))
    query = train.copy()
    ref = fit(train.copy(), True)
    model = fit(train, False)
    assert_array_equal(train.toarray() if sparse.issparse(train) else train, X)
    for method in ("predict", "decision_function", "predict_proba"):
        if hasattr(ref, method):
            expected = getattr(ref, method)(query.copy())
            assert_array_equal(getattr(model, method)(query), expected)
            assert_array_equal(query.toarray() if sparse.issparse(query) else query, X)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csc_matrix])
def test_parallel_indicator_members_can_write_features_and_targets(storage):
    class InPlace(sr.Ridge):
        def fit(self, x, y):
            assert_array_equal(x, X)
            self.label = y[0]
            x.fill(0.)
            y.fill(0)
            return self

        def predict(self, x):
            assert_array_equal(x, X)
            x.fill(self.label)
            return x[:, 0]

    x = X.astype(float)
    bits = np.column_stack([Y == 10, Y == 20]).astype(np.intp)
    y = storage(bits.copy())
    model = sr.OneVsRestClassifier(InPlace(), n_jobs=2).fit(x, y)
    out = model.predict(x)
    assert_array_equal(out.toarray() if sparse.issparse(out) else out, [[1, 0]] * len(X))
    assert_array_equal(x, X)
    assert_array_equal(y.toarray() if sparse.issparse(y) else y, bits)


@pytest.mark.parametrize("freeze", [sr.FrozenEstimator, FrozenEstimator])
@pytest.mark.parametrize("pipeline", [None, sr.Pipeline, Pipeline])
@pytest.mark.parametrize("strategy", [sr.OneVsRestClassifier, sr.OneVsOneClassifier, sr.OutputCodeClassifier])
def test_frozen_binary_members_share_a_fit_but_not_template_edits(strategy, pipeline, freeze):
    original = sr.LogisticRegression().fit(X, Y == 10)
    replacement = sr.LogisticRegression().fit(X, Y != 10)
    frozen = freeze(original)
    template = pipeline([("last", frozen)]) if pipeline else frozen
    opts = dict(random_state=2, code_size=4.) if strategy is sr.OutputCodeClassifier else {}
    model = strategy(template, n_jobs=2, **opts).fit(X, Y)
    # Skip constant code bits, which did not fit a classifier.
    members = [m.named_steps["last"] if pipeline else m for m in model.estimators_
               if isinstance(m, pipeline or freeze)]
    assert len(members) >= 2
    frozen.set_params(estimator=replacement)
    assert all(m.estimator is original for m in members)
    assert_array_equal(members[0].predict(X), original.predict(X))
    members[0].set_params(estimator=replacement)
    assert all(m.estimator is original for m in members[1:])
    assert_array_equal(members[1].predict(X), original.predict(X))


@pytest.mark.parametrize("strategy", [OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier])
def test_parallel_binary_fits_preserve_class_pair_and_bit_order(strategy):
    workers = set()
    calls = count()
    first_two = Barrier(2, timeout=10)

    class Traced(sr.RidgeClassifier):
        def fit(self, X, y):
            workers.add(get_ident())
            if next(calls) < 2:
                first_two.wait()
            return super().fit(X, y)

    x = sparse.csr_array(np.arange(30.).reshape(15, 2))
    y = np.arange(15) % 5
    opts = {"random_state": 0, "code_size": 2.} if strategy is OutputCodeClassifier else {}
    ref = strategy(sr.RidgeClassifier(), **opts).fit(x, y)
    model = getattr(sr, strategy.__name__)(Traced(), n_jobs=2, **opts).fit(x, y)
    assert len(workers) == 2 and clone(model).n_jobs == 2
    assert_array_equal(model.predict(x), ref.predict(x))
    for actual, expected in zip(model.estimators_, ref.estimators_, strict=True):
        assert_array_equal(actual.decision_function(x), expected.decision_function(x))
    previous = model.estimators_
    with pytest.raises(ValueError, match="n_jobs"):
        model.set_params(n_jobs=0).fit(x, y)
    assert model.estimators_ is previous
    assert_array_equal(model.predict(x), ref.predict(x))


def test_invalid_worker_count_does_not_draw_an_output_code_book():
    stream = np.random.RandomState(17)
    model = sr.OutputCodeClassifier(sr.RidgeClassifier(), random_state=stream, n_jobs=1.5)
    with pytest.raises(ValueError, match="n_jobs"):
        model.fit(X, Y)
    assert stream.uniform() == np.random.RandomState(17).uniform()


def test_one_vs_rest_progress_keeps_the_reference_stream_and_clone_settings(capsys):
    base = sr.RidgeClassifier()
    model = sr.OneVsRestClassifier(base)
    ref = OneVsRestClassifier(base)
    assert inspect.signature(type(model)) == inspect.signature(type(ref))
    assert model.get_params() == ref.get_params()
    expected = model.fit(X, Y).predict(X)
    assert capsys.readouterr() == ("", "")
    for level in (True, 10, 50):
        ref.set_params(verbose=level).fit(X, Y)
        reference = capsys.readouterr()
        fitted = clone(model.set_params(n_jobs=2, verbose=level)).fit(X, Y)
        output = capsys.readouterr()
        assert tuple(map(bool, output)) == tuple(map(bool, reference))
        report = output.out or output.err
        assert "Done 3 of 3" in report
        assert report.count("Fitted class index") == (3 if level >= 10 else 0)
        assert_array_equal(fitted.predict(X), expected)
    for invalid in (-1, "1", 1.5):
        with pytest.raises(ValueError, match="verbose"):
            model.set_params(verbose=invalid).fit(X, Y + 1)
        assert_array_equal(model.predict(X), expected)


@pytest.mark.parametrize("storage", [sparse.coo_matrix, sparse.csc_array, sparse.csr_matrix])
@pytest.mark.parametrize("strategy", [OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier])
def test_sparse_binary_fits_and_continuous_responses(monkeypatch, storage, strategy):
    query = storage([[0., 0.], [4., 0.], [-1., 2.], [0., 1.]])
    train = storage(X)
    # Seed zero gives both informative and constant code columns.
    options = {"random_state": 0} if strategy is OutputCodeClassifier else {}
    base = sr.LogisticRegression if strategy is OneVsRestClassifier else sr.RidgeClassifier
    ref = strategy(base(), **options).fit(train, Y)
    expected = ref.predict(query)
    if strategy is OneVsOneClassifier:
        responses = ref.decision_function(query)
    elif strategy is OneVsRestClassifier:
        responses = ref.predict_proba(query)
    else:
        responses = _bit_scores(ref, query)

    def reject_dense(*args, **kwargs):
        pytest.fail("expanded sparse features to a dense matrix")

    for kind in {storage, sparse.csr_array, sparse.csr_matrix}:
        monkeypatch.setattr(kind, "toarray", reject_dense)
    model = getattr(sr, strategy.__name__)(base(), **options).fit(train, Y)
    with pytest.raises(ValueError):
        model.fit(train, Y[:-1])
    with pytest.raises(ValueError):
        model.predict(storage((2, 3)))
    assert_array_equal(model.predict(query), expected)
    if strategy is OneVsOneClassifier:
        assert_allclose(model.decision_function(query), responses, atol=1e-13)
    elif strategy is OneVsRestClassifier:
        assert_allclose(model.predict_proba(query), responses, atol=1e-13)
    else:
        assert_array_equal(model.code_book_, ref.code_book_)
        assert_allclose(_bit_scores(model, query), responses, atol=1e-13)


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


def test_precomputed_pairs_keep_training_columns_in_target_order():
    x = np.array([[-1., 0.], [0., 1.], [2., 0.], [-2., 0.], [0., 3.], [2.5, 0.]])
    y = np.array(["a", "b", "c", "a", "b", "c"])
    gram, query = x @ x.T, x[[5, 0, 4]] @ x.T
    base = sr.Pipeline([("center", sr.KernelCenterer()), ("line", sr.RidgeClassifier())])
    ref = OneVsOneClassifier(base).fit(gram, y)
    model = sr.OneVsOneClassifier(base).fit(gram, y)
    assert model.n_classes_ == 3 and model.n_features_in_ == len(y)
    assert_array_equal(model.pairwise_indices_, [[0, 1, 3, 4], [0, 2, 3, 5], [1, 2, 4, 5]])
    assert_array_equal(model.pairwise_indices_, ref.pairwise_indices_)
    assert [m.n_features_in_ for m in model.estimators_] == [4, 4, 4]
    with pytest.raises(ValueError, match="square"):
        model.fit(gram[:, :-1], y)
    with pytest.raises(ValueError):
        model.predict(query[:, :4])
    # Changing the template must not change the column layout of a fitted pair.
    model.set_params(estimator=sr.RidgeClassifier())
    assert_array_equal(model.predict(query), ["c", "a", "b"])
    assert_allclose(model.decision_function(query), ref.decision_function(query), atol=1e-13, rtol=0)
    model.fit(x, y)
    assert model.pairwise_indices_ is None
    assert_array_equal(model.predict(x), OneVsOneClassifier(sr.RidgeClassifier()).fit(x, y).predict(x))


@pytest.mark.filterwarnings("ignore:Precomputed sparse input was not sorted:sklearn.exceptions.EfficiencyWarning")
def test_sparse_precomputed_pairs_restore_different_column_counts():
    x = np.array([2., 5., 1., 0., 4., 12., 1., 8., 10.])
    y = np.array([0, 1, 0, 0, 1, 2, 0, 1, 2])
    # Add a constant so even a zero distance is stored as a sparse edge.
    train = 1 + np.abs(x[:, None] - x)
    query = 1 + np.abs(np.array([[1.1], [4.4], [11.]]) - x)
    base = KNeighborsClassifier(1, metric="precomputed")
    ref = OneVsOneClassifier(base).fit(train, y)
    model = sr.OneVsOneClassifier(base, n_jobs=2).fit(sparse.coo_matrix(train), y)
    restored = pickle.loads(pickle.dumps(model))
    assert [len(rows) for rows in restored.pairwise_indices_] == [7, 6, 5]
    assert_array_equal(restored.predict(sparse.csr_array(query)), [0, 1, 2])
    assert_array_equal(restored.decision_function(sparse.csc_matrix(query)), ref.decision_function(query))


def test_precomputed_pair_vote_and_unavailable_margin_cannot_change_probability_input():
    class InPlace(KNeighborsClassifier):
        def predict(self, x):
            votes = super().predict(x)
            x.fill(0.)
            return votes

        def decision_function(self, x):
            assert np.all(x > 0)
            x.fill(0.)
            raise NotImplementedError

    positions = np.arange(len(X), dtype=float)
    train = 1 + np.abs(positions[:, None] - positions)
    query = train[[3, 1, 5]]
    ref = OneVsOneClassifier(KNeighborsClassifier(1, metric="precomputed")).fit(train, Y)
    model = sr.OneVsOneClassifier(InPlace(1, metric="precomputed")).fit(train, Y)
    assert_array_equal(model.decision_function(query), ref.decision_function(query))
    assert_array_equal(query, train[[3, 1, 5]])


@pytest.mark.parametrize("freeze", [sr.FrozenEstimator, FrozenEstimator])
@pytest.mark.parametrize("width", [4, 6])
def test_frozen_pairs_keep_external_distance_columns_even_for_square_batches(freeze, width):
    refs = np.arange(width, dtype=float)
    base = KNeighborsClassifier(1, metric="precomputed").fit(
        abs(refs[:, None] - refs), refs >= 2)
    distances = abs(np.arange(len(Y))[:, None] - refs)
    # Every pair votes for its smaller class below 2 and its larger class otherwise.
    expected = np.where(base.predict(distances), 30, 10)
    for template in (freeze(base), sr.Pipeline([("inner", Pipeline([("fixed", freeze(base))]))])):
        model = sr.OneVsOneClassifier(template, n_jobs=2).fit(distances, Y)
        assert model.pairwise_indices_ is None
        assert not get_tags(model).input_tags.pairwise
        assert_array_equal(pickle.loads(pickle.dumps(model)).predict(distances), expected)
        assert_array_equal(cross_val_score(model, distances, Y, cv=2, error_score="raise"),
                           [2/3, 2/3])
    assert get_tags(base).input_tags.pairwise


def test_trainable_pairs_find_the_first_consumer_after_an_empty_transform():
    x = np.arange(len(Y), dtype=float)
    distances = abs(x[:, None] - x)
    base = KNeighborsClassifier(1, metric="precomputed")
    skip = Pipeline([("off", "passthrough")])
    template = sr.Pipeline([("skip", skip), ("knn", base)])
    model = sr.OneVsOneClassifier(template).fit(distances, Y)
    assert get_tags(model).input_tags.pairwise
    assert_array_equal(model.predict(distances), Y)
    assert_array_equal(cross_val_score(model, distances, Y, cv=2, error_score="raise"),
                       cross_val_score(OneVsOneClassifier(base), distances, Y, cv=2))


@pytest.mark.parametrize("strategy", [OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier])
def test_precomputed_distances_follow_both_the_cv_fold_and_the_binary_fit(strategy):
    x = np.array([-1., 3., 9., -2., 4., 10.])
    distances = np.abs(x[:, None] - x)
    y = np.array([1, 2, 3, 1, 2, 3])
    folds = [([4, 5, 3], [1, 0, 2]), ([2, 0, 1], [5, 3, 4])]
    base = KNeighborsClassifier(1, metric="precomputed")
    options = dict(code_size=3., random_state=2) if strategy is OutputCodeClassifier else {}
    model = getattr(sr, strategy.__name__)(base, **options)
    assert get_tags(model).input_tags.pairwise
    # The pinned OutputCodeClassifier does not forward the pairwise tag.
    # Slice the square training blocks explicitly for the reference.
    ref = [strategy(base, **options).fit(distances[np.ix_(train, train)], y[train])
           .score(distances[np.ix_(test, train)], y[test]) for train, test in folds]
    assert_array_equal(ref, [1., 1.])
    assert_array_equal(cross_val_score(model, distances, y, cv=folds, error_score="raise"), ref)
    search = sr.GridSearchCV(model, {}, cv=folds).fit(distances, y)
    assert_array_equal(search.cv_results_["mean_test_score"], [np.mean(ref)])
    assert not get_tags(model.set_params(estimator=sr.RidgeClassifier())).input_tags.pairwise


@pytest.mark.parametrize("base", [
    DummyClassifier(strategy="constant", constant=1), sr.LogisticRegression(),
    sr.RidgeClassifier(), sr.Ridge(),
])
def test_binary_one_vs_rest_uses_one_positive_class_model(base):
    y = np.array(["z", "z", "z", "a", "a", "a"])
    x = sparse.csr_matrix(np.arange(6.)[:, None])
    q = sparse.csc_array([[1.], [2.5], [4.]])
    model = sr.OneVsRestClassifier(base).fit(x, y)
    ref = OneVsRestClassifier(base).fit(x, y)
    assert len(model.estimators_) == len(ref.estimators_) == 1
    assert model.n_classes_ == 2 and not model.multilabel_
    assert_array_equal(model.classes_, ref.classes_)
    assert_array_equal(model.predict(q), ref.predict(q))
    for name in ("decision_function", "predict_proba"):
        assert hasattr(model, name) == hasattr(ref, name)
        if hasattr(ref, name):
            response = getattr(model, name)
            assert response.__name__ == name
            assert_allclose(response(q), getattr(ref, name)(q), atol=1e-13)
    if isinstance(base, DummyClassifier):
        # Two constant-positive fits would instead tie at [0.5, 0.5].
        assert_array_equal(model.predict_proba(q), [[0., 1.]] * 3)
        assert_array_equal(model.predict(q), ["z"] * 3)


def test_one_vs_rest_uses_margins_even_when_probabilities_disagree():
    class UniformProbabilities(sr.RidgeClassifier):
        def predict_proba(self, X):
            return np.full((X.shape[0], 2), .5)

    model = sr.OneVsRestClassifier(UniformProbabilities()).fit(X, Y)
    ref = OneVsRestClassifier(UniformProbabilities()).fit(X, Y)
    assert np.unique(ref.predict(X)).size > 1
    assert_array_equal(model.predict(X), ref.predict(X))
    assert_array_equal(model.decision_function(X), ref.decision_function(X))
    assert_allclose(model.predict_proba(X), 1 / 3)


@pytest.mark.parametrize("error", [AttributeError, NotImplementedError])
def test_one_vs_rest_uses_the_probability_cutoff_when_a_margin_is_unavailable(error):
    class ProbabilityFallback(sr.LogisticRegression):
        def decision_function(self, X):
            raise error("no margins for this fit")

        def predict_proba(self, X):
            p = np.array([.2, .5, np.nextafter(.5, 1.)])
            return np.column_stack([1. - p, p])

    model = sr.OneVsRestClassifier(ProbabilityFallback())
    labels = np.where(Y == 10, "a", "b")
    assert_array_equal(model.fit(X, labels).predict(X[:3]), ["a", "a", "b"])
    indicators = sparse.csr_matrix(np.column_stack([Y == 10, Y == 20]))
    assert_array_equal(model.fit(X, indicators).predict(X[:3]).toarray(), [[0, 0], [0, 0], [1, 1]])


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix, sparse.coo_array])
@pytest.mark.parametrize("base", [sr.LogisticRegression(), sr.Ridge(), KNeighborsClassifier(1)])
def test_two_indicator_columns_are_independent_labels_not_one_binary_fit(storage, base):
    y = storage([[1, 0], [1, 1], [0, 1], [0, 0], [1, 1], [1, 0]])
    x = sparse.csr_array(X)
    query = x[[1, 3, 5]]
    model = sr.OneVsRestClassifier(base, n_jobs=2).fit(x, y)
    ref = OneVsRestClassifier(base).fit(x, y)
    assert get_tags(model).target_tags.multi_output
    assert model.multilabel_ and len(model.estimators_) == model.n_classes_ == 2
    assert_array_equal(model.classes_, [0, 1])
    assert model.label_binarizer_.sparse_input_ == sparse.issparse(y)
    restored = pickle.loads(pickle.dumps(model))
    actual, expected = restored.predict(query), ref.predict(query)
    if sparse.issparse(y):
        assert sparse.isspmatrix_csr(actual)
        actual, expected = actual.toarray(), expected.toarray()
    assert_array_equal(actual, expected, strict=True)
    assert restored.score(x, y, sample_weight=np.arange(6)) == ref.score(x, y, sample_weight=np.arange(6))
    for method in ("predict_proba", "decision_function"):
        assert hasattr(restored, method) == hasattr(ref, method)
        if hasattr(ref, method):
            assert_array_equal(getattr(restored, method)(query), getattr(ref, method)(query))
    if isinstance(base, KNeighborsClassifier):
        assert_array_equal(restored.predict_proba(query), [[1, 1], [0, 0], [1, 0]])
    # A dense column of ordinary labels still describes a single output.
    restored.fit(x, Y[:, None])
    assert not restored.multilabel_ and restored.predict(query).shape == (3,)


def test_unrelated_constant_labels_do_not_change_another_columns_margin_threshold():
    class SmallMargin(sr.RidgeClassifier):
        def decision_function(self, X):
            return np.full(X.shape[0], .125)

    model = sr.OneVsRestClassifier(SmallMargin())
    for order in ([0, 1, 2], [1, 2, 0]):
        y = np.column_stack([np.zeros(6), Y == 10, np.ones(6)])[:, order]
        with pytest.warns(UserWarning, match="all training examples"):
            model.fit(X, y)
        assert_array_equal(model.decision_function(X[:1]), np.array([[0., .125, 1.]])[:, order])
        assert_array_equal(model.predict(X[:1]), np.array([[0, 1, 1]])[:, order])
        assert not hasattr(model, "predict_proba")


def test_sparse_indicator_fits_keep_columns_sparse_and_publish_only_complete_models(monkeypatch):
    x = sparse.csr_matrix(X)
    y = sparse.csc_array([[1, 0, 1], [0, 1, 1], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 1]])
    expected = sr.OneVsRestClassifier(sr.RidgeClassifier()).fit(X, y.toarray()).predict(X)

    def reject_dense(*args, **kwargs):
        pytest.fail("expanded a sparse feature or target matrix")

    for cls in (sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array):
        monkeypatch.setattr(cls, "toarray", reject_dense)
    model = sr.OneVsRestClassifier(sr.RidgeClassifier(), n_jobs=2).fit(x, y)
    previous = model.estimators_
    for bad in (y[:-1], y * 2, y[:, :0]):
        with pytest.raises(ValueError):
            model.fit(x, bad)
    assert model.estimators_ is previous
    assert (model.predict(x) != sparse.csr_matrix(expected)).nnz == 0
    assert model.score(x, expected) == 1.


@pytest.mark.parametrize("method", ["predict_proba", "decision_function"])
def test_one_vs_rest_captures_each_column_before_the_next_member_reuses_it(method):
    scratch = np.empty((len(X), 2), order="F")

    class Shared(sr.LogisticRegression):
        def predict_proba(self, X):
            scratch[:] = super().predict_proba(X)
            return scratch

        def decision_function(self, X):
            scratch[:, 0] = super().decision_function(X)
            return scratch[:, 0]

    x = sparse.csr_array(X)
    ref = sr.OneVsRestClassifier(sr.LogisticRegression()).fit(x, Y)
    model = sr.OneVsRestClassifier(Shared()).fit(x, Y)
    assert_array_equal(getattr(model, method)(x), getattr(ref, method)(x))


@pytest.mark.parametrize("binary", [False, True])
def test_one_vs_rest_checks_sample_axes_before_flattening_or_comparing(binary):
    class Short(sr.Ridge):
        def predict(self, X):
            return np.ones(1)

    class Transposed(sr.RidgeClassifier):
        def decision_function(self, X):
            return super().decision_function(X)[None, :]

    y = Y > 10 if binary else Y
    with pytest.raises(ValueError, match="one binary score per sample"):
        sr.OneVsRestClassifier(Short()).fit(X, y).predict(X)
    model = sr.OneVsRestClassifier(Transposed()).fit(X, y)
    with pytest.raises(ValueError, match="one binary score per sample"):
        model.decision_function(X)


@pytest.mark.parametrize("shape", [(1, 2), (len(X), 1), (len(X), 3)])
def test_binary_probabilities_must_have_two_columns_and_one_row_per_query(shape):
    class BadColumns(sr.KNeighborsClassifier):
        def predict_proba(self, X):
            return np.full(shape, 1. / shape[1])

    base = BadColumns(1)
    ovr = sr.OneVsRestClassifier(base).fit(X, Y)
    with pytest.raises(ValueError, match="two probabilities per sample"):
        ovr.predict_proba(X)
    for model in [ovr, sr.OneVsOneClassifier(base).fit(X, Y),
                  sr.OutputCodeClassifier(base, random_state=42).fit(X, Y)]:
        with pytest.raises(ValueError, match="two probabilities per sample"):
            model.predict(X)


def test_single_observed_label_uses_a_constant_model():
    x = sparse.csr_array(X)
    model = sr.OneVsRestClassifier(sr.RidgeClassifier())
    assert not hasattr(model, "predict_proba")
    with pytest.warns(UserWarning, match="all training examples"):
        model.fit(x, np.full(len(Y), 7))
    assert_array_equal(model.predict(x), np.full(len(Y), 7))
    assert_array_equal(model.predict_proba(x), [[1., 0.]] * len(Y))
    model.fit(x, Y)
    assert not hasattr(model, "predict_proba")


@pytest.mark.parametrize("y", [Y * 0, sparse.csr_array(np.column_stack([Y * 0, Y > 0]))])
def test_constant_one_vs_rest_responses_require_a_query_row(y):
    model = sr.OneVsRestClassifier(sr.RidgeClassifier())
    with pytest.warns(UserWarning, match="all training examples"):
        model.fit(X, y)
    for query in (X[:0, ::-1], sparse.csr_array(X[:0])):
        for method in (model.predict, model.decision_function, model.predict_proba):
            with pytest.raises(ValueError, match="sample"):
                method(query)
    assert model.score(X, y) == 1.


def test_multilabel_members_validate_strided_empty_queries_without_losing_the_fit():
    x = X.astype(float)
    model = sr.OneVsRestClassifier(sr.Ridge()).fit(x, np.column_stack([Y == 10, Y == 20]))
    before = model.predict(x)
    with pytest.raises(ValueError):
        model.predict(x[:0, ::-1])
    assert_array_equal(model.predict(x), before)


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


def test_pairwise_vote_survives_the_same_estimators_probability_call():
    x = np.eye(3)
    y = [10, 20, 30]
    scratch = np.empty((len(x), 2), dtype=np.uintp)

    class Shared(sr.KNeighborsClassifier):
        def predict(self, X):
            scratch[:, 0] = super().predict(X)
            return scratch[:, 0]

        def predict_proba(self, X):
            # With one neighbor, both probabilities are exact zeros and ones.
            # The first probability overwrites the vote with its complement.
            scratch[:] = super().predict_proba(X)
            return scratch

    model = sr.OneVsOneClassifier(Shared(1)).fit(x, y)
    ref = sr.OneVsOneClassifier(sr.KNeighborsClassifier(1)).fit(x, y)
    assert_array_equal(model.predict(x), y)
    assert_array_equal(model.decision_function(x), ref.decision_function(x))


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
    model = sr.OutputCodeClassifier(sr.RidgeClassifier(), random_state=stream, n_jobs=2)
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
