import inspect
import pickle

import numpy as np
import pytest
from scipy import sparse
from sklearn import linear_model, multioutput, neighbors
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold

import sklearn_rust as rust


X = np.arange(6.)[:, None]
Y = np.c_[X, 10 + X]
LABELS = np.c_[X >= 2, X < 4].astype(int)


@pytest.mark.parametrize("name,base,y", [
    ("RegressorChain", rust.Ridge, Y), ("ClassifierChain", rust.RidgeClassifier, LABELS),
])
def test_chain_constructor_nested_parameters_and_verbose_order(name, base, y, capsys):
    chain = getattr(rust, name)
    reference = getattr(multioutput, name)
    assert inspect.signature(chain) == inspect.signature(reference)
    template = base()
    model = chain(estimator=template, order=[1, 0])
    ref = reference(estimator=template, order=[1, 0])
    assert model.get_params() == ref.get_params()
    model.set_params(estimator__alpha=2.).fit(X, y)
    assert not capsys.readouterr().out
    fresh = clone(model).set_params(verbose=True)
    assert fresh.estimator is not template and fresh.estimator.alpha == 2.
    assert not hasattr(fresh, "estimators_")
    fresh.fit(X, y)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "(1 of 2) Processing order 1" in lines[0]
    assert "(2 of 2) Processing order 0" in lines[1]
    np.testing.assert_array_equal(fresh.predict(X), model.predict(X))
    with pytest.raises(ValueError, match="verbose"):
        model.set_params(verbose="false").fit(X, y)


@pytest.mark.parametrize("chain,base,y", [
    (rust.RegressorChain, rust.Ridge, Y), (rust.ClassifierChain, rust.RidgeClassifier, LABELS),
])
def test_legacy_chain_keywords_and_fitted_state_use_a_single_template(chain, base, y):
    model = chain(base_estimator=base()).set_params(base_estimator__alpha=2.).fit(X, y)
    assert model.base_estimator is model.estimator and model.estimator.alpha == 2.
    assert "base_estimator" not in model.get_params()
    with pytest.raises(TypeError, match="estimator"):
        chain(estimator=base(), base_estimator=base())
    with pytest.raises(TypeError, match="estimator"):
        model.set_params(estimator__alpha=2., base_estimator__alpha=3.)
    before = model.predict(X)
    # Older checkpoints stored base_estimator and only the fitted links and order.
    state = vars(model)
    state["base_estimator"] = state.pop("estimator")
    for key in ("cv", "verbose", "chain_method", "classes_", "chain_method_"):
        state.pop(key, None)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.cv is None and not restored.verbose
    assert restored.get_params()["estimator__alpha"] == 2.
    if chain is rust.ClassifierChain:
        assert restored.chain_method == restored.chain_method_ == "predict"
        np.testing.assert_array_equal(restored.classes_, [[0, 1], [0, 1]])
    np.testing.assert_array_equal(restored.predict(X), before)
    np.testing.assert_array_equal(clone(restored).fit(X, y).predict(X), before)


@pytest.mark.parametrize("storage", [sparse.csr_matrix, sparse.csc_array, sparse.coo_matrix])
@pytest.mark.parametrize("name,base,targets", [
    ("MultiOutputRegressor", "Ridge", Y), ("RegressorChain", "Ridge", Y),
    ("MultiOutputClassifier", "RidgeClassifier", LABELS), ("ClassifierChain", "RidgeClassifier", LABELS),
])
def test_sparse_multioutput_keeps_features_sparse_through_each_fit_and_query(monkeypatch, storage, name, base, targets):
    options = {"order": [1, 0]} if name.endswith("Chain") else {}
    train = storage(X)
    query = np.array([[.25], [2.5], [4.75]])
    reference = getattr(multioutput, name)(getattr(linear_model, base)(), **options).fit(train, targets)
    expected = reference.predict(storage(query))
    model = getattr(rust, name)(getattr(rust, base)(), **options)
    with pytest.raises(NotFittedError):
        model.predict(train)

    def reject_dense(*args, **kwargs):
        pytest.fail("expanded a sparse feature matrix")

    for kind in {storage, sparse.csr_matrix, sparse.csr_array}:
        monkeypatch.setattr(kind, "toarray", reject_dense)
    model.fit(train, targets)
    assert model.n_features_in_ == 1
    assert [m.n_features_in_ for m in model.estimators_] == ([1, 2] if options else [1, 1])
    with pytest.raises(ValueError):
        model.fit(train, targets[:-1])
    with pytest.raises(ValueError):
        model.predict(storage(Y))
    for rows in (query, storage(query)):
        if base == "Ridge":
            # Allow roundoff from the sparse and dense Ridge solves.
            np.testing.assert_allclose(model.predict(rows), expected, atol=1e-12, rtol=0)
        else:
            np.testing.assert_array_equal(model.predict(rows), expected)


@pytest.mark.parametrize("chain", [False, True])
def test_sparse_output_jobs_and_held_out_feedback_keep_exact_label_columns(chain):
    # The second target cannot be appended as a float; the two IDs would coincide.
    x = sparse.csr_array(np.tile([[-1.], [1.]], (6, 1)))
    y = [[-3, 2**63, "a"], [7, 2**63 + 1, "b"]] * 6
    base = rust.RidgeClassifier()
    model = (rust.ClassifierChain(base, order=[1, 2, 0], cv=3) if chain
             else rust.MultiOutputClassifier(base, n_jobs=2))
    model = pickle.loads(pickle.dumps(model.fit(x, y)))
    assert model.predict(x).tolist() == y
    assert model.score(x, y) == 1.
    rounded = [[a, float(b), c] for a, b, c in y]
    assert model.score(x, rounded) == .5
    if chain:
        assert model.score(x, rounded, sample_weight=[3., 1.] * 6) == .75
        # Compare the actual held-out feedback with a fit on explicit codes.
        codes = np.tile([0, 1], 6)
        expected = rust.ClassifierChain(base, cv=3).fit(x, np.column_stack([codes] * 3))
        for link, control in zip(model.estimators_, expected.estimators_, strict=True):
            np.testing.assert_array_equal(link.coef_, control.coef_)


def test_multioutput_probabilities_on_all_zero_sparse_rows():
    # A feature matrix with no stored entries is still a valid training set.
    x = sparse.csr_array((len(LABELS), 3))
    query = sparse.csc_matrix((2, 3))
    model = rust.MultiOutputClassifier(rust.LogisticRegression()).fit(x, LABELS)
    ref = multioutput.MultiOutputClassifier(rust.LogisticRegression()).fit(x, LABELS)
    for actual, expected in zip(model.predict_proba(query), ref.predict_proba(query), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("name", ["MultiOutputClassifier", "ClassifierChain"])
def test_subset_accuracy_never_broadcasts_labels_across_outputs_or_rows(name):
    y = np.column_stack([X[:, 0] >= 3] * 2).astype(int)
    query = np.zeros((4, 1))
    model = getattr(rust, name)(rust.RidgeClassifier()).fit(X, y)
    ref = getattr(multioutput, name)(linear_model.RidgeClassifier()).fit(X, y)
    correct = np.zeros((4, 2), dtype=int)
    assert model.score(query, correct) == ref.score(query, correct) == 1.
    for partial in ([0], correct[:, 0], correct[:, :1], correct[:, :, None]):
        with pytest.raises(ValueError):
            model.score(query, partial)
    # One row of labels is not a complete target matrix for four samples.
    with pytest.raises(ValueError):
        model.score(query, correct[:1])
    correct[1, 0] = 1
    assert model.score(query, correct) == ref.score(query, correct) == .75


def test_only_a_single_link_chain_accepts_a_flat_accuracy_target():
    y = LABELS[:, :1]
    for module in (rust, multioutput):
        chain = module.ClassifierChain(rust.RidgeClassifier()).fit(X, y)
        assert chain.score(X, y.ravel()) == chain.score(X, y)
        independent = module.MultiOutputClassifier(rust.RidgeClassifier()).fit(X, y)
        with pytest.raises(ValueError):
            independent.score(X, y.ravel())


@pytest.mark.parametrize("weights,expected", [
    ([1, 4, 2, 3], .4), ([0, 4, 2, 0], 0.), ([-1, 4, 2, 3], .25),
])
def test_chain_accuracy_weights_whole_rows_not_individual_labels(weights, expected):
    # Rows 1 and 2 both fail, whether one or both of their labels is wrong.
    y = np.column_stack([X[:, 0] >= 3] * 2).astype(int)
    query = sparse.csr_array((4, 1))
    targets = np.array([[0, 0], [1, 0], [1, 1], [0, 0]])
    for chain in (rust.ClassifierChain, multioutput.ClassifierChain):
        model = chain(rust.RidgeClassifier(), order=[1, 0]).fit(X, y)
        assert model.score(query, targets) == .5
        assert model.score(query, targets, sample_weight=weights) == expected


@pytest.mark.parametrize("weights", [
    1., [1.], [[1.]] * len(X), np.zeros(len(X)), np.full(len(X), np.nan),
    np.full(len(X), np.inf), np.ones(len(X), dtype=complex),
])
def test_chain_rejects_invalid_score_weights(weights):
    for chain in (rust.ClassifierChain, multioutput.ClassifierChain):
        model = chain(rust.RidgeClassifier()).fit(X, LABELS)
        with pytest.raises(ValueError):
            model.score(X, LABELS, sample_weight=weights)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array, sparse.csc_matrix])
def test_fitted_classes_follow_links_but_scores_follow_target_columns(storage):
    # Unequal labels make feeding a probability to the next link observable.
    x = storage(np.arange(12.)[:, None])
    q = storage([[1.5], [5.], [10.]])
    y = np.c_[np.arange(12) % 2 + 2, np.arange(12) % 2 * 5 + 3, np.arange(12) % 2 + 9]
    base = rust.LogisticRegression()
    order = [2, 0, 1]
    model = rust.ClassifierChain(base, order=order).fit(x, y)
    ref = multioutput.ClassifierChain(base, order=order).fit(x, y)
    np.testing.assert_array_equal(model.classes_, [[9, 10], [2, 3], [3, 8]])
    np.testing.assert_array_equal(model.classes_, ref.classes_)
    assert model.chain_method_ == ref.chain_method_ == "predict"
    for method in ("predict", "predict_proba", "predict_log_proba", "decision_function"):
        # Both wrappers fit the same binary solver, so only stacking roundoff is allowed.
        np.testing.assert_allclose(getattr(model, method)(q), getattr(ref, method)(q), atol=1e-13, rtol=0.)
    with pytest.raises(ValueError):
        model.fit(x, np.c_[y[:, :2] + 50, y[:, 2] * 0])
    np.testing.assert_array_equal(model.classes_, ref.classes_)
    np.testing.assert_allclose(model.predict_proba(q), ref.predict_proba(q), atol=1e-13, rtol=0.)


@pytest.mark.parametrize("wrap", [rust.MultiOutputClassifier, rust.ClassifierChain])
def test_probability_availability_follows_the_fitted_classifier(wrap):
    model = wrap(rust.RidgeClassifier())
    assert not hasattr(model, "predict_proba")
    model.fit(X, LABELS)
    assert not hasattr(model, "predict_proba")
    if isinstance(model, rust.ClassifierChain):
        ref = multioutput.ClassifierChain(rust.RidgeClassifier()).fit(X, LABELS)
        np.testing.assert_array_equal(model.decision_function(X), ref.decision_function(X))


def test_chain_rejects_an_ambiguous_probability_column():
    model = rust.ClassifierChain(rust.DummyClassifier()).fit(X, np.c_[X[:, 0] % 3, LABELS])
    assert not hasattr(model, "decision_function")
    with pytest.raises(ValueError, match="two classes"):
        model.predict_proba(X)


def test_probability_feature_changes_the_last_neighbor_and_the_predicted_label():
    # With a hard 1 the third neighbor is row 3. With p=2/3 it is row 2.
    x = np.array([[0.], [.1], [.2], [.65]])
    y = np.array([[1, 1], [0, 1], [0, 0], [1, 1]])
    model = rust.ClassifierChain(rust.KNeighborsClassifier(3), order=[1, 0]).fit(x, y)
    np.testing.assert_array_equal(model.predict([[0.]]), [[1, 1]])
    methods = ["decision_function", "predict_proba", "predict"]
    model.set_params(chain_method=methods).fit(x, y)
    ref = multioutput.ClassifierChain(neighbors.KNeighborsClassifier(3), order=[1, 0],
                                     chain_method=methods).fit(x, y)
    assert model.chain_method_ == ref.chain_method_ == "predict_proba"
    np.testing.assert_array_equal(model.predict([[0.]]), [[0, 1]])
    np.testing.assert_array_equal(model.predict_proba([[0.]]), [[1 / 3, 2 / 3]])
    np.testing.assert_array_equal(model.predict_proba(x), ref.predict_proba(x))


@pytest.mark.parametrize("method", ["predict_log_proba", "decision_function"])
def test_classifier_chain_uses_the_fitted_feature_method_even_after_rejected_refit(method):
    x = sparse.csr_array(X)
    model = rust.ClassifierChain(rust.LogisticRegression(), chain_method=method).fit(x, LABELS)
    ref = multioutput.ClassifierChain(rust.LogisticRegression(), chain_method=method).fit(x, LABELS)
    for bad in ("fit", [], None, [method, 42]):
        with pytest.raises(ValueError, match="chain_method"):
            model.set_params(chain_method=bad).fit(x, LABELS)
    with pytest.raises(AttributeError, match="predict_proba"):
        model.set_params(base_estimator=rust.RidgeClassifier(), chain_method="predict_proba").fit(x, LABELS)
    assert model.chain_method_ == ref.chain_method_ == method
    for response in ("predict", "predict_proba", "decision_function"):
        # Both wrappers fit the same solver. Allow roundoff in the appended sparse column.
        np.testing.assert_allclose(getattr(model, response)(x), getattr(ref, response)(x),
                                   atol=1e-13, rtol=0)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csc_array, sparse.coo_matrix])
def test_regressor_chain_held_out_means_reverse_the_second_slope(storage):
    # The first link predicts [2,2,0,0] out of fold. After centering, the
    # second slope is -4/(4+4), versus +4/(4+4) when trained on the truth.
    x = storage(np.zeros((4, 1)))
    y = np.array([[0., 0.], [0., 0.], [2., 2.], [2., 2.]])
    model = rust.RegressorChain(rust.Ridge(alpha=4.)).fit(x, y)
    np.testing.assert_allclose(model.estimators_[1].coef_, [0., .5], atol=1e-14, rtol=0)
    model.set_params(cv=2).fit(x, y)
    np.testing.assert_allclose(model.estimators_[1].coef_, [0., -.5], atol=1e-14, rtol=0)
    assert model.estimators_[1].intercept_ == pytest.approx(1.5, abs=1e-14)
    # Prediction must use the model fitted on all four rows.
    np.testing.assert_allclose(model.predict([[1.]]), [[1., 1.]], atol=1e-14, rtol=0)


def test_stratified_chain_margins_are_not_labels_or_in_sample_scores():
    x = np.zeros((6, 1))
    y = np.array([[0, 1], [1, 1], [1, 0], [0, 1], [0, 0], [1, 0]])
    opts = dict(cv=2, chain_method="decision_function")
    model = rust.ClassifierChain(rust.RidgeClassifier(), **opts).fit(x, y)
    ref = multioutput.ClassifierChain(linear_model.RidgeClassifier(), **opts).fit(x, y)
    # Rows 0,1,3 get +1/3 and the rest -1/3. The signed second target
    # gives 2/(2/3+1) = 1.2; allow roundoff in the two Ridge solves.
    np.testing.assert_allclose(model.estimators_[1].coef_, [[0., 1.2]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.decision_function(x), ref.decision_function(x), atol=1e-12, rtol=0)


def test_chain_replays_a_one_shot_partition_in_original_row_order():
    x = sparse.csr_array(X)
    targets = np.c_[Y, X ** 2]
    folds = [(a[::-1], b[::-1]) for a, b in KFold(3).split(x)][::-1]
    opts = dict(order=[2, 0, 1])
    masks = [(np.isin(X[:, 0], a), np.isin(X[:, 0], b)) for a, b in folds]
    # A boolean mask selects rows in input order, not reversed index order.
    for cv, indices in [(iter(folds), folds), (masks, [(np.sort(a), np.sort(b)) for a, b in folds])]:
        ref = multioutput.RegressorChain(rust.Ridge(), cv=indices, **opts).fit(x, targets)
        model = rust.RegressorChain(rust.Ridge(), cv=cv, **opts).fit(x, targets)
        np.testing.assert_array_equal(model.predict(x), ref.predict(x))


def test_splitter_sees_each_augmented_matrix_and_only_the_current_target():
    class Splitter:
        def split(self, x, y):
            visited.append((x.shape[1], y.copy()))
            return KFold(3).split(x, y)

    visited = []
    targets = np.c_[X ** 2, Y]
    model = rust.RegressorChain(rust.Ridge(), order=[2, 0, 1], cv=Splitter()).fit(X, targets)
    assert [width for width, _ in visited] == [1, 2]
    np.testing.assert_array_equal([y for _, y in visited], targets[:, [2, 0]].T)
    ref = multioutput.RegressorChain(rust.Ridge(), order=[2, 0, 1], cv=3).fit(X, targets)
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))


def test_chain_aligns_a_missing_positive_or_negative_class_before_appending():
    class RecordInputs(neighbors.KNeighborsClassifier):
        def fit(self, X, y):
            self.inputs_ = X.copy()
            return super().fit(X, y)

    y = np.c_[[3, 3, 3, 7, 7, 7], LABELS[:, 1]]
    opts = dict(cv=KFold(2), chain_method="predict_proba")
    for chain in (rust.ClassifierChain, multioutput.ClassifierChain):
        with pytest.warns(RuntimeWarning, match="classes"):
            model = chain(RecordInputs(1), **opts).fit(X, y)
        np.testing.assert_array_equal(model.estimators_[1].inputs_[:, 1], [1, 1, 1, 0, 0, 0])


@pytest.mark.parametrize("cv", [None, 3])
@pytest.mark.parametrize("method", ["predict_proba", "predict_log_proba", "decision_function"])
def test_reversing_binary_class_order_keeps_chain_feedback_and_readout(cv, method):
    class Reverse(rust.LogisticRegression):
        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ = self.classes_[::-1]
            return self

        def predict_proba(self, X):
            return super().predict_proba(X)[:, ::-1]

        def predict_log_proba(self, X):
            return super().predict_log_proba(X)[:, ::-1]

        def decision_function(self, X):
            return -super().decision_function(X)

        def predict(self, X):
            return self.classes_[self.predict_proba(X).argmax(axis=1)]

    rows = np.arange(18)
    x = sparse.csr_array(rows[:, None] / 4.)
    y = np.c_[np.where(rows > 7, 8, 3), np.where(rows % 3 == 0, 70, -2)]
    opts = dict(order=[1, 0], chain_method=method, cv=cv)
    ref = rust.ClassifierChain(rust.LogisticRegression(), **opts).fit(x, y)
    model = rust.ClassifierChain(Reverse(), **opts).fit(x, y)
    np.testing.assert_array_equal(model.classes_, [[-2, 70], [3, 8]])
    np.testing.assert_array_equal(model.estimators_[1].coef_, ref.estimators_[1].coef_)
    for name in ("predict", "predict_proba", "predict_log_proba", "decision_function"):
        np.testing.assert_array_equal(getattr(model, name)(x), getattr(ref, name)(x))


def test_bad_link_vocabulary_cannot_replace_a_complete_classifier_chain():
    class Duplicate(rust.RidgeClassifier):
        def fit(self, X, y):
            super().fit(X, y)
            if X.shape[1] > 1:
                self.classes_[:] = self.classes_[0]
            return self

    model = rust.ClassifierChain(rust.RidgeClassifier()).fit(X, LABELS)
    before = model.predict(X)
    with pytest.raises(ValueError, match="distinct fitted classes"):
        model.set_params(estimator=Duplicate()).fit(X, LABELS + 1)
    np.testing.assert_array_equal(model.predict(X), before)


@pytest.mark.parametrize("cv", [
    1, 7, [([2, 3, 4, 5], [0, 1])],
    [([3, 4, 5], [0, 0, 2]), ([0, 1, 2], [3, 4, 5])],
    [([2, 3, 4, 5], [0, 1, 2]), ([0, 1, 2], [3, 4, 5])],
], ids=["one-fold", "too-many", "missing", "repeated", "leakage"])
def test_invalid_chain_folds_cannot_replace_a_complete_fit(cv):
    model = rust.RegressorChain(rust.Ridge()).fit(X, Y)
    before = model.predict(X)
    members = tuple(model.estimators_)
    with pytest.raises(ValueError):
        model.set_params(cv=cv).fit(X, -Y)
    assert tuple(model.estimators_) == members
    np.testing.assert_array_equal(model.predict(X), before)


@pytest.mark.parametrize("order", [None, [1, 0], np.array([1, 0]), "random"])
def test_chain_predictions_in_original_column_order(order):
    params = dict(order=order, random_state=0)
    expected_order = [0, 1] if order is None else [1, 0]
    query = np.array([[0.25], [2.5], [4.75]])

    reg = rust.RegressorChain(rust.Ridge(), **params).fit(X, Y)
    ref = multioutput.RegressorChain(linear_model.Ridge(), **params).fit(X, Y)
    np.testing.assert_array_equal(reg.order_, expected_order)
    np.testing.assert_array_equal(reg.order_, ref.order_)
    # Allow double-precision roundoff from the two Ridge solves.
    np.testing.assert_allclose(reg.predict(query), ref.predict(query), rtol=0, atol=1e-12)

    clf = rust.ClassifierChain(rust.RidgeClassifier(), **params).fit(X, LABELS)
    ref = multioutput.ClassifierChain(linear_model.RidgeClassifier(), **params).fit(X, LABELS)
    np.testing.assert_array_equal(clf.order_, expected_order)
    np.testing.assert_array_equal(clf.order_, ref.order_)
    np.testing.assert_array_equal(clf.predict(query), ref.predict(query))


def test_random_order_uses_callers_stream_across_refits():
    targets = np.c_[Y, -Y]
    chain = rust.RegressorChain(rust.Ridge(), order="random", random_state=np.random.RandomState(0))
    ref = multioutput.RegressorChain(
        linear_model.Ridge(), order="random", random_state=np.random.RandomState(0)
    )
    for _ in range(2):
        chain.fit(X, targets)
        ref.fit(X, targets)
        np.testing.assert_array_equal(chain.order_, ref.order_)


def test_invalid_order_rejected_before_first_estimator_fit(monkeypatch):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("base estimator fit before order validation")

    monkeypatch.setattr(rust.Ridge, "fit", unexpected_fit)
    chain = rust.RegressorChain(rust.Ridge(), order=[0, 2])
    with pytest.raises(ValueError, match="order"):
        chain.fit(X, Y)
    assert not hasattr(chain, "order_")
    assert not hasattr(chain, "estimators_")


@pytest.mark.parametrize("order", [
    [0], [0, 1, 2], [0, 0], [-1, 0], [0, 2], [0, 1.5], [0., 1.],
    [False, 1], ["0", "1"], np.array([[0, 1]]), "unknown",
])
@pytest.mark.parametrize("classifier", [False, True])
def test_invalid_order_preserves_fitted_chain(order, classifier):
    if classifier:
        chain = rust.ClassifierChain(rust.RidgeClassifier())
        targets = LABELS
    else:
        chain = rust.RegressorChain(rust.Ridge())
        targets = Y
    chain.order = np.array([1, 0])
    chain.fit(X, targets)
    estimators = tuple(chain.estimators_)
    before = chain.predict(X)

    chain.order = order
    with pytest.raises(ValueError, match="order"):
        chain.fit(X, targets)
    np.testing.assert_array_equal(chain.order_, [1, 0])
    assert tuple(chain.estimators_) == estimators
    np.testing.assert_array_equal(chain.predict(X), before)


def test_second_target_nan_cannot_replace_a_ridge_chain_with_a_prefix():
    chain = rust.RegressorChain(rust.Ridge()).fit(X, Y)
    before = chain.predict([[2.]])
    with pytest.raises(ValueError, match="finite"):
        chain.fit(X, np.c_[X + 7, np.full(len(X), np.nan)])
    np.testing.assert_array_equal(chain.predict([[2.]]), before)


@pytest.mark.parametrize("chain_type,base,targets", [
    (rust.RegressorChain, rust.Ridge, Y),
    (rust.ClassifierChain, rust.RidgeClassifier, LABELS),
])
def test_chain_publishes_only_complete_fits(chain_type, base, targets, monkeypatch):
    old = chain_type(base()).fit(X, targets)
    before = old.predict(X)
    members = tuple(old.estimators_)
    old.set_params(order=[1, 0])
    fresh = chain_type(base(), order=[1, 0])
    new_x = np.c_[X, X**2]
    fit = base.fit

    def reject_second(self, x, y):
        if x.shape[1] == 3:
            raise RuntimeError("second fit failed")
        return fit(self, x, y)

    with monkeypatch.context() as patch:
        patch.setattr(base, "fit", reject_second)
        for model in (old, fresh):
            with pytest.raises(RuntimeError, match="second fit"):
                model.fit(new_x, targets)
    for name in ("order_", "estimators_", "n_features_in_", "classes_", "chain_method_"):
        assert not hasattr(fresh, name)
    with pytest.raises(NotFittedError):
        fresh.predict(new_x)
    assert old.n_features_in_ == 1
    np.testing.assert_array_equal(old.order_, [0, 1])
    assert tuple(old.estimators_) == members
    np.testing.assert_array_equal(old.predict(X), before)

    old.fit(new_x, targets)
    assert old.n_features_in_ == 2
    np.testing.assert_array_equal(old.order_, [1, 0])
    np.testing.assert_array_equal(old.predict(new_x), fresh.fit(new_x, targets).predict(new_x))


def test_empty_target_matrix_cannot_erase_a_chain():
    model = rust.RegressorChain(rust.Ridge()).fit(X, Y)
    before = model.predict(X)
    with pytest.raises(ValueError):
        model.fit(X, Y[:, :0])
    np.testing.assert_array_equal(model.predict(X), before)


def test_fitted_template_is_neither_refitted_nor_reused_by_a_chain():
    template = rust.Ridge().fit(X, -Y[:, 0])
    before = template.predict(X)
    chain = rust.RegressorChain(template).fit(X, Y)
    control = rust.RegressorChain(rust.Ridge()).fit(X, Y)
    np.testing.assert_array_equal(template.predict(X), before)
    np.testing.assert_array_equal(chain.predict(X), control.predict(X))
