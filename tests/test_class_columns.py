"""Class identity across fold fits, full-data refits and public predictions."""
import itertools
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline

import sklearn_rust as rust


class _Recorder(BaseEstimator):
    """The final estimator deliberately reports probabilities in reverse order."""

    def fit(self, X, y):
        self.inputs_ = X.copy()
        self.classes_ = np.unique(y)[::-1]
        return self

    def predict_proba(self, X):
        weights = np.arange(len(self.classes_), 0, -1)
        return np.tile(weights / weights.sum(), (len(X), 1))

    def predict(self, X):
        return np.full(len(X), self.classes_[0])


class _Columns(BaseEstimator):
    """Read a different feature for each fitted label, in the specified order."""

    def __init__(self, vocabulary, order, unsigned=False):
        self.vocabulary = vocabulary
        self.order = order
        self.unsigned = unsigned

    def fit(self, X, y):
        present = set(y.tolist())
        self.ids_ = [i for i in self.order if self.vocabulary[i] in present]
        self.classes_ = np.asarray([self.vocabulary[i] for i in self.ids_],
                                   dtype=np.uint64 if self.unsigned else None)
        return self

    def predict_proba(self, X):
        values = X[:, self.ids_]
        return values / values.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def test_legacy_stack_uses_positional_columns_until_the_next_fit():
    x = np.array([[1., 3.], [3., 1.], [2., 3.], [3., 2.]])
    y = np.array(["cat", "dog"] * 2)
    member = _Columns(["cat", "dog"], [1, 0]).fit(x, y)
    model = rust.StackingClassifier([("reverse", member)], _Recorder(), cv="prefit").fit(x, y)
    # The older final estimator saw column 1 (cat), not the column for dog.
    positional = member.predict_proba(x)[:, 1:]
    model.final_estimator_.inputs_ = positional.copy()
    del model._member_classes, model._prefit, model._original_final
    restored = pickle.loads(pickle.dumps(model.set_params(cv=2)))
    assert_array_equal(restored.transform(x), restored.final_estimator_.inputs_)
    assert_array_equal(restored.predict(x), ["dog"] * len(x))
    restored.set_params(cv="prefit").fit(x, y)
    assert_array_equal(restored.transform(x), member.predict_proba(x)[:, :1])


@pytest.mark.parametrize("aligned", [False, True])
def test_legacy_regression_stack_needs_no_class_vocabulary(aligned, restore):
    x = np.arange(8.)[:, None]
    model = rust.StackingRegressor([("ridge", rust.Ridge())], rust.Ridge(), cv=2).fit(x, x[:, 0] ** 2)
    before = model.predict(x)
    del model._prefit
    if aligned:
        model._member_classes = None
    else:
        del model._member_classes
    assert_array_equal(restore(model).predict(x), before)


@pytest.mark.parametrize("prefit", [False, True])
def test_shared_vocabulary_preserves_the_training_scale_when_cv_changes(restore, prefit):
    x = np.array([[1., 3.], [3., 1.], [2., 3.], [3., 2.]])
    y = np.array([11, 37] * 2)
    keys = y[:2] if prefit else np.arange(2)
    member = _Columns(keys, [1, 0]).fit(x, y)
    stack = rust.StackingClassifier([("one", member), ("off", "drop"), ("two", member)],
                                    _Recorder(), cv="prefit" if prefit else 2, stack_method="predict")
    stack.fit(x, y)
    expected = np.column_stack([keys[[1, 0, 1, 0]]] * 2)
    assert_array_equal(stack.final_estimator_.inputs_, expected)
    # The intermediate format stored one vocabulary for all members.
    stack._member_classes = keys
    del stack._prefit, stack._original_final
    stack.set_params(cv=2 if prefit else "prefit")
    restored = restore(stack)
    assert_array_equal(restored.transform(x), expected)
    assert_array_equal(restored.predict(x), [37] * len(x))
    assert_array_equal(restore(restored).predict_proba(x), stack.final_estimator_.predict_proba(expected)[:, ::-1])


@pytest.mark.parametrize("labels,unsigned", [
    (["cat", "dog", "owl", "yak"], False),
    ([11, 22, 77, 99], False),
    ([2**62 + i for i in range(4)], True),
])
def test_stacking_matches_label_lookup_in_every_column_order(labels, unsigned):
    # Training folds have two or three classes, with gaps. Reversing
    # validation rows also checks the scatter back to original row IDs.
    x = np.arange(1., 33.).reshape(8, 4)[:, ::-1]
    y = np.array(labels * 2)
    rows = np.arange(len(x))
    splits = [(np.setdiff1d(rows, test), test) for test in ([6, 0, 4, 2], [5, 1], [7, 3])]
    expected = np.zeros_like(x)
    for train, test in splits:
        for i in test:
            weights = [x[i, j] if label in y[train] else 0. for j, label in enumerate(labels)]
            expected[i] = np.asarray(weights) / sum(weights)
    for order in itertools.permutations(range(4)):
        # Ordinary stacking trains members on the sorted label codes.
        base = _Columns(list(range(4)), order, unsigned)
        with pytest.warns(RuntimeWarning, match="missing classes"):
            model = rust.StackingClassifier([("base", base)], _Recorder(), cv=splits).fit(x, y)
        assert_array_equal(model.final_estimator_.inputs_, expected)
        assert_array_equal(model.transform(x), x / x.sum(axis=1, keepdims=True))
        assert_array_equal(model.predict_proba(x[:1]), [[.1, .2, .3, .4]])
        assert_array_equal(model.predict(x), model.classes_[model.predict_proba(x).argmax(axis=1)])
        # Prefit members instead report original labels, including adjacent
        # large integers. A later parameter change must not alter that schema.
        fitted = _Columns(labels, order, unsigned).fit(x, y)
        prefit = rust.StackingClassifier([("base", fitted)], _Recorder(), cv="prefit").fit(x, y)
        prefit.set_params(cv=2)
        assert_array_equal(prefit.final_estimator_.inputs_, model.transform(x))
        assert_array_equal(prefit.transform(x), model.transform(x))


def test_single_class_binary_links_put_all_mass_on_the_only_training_label():
    x = np.arange(8.)[:, None]
    y = np.array(["high", "low"] * 4)
    even = np.arange(len(x)) % 2 == 0
    bases = [("hist", rust.HistGradientBoostingClassifier(max_iter=2, random_state=0)),
             ("mlp", rust.MLPClassifier(max_iter=2, random_state=0)),
             ("knn", rust.KNeighborsClassifier(1))]
    with pytest.warns(RuntimeWarning, match="missing classes"):
        model = rust.StackingClassifier(bases, _Recorder(), cv=[(even, ~even), (~even, even)]).fit(x, y)
    # Keep just the second probability, after assigning the singleton mass.
    assert_array_equal(model.final_estimator_.inputs_, np.tile(even[:, None], (1, len(bases))))
    assert_array_equal(model.transform(x), np.hstack([m.predict_proba(x)[:, 1:] for m in model.estimators_]))


@pytest.mark.parametrize("flat", [False, True])
def test_soft_voters_use_encoded_columns_before_transform_and_weighting(flat):
    x = np.array([[1., 2., 5.], [2., 5., 1.], [4., 3., 1.]])
    y = np.array(["owl", "cat", "dog"])
    reported = x / x.sum(axis=1, keepdims=True)
    prior = np.full_like(reported, 1. / 3.)
    for order in itertools.permutations(range(3)):
        bases = [("reordered", _Columns([0, 1, 2], order, unsigned=True)),
                 ("unused", "drop"), ("prior", rust.DummyClassifier())]
        model = rust.VotingClassifier(bases, voting="soft", weights=[2, 99, -1],
                                      flatten_transform=flat).fit(x, y)
        expected = np.hstack([reported, prior]) if flat else np.stack([reported, prior])
        assert_array_equal(model.transform(x), expected)
        assert_array_equal(model.predict_proba(x), 2. * reported - prior)
        assert_array_equal(model.predict(x), ["owl", "dog", "cat"])


def test_soft_vote_single_label_has_one_named_column_per_active_member():
    x = np.arange(8.)[:, None]
    y = np.repeat("only", len(x))
    members = [("mlp", rust.MLPClassifier(max_iter=2, random_state=0)),
               ("hist", rust.HistGradientBoostingClassifier(max_iter=1, random_state=0))]
    model = rust.VotingClassifier(members, voting="soft").fit(x, y)
    assert_array_equal(model.predict(x), y)
    assert_array_equal(model.predict_proba(x), np.ones((8, 1)))
    assert_array_equal(model.transform(x), np.ones((8, 2)))
    assert len(model.get_feature_names_out()) == 2
    assert_array_equal(model.set_params(flatten_transform=False).transform(x), np.ones((2, 8, 1)))


@pytest.mark.parametrize("classifier", [True, False])
def test_test_coverage_does_not_authorize_training_on_a_held_out_row(classifier):
    x = np.arange(8.)[:, None]
    y = np.arange(len(x)) % 2
    model = (rust.StackingClassifier([("base", rust.KNeighborsClassifier(1))], _Recorder(), cv=2)
             if classifier else rust.StackingRegressor([("base", rust.Ridge())], cv=2))
    model.fit(x, y)
    before = model.predict(x)
    left = x[:, 0] < 4
    for plan in [[(np.arange(3, 8), left), (left, ~left)],
                 [(~left, left), (x[:, 0] < 5, np.arange(7, 3, -1))]]:
        with pytest.raises(ValueError, match="disjoint"):
            model.set_params(cv=plan).fit(x, y + 10)
        assert_array_equal(model.predict(x), before)
    with pytest.raises(ValueError, match="partition"):
        model.set_params(cv=[(~left, [0, 1, 1, 3]), (left, ~left)]).fit(x, y)


class _Invalid(BaseEstimator):
    def __init__(self, labels, shape):
        self.labels = labels
        self.shape = shape

    def fit(self, X, y):
        self.classes_ = np.asarray(self.labels)
        return self

    def predict_proba(self, X):
        return np.full(self.shape, 1. / self.shape[1])

    def predict(self, X):
        return np.full(len(X), self.classes_[0])


@pytest.mark.parametrize("freeze", [rust.FrozenEstimator, FrozenEstimator])
@pytest.mark.parametrize("encoded", [False, True])
def test_single_hard_answer_cannot_choose_the_frozen_label_domain(freeze, encoded):
    x = np.arange(12.)[:, None]
    y = np.array([1, 2] * 6)
    # The answer 1 is the first label but the second code. Only classes_
    # disambiguates it, even with a single unique prediction over all rows.
    base = rust.DummyClassifier(strategy="constant", constant=1).fit(x, y - int(encoded))
    fixed = Pipeline([("skip", None), ("model", freeze(base))])
    members = [("locked", fixed), ("off", "drop"), ("new", rust.DummyClassifier())]
    expected = np.tile([int(encoded), 0], (len(x), 1))
    vote = rust.VotingClassifier(members, weights=[3, 0, 1]).fit(x, y)
    assert_array_equal(vote.transform(x), expected)
    assert_array_equal(vote.predict(x[:1]), [1 + int(encoded)])
    stack = rust.StackingClassifier(members, _Recorder(), stack_method="predict", cv=3).fit(x, y)
    assert_array_equal(stack.final_estimator_.inputs_, expected)
    stack.set_params(cv="prefit")
    assert_array_equal(stack.transform(x[:1]), expected[:1])
    final = rust.StackingClassifier([("new", rust.DummyClassifier())], fixed, cv=3).fit(x, y)
    assert_array_equal(final.predict(x[:1]), [1 + int(encoded)])
    assert_array_equal(final.predict_proba(x[:1]), [[int(not encoded), int(encoded)]])


@pytest.mark.parametrize("keys", [["bee", "cat", "dog"], [2**62, 2**62 + 1, 2**62 + 2]])
def test_reordered_frozen_probabilities_and_new_member_codes_share_columns(keys):
    x = np.arange(1., 37.).reshape(12, 3)
    y = np.array(keys * 4)
    original = _Columns(keys, [2, 0, 1], unsigned=y.dtype.kind == "i").fit(x, y)
    members = [("fixed", rust.FrozenEstimator(original)), ("new", _Columns([0, 1, 2], [1, 0, 2]))]
    expected = np.tile(x / x.sum(axis=1, keepdims=True), (1, 2))
    voter = rust.VotingClassifier(members, voting="soft").fit(x, y)
    stack = rust.StackingClassifier(members, _Recorder(), cv=3).fit(x, y)
    assert_array_equal(voter.transform(x), expected)
    assert_array_equal(stack.final_estimator_.inputs_, expected)
    assert_array_equal(stack.transform(x), expected)
    # A rejected replacement must leave the old column interpretation intact.
    for model in [voter, stack]:
        for labels in ([0, 0, 1], [0, 1], [0, 1, 3]):
            invalid = rust.FrozenEstimator(_Invalid(labels, (len(x), len(labels))).fit(x, y))
            with pytest.raises(ValueError, match="class"):
                model.set_params(estimators=[("bad", invalid)]).fit(x, y)
            assert_array_equal(model.transform(x), expected)


@pytest.mark.parametrize("labels,shape", [
    ([0, .9, 2], (3, 3)), ([0, 1, 3], (3, 3)), ([0, 0, 2], (3, 3)),
    ([0, 2], (3, 2)), ([0, 1, 2], (1, 3)), ([0, 1, 2], (3, 1)),
    ([], (3, 1)), ([[0, 1, 2]], (3, 3)),
])
def test_invalid_response_does_not_broadcast_or_publish_partial_refits(labels, shape):
    x = np.arange(6.)[:, None]
    y = np.array([0, 1, 2] * 2)
    good = rust.KNeighborsClassifier(1)
    bad = _Invalid(labels, shape)
    stack = rust.StackingClassifier([("good", good), ("again", good)], _Recorder(), cv=2).fit(x, y)
    before = stack.transform(x)
    with pytest.raises(ValueError):
        stack.set_params(estimators=[("good", good), ("bad", bad)]).fit(x, y)
    assert_array_equal(stack.transform(x), before)
    with pytest.raises(ValueError):
        rust.CalibratedClassifierCV(bad, cv=2).fit(x, y)


def test_rounded_float_labels_do_not_match_adjacent_integer_classes():
    x = np.arange(6.)[:, None]
    y = np.array([2**53, 2**53 + 1] * 3)
    bad = _Invalid(y[:2].astype(float), (3, 2))
    prefit = _Invalid(bad.labels, (6, 2)).fit(x, y)
    for model in [rust.StackingClassifier([("bad", prefit)], _Recorder(), cv="prefit"),
                  rust.CalibratedClassifierCV(bad, cv=2)]:
        with pytest.raises(ValueError, match="distinct"):
            model.fit(x, y)


def test_a_shorter_vocabulary_must_match_the_actual_training_classes():
    x = np.arange(6.)[:, None]
    y = np.repeat([10, 20, 30], 2)
    # Training saw only 10 and 30, but this member claims to have seen 20.
    # Both reported labels exist globally. Only the local check can catch it.
    splits = [([0, 1, 4, 5], [2, 3]), ([2, 3], [0, 1, 4, 5])]
    with pytest.raises(ValueError, match="vocabulary"):
        rust.StackingClassifier([("bad", _Invalid([0, 1], (2, 2)))], _Recorder(),
                                cv=splits).fit(x, y)


@pytest.mark.parametrize("labels", [[0, 1], [0, 1, 1], [0, 1, 3], [10, 20, 30]])
def test_a_soft_voter_must_report_each_encoded_class_once(labels):
    x = np.arange(6.)[:, None]
    y = np.repeat([10, 20, 30], 2)
    voter = _Invalid(labels, (6, len(labels)))
    model = rust.VotingClassifier([("bad", voter)], voting="soft").fit(x, y)
    for method in (model.transform, model.predict_proba, model.predict):
        with pytest.raises(ValueError, match="class"):
            method(x)


@pytest.mark.parametrize("method", ["isotonic", "sigmoid"])
def test_calibration_requires_complete_training_classes_but_not_complete_holdouts(method):
    x = np.arange(1., 37.).reshape(12, 3)
    labels = [11, 55, 77]
    y = np.array(labels * 4)
    for mask in range(1, 8):
        test = [i for i in range(3, 12) if mask & (1 << (i % 3))]
        cv = [([0, 1, 2], test)]
        expected = None
        for order in itertools.permutations(range(3)):
            base = _Columns(labels, order)
            model = rust.CalibratedClassifierCV(base, cv=cv, method=method).fit(x, y)
            p = model.predict_proba(x)
            assert_allclose(p.sum(axis=1), 1., atol=1e-14, rtol=0.)
            if expected is None:
                expected = p
            else:
                assert_array_equal(p, expected)
        if mask < 7:
            with pytest.raises(ValueError, match="training fold must contain every class"):
                model.set_params(cv=[(test, [0, 1, 2])]).fit(x, y)
            assert_array_equal(model.predict_proba(x), expected)


class _Margin(BaseEstimator):
    def __init__(self, reverse):
        self.reverse = reverse

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if self.reverse:
            self.classes_ = self.classes_[::-1]
        return self

    def decision_function(self, X):
        return (.5 - X[:, 0]) if self.reverse else (X[:, 0] - .5)


class _Probability(_Margin):
    def predict_proba(self, X):
        return (1. - X[:, :1]) if self.reverse else X[:, :1]


def test_binary_margins_keep_their_orientation_in_members_and_final_estimator():
    x = np.arange(1, 9)[:, None] / 8.
    y = np.repeat(["cold", "hot"], 4)
    for member, final in itertools.product([False, True], repeat=2):
        stack = rust.StackingClassifier([("margin", _Margin(member))], _Margin(final), cv=2).fit(x, y)
        assert_array_equal(stack.transform(x), x - .5)
        assert_array_equal(stack.decision_function(x), x[:, 0] - 1.)


def test_frozen_margins_use_the_original_positive_key_at_both_levels():
    x = np.arange(1, 9)[:, None] / 8.
    y = np.repeat(["cold", "hot"], 4)
    member = rust.FrozenEstimator(_Margin(True).fit(x, y))
    final = rust.FrozenEstimator(_Margin(True).fit(x - .5, y))
    stack = rust.StackingClassifier([("margin", member)], final, cv=2).fit(x, y)
    assert_array_equal(stack.transform(x), x - .5)
    assert_array_equal(stack.decision_function(x), x[:, 0] - 1.)


@pytest.mark.parametrize("base", [_Margin, _Probability])
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_reversing_one_binary_response_preserves_the_positive_class(base, method):
    x = np.arange(1, 9)[:, None] / 8.
    y = np.repeat(["cold", "hot"], 4)
    actual = [rust.CalibratedClassifierCV(base(reverse), cv=2, method=method).fit(x, y)
              .predict_proba(x) for reverse in [False, True]]
    assert actual[0][0, 1] < actual[0][-1, 1]
    assert_array_equal(*actual)
