"""Publication order and failures shared by Python voters and stacks."""
from threading import Event

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust


ensembles = [rust.VotingClassifier, rust.VotingRegressor,
             rust.StackingClassifier, rust.StackingRegressor]


class _Constant:
    def __init__(self, label):
        self.label = label

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.full(len(X), self.label)


@pytest.mark.parametrize("kind", ensembles)
@pytest.mark.parametrize("jobs", [1, 2])
def test_member_iterator_failure_is_not_a_short_success(kind, jobs):
    x, y = np.arange(12.)[:, None], np.arange(12) % 2
    last = Event()

    class Fails(_Constant):
        def fit(self, X, y):
            if self.label == 1:
                last.set()
                raise ValueError("later member")
            # In parallel, force the later exception to be raised first.
            if jobs == 2:
                assert last.wait(5)
            raise StopIteration("no more training data")

    model = kind([("old", _Constant(0))], n_jobs=jobs).fit(x, y)
    members, names = model.estimators_, model.named_estimators_
    before = model.predict(x)
    model.set_params(estimators=[("good", _Constant(0)), ("skip", "drop"),
                                 ("first", Fails(0)), ("last", Fails(1))])
    with pytest.raises(RuntimeError, match="first") as failure:
        model.fit(x, y + 10)
    assert isinstance(failure.value.__cause__, StopIteration)
    assert last.is_set() == (jobs == 2)
    assert model.estimators_ is members and model.named_estimators_ is names
    assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("kind", ensembles)
@pytest.mark.parametrize("jobs", [1, 2])
def test_fitted_names_follow_the_validated_slots_even_if_a_callback_reorders_them(kind, jobs):
    x, y = np.arange(12.)[:, None], np.arange(12) % 2

    class Reorders(_Constant):
        def fit(self, X, y):
            if len(X) == len(x):
                slots.reverse()
            return super().fit(X, y)

    slots = [("z", Reorders(1)), ("a", _Constant(0)), ("unused", "drop")]
    model = kind(slots, n_jobs=jobs).fit(x, y)
    assert list(model.named_estimators) == ["unused", "a", "z"]
    assert list(model.named_estimators_) == ["z", "a", "unused"]
    assert model.named_estimators_.unused == "drop"
    assert model.named_estimators_.z is model.estimators_[0]
    assert model.named_estimators_.a is model.estimators_[1]
    assert_array_equal(model.transform(x), np.tile([1, 0], (len(x), 1)))
    assert_array_equal(model.get_feature_names_out(),
                       [f"{kind.__name__.lower()}_{name}" for name in ("z", "a")])
    if kind is rust.VotingRegressor:
        model.set_params(weights=[3, 1, 100])
        assert_array_equal(model.predict(x), np.full(len(x), .75))


def test_drop_is_a_string_marker_and_negative_jobs_use_python_arithmetic(monkeypatch):
    class Member(_Constant):
        def __eq__(self, other):
            raise AssertionError("checking a slot must not call estimator equality")

    monkeypatch.setattr("os.cpu_count", lambda: 128)
    slots = [("a", Member(1)), ("off", "drop"), ("b", Member(0))]
    x = np.arange(4.)[:, None]
    model = rust.VotingRegressor(slots, n_jobs=np.int8(-1), weights=[1, 100, 3]).fit(x, x[:, 0])
    assert_array_equal(model.predict(x), np.full(len(x), .25))
    assert_array_equal(model.get_feature_names_out(), ["votingregressor_a", "votingregressor_b"])


def test_reused_prediction_arrays_do_not_change_an_earlier_vote():
    x, y = np.arange(6.)[:, None], np.array([7, 31] * 3)
    hard = np.empty((len(x), 1), dtype=np.intp)
    soft = np.empty((len(x), 2))

    class Shared(_Constant):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return super().fit(X, y)

        def predict(self, X):
            hard[:] = self.label
            return hard

        def predict_proba(self, X):
            soft[:] = [1 - self.label, self.label]
            return soft

    members = [("left", Shared(0)), ("right", Shared(1))]
    reg = rust.VotingRegressor(members, weights=[3, 1]).fit(x, y)
    vote = rust.VotingClassifier(members, weights=[3, 1]).fit(x, y)
    assert_array_equal(reg.predict(x), np.full(len(x), .25))
    assert_array_equal(vote.transform(x), np.tile([0, 1], (len(x), 1)))
    assert_array_equal(vote.predict(x), np.full(len(x), 7))
    vote.set_params(voting="soft")
    assert_array_equal(vote.transform(x), np.tile([1., 0., 0., 1.], (len(x), 1)))
    assert_array_equal(vote.predict_proba(x), np.tile([.75, .25], (len(x), 1)))


@pytest.mark.parametrize("kind", ensembles)
@pytest.mark.parametrize("jobs", [1, 2])
def test_in_place_members_cannot_rewrite_siblings_or_passthrough(kind, jobs):
    target = np.arange(12.) % 2
    design = np.column_stack([target, np.arange(12.)])
    weights = np.arange(1., 13.)
    x, y, w = design.copy(), target.copy(), weights.copy()

    class Member(_Constant):
        def fit(self, X, y, sample_weight):
            self.seen_ = X.copy(), y.copy(), sample_weight.copy()
            if self.label:
                X[:] = 1.
                y[:] = 1
                sample_weight[:] = 0.
            return super().fit(X, y)

        def predict(self, X):
            if self.label:
                X[:] = 1.
            return X[:, 0].astype(np.intp)

    stack = kind in (rust.StackingClassifier, rust.StackingRegressor)
    opts = dict(cv=3, passthrough=True, final_estimator=Member(1)) if stack else {}
    model = kind([("edit", Member(1)), ("read", Member(0))], n_jobs=jobs, **opts).fit(
        x, y, sample_weight=w)
    for member in model.estimators_:
        for actual, expected in zip(member.seen_, (design, target, weights)):
            assert_array_equal(actual, expected)
    block = np.column_stack([np.ones(len(x)), target])
    if stack:
        block = np.column_stack([block, design])
        for actual, expected in zip(model.final_estimator_.seen_, (block, target, weights)):
            assert_array_equal(actual, expected)
    assert_array_equal(model.transform(x), block)
    assert_array_equal(x, design)
    assert_array_equal(y, target)
    assert_array_equal(w, weights)


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("passthrough", [False, True])
def test_stack_keeps_the_method_and_inputs_requested_at_fit(jobs, passthrough):
    x, y = np.arange(24.).reshape(12, 2), np.arange(12) % 2

    class Scores(_Constant):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            stack.stack_method = "predict"
            return super().fit(X, y)

        def predict_proba(self, X):
            return np.tile([.25, .75], (len(X), 1))

    class Final(_Constant):
        def fit(self, X, y):
            self.inputs_ = X.copy()
            stack.passthrough = not passthrough
            return super().fit(X, y)

    slots = [("p", Scores(0)), ("off", "drop"), ("c", _Constant(1))]
    stack = rust.StackingClassifier(slots, Final(0), cv=2, n_jobs=jobs, passthrough=passthrough)
    stack.fit(x, y)
    block = np.tile([.75, 1], (len(x), 1))
    expected = np.column_stack([block, x]) if passthrough else block
    assert stack.stack_method_ == ["predict_proba", "predict"]
    assert_array_equal(stack.final_estimator_.inputs_, expected)
    assert_array_equal(stack.transform(x), expected)
    assert len(stack.get_feature_names_out()) == expected.shape[1]


@pytest.mark.parametrize("kind", [rust.StackingClassifier, rust.StackingRegressor])
@pytest.mark.parametrize("jobs", [1, 2])
def test_final_rejection_preserves_fitted_members_and_input_names(kind, jobs):
    x, y = np.arange(24.).reshape(12, 2), np.arange(12) % 2

    class Named(_Constant):
        def fit(self, X, y):
            self.feature_names_in_ = np.array([f"{self.label}_{i}" for i in range(X.shape[1])])
            return super().fit(X, y)

    class Reject(_Constant):
        def fit(self, X, y):
            assert X.shape == (len(x), 2)
            raise ValueError("rejected final features")

    slots = [("z", Named(1)), ("skip", "drop"), ("a", Named(0)), ("b", _Constant(1))]
    model = kind(slots, _Constant(0), cv=2, n_jobs=jobs, passthrough=True).fit(x, y)
    assert_array_equal(model.feature_names_in_, ["0_0", "0_1"])
    names, final = model.get_feature_names_out(), model.final_estimator_
    before = model.predict(x)
    model.set_params(estimators=[("new", Named(1)), ("other", _Constant(0))],
                     final_estimator=Reject(0), passthrough=False)
    with pytest.raises(ValueError, match="rejected final"):
        model.fit(x[:, :1], y + 10)
    assert model.final_estimator_ is final
    assert_array_equal(model.get_feature_names_out(), names)
    assert_array_equal(model.predict(x), before)
    model.set_params(estimators=[("last", _Constant(0))], final_estimator=_Constant(1))
    model.fit(x, y)
    assert not hasattr(model, "feature_names_in_")
