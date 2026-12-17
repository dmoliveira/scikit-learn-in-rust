import itertools
import pickle
import warnings
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import model_selection as ref
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.feature_selection import RFECV, SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import TargetEncoder

import sklearn_rust as rust
from sklearn_rust.model_selection import _kfold_splits, _parameter_samples, _stratified_test_folds


@pytest.mark.parametrize("positive", [None, "left"])
@pytest.mark.parametrize("method", ["auto", "predict_proba", "decision_function"])
def test_fixed_threshold_uses_the_selected_response_and_positive_label(positive, method):
    x = np.array([[-2.], [-1.], [1.], [2.]])
    y = np.array(["left", "left", "right", "right"])
    q = np.linspace(-1., 1., 257)[:, None]
    base = rust.LogisticRegression(fit_intercept=False).fit(x, y)
    opts = dict(pos_label=positive, response_method=method)
    for classifier in (rust.FixedThresholdClassifier, ref.FixedThresholdClassifier):
        wrapped = classifier(base, **opts)
        # The middle score is exactly on both automatic cutoffs.
        assert wrapped.predict(q)[128] == (positive or "right")
    model = rust.FixedThresholdClassifier(base, **opts).fit(x, y)
    expected = ref.FixedThresholdClassifier(base, **opts).fit(x, y)
    assert model.estimator_ is not base
    assert_array_equal(model.predict(q), expected.predict(q))
    model.set_params(threshold=0.2)
    expected.set_params(threshold=0.2)
    assert_array_equal(model.predict(q), expected.predict(q))
    assert_array_equal(model.predict_proba(q), base.predict_proba(q))


@pytest.mark.parametrize("base", [
    rust.RidgeClassifier(), rust.SGDClassifier(random_state=7), rust.Perceptron(),
])
def test_fixed_threshold_auto_falls_back_to_a_pipeline_margin(base):
    x = np.array([[-2.], [-1.], [1.], [2.]])
    y = [4, 4, 9, 9]
    pipeline = rust.Pipeline([("scale", rust.StandardScaler()), ("model", base)])
    model = rust.FixedThresholdClassifier(pipeline, pos_label=4).fit(x, y)
    assert not hasattr(model, "predict_proba")
    assert not hasattr(model, "predict_log_proba")
    assert model.best_threshold_ == 0.
    assert_array_equal(model.predict(x), np.where(model.decision_function(x) <= 0., 4, 9))
    assert not hasattr(base, "classes_")


def _assert_same_splits(actual, expected):
    assert len(actual) == len(expected)
    for (train, test), (ref_train, ref_test) in zip(actual, expected):
        assert_array_equal(train, ref_train)
        assert_array_equal(test, ref_test)


def _messages(record):
    return [str(w.message) for w in record if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("y,k", [
    ([0, 0, 0, 1, 1, 1, 1, 1, 2, 2], 3),
    ([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], 3),
    ([1, 0, 1, 1, 0, 2, 1, 1, 0, 1], 4),
    ([2, 2, 0, 1, 0, 2, 1, 0, 2, 2, 1], 3),
    (["b", "b", "a", "b", "b", "b", "a", "b", "b"], 5),
    ([3, 3, 3, 3, 3, 3, 7, 7, 5], 4),
])
def test_stratified_splits_match_stratified_kfold(y, k):
    y = np.asarray(y)
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected = list(ref.StratifiedKFold(k).split(np.zeros(len(y)), y))
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual = _kfold_splits(len(y), k, y=y, stratified=True)
    _assert_same_splits(actual, expected)
    assert _messages(actual_warnings) == _messages(expected_warnings)


def test_stratified_splits_raise_like_stratified_kfold():
    with pytest.raises(ValueError, match="cannot be greater than the number of members in each class"):
        _kfold_splits(6, 3, y=np.array([0, 0, 1, 1, 2, 2]), stratified=True)
    with pytest.raises(ValueError, match="greater than the number of samples"):
        _kfold_splits(2, 3, y=np.array([0, 1]), stratified=True)


def test_shuffled_class_runs_keep_a_single_cursor_across_small_wrapped_groups():
    # The class visiting order is 8, 2, 7, 4. Class 2 gets the IDs
    # [0, 1, 4] before its shuffle; restarting the deal would give [0, 1, 2].
    y = np.array([8, 2, 7, 8, 4, 2, 8, 8, 4, 8, 7, 8, 2, 8, 8, 8])
    stream, control = np.random.RandomState(39), np.random.RandomState(39)
    for _ in range(2):
        with pytest.warns(UserWarning, match="least populated"):
            ids = _stratified_test_folds(y, 5, rng=stream)
        with pytest.warns(UserWarning, match="least populated"):
            expected = list(ref.StratifiedKFold(5, shuffle=True, random_state=control).split(y, y))
        for f, (_, test) in enumerate(expected):
            assert_array_equal(np.flatnonzero(ids == f), test)
        assert_array_equal(np.sort(ids[y == 2]), [0, 1, 4])
    assert_array_equal(stream.randint(2**32, size=8), control.randint(2**32, size=8))


@pytest.mark.parametrize("n,k", [(10, 3), (11, 4), (7, 7)])
def test_plain_splits_match_kfold(n, k):
    expected = list(ref.KFold(k).split(np.zeros(n)))
    _assert_same_splits(_kfold_splits(n, k), expected)
    continuous = np.linspace(0., 1., n) ** 2
    _assert_same_splits(_kfold_splits(n, k, y=continuous, stratified=True), expected)


def test_integer_plan_can_replay_without_sharing_mutable_indices():
    plan = _kfold_splits(11, np.int64(3))
    expected = list(ref.KFold(3).split(np.zeros(11)))
    first = iter(plan)
    train, test = next(first)
    assert train.dtype == test.dtype == np.intp
    train.fill(0)
    test.fill(0)
    _assert_same_splits(plan, expected)
    _assert_same_splits(list(first), expected[1:])
    _assert_same_splits([plan[-1]], expected[-1:])
    with pytest.raises(IndexError):
        plan[len(plan)]
    with pytest.raises(IndexError):
        plan[-len(plan) - 1]


@pytest.mark.parametrize("k,width", [(3, 1), (256, 1), (257, 2), (65536, 2), (65537, 4)])
def test_stratified_replay_owns_each_pair_across_unsigned_boundaries(k, width):
    # First-seen label 9 gets even rows. The next label starts two
    # positions later in the cyclic deal; neither the rows nor its IDs
    # can be recovered by just repeating a sequence of contiguous blocks.
    size = k + 2
    y = np.tile([9, 1], size)
    plan = _kfold_splits(len(y), np.int64(k), y[:, None], stratified=True)
    assert len(plan) == k and plan.index_bytes == width * len(y)
    y.fill(0)
    ids = np.column_stack([np.sort(np.arange(size) % k),
                           np.sort(np.arange(size, 2*size) % k)]).ravel()
    for f in (0, k//2, k-1):
        train, test = plan[np.int64(f)]
        assert_array_equal(train, np.flatnonzero(ids != f), strict=True)
        assert_array_equal(test, np.flatnonzero(ids == f), strict=True)
        train.fill(-1)
        test.fill(-1)
        again, held = plan[f-k]
        assert_array_equal(again, np.flatnonzero(ids != f), strict=True)
        assert_array_equal(held, np.flatnonzero(ids == f), strict=True)
    with pytest.raises(IndexError):
        plan[-k-1]
    with pytest.raises(IndexError):
        plan[k]


def test_stratified_replay_rejects_misaligned_rows_before_indexing():
    with pytest.raises(ValueError, match="one target per row"):
        _kfold_splits(7, 2, [0, 1] * 3, stratified=True)


@pytest.mark.parametrize("gapped", [False, True])
def test_ridge_search_unequal_folds_and_gaps_against_independent_grid(gapped):
    rng = np.random.default_rng(227)
    x = rng.normal(size=(53, 4))
    y = 2. + 3. * x[:, 0] - x[:, 2] + rng.normal(size=len(x))
    query = rng.normal(size=(11, 4))
    split = ref.TimeSeriesSplit(5, gap=3) if gapped else ref.KFold(5)
    grid = {"alpha": [.1, 1., 100.]}
    reference = ref.GridSearchCV(Ridge(), grid, cv=split).fit(x, y)
    for cv in [split.split(x), list(split.split(x)), split if gapped else 5]:
        actual = rust.GridSearchCV(rust.Ridge(), grid, cv=cv).fit(x, y)
        assert actual.best_params_ == reference.best_params_
        assert_allclose(actual.cv_results_["mean_test_score"], reference.cv_results_["mean_test_score"],
                        atol=1e-12, rtol=0)
        assert_allclose(actual.predict(query), reference.predict(query), atol=1e-12, rtol=0)


def _check_search_folds(actual, expected):
    # Check every split before comparing the reductions. The reference
    # rounds intermediate sums; the search rounds the final mean once.
    rows = []
    for i in range(expected.n_splits_):
        key = f"split{i}_test_score"
        assert_array_equal(actual.cv_results_[key], expected.cv_results_[key])
        rows.append(expected.cv_results_[key])
    exact = [float(sum(map(Fraction, col)) / len(rows)) for col in zip(*rows)]
    assert_array_equal(actual.cv_results_["mean_test_score"], exact)
    np.testing.assert_array_max_ulp(exact, expected.cv_results_["mean_test_score"], maxulp=1)
    assert_array_equal(actual.cv_results_["rank_test_score"], expected.cv_results_["rank_test_score"])
    assert actual.best_index_ == expected.best_index_


def test_grid_search_scores_match_stratified_folds():
    rng = np.random.RandomState(0)
    x = rng.normal(size=(30, 2))
    y = np.repeat([0, 1, 2], [18, 8, 4])
    x[y == 1] += 1.2
    x[y == 2] -= 1.2
    grid = {"n_neighbors": [1, 3, 5, 7]}
    expected = ref.GridSearchCV(KNeighborsClassifier(), grid, cv=4).fit(x, y)
    actual = rust.GridSearchCV(rust.KNeighborsClassifier(), grid, cv=4).fit(x, y)
    _check_search_folds(actual, expected)


class _FirstLabel(ClassifierMixin, BaseEstimator):
    """Score agreement with the first training label, or its complement."""

    def __init__(self, reverse=False):
        self.reverse = reverse

    def fit(self, X, y):
        self.first_ = y[0]
        self.classes_ = np.unique(y)
        self.coef_ = np.arange(X.shape[1], 0, -1)
        return self

    def predict(self, X):
        return np.repeat(self.first_, len(X))

    def score(self, X, y):
        reverse = self.reverse if self.reverse is not None else bool(X[0, -1])
        return np.mean((self.predict(X) == y) != reverse)


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("keys,dtype,plain", [
    ((0, 1), object, True), ((False, True), object, True), ((0., 1.e32), float, True),
    ((0, 1), int, False), (("z", "a"), object, False), ((2**63, 2**63 + 1), np.uint64, False),
])
def test_search_uses_uncoded_target_to_choose_the_validation_plan(name, keys, dtype, plain):
    x = np.arange(8.)[:, None]
    y = np.repeat(np.array(keys, dtype=dtype), 4)
    grid = {"reverse": [False, True]}
    opts = dict(n_iter=2, random_state=73) if name == "RandomizedSearchCV" else {}
    with np.errstate(invalid="ignore"):
        expected = getattr(ref, name)(_FirstLabel(), grid, cv=2, **opts).fit(x, y)
    actual = getattr(rust, name)(_FirstLabel(), grid, cv=2, **opts).fit(x, y)
    scores = actual.cv_results_["mean_test_score"]
    assert_array_equal(scores, expected.cv_results_["mean_test_score"])
    assert_array_equal(scores, [0., 1.] if plain else [.5, .5])
    assert actual.best_params_ == expected.best_params_ == {"reverse": plain}
    assert_array_equal(actual.classes_, np.unique(y), strict=True)


@pytest.mark.parametrize("selector", [RFECV, SequentialFeatureSelector])
def test_selectors_keep_the_raw_target_split_when_comparing_columns(selector):
    # Only the second feature asks for disagreement. Ordinary folds
    # reward that feature; stratification would tie both at 0.5.
    x = np.tile([0., 1.], (8, 1))
    y = np.repeat(np.array([0, 1], dtype=object), 4)
    expected = selector(_FirstLabel(None), cv=2, scoring=_FirstLabel.score).fit(x, y)
    actual = getattr(rust, selector.__name__)(_FirstLabel(None), cv=2).fit(x, y)
    assert_array_equal(actual.support_, expected.support_)
    assert_array_equal(actual.support_, [selector is RFECV, True])


@pytest.mark.parametrize("make", [
    lambda cv: rust.CalibratedClassifierCV(rust.GaussianNB(), cv=cv),
    lambda cv: rust.TunedThresholdClassifierCV(rust.GaussianNB(), cv=cv, thresholds=[.3, .7]),
    lambda cv: rust.StackingClassifier([("nb", rust.GaussianNB())], cv=cv),
], ids=["calibration", "threshold", "stacking"])
def test_class_only_wrappers_split_on_checked_codes_and_expose_original_keys(make):
    # These wrappers already know the target is discrete. A contiguous
    # split would remove a whole class from each training side.
    x = np.arange(12.)[:, None]
    keys = np.array([2**100, 2**100 + 1], dtype=object)
    ids = np.repeat([0, 1], 6)
    y = keys[ids]
    actual = make(2).fit(x, y)

    class Explicit:
        def split(self, X, labels):
            assert_array_equal(labels, y, strict=True)
            yield from ref.StratifiedKFold(2).split(X, ids)

    explicit = make(Explicit()).fit(x, y)
    assert_array_equal(actual.classes_, keys, strict=True)
    assert_array_equal(actual.predict(x), explicit.predict(x))


def _search(name, base, grid, **options):
    if name == "RandomizedSearchCV":
        options.update(n_iter=3, random_state=0)
    return getattr(rust, name)(base, grid, cv=2, **options)


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("classifier", [False, True])
def test_search_only_delegates_to_the_current_refit(name, classifier):
    x = np.arange(12.)[:, None]
    query = [[1.5], [9.5]]
    if classifier:
        base, grid = rust.KNeighborsClassifier(), {"n_neighbors": [1, 3, 5]}
        y = (x[:, 0] >= 6).astype(int)
        other = 1 - y
    else:
        base, grid = rust.Ridge(), {"alpha": [.1, 1., 10.]}
        y = x[:, 0]
        other = -y

    model = _search(name, base, grid).fit(x, y)
    old = model.predict(query)
    predict = model.predict
    assert hasattr(model, "predict_proba") == classifier
    initial = _search(name, base, grid, refit=False).fit(x, other)
    model.set_params(refit=False).fit(x, other)
    with pytest.raises(AttributeError, match="refit"):
        predict(query)
    fresh = _search(name, base, grid).fit(x, other)
    for search in (initial, model):
        assert search.best_index_ == fresh.best_index_
        assert search.best_params_ == fresh.best_params_
        assert search.best_score_ == fresh.best_score_
        assert_array_equal(search.cv_results_["mean_test_score"], fresh.cv_results_["mean_test_score"])
        assert not hasattr(search, "best_estimator_")
        assert not hasattr(search, "predict")
        assert not hasattr(search, "predict_proba")
        with pytest.raises(AttributeError, match="refit"):
            search.score(x, other)
        search.set_params(refit=True)
        with pytest.raises((AttributeError, ValueError)):
            search.predict(query)
        search.fit(x, other)
        assert_array_equal(search.predict(query), fresh.predict(query))
        assert not np.array_equal(search.predict(query), old)
        if classifier:
            assert_array_equal(search.predict_proba(query), fresh.predict_proba(query))
    assert_array_equal(predict(query), fresh.predict(query))


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
def test_rejected_search_refit_preserves_both_results_and_predictions(name):
    class RejectFinalFit(Ridge):
        def fit(self, X, y):
            if len(X) == 12 and y[0] < 0:
                raise ValueError("rejected final fit")
            return super().fit(X, y)

    x = np.arange(12.)[:, None]
    model = _search(name, RejectFinalFit(), {"alpha": [.1, 1., 10.]}).fit(x, x[:, 0])
    results, params, score = model.cv_results_, model.best_params_, model.best_score_
    metadata = model.n_splits_, model.best_index_, model.refit_time_
    before = model.predict(x)
    with pytest.raises(ValueError, match="rejected final fit"):
        model.set_params(cv=3).fit(x, np.tile([-1., 1.], 6))
    assert model.cv_results_ is results
    assert model.best_params_ == params and model.best_score_ == score
    assert (model.n_splits_, model.best_index_, model.refit_time_) == metadata
    assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("space,draws,seed", [
    ({"alpha": [.1, 1., 10.]}, 3, 0),
    ({"fit_intercept": [False, True], "alpha": np.array([.1, 1., 10.])}, 4, 42),
    ([{"alpha": [.1, .1]}, {"fit_intercept": [False, True], "alpha": [1., 10.]}], 6, 2),
    ({"alpha": range(1, 1_000_001)}, 3, 17),
    ({"alpha": range(1, 101)}, 99, 7),
])
def test_finite_randomized_search_draws_scores_and_refit(space, draws, seed):
    x = np.arange(12.)[:, None]
    y = 2 * x[:, 0] + 1
    query = np.array([[-2.], [3.5], [16.]])
    opts = dict(n_iter=draws, random_state=seed)
    params = list(ref.ParameterSampler(space, **opts))
    expected = ref.RandomizedSearchCV(Ridge(), space, cv=3, **opts).fit(x, y)
    actual = rust.RandomizedSearchCV(rust.Ridge(), space, cv=3, **opts).fit(x, y)
    assert actual.cv_results_["params"] == params
    assert_allclose(actual.cv_results_["mean_test_score"], expected.cv_results_["mean_test_score"], atol=1e-12)
    assert actual.best_index_ == expected.best_index_
    assert actual.best_params_ == expected.best_params_
    assert_allclose(actual.predict(query), expected.predict(query), atol=1e-12)


def test_randomized_search_caps_budget_and_rejects_empty_values():
    x = np.arange(12.)[:, None]
    y = 2 * x[:, 0] + 1
    space = {"alpha": [.1, 1., 10.]}
    model = rust.RandomizedSearchCV(rust.Ridge(), space, cv=3, n_iter=5, random_state=0)
    with pytest.warns(UserWarning, match="smaller than n_iter=5"):
        model.fit(x, y)
    assert model.cv_results_["params"] == list(ref.ParameterGrid(space))
    assert model.best_params_ == {"alpha": .1}
    for invalid in ([], {"alpha": []}, [{"alpha": []}, space]):
        with pytest.raises(ValueError, match="empty"):
            model.set_params(param_distributions=invalid).fit(x, y)


def test_finite_draws_decode_product_blocks_in_sorted_key_order():
    # Compare with independent enumeration, including empty dictionaries
    # (one position each), repeated values, and adjacent block boundaries.
    for rank in range(4):
        for widths in itertools.product((1, 2, 3), repeat=rank):
            block = {key: range(w) for key, w in zip("zab", widths)}
            space = [{}, block, {"y": [5, 5], "x": [False, True]}, {}]
            grid = list(ref.ParameterGrid(space))
            assert list(_parameter_samples(space, len(grid), 0)) == grid
            for budget in (1, len(grid) - 1):
                ids = np.random.RandomState(17).permutation(len(grid))[:budget]
                assert list(_parameter_samples(space, budget, 17)) == [grid[i] for i in ids]


def test_virtual_grid_reports_unrepresentable_permutation_as_value_error():
    size = int(np.iinfo(np.intp).max)
    space = {"alpha": range(size)}
    assert len(list(_parameter_samples(space, 3, 7))) == 3
    with pytest.raises(ValueError, match="too large to store"):
        next(_parameter_samples(space, size // 50, 7))


@pytest.mark.parametrize("alphas", [
    [1., 1., 10.],   # tie for first place
    [1., 10., 10.],  # tie for a later place
    [1., 1., 1.],    # every candidate tied
    [.1, 1., 10.],   # untied control
])
def test_search_ranks_tied_scores_equally(alphas):
    x = np.arange(12.)[:, None]
    y = 2 * x[:, 0] + 1
    grid = {"alpha": alphas}
    expected = ref.GridSearchCV(Ridge(), grid, cv=3).fit(x, y)
    actual = rust.GridSearchCV(rust.Ridge(), grid, cv=3).fit(x, y)
    assert actual.cv_results_["params"] == [{"alpha": a} for a in alphas]
    assert_array_equal(actual.cv_results_["rank_test_score"],
                       expected.cv_results_["rank_test_score"])
    # The first candidate with the best score is the one refit.
    assert actual.best_params_ == {"alpha": alphas[int(np.argmin(
        actual.cv_results_["rank_test_score"]))]}
    opts = dict(n_iter=len(alphas), random_state=0)
    expected = ref.RandomizedSearchCV(Ridge(), grid, cv=3, **opts).fit(x, y)
    actual = rust.RandomizedSearchCV(rust.Ridge(), grid, cv=3, **opts).fit(x, y)
    assert actual.cv_results_["params"] == expected.cv_results_["params"]
    assert_array_equal(actual.cv_results_["rank_test_score"],
                       expected.cv_results_["rank_test_score"])
    assert actual.best_params_ == expected.best_params_


def test_search_ranks_nan_scores_as_tied_for_last_place():
    class NanScore(rust.Ridge):
        def score(self, X, y):
            return float("nan") if self.alpha > 5. else super().score(X, y)

    x = np.arange(12.)[:, None]
    y = 2 * x[:, 0] + 1
    # NaN scores (e.g. R2 on one-row folds) tie at the worst rank
    # instead of each taking a separate one.
    actual = rust.GridSearchCV(
        NanScore(), {"alpha": [1., 10., 10.]}, cv=3, refit=False).fit(x, y)
    assert np.isnan(actual.cv_results_["mean_test_score"][1:]).all()
    assert_array_equal(actual.cv_results_["rank_test_score"], [1, 2, 2])
    actual = rust.GridSearchCV(
        NanScore(), {"alpha": [10., 10.]}, cv=3, refit=False).fit(x, y)
    assert_array_equal(actual.cv_results_["rank_test_score"], [1, 1])


@pytest.mark.parametrize("search", [rust.GridSearchCV, rust.RandomizedSearchCV])
def test_search_ranks_the_rounded_average_of_the_recorded_scores(search):
    limit = float(np.finfo(float).max)
    tiny = float.fromhex("0x1p-1074")
    next_one = np.nextafter(1., 2.)

    class Report(Ridge):
        def fit(self, X, y):
            return self

        def score(self, X, y):
            return self.alpha[int(X[0, 0]) // 2]

    opts = {} if search is rust.GridSearchCV else dict(n_iter=2, random_state=73)
    x = np.arange(6.)[:, None]
    for rows, winner in [
        ([(limit, limit, -limit), (limit/2,) * 3], 1),
        ([(0.,) * 3, (limit, 1., -limit)], 1),
        ([(1.,) * 3, (1., next_one, next_one)], 1),
        ([(.8, .2, .2), (.2, .2, .8)], 0),
        ([(tiny, -tiny, 0.), (tiny, 0., tiny)], 1),
    ]:
        with np.errstate(all="raise"):
            model = search(Report(), {"alpha": rows}, cv=3, **opts).fit(x, x[:, 0])
        means = [float(sum(map(Fraction, scores))/3) for scores in rows]
        report = model.cv_results_
        assert_array_equal(report["mean_test_score"], means)
        assert_array_equal(report["rank_test_score"], [1 + int(v < max(means)) for v in means])
        assert model.best_index_ == winner and model.best_estimator_.alpha == rows[winner]
        assert np.isfinite(report["std_test_score"]).all()
        # The second tiny row has nonzero spread but standard deviation
        # sqrt(2)/3 of a least unit. The first rounds up to one unit.
        if rows[0][0] == tiny:
            assert_array_equal(report["std_test_score"], [tiny, 0.])
        else:
            assert_array_equal(report["std_test_score"] == 0, [len(set(row)) == 1 for row in rows])


@pytest.mark.parametrize("a,b,std", [
    (1., np.nextafter(1., 2.), 2.**-53),
    (-np.finfo(float).max, np.finfo(float).max, np.finfo(float).max),
    (0., 5e-324, 0.),      # half a least unit, even neighbor below
    (0., 1.5e-323, 1e-323),  # 1.5 units, even neighbor above
])
def test_search_deviation_uses_the_unrounded_center(a, b, std):
    class Reading(Ridge):
        def score(self, X, y):
            return X[0, 0]

    x = np.array([[a], [b]])
    with np.errstate(all="raise"):
        result = rust.GridSearchCV(Reading(), {}, cv=2, refit=False).fit(x, [0, 0])
    assert result.cv_results_["std_test_score"][0] == std


@pytest.mark.filterwarnings("ignore:One or more of the test scores are non-finite:UserWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered in subtract:RuntimeWarning")
@pytest.mark.parametrize("name,count,options", [
    ("GridSearchCV", 4, {}),
    ("RandomizedSearchCV", 5, {"n_iter": 4, "random_state": 17}),
])
@pytest.mark.parametrize("refit", [False, True])
def test_search_refits_the_first_rank_one_position_even_without_a_finite_score(name, count, options, refit):
    class Recorded(Ridge):
        def fit(self, X, y):
            if len(X) == len(x):
                refits.append(self.alpha)
            return self

        def score(self, X, y):
            return by_slot[self.alpha]

    x = np.arange(6.)[:, None]
    grid = {"alpha": list(range(count))}
    params = list(ref.ParameterSampler(grid, **options) if options else ref.ParameterGrid(grid))
    # Assign a score to each evaluated position, including separated ties.
    # Count better opponents directly, without sorting or a numeric sentinel.
    for means in itertools.product([np.nan, -np.inf, -1., 0., np.inf], repeat=len(params)):
        by_slot = {p["alpha"]: v for p, v in zip(params, means)}
        refits = []
        ranks = [1 + sum(not np.isnan(b) and (np.isnan(a) or b > a) for b in means)
                 for a in means]
        best = ranks.index(1)
        model = getattr(rust, name)(Recorded(), grid, cv=2, refit=refit, **options).fit(x, x[:, 0])
        assert model.cv_results_["params"] == params
        assert_array_equal(model.cv_results_["mean_test_score"], means)
        assert_array_equal(model.cv_results_["rank_test_score"], ranks)
        assert model.best_index_ == best
        assert model.best_params_ == params[best]
        np.testing.assert_equal(model.best_score_, means[best])
        assert refits == ([params[best]["alpha"]] if refit else [])
        if refit:
            assert model.best_estimator_.alpha == params[best]["alpha"]


@pytest.mark.parametrize("folds,ranks,best", [
    ([(0., 0.), (2., 4.), (2., 0.), (4., 2.)], [4, 1, 3, 1], 1),
    # Subtracting one from the worst finite mean would not lower it.
    ([(np.nan, 0.), (-2.**54, -2.**54), (0., np.nan), (-np.inf, 0.)], [3, 1, 3, 2], 1),
    ([(np.nan, 0.), (-0., -0.), (0., 0.), (5e-324, 5e-324)], [4, 2, 2, 1], 3),
])
def test_repeated_search_values_keep_their_own_fold_scores_and_positions(folds, ranks, best):
    class Scripted(Ridge):
        def score(self, X, y):
            return next(scores)

    x = np.arange(6.)[:, None]
    for model in (rust.GridSearchCV(Scripted(), {"alpha": [1.] * 4}, cv=2),
                  rust.RandomizedSearchCV(Scripted(), {"alpha": [1.] * 6},
                                          n_iter=4, random_state=17, cv=2)):
        scores = itertools.chain.from_iterable(folds)
        model.fit(x, x[:, 0])
        assert list(scores) == []
        assert model.cv_results_["params"] == [{"alpha": 1.}] * 4
        assert_array_equal(model.cv_results_["rank_test_score"], ranks)
        assert model.best_index_ == best
        assert model.best_score_ == sum(folds[best]) / 2


def test_exhaustive_and_full_budget_search_break_ties_in_the_same_grid_order():
    class Crossed(Ridge):
        def score(self, X, y):
            return float((self.alpha == 2.) != self.fit_intercept)

    x = np.arange(6.)[:, None]
    grid = [{"fit_intercept": [False, True], "alpha": [1., 2.]}, {}, {"alpha": [1.]}]
    expected = ref.GridSearchCV(Crossed(), grid, cv=2).fit(x, x[:, 0])
    assert expected.best_params_ == {"alpha": 1., "fit_intercept": True}
    for model in (rust.GridSearchCV(Crossed(), grid, cv=2),
                  rust.RandomizedSearchCV(Crossed(), grid, n_iter=6, random_state=0, cv=2)):
        model.fit(x, x[:, 0])
        assert model.cv_results_["params"] == expected.cv_results_["params"]
        assert_array_equal(model.cv_results_["rank_test_score"], expected.cv_results_["rank_test_score"])
        assert model.best_index_ == expected.best_index_ == 1
        assert model.best_params_ == expected.best_params_
        assert_allclose(model.predict(x), expected.predict(x))


@pytest.mark.parametrize("grid", [[], {"alpha": []}, [{}, {"alpha": []}]])
def test_empty_search_is_rejected_before_publishing_a_winner(grid):
    x = np.arange(6.)[:, None]
    model = rust.GridSearchCV(rust.Ridge(), {}, cv=2, refit=False).fit(x, x[:, 0])
    assert model.best_index_ == 0 and model.best_params_ == {}
    previous = model.cv_results_
    with pytest.raises(ValueError, match="candidate|nonempty"):
        model.set_params(param_grid=grid).fit(x, x[:, 0])
    assert model.cv_results_ is previous
    assert model.best_index_ == 0 and model.best_params_ == {}


def test_randomized_search_distributions_still_draw_with_replacement():
    from scipy.stats import uniform
    space = {"alpha": uniform(.1, 2.), "fit_intercept": [True]}
    x = np.arange(12.)[:, None]
    model = rust.RandomizedSearchCV(rust.Ridge(), space, n_iter=5, cv=3, random_state=0)
    params = model.fit(x, x[:, 0]).cv_results_["params"]
    assert len({p["alpha"] for p in params}) == 5
    assert all(p["fit_intercept"] for p in params)
    assert model.fit(x, x[:, 0]).cv_results_["params"] == params


def _classes():
    rng = np.random.RandomState(0)
    x = rng.normal(size=(30, 3))
    y = np.repeat([0, 1], [18, 12])
    x[y == 1, :2] += 1.2
    return x, y


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("base,key", [(rust.RidgeClassifier, "alpha"), (rust.LogisticRegression, "C")])
def test_threshold_can_tune_a_search_winner(name, base, key):
    x, y = _classes()
    grid = {key: [.1, 1., 10.]}
    options = dict(n_iter=2, random_state=42) if name == "RandomizedSearchCV" else {}
    reference = getattr(ref, name)(base(), grid, cv=2, **options)
    search = getattr(rust, name)(base(), grid, cv=2, **options)
    assert not hasattr(search, "classes_")
    assert not hasattr(search, "n_features_in_")
    margin = search.decision_function
    with pytest.raises(NotFittedError):
        margin(x)

    tune = dict(cv=3, thresholds=11, scoring="accuracy")
    expected = ref.TunedThresholdClassifierCV(reference, **tune).fit(x, y)
    actual = rust.TunedThresholdClassifierCV(search, **tune).fit(x, y)
    assert_array_equal(actual.classes_, expected.classes_)
    assert actual.n_features_in_ == x.shape[1]
    assert actual.best_threshold_ == pytest.approx(expected.best_threshold_, abs=1e-12)
    assert_array_equal(actual.predict(x), expected.predict(x))
    assert hasattr(actual, "predict_log_proba") == (key == "C")
    if key == "C":
        assert_allclose(actual.predict_log_proba(x), expected.predict_log_proba(x), atol=1e-12)

    # A saved method must use the latest refit and never expose a stale classifier.
    search.fit(x, y)
    assert_allclose(margin(x), expected.decision_function(x), atol=1e-12)
    search.set_params(refit=False).fit(x, 1 - y)
    for field in ("decision_function", "predict_log_proba", "classes_", "n_features_in_"):
        assert not hasattr(search, field)
    with pytest.raises(AttributeError, match="refit"):
        margin(x)


def test_none_and_split_lists_match_scikit_learn():
    x, y = _classes()
    grid = {"n_neighbors": [1, 3, 5, 7]}
    splits = list(ref.StratifiedKFold(3).split(x, y))[::-1]
    for cv in [None, splits]:
        expected = ref.GridSearchCV(KNeighborsClassifier(), grid, cv=cv).fit(x, y)
        actual = rust.GridSearchCV(rust.KNeighborsClassifier(), grid, cv=cv).fit(x, y)
        _check_search_folds(actual, expected)
        expected = SequentialFeatureSelector(KNeighborsClassifier(3), n_features_to_select=1, cv=cv).fit(x, y)
        actual = rust.SequentialFeatureSelector(rust.KNeighborsClassifier(3), n_features_to_select=1, cv=cv).fit(x, y)
        assert_array_equal(actual.support_, expected.support_)


@pytest.mark.parametrize("make,result", [
    (lambda cv: rust.RandomizedSearchCV(rust.KNeighborsClassifier(), {"n_neighbors": [1, 3, 5]}, n_iter=3,
                                        random_state=0, cv=cv), lambda m, x: m.cv_results_["mean_test_score"]),
    (lambda cv: rust.RFECV(rust.LogisticRegression(), cv=cv), lambda m, x: m.ranking_),
    (lambda cv: rust.CalibratedClassifierCV(rust.GaussianNB(), cv=cv), lambda m, x: m.predict_proba(x)),
    (lambda cv: rust.TunedThresholdClassifierCV(rust.GaussianNB(), cv=cv), lambda m, x: m.best_threshold_),
    (lambda cv: rust.StackingClassifier([("nb", rust.GaussianNB())], cv=cv), lambda m, x: m.transform(x)),
], ids=["randomized_search", "rfecv", "calibration", "threshold", "stacking"])
def test_none_means_five_folds(make, result):
    x, y = _classes()
    assert_array_equal(result(make(None).fit(x, y), x), result(make(5).fit(x, y), x))


def test_target_encoder_accepts_none_and_split_lists():
    x = np.repeat([["a"], ["b"], ["c"]], 10, axis=0).astype(object)
    y = np.random.RandomState(1).normal(size=30)
    splits = list(ref.KFold(3).split(x))
    for cv, options in [(None, {"shuffle": False}), (splits, {})]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            expected = TargetEncoder(cv=cv, **options).fit_transform(x, y)
        actual = rust.TargetEncoder(cv=cv, **options).fit_transform(x, y)
        assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("splits", [
    [([2, 3, 4, 5], [0, 1])],
    [([3, 4, 5], [0, 1, 2]), ([0, 1], [2, 3, 4, 5])],
    [([3, 4, 5], [0, 1, 2]), ([0, 1, 5], [2, 3, 4])],
], ids=["missing", "repeated", "repeated-and-missing"])
def test_stacking_requires_a_validation_partition(splits):
    x = np.arange(6.)[:, None]
    y = x[:, 0] + 1
    for stack, ridge in [(StackingRegressor, Ridge), (rust.StackingRegressor, rust.Ridge)]:
        with pytest.raises(ValueError, match="partition"):
            stack([("ridge", ridge())], cv=splits).fit(x, y)


class RecordInputs(rust.LogisticRegression):
    def fit(self, X, y):
        self.inputs_ = X.copy()
        return super().fit(X, y)


def test_one_binary_member_does_not_halve_the_final_penalty():
    x = np.arange(12.)[:, None]
    y = (x[:, 0] > 5).astype(int)
    base = LogisticRegression()
    stack = rust.StackingClassifier([("a", base)], RecordInputs(), cv=3).fit(x, y)
    # Independently compute held-out probabilities. The second column
    # alone must reach the final fit, not the full-data member's predictions.
    held = ref.cross_val_predict(base, x, y, cv=3, method="predict_proba")
    assert_allclose(stack.final_estimator_.inputs_, held[:, 1:])
    assert stack.transform(x).shape == (12, 1)
    query = np.array([[-1.], [3.5], [6.25], [12.]])
    both = base.fit(x, y).predict_proba(query)
    assert_allclose(stack.transform(query), both[:, 1:])

    # With a free intercept, fitting [1-p, p] at C=1 has the same effective
    # penalty as fitting p at C=2. Compare predictions, not just widths.
    def predict(train, test, c):
        return LogisticRegression(C=c, tol=1e-11).fit(train, y).predict_proba(test)

    redundant = predict(held, both, 1.)
    single = predict(held[:, 1:], both[:, 1:], 1.)
    assert_allclose(redundant, predict(held[:, 1:], both[:, 1:], 2.), atol=1e-7)
    assert np.max(np.abs(redundant - single)) > .01


@pytest.mark.parametrize("n_classes", [2, 3])
def test_stacking_uses_the_same_response_layout_at_fit_and_after_reload(n_classes):
    x = np.random.default_rng(323).normal(size=(48, 3))
    y = np.array(["red", "blue", "green"])[np.arange(len(x)) % n_classes]
    folds = list(ref.StratifiedKFold(3).split(x, y))[::-1]
    members = [("probability", LogisticRegression()), ("margin", RidgeClassifier())]
    expected = StackingClassifier(members, RecordInputs(), cv=folds).fit(x, y)
    actual = rust.StackingClassifier(members, RecordInputs(), cv=folds).fit(x, y)
    columns = 2 if n_classes == 2 else 6
    assert actual.final_estimator_.inputs_.shape == (len(x), columns)
    assert_allclose(actual.final_estimator_.inputs_, expected.final_estimator_.inputs_)
    query = x[::3] + 0.17
    saved = pickle.loads(pickle.dumps(actual))
    assert_array_equal(saved.get_feature_names_out(), expected.get_feature_names_out())
    assert_allclose(saved.transform(query), expected.transform(query))
    assert_allclose(saved.predict_proba(query), expected.predict_proba(query))
    assert_array_equal(saved.predict(query), expected.predict(query))


def test_stacking_routes_precomputed_distances_in_training_target_order():
    x = np.random.default_rng(323).normal(size=18)
    distances = np.abs(x[:, None] - x)
    y = np.where(x > 0, "right", "left")
    folds = [(a[::-1], b[::-1]) for a, b in ref.StratifiedKFold(3).split(distances, y)]
    members = [("neighbors", KNeighborsClassifier(3, metric="precomputed"))]
    expected = StackingClassifier(members, RecordInputs(), cv=folds).fit(distances, y)
    actual = rust.StackingClassifier(members, RecordInputs(), cv=folds).fit(distances, y)
    assert_array_equal(actual.final_estimator_.inputs_, expected.final_estimator_.inputs_)
    query = np.abs(np.array([[-.2], [.7]]) - x)
    assert_array_equal(actual.transform(query), expected.transform(query))
    assert_array_equal(actual.predict(query), expected.predict(query))


def test_stacking_aligns_probabilities_when_a_fold_lacks_the_middle_class():
    x = (np.arange(9.) ** 2)[:, None]
    y = np.repeat([1, 9, 5], [4, 4, 1])
    with pytest.warns(UserWarning, match="least populated"), pytest.warns(RuntimeWarning, match="classes"):
        expected = ref.cross_val_predict(KNeighborsClassifier(1), x, y, cv=3, method="predict_proba")
    with pytest.warns(UserWarning, match="least populated"), pytest.warns(RuntimeWarning, match="classes"):
        actual = rust.StackingClassifier(
            [("knn", rust.KNeighborsClassifier(1))], final_estimator=RecordInputs(), cv=3,
        ).fit(x, y)
    assert_array_equal(actual.final_estimator_.inputs_, expected)
    assert_array_equal(actual.transform(x), KNeighborsClassifier(1).fit(x, y).predict_proba(x))


def test_stacking_aligns_an_absent_binary_class_before_dropping_the_first_probability():
    x = np.arange(8.)[:, None]
    y = np.repeat(["early", "late"], 4)
    # Each fold trains on only one class. The sole column has different
    # meanings in the two folds until it is aligned with both labels.
    with pytest.warns(RuntimeWarning, match="classes"):
        stack = rust.StackingClassifier(
            [("knn", rust.KNeighborsClassifier(1))], RecordInputs(), cv=ref.KFold(2)
        ).fit(x, y)
    assert_array_equal(stack.final_estimator_.inputs_, [[1.]] * 4 + [[0.]] * 4)
    assert_array_equal(stack.transform(x), [[0.]] * 4 + [[1.]] * 4)


@pytest.mark.parametrize("refit", [True, False])
def test_threshold_scores_only_the_single_holdout(refit):
    x = np.array([-2., -1., 1., 2., -1.5, 1.5])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1])
    opts = dict(cv=[(np.arange(4), np.arange(4, 6))], thresholds=5, scoring="accuracy", refit=refit)
    expected = ref.TunedThresholdClassifierCV(KNeighborsClassifier(1), **opts).fit(x, y)
    actual = rust.TunedThresholdClassifierCV(rust.KNeighborsClassifier(1), **opts).fit(x, y)
    assert actual.best_score_ == expected.best_score_ == 1.
    assert actual.best_threshold_ == expected.best_threshold_ == .25
    assert_array_equal(actual.predict(x), expected.predict(x))


def test_threshold_averages_overlapping_folds_with_equal_weight():
    x = np.array([-2., -1., 1., 2., -1.5, 1.5, 1.1])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1, 0])
    cv = [(np.arange(4), np.array([4, 5])), (np.arange(4), np.array([4, 5, 6]))]
    opts = dict(cv=cv, thresholds=[.25, .75], scoring="accuracy")
    expected = ref.TunedThresholdClassifierCV(KNeighborsClassifier(1), **opts).fit(x, y)
    actual = rust.TunedThresholdClassifierCV(rust.KNeighborsClassifier(1), **opts).fit(x, y)
    assert_allclose(actual.best_score_, (1. + 2. / 3.) / 2.)
    assert actual.best_score_ == expected.best_score_
    assert actual.best_threshold_ == expected.best_threshold_


def test_explicit_thresholds_score_the_same_candidates_in_any_order():
    # The 1.10.0 reference also interpolates descending grids incorrectly.
    # Count correct predictions directly, with each probability held out.
    x = np.array([-2., -1., 1., 2., -1.5, -.5, .5, 1.5])[:, None]
    y = np.array([0, 0, 1, 1] * 2)
    splits = list(ref.StratifiedKFold(2).split(x, y))
    folds = [(rust.LogisticRegression().fit(x[a], y[a]).predict_proba(x[b])[:, 1], y[b])
             for a, b in splits]
    for grid in itertools.permutations([.01, .5, .99]):
        scores = [np.mean([np.mean((p >= t) == truth) for p, truth in folds]) for t in grid]
        model = rust.TunedThresholdClassifierCV(rust.LogisticRegression(), cv=splits,
                                                scoring="accuracy", thresholds=grid).fit(x, y)
        assert model.best_threshold_ == grid[np.argmax(scores)] == .5
        assert model.best_score_ == max(scores) == 1.


def test_explicit_threshold_ties_use_caller_order_and_keep_the_selected_holdout():
    x = np.array([-2., -1., 1., 2., -1.5, 1.5, 1.1])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1, 0])
    cv = [(np.arange(4), np.array([4, 5, 6]))]
    model = rust.TunedThresholdClassifierCV(rust.KNeighborsClassifier(1), cv=cv,
                                            scoring="accuracy", refit=False)
    for grid in ([.75, .25, .75], [.25, .75, .25]):
        model.set_params(thresholds=grid).fit(x, y)
        assert model.best_threshold_ == grid[0]
        assert model.best_score_ == 2 / 3
        assert_array_equal(model.predict(x[4:]), [0, 1, 1])
    for invalid in [np.nan, np.inf, -np.inf]:
        with pytest.raises(ValueError, match="finite"):
            model.set_params(thresholds=[.1, invalid, .9]).fit(x, y)
        assert_array_equal(model.predict(x[4:]), [0, 1, 1])


def test_threshold_interpolates_different_probability_ranges():
    x, y = _classes()
    opts = dict(cv=3, thresholds=7, scoring="accuracy")
    expected = ref.TunedThresholdClassifierCV(KNeighborsClassifier(5), **opts).fit(x, y)
    actual = rust.TunedThresholdClassifierCV(rust.KNeighborsClassifier(5), **opts).fit(x, y)
    assert_allclose(actual.best_threshold_, expected.best_threshold_)
    assert_allclose(actual.best_score_, expected.best_score_)


@pytest.mark.parametrize("base,method", [
    (rust.RidgeClassifier, "auto"), (rust.RidgeClassifier, "decision_function"),
    (rust.LogisticRegression, "auto"), (rust.LogisticRegression, "predict_proba"),
    (rust.LogisticRegression, "decision_function"),
])
def test_tuned_threshold_uses_the_same_response_for_scoring_and_prediction(base, method):
    x, y = _classes()
    opts = dict(cv=3, scoring="accuracy", thresholds=17, response_method=method, store_cv_results=True)
    expected = ref.TunedThresholdClassifierCV(base(), **opts).fit(x, y)
    model = rust.TunedThresholdClassifierCV(base(), **opts)
    assert hasattr(model, "predict_proba") == hasattr(base(), "predict_proba")
    margin = model.decision_function
    with pytest.raises(NotFittedError):
        margin(x)
    model.fit(x, y)
    assert model.n_features_in_ == x.shape[1]
    assert_array_equal(model.classes_, expected.classes_)
    assert_allclose(margin(x), expected.decision_function(x), atol=1e-12)
    for key in ("thresholds", "scores"):
        assert_allclose(model.cv_results_[key], expected.cv_results_[key], atol=1e-12)
    assert model.best_threshold_ == pytest.approx(expected.best_threshold_, abs=1e-12)
    assert model.best_score_ == pytest.approx(expected.best_score_, abs=1e-12)
    assert_array_equal(model.predict(x), expected.predict(x))
    if hasattr(base(), "predict_proba"):
        assert_allclose(model.predict_log_proba(x), expected.predict_log_proba(x), atol=1e-12)


def test_tuned_margin_owns_its_grid_and_replaces_results_only_on_success():
    x = np.array([-2., -1., 1., 2., -1.5, 1.5])[:, None]
    y = np.array(["no", "no", "yes", "yes", "no", "yes"])
    grid = np.array([.2, -.2, .1])
    model = rust.TunedThresholdClassifierCV(
        rust.RidgeClassifier(), cv=[(np.arange(4), np.arange(4, 6))], thresholds=grid,
        scoring="accuracy", refit=False, store_cv_results=True,
    ).fit(x, y)
    grid[:] = 0.
    assert_array_equal(model.cv_results_["thresholds"], [.2, -.2, .1])
    assert_array_equal(model.cv_results_["scores"], [1., 1., 1.])
    assert model.best_threshold_ == .2
    assert not hasattr(model, "predict_proba")
    with pytest.raises(AttributeError, match="predict_proba"):
        model.set_params(response_method="predict_proba", store_cv_results=False).fit(x, y)
    assert_array_equal(model.predict(x), y)
    assert_array_equal(model.cv_results_["thresholds"], [.2, -.2, .1])
    model.set_params(response_method="auto", thresholds=5).fit(x, y)
    assert not hasattr(model, "cv_results_")
