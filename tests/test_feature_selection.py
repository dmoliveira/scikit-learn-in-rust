import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix, issparse
from sklearn import feature_selection as ref
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

from sklearn_rust import LogisticRegression as RustLogisticRegression, Ridge as RustRidge, VarianceThreshold
from sklearn_rust import feature_selection as rust


@pytest.fixture
def data():
    rng = np.random.default_rng(81)
    x = rng.poisson(.31, size=(387, 73)).astype(float)
    classes = np.where(x[:, 3] > 0, "red", np.where(x[:, 2] > 1, "blue", "green"))
    target = x[:, 4] - .2 * x[:, 11] + rng.normal(size=len(x))
    return x[:, ::-1], classes, target


@pytest.mark.parametrize("name", ["f_regression", "r_regression", "chi2", "f_classif"])
@pytest.mark.parametrize("sparse", [False, True])
def test_column_statistics_match_scipy_tails(data, name, sparse):
    x, classes, target = data
    y = target if "regression" in name else classes
    expected = getattr(ref, name)(x, y)
    actual = getattr(rust, name)(csr_matrix(x) if sparse else x, y)
    assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


def _check_selected_names(model, expected, width):
    from sklearn.exceptions import NotFittedError

    names = [f"測定_{i}" for i in range(model.n_features_in_)]
    for supplied in (None, names):
        actual = model.get_feature_names_out(supplied)
        assert actual.shape == (width,) and actual.dtype == object
        assert_array_equal(actual, expected.get_feature_names_out(supplied))
    for selector in (model, expected):
        with pytest.raises(NotFittedError):
            clone(selector).get_feature_names_out()
        with pytest.raises(ValueError):
            selector.get_feature_names_out(names[:-1])


@pytest.mark.parametrize("name,options", [
    ("SelectKBest", dict(k=7)), ("SelectKBest", dict(k="all")),
    ("SelectPercentile", dict(percentile=11)), ("SelectFpr", dict(alpha=.1)),
    ("SelectFwe", dict(alpha=.1)), ("SelectFdr", dict(alpha=.1)),
    ("GenericUnivariateSelect", dict(mode="fdr", param=.1)),
])
def test_sparse_held_out_selection_and_inverse(data, name, options):
    x, y, _ = data
    train, test = csr_matrix(x[:300]), csr_matrix(x[300:])
    expected = getattr(ref, name)(ref.chi2, **options).fit(train, y[:300])
    model = clone(getattr(rust, name)(rust.chi2, **options)).fit(train, y[:300])
    assert_array_equal(model.get_support(), expected.get_support())
    assert_array_equal(model.get_support(True), expected.get_support(True))
    z = model.transform(test)
    assert issparse(z)
    _check_selected_names(model, expected, z.shape[1])
    assert_array_equal(z.toarray(), expected.transform(test).toarray())
    assert_array_equal(model.inverse_transform(z).toarray(),
                       expected.inverse_transform(z).toarray())
    assert_array_equal(model.transform(test.toarray()), z.toarray())


@pytest.mark.parametrize("name,options", [
    ("RFE", {}), ("RFECV", dict(cv=3)), ("SelectFromModel", {}),
    ("SequentialFeatureSelector", dict(cv=3)),
])
def test_model_based_names_keep_original_column_positions(name, options):
    x = np.tile(np.indices((2,) * 4).reshape(4, -1).T * 2. - 1., (3, 1))
    y = 5 * x[:, 1] + 9 * x[:, 3]
    model = getattr(rust, name)(RustRidge(), **options).fit(x, y)
    expected = getattr(ref, name)(Ridge(), **options).fit(x, y)
    _check_selected_names(model, expected, model.transform(x).shape[1])
    assert_array_equal(model.get_feature_names_out(), ["x1", "x3"])
    assert_array_equal(model.get_feature_names_out(["a", "b", "c", "b"]), ["b", "b"])


def test_selected_names_follow_refits_and_empty_support():
    model = rust.SelectKBest(lambda X, y: np.arange(X.shape[1]), k=1).fit(np.eye(3))
    assert_array_equal(model.get_feature_names_out(), ["x2"])
    model.set_params(k=0).fit(np.eye(5))
    empty = model.get_feature_names_out()
    assert empty.shape == (0,) and empty.dtype == object
    with pytest.raises(ValueError):
        model.get_feature_names_out(["a", "b", "c"])
    model.set_params(k=2).fit(np.eye(4))
    assert_array_equal(model.get_feature_names_out(), ["x2", "x3"])


def test_invalid_counts_constants_and_score_only_callbacks():
    x = [[0., 1.], [0., 2.], [0., 3.], [0., 5.]]
    y = [0, 0, 1, 1]
    score, p = rust.f_classif(x, y)
    assert np.isnan(score[0]) and np.isnan(p[0])
    assert_array_equal(rust.SelectKBest(rust.r_regression, k=1).fit(x, y).get_support(), [False, True])
    with pytest.raises(ValueError):
        rust.SelectFdr(rust.r_regression).fit(x, y)
    with pytest.raises(ValueError):
        rust.chi2(-np.asarray(x), y)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("name,options", [("SelectKBest", dict(k=1)), ("SelectFdr", {})])
def test_callback_pairs_match_the_reference(sparse, name, options):
    x = np.eye(2)
    if sparse:
        x = csr_matrix(x)
    y = [0, 1]
    scores = np.array([3., 2.])
    p = np.array([.001, .7])
    for result in [[scores.tolist(), p.tolist()], [scores, p], (scores, p)]:
        def paired(X, y):
            return result

        model = getattr(rust, name)(paired, **options).fit(x, y)
        control = getattr(ref, name)(paired, **options).fit(x, y)
        assert_array_equal(model.scores_, control.scores_)
        assert_array_equal(model.pvalues_, control.pvalues_)
        assert_array_equal(model.get_support(True), control.get_support(True))
    assert_array_equal(scores, [3., 2.])
    assert_array_equal(p, [.001, .7])
    with pytest.raises(ValueError):
        getattr(rust, name)(lambda X, y: [scores, p[:1]], **options).fit(x, y)


def test_two_flat_scores_are_not_mistaken_for_a_pair():
    x = np.eye(2)
    model = rust.SelectKBest(lambda X, y: [3., 2.], k=1).fit(x)
    expected = ref.SelectKBest(lambda X, y: np.array([3., 2.]), k=1).fit(x)
    assert_array_equal(model.get_support(), expected.get_support())
    assert model.pvalues_ is None
    with pytest.raises(ValueError, match="requires p-values"):
        rust.SelectFdr(lambda X, y: [3., 2.]).fit(x)


@pytest.mark.parametrize("layout", ["dense", "csr", "csc"])
def test_variance_threshold_reuses_the_training_mask(layout):
    assert VarianceThreshold is rust.VarianceThreshold
    x = np.array([[-10., 7., 1.], [10., 7., 2.]])
    if layout != "dense":
        x = csr_matrix(x).asformat(layout)
    model = clone(rust.VarianceThreshold())
    control = ref.VarianceThreshold()
    z = model.fit_transform(x)
    expected = control.fit_transform(x)
    _check_selected_names(model, control, z.shape[1])
    assert issparse(z) == (layout != "dense")
    if issparse(z):
        z, expected = z.toarray(), expected.toarray()
    assert_array_equal(z, expected)
    assert_array_equal(model.variances_, control.variances_)
    assert model.n_features_in_ == 3
    for indices in [True, False]:
        assert_array_equal(model.get_support(indices), control.get_support(indices))
    model.get_support(True)[:] = 0  # Editing a returned array must not change the mask.
    query = np.array([[0., 99., 4.], [-2., 1., 0.], [0., 0., 0.]])
    for held in [query, csr_matrix(query)]:
        z = model.transform(held)
        restored = model.inverse_transform(z)
        assert issparse(held) == issparse(z) == issparse(restored)
        expected = control.transform(held)
        inverse = control.inverse_transform(expected)
        if issparse(held):
            z, expected = z.toarray(), expected.toarray()
            restored, inverse = restored.toarray(), inverse.toarray()
        assert_array_equal(z, expected)
        assert_array_equal(restored, inverse)
    with pytest.raises(ValueError):
        model.transform(query[:, :2])
    with pytest.raises(ValueError):
        model.inverse_transform(csr_matrix(query))


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("padded", [False, True])
def test_dense_variance_uses_logical_order_for_strided_training_rows(order, padded):
    n = 100_000
    step = 2 if padded else 1
    x = np.full((n * step, 3), np.inf, order=order)[::step]
    x[:, 0] = 0.1
    x[:, 1] = 1e12 + np.arange(n) % 2
    x[:, 2] = 2 * (np.arange(n) % 2)
    for train in (x, x[::-1]):
        for cutoff in (1e-26, 0.4):
            expected = ref.VarianceThreshold(cutoff).fit(train)
            actual = rust.VarianceThreshold(cutoff).fit(train)
            assert_array_equal(actual.variances_, expected.variances_)
            assert_array_equal(actual.get_support(), expected.get_support())


def test_oversized_sparse_variance_fit_keeps_the_previous_selection():
    model = rust.VarianceThreshold().fit([[1., 2.], [1., 3.]])
    width = np.iinfo(np.intp).max // 8
    x = csr_matrix(([1.], [0], [0, 1, 1]), shape=(2, width))
    with pytest.raises(ValueError, match="too many columns"):
        model.fit(x)
    assert_array_equal(model.transform([[10., 11.]]), [[11.]])
    assert_array_equal(model.variances_, [0., 0.25])


def test_sparse_variance_canonicalizes_duplicates_on_a_copy():
    # The first row is unsorted and repeats the third column.
    x = csr_matrix(([1., 3., -1., 2.], [2, 0, 2, 0], [0, 3, 4, 4]), shape=(3, 4))
    original = x.copy()
    fit = rust.VarianceThreshold().fit(x)
    expected = ref.VarianceThreshold().fit(x.toarray())
    assert_allclose(fit.variances_, expected.variances_)
    assert_array_equal(fit.get_support(True), [0])
    assert_array_equal(x.data, original.data)
    assert_array_equal(x.indices, original.indices)


def test_variance_missing_columns_and_nonfinite_inverse():
    x = [[np.nan, -10., -10., 7.], [np.nan, 10., 10., np.nan],
         [np.nan, np.nan, -10., np.nan], [np.nan, np.nan, 10., np.nan]]
    with pytest.warns(RuntimeWarning):
        control = ref.VarianceThreshold().fit(x)
    model = rust.VarianceThreshold().fit(x)
    assert_array_equal(model.variances_, control.variances_)
    assert_array_equal(model.get_support(True), [1, 2])
    held = [[np.nan, 42., np.nan, 3.]]
    assert_array_equal(model.transform(held), control.transform(held))
    for value in [np.nan, np.inf, -np.inf]:
        with pytest.raises(ValueError):
            model.inverse_transform([[value, 2.]])
        with pytest.raises(ValueError):
            model.fit([[value, np.nan], [1., 3.]])
    assert_array_equal(model.get_support(True), [1, 2])


@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_implicit_zero_scatter_at_a_strict_variance_tie(layout):
    from sklearn.preprocessing import StandardScaler as ReferenceScaler
    from sklearn_rust import StandardScaler

    # The first column has one 1 and five implicit zeros. Rounding the
    # contribution of the five zeros separately can move the cutoff by one ULP.
    x = csr_matrix([[1., 4., 1.]] + [[0.] * 3] * 5 + [[np.nan, np.nan, 0.]]).asformat(layout)
    expected = ReferenceScaler(with_mean=False).fit(x).var_
    assert_array_equal(StandardScaler(with_mean=False).fit(x).var_, expected)
    tie = expected[0]
    for cutoff, indices in [(np.nextafter(tie, 0.), [0, 1]), (tie, [1])]:
        model = rust.VarianceThreshold(cutoff).fit(x)
        assert_array_equal(model.variances_, ref.VarianceThreshold(cutoff).fit(x).variances_)
        assert_array_equal(model.get_support(True), indices)
        assert_array_equal(model.transform(x).toarray(), x.toarray()[:, indices])


@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_variance_distinguishes_stored_nans_from_absent_zeros(layout):
    x = csr_matrix([[np.nan, 2., 0., -10.], [4., 1., 3., 10.], [0., 0., 0., np.nan]])
    train = x.asformat(layout)
    original = train.data.copy()
    held = csr_matrix([[np.nan, 1., 0., 4.], [0., 0., 0., 0.], [3., 0., 0., np.nan]])
    for cutoff in [0., 2.]:
        model = rust.VarianceThreshold(cutoff)
        control = ref.VarianceThreshold(cutoff)
        z = model.fit_transform(train)
        expected = control.fit_transform(train)
        assert issparse(z)
        assert_array_equal(model.variances_, control.variances_)
        assert_array_equal(model.get_support(), control.get_support())
        assert_array_equal(z.toarray(), expected.toarray())
        projected, expected = model.transform(held), control.transform(held)
        restored = model.inverse_transform(projected)
        inverse = control.inverse_transform(expected).tocsr()
        for actual, target in [(projected, expected.tocsr()), (restored, inverse)]:
            assert issparse(actual)
            assert actual.shape == target.shape
            assert_array_equal(actual.indptr, target.indptr)
            assert_array_equal(actual.indices, target.indices)
            assert_array_equal(actual.data, target.data)
    assert_array_equal(train.data, original)
    with pytest.raises(ValueError, match="finite"):
        rust.f_regression(train, [1., 2., 3.])
    for value in [np.inf, -np.inf]:
        bad = csr_matrix([[value, 1.], [np.nan, 2.]])
        for cls in [rust.VarianceThreshold, ref.VarianceThreshold]:
            with pytest.raises(ValueError):
                cls().fit(bad)


def _check_rfecv(actual, expected):
    assert actual.n_features_ == expected.n_features_
    assert_array_equal(actual.support_, expected.support_)
    assert_array_equal(actual.ranking_, expected.ranking_)
    assert actual.cv_results_.keys() == expected.cv_results_.keys()
    for key, values in expected.cv_results_.items():
        if "score" in key:
            assert_allclose(actual.cv_results_[key], values, rtol=1e-12, atol=1e-14)
        else:
            assert_array_equal(actual.cv_results_[key], values)


def test_rfecv_step_does_not_score_skipped_subsets():
    # The third feature's slope flips between folds. Two columns would win,
    # but step=2 can visit only three columns and one column.
    x = np.tile(np.indices((2, 2, 2)).reshape(3, -1).T * 2. - 1., (4, 1))
    y = 3 * x[:, 0] + 2 * x[:, 1] + np.repeat([-1, 1, -1, 1], 8) * x[:, 2]
    expected = ref.RFECV(Ridge(), step=2, cv=4).fit(x, y)
    actual = rust.RFECV(RustRidge(), step=2, cv=4).fit(x, y)
    assert_array_equal(expected.cv_results_["n_features"], [1, 3])
    _check_rfecv(actual, expected)


def test_rfecv_ordered_labels_and_refit():
    rng = np.random.RandomState(3)
    x = rng.normal(size=(20, 3))
    y = np.repeat(["dry", "wet"], 10)
    x[10:, :2] += [.9, .3]
    expected = ref.RFECV(LogisticRegression()).fit(x, y)
    # A fitted prototype must neither leak state into a fold nor be modified.
    prototype = RustLogisticRegression().fit(x[:, :2], y)
    actual = rust.RFECV(prototype, cv=None).fit(x, y)
    _check_rfecv(actual, expected)
    assert_array_equal(actual.cv_results_["mean_test_score"], [.7, .55, .45])
    assert_array_equal(actual.classes_, expected.classes_)
    assert prototype.n_features_in_ == 2
    query = rng.normal(size=(97, 3))
    assert_array_equal(actual.predict(query), expected.predict(query))
    assert actual.score(x, y) == expected.score(x, y)
    with pytest.raises(ValueError):
        actual.predict(query[:, :2])


def test_rfecv_fractional_step_fits_each_fold_width_once():
    rng = np.random.RandomState(90)
    x = rng.normal(size=(37, 9))
    y = x[:, 3] - x[:, 8] + 0.1 * rng.normal(size=len(x))
    splits = list(KFold(3).split(x))[::-1]
    calls = []

    class TracedRidge(Ridge):
        def fit(self, X, y):
            calls.append((X.shape[1], y.copy()))
            return super().fit(X, y)

    opts = dict(step=.34, min_features_to_select=2, cv=splits)
    actual = rust.RFECV(TracedRidge(), **opts).fit(x, y)
    expected = ref.RFECV(Ridge(), **opts).fit(x, y)
    _check_rfecv(actual, expected)
    assert_array_equal(actual.cv_results_["n_features"], [2, 3, 6, 9])
    validation = [(p, rows) for p, rows in calls if len(rows) < len(x)]
    assert len(validation) == 12
    for i, (train, _) in enumerate(splits):
        path = validation[4 * i:4 * (i + 1)]
        assert [p for p, _ in path] == [9, 6, 3, 2]
        for _, targets in path:
            assert_array_equal(targets, y[train])
    assert_allclose(actual.predict(x), expected.predict(x), atol=1e-13)


def test_rfe_squared_multioutput_weights_and_stable_ties():
    # Squared column norms are 9 and 8 before shrinkage; L1 gives 3 and 4.
    x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    y = np.column_stack((3 * x[:, 0] + 2 * x[:, 1], 2 * x[:, 1]))
    expected = ref.RFE(Ridge(), n_features_to_select=.5).fit(x, y)
    actual = rust.RFE(RustRidge(), n_features_to_select=.5).fit(x, y)
    assert_array_equal(actual.support_, expected.support_)
    assert_allclose(actual.predict(x), expected.predict(x), atol=1e-13)

    x = np.arange(60 * 22, dtype=float).reshape(60, 22)
    y = np.zeros(60)
    actual = rust.RFECV(RustRidge(), step=4, cv=3).fit(x, y)
    _check_rfecv(actual, ref.RFECV(Ridge(), step=4, cv=3).fit(x, y))
    assert_array_equal(actual.get_support(True), [21])


class _Weighted:
    def __init__(self, weights, score=1.):
        self.weights = weights
        self.value = score

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        self.coef_ = self.weights if X.shape[1] == 4 else np.ones(X.shape[1])
        return self

    def score(self, X, y):
        assert X.shape[1] == self.n_features_in_
        return self.value if self.n_features_in_ == 1 else 1.


@pytest.mark.parametrize("weights", [
    1., [], [1.], np.ones(5), np.ones((0, 4)), np.ones((2, 3)), np.ones((2, 2, 4)),
    [1., 2., np.nan, 4.], [[1., 2., 3., -np.inf]], np.ones(4, dtype=complex),
])
def test_bad_importances_cannot_publish_an_inconsistent_mask(weights):
    x, y = np.arange(32).reshape(8, 4), np.arange(8)
    for selector in [rust.RFE(_Weighted(np.ones(4)), n_features_to_select=1, step=3),
                     rust.RFECV(_Weighted(np.ones(4)), step=3, cv=2),
                     rust.SelectFromModel(_Weighted(np.ones(4)), threshold=.5)]:
        selector.fit(x, y)
        old = selector.estimator_
        support = selector.get_support()
        selector.estimator.weights = weights
        with pytest.raises(ValueError, match="current feature"):
            selector.fit(x, y)
        assert selector.estimator_ is old
        assert_array_equal(selector.get_support(), support)
        assert selector.transform(x).shape[1] == support.sum()


@pytest.mark.parametrize("weights", [
    np.array([50000, 2, 3, 4], dtype=np.int32),
    [2e200, -1e200, 1., 0.],
    [[-2e-200, 1e-200, 0., -0.]],
    np.array([[5., 3., 1., 0.], [0., -3., 1., 0.]]) * 1e200,
    np.array([[5., 3., 1., 0.], [0., -3., 1., 0.]]) * 1e-200,
])
def test_rfe_does_not_create_ties_by_squaring_out_of_range(weights):
    x, y = np.arange(32).reshape(8, 4), np.arange(8)
    # First column has the largest magnitude (or Euclidean norm).
    # The second wins under L1 in the multi-output cases.
    for selector in [rust.RFE(_Weighted(weights), n_features_to_select=1, step=3),
                     rust.RFECV(_Weighted(weights), step=3, cv=2)]:
        with np.errstate(all="raise"):
            selector.fit(x, y)
        assert_array_equal(selector.ranking_, [1, 2, 2, 2])
        assert_array_equal(selector.transform(x), x[:, :1])
        assert selector.n_features_ == selector.estimator_.n_features_in_ == 1


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf, np.finfo(float).max])
def test_rfecv_rejects_nonfinite_scores_and_totals_before_refitting(invalid):
    x, y = np.arange(32).reshape(8, 4), np.arange(8)
    selector = rust.RFECV(_Weighted(np.ones(4), score=0.), step=3, cv=2).fit(x, y)
    results = selector.cv_results_
    selector.estimator.value = invalid
    with pytest.raises(ValueError, match="validation score"):
        selector.fit(x, y)
    assert selector.cv_results_ is results
    assert selector.n_features_ == selector.estimator_.n_features_in_ == 4


@pytest.mark.parametrize("step", [0, -1, -.1, 1., np.nan])
def test_rfecv_rejects_invalid_step(step):
    for cls in [ref.RFECV, rust.RFECV]:
        with pytest.raises(ValueError):
            cls(Ridge(), step=step).fit(np.ones((12, 3)), np.arange(12))
