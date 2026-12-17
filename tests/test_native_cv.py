"""Explicit folds must use both index arrays, even if they omit rows."""
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import covariance, linear_model as lm, model_selection as ms
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KernelCenterer
from sklearn.utils import get_tags

import sklearn_rust as rust


@pytest.fixture
def data():
    rng = np.random.default_rng(156)
    x = rng.standard_normal((191, 18))[:, ::2]
    x[abs(x) < .55] = 0.
    y = x[:, 1] - .6 * x[:, 7] + .65 * rng.standard_normal(len(x))
    w = rng.uniform(.1, 3., size=len(x))
    return x, y, w


def windows(x):
    # Neither the future nor the gap belongs to the training fold.
    return [(a[::-1], b[::-1]) for a, b in TimeSeriesSplit(3, gap=7, max_train_size=87).split(x)]


@pytest.mark.parametrize("name", ["LassoCV", "ElasticNetCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV"])
def test_weighted_one_shot_paths_and_refit(name, data):
    x, y, w = data
    if name.startswith("Multi"):
        y = np.column_stack([y, x[:, 2] + .3 * y])
    args = dict(alphas=(.35, .07, .005), tol=1e-10, max_iter=3000)
    if "Elastic" in name:
        args["l1_ratio"] = [.35, .85]
    splits = windows(x)
    expected = getattr(lm, name)(cv=splits, **args).fit(x, y, sample_weight=w)
    for design in (x, sparse.csc_array(x)):
        cv = _lazy_pairs(splits, len(x), np.intp) if sparse.issparse(design) else iter(splits)
        fit = getattr(rust, name)(cv=cv, n_jobs=-1, **args).fit(design, y, sample_weight=w)
        assert_allclose(fit.mse_path_, expected.mse_path_, rtol=3e-8, atol=1e-9)
        assert fit.alpha_ == expected.alpha_
        assert_allclose(fit.predict(x), expected.predict(x), atol=2e-8)


@pytest.mark.parametrize("name", ["LassoCV", "ElasticNetCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV"])
def test_coordinate_folds_normalize_original_weights_on_each_side(name):
    # The omitted row dominates the refit. It must not set the rounding
    # scale for either side of this fixed validation window.
    x = np.array([[-1.], [1.], [1.], [1.], [0.]])
    y = np.array([-1., 1., 0., .75, 0.])
    if name.startswith("Multi"):
        y = np.column_stack([y, np.zeros(len(y))])
    kwargs = dict(l1_ratio=[1., .25]) if "Elastic" in name else {}
    train, test = [1, 0], [3, 2]
    cfg = getattr(rust, name)(alphas=[.875, .625, .5, .375, .125], fit_intercept=False,
                             cv=[(train, test)], **kwargs)
    control = clone(cfg).fit(x, y)
    for design in (x, sparse.csr_array(x)):
        for tr, te in [(1., 3e-16), (1e-300, 1.), (1., 1e-300), (1e-300, 1e-300)]:
            for sign in (1., -1.):
                w = sign * np.array([tr, tr, te, te, 1e308])
                fit = cfg.fit(design, y, sample_weight=w)
                assert_array_equal(fit.mse_path_, control.mse_path_)
                assert fit.alpha_ == control.alpha_
                if kwargs:
                    assert fit.l1_ratio_ == control.l1_ratio_
                assert_array_equal(fit.coef_, np.zeros_like(fit.coef_))
        with pytest.raises(ValueError, match="same sign"):
            cfg.fit(design, y, sample_weight=[1., 1., 1., 1., -1e308])


@pytest.mark.parametrize("name", ["LarsCV", "LassoLarsCV", "OrthogonalMatchingPursuitCV"])
def test_active_columns_follow_window_order(name, data):
    x, y, _ = data
    splits = windows(x)
    expected = getattr(lm, name)(cv=splits).fit(x, y)
    for design in (x, sparse.csr_array(x)):
        cv = _lazy_pairs(splits, len(x), np.uintp) if sparse.issparse(design) else splits
        fit = getattr(rust, name)(cv=cv).fit(design, y)
        if name.startswith("Orthogonal"):
            assert fit.n_nonzero_coefs_ == expected.n_nonzero_coefs_
            for fold, (a, b) in enumerate(splits):
                for k, loss in enumerate(fit.mse_path_[:, fold], start=1):
                    model = lm.OrthogonalMatchingPursuit(n_nonzero_coefs=k).fit(x[a], y[a])
                    assert_allclose(loss, np.mean((model.predict(x[b]) - y[b])**2), atol=2e-11)
        else:
            for attr in ("alpha_", "cv_alphas_", "mse_path_", "coef_path_"):
                assert_allclose(getattr(fit, attr), getattr(expected, attr), atol=2e-11, rtol=1e-9)
        assert_allclose(fit.predict(x), expected.predict(x), atol=2e-11)


@pytest.mark.parametrize("name", ["RidgeCV", "RidgeClassifierCV", "LogisticRegressionCV"])
def test_grouped_weighted_selection_with_original_targets(name, data):
    x, y, w = data
    groups = np.arange(len(x)) // 13
    if name != "RidgeCV":
        y = np.where(y > .7, "warm", np.where(y < -.8, "cold", "mild"))
    opts = dict(alphas=(30., 3., .3))
    if name == "LogisticRegressionCV":
        opts.update(scoring="neg_log_loss", tol=1e-9, max_iter=500)
    splits = list(GroupKFold(4).split(x, y, groups))
    expected = getattr(lm, name)(cv=splits, **opts).fit(x, y, sample_weight=w)
    for design in (x, sparse.csr_matrix(x)):
        class Inspect:
            calls = 0

            def split(self, X, target, *, groups):
                assert X is design and target is y
                self.calls += 1
                pairs = GroupKFold(4).split(X, target, groups)
                return _lazy_pairs(pairs, len(x), np.intp) if sparse.issparse(X) else pairs

        cv = Inspect()
        fit = getattr(rust, name)(cv=cv, **opts).fit(design, y, sample_weight=w, groups=groups)
        assert cv.calls == 1
        assert_allclose(fit.alpha_, expected.alpha_)
        if name == "LogisticRegressionCV":
            assert_allclose(fit.coefs_paths_, expected.coefs_paths_, atol=2e-5)
            assert_allclose(fit.scores_, expected.scores_, atol=3e-6)
        else:
            assert_allclose(fit.best_score_, expected.best_score_, atol=1e-9)
        if name == "RidgeCV":
            assert_allclose(fit.predict(x), expected.predict(x), atol=1e-9)
        else:
            assert_array_equal(fit.predict(x), expected.predict(x))


def test_overlapping_holdouts_and_reused_boolean_buffers(data):
    x, y, w = data
    labels = (y >= 0).astype(int)
    splits = [(np.arange(80), np.arange(95, n)) for n in (124, 177)]

    def masks():
        train, test = np.zeros((2, len(x)), dtype=bool)
        for a, b in splits:
            train.fill(False)
            test.fill(False)
            train[a], test[b] = True, True
            yield train, test

    opts = dict(alphas=(10., 1.), scoring="neg_log_loss", refit=False, tol=1e-9, max_iter=500)
    expected = lm.LogisticRegressionCV(cv=splits, **opts).fit(x, labels, sample_weight=w)
    fit = rust.LogisticRegressionCV(cv=masks(), n_jobs=-1, **opts).fit(x, labels, sample_weight=w)
    assert_allclose(fit.scores_, expected.scores_, atol=3e-6)
    assert_allclose(fit.coefs_paths_, expected.coefs_paths_, atol=2e-5)
    assert_allclose(fit.predict_proba(x), expected.predict_proba(x), atol=1e-5)


def test_shuffled_and_single_holdout_ridge(data):
    x, y, w = data
    y = np.column_stack((y, x[:, 3] + .1 * y))
    for cv in (KFold(4, shuffle=True, random_state=11), windows(x)[:1]):
        expected = lm.RidgeCV(cv=cv).fit(x, y, sample_weight=w)
        fit = rust.RidgeCV(cv=cv).fit(x, y, sample_weight=w)
        assert_allclose(fit.best_score_, expected.best_score_, atol=1e-9)
        assert_allclose(fit.predict(x), expected.predict(x), atol=1e-9)


@pytest.mark.parametrize("alphas", [4, (.15, .05, .01)])
def test_graphical_reuses_one_generator_for_all_refinements(alphas, data):
    x, _, _ = data
    args = dict(alphas=alphas, n_refinements=2, tol=1e-9, enet_tol=1e-10, max_iter=300)
    splits = windows(x)
    expected = covariance.GraphicalLassoCV(cv=splits, **args).fit(x)
    fit = rust.GraphicalLassoCV(cv=iter(splits), **args).fit(x)
    for key, values in expected.cv_results_.items():
        assert_allclose(fit.cv_results_[key], values, atol=1e-8)
    assert_allclose(fit.alpha_, expected.alpha_)
    assert_allclose(fit.precision_, expected.precision_, atol=1e-8)


@pytest.mark.parametrize("name", [
    "RidgeCV", "RidgeClassifierCV", "LogisticRegressionCV",
    "LassoCV", "ElasticNetCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV",
    "LarsCV", "LassoLarsCV", "OrthogonalMatchingPursuitCV", "GraphicalLassoCV",
])
def test_finishing_the_split_iterator_cannot_replace_the_solver_inputs(name, data):
    x, y, w = data
    if name.startswith("MultiTask"):
        y = np.column_stack((y, x[:, 2]))[:, ::-1]
    if name in ("RidgeClassifierCV", "LogisticRegressionCV"):
        y = np.where(y > 0, "red", "blue")
    model = getattr(rust, name)()
    if name == "LogisticRegressionCV":
        model.set_params(scoring="neg_log_loss")
    if hasattr(model, "alphas"):
        model.set_params(alphas=np.array([.24, .07, .01]))
    kwargs = ({"sample_weight": w} if hasattr(model, "alphas") and name != "GraphicalLassoCV"
              else {})
    plan = windows(x)
    query = x[:7].copy()
    control = clone(model).set_params(cv=plan).fit(x, y, **kwargs)

    class Splitter:
        def split(self, X, target, *, groups):
            # Keep the original splitter protocol. Here the grouping column
            # is also used for weights, even though weights aren't passed to split.
            assert X is x and target is y and groups is w
            yield from plan
            X.fill(0.)
            target.fill(0)
            groups.fill(0.)
            if hasattr(model, "alphas"):
                model.alphas.fill(np.nan)

    actual = model.set_params(cv=Splitter()).fit(x, y, groups=w, **kwargs)
    assert not w.any()
    if name == "GraphicalLassoCV":
        for key, values in control.cv_results_.items():
            assert_array_equal(actual.cv_results_[key], values)
        assert_array_equal(actual.precision_, control.precision_)
    else:
        for key in ("scores_", "mse_path_", "coef_", "intercept_", "classes_"):
            if hasattr(control, key):
                assert_array_equal(getattr(actual, key), getattr(control, key))
        assert_array_equal(actual.predict(query), control.predict(query))


def test_ridge_freezes_the_refit_even_for_a_row_omitted_from_every_split():
    # Row 6 is absent from selection. Changing just its target from 2
    # to 0 would move the refitted slope from 34/41 to 22/41.
    x = np.array([0., 1., 2., 0., 1., 2., 2.])[:, None]
    y = x[:, 0].copy()

    def folds():
        yield [0, 1, 2], [3, 4, 5]
        y[-1] = 0.
        model.set_params(fit_intercept=False, alpha_per_target=True)

    model = rust.RidgeCV(alphas=[1., 2.], cv=folds())
    model.fit(x, y)
    assert_allclose(model.scores_[:, 0], [8/9, 3/4])
    assert model.alpha_ == 1.
    assert_allclose(model.coef_, [34/41])
    assert_allclose(model.predict([[0.]]), [8/41])


def test_graphical_splitter_may_reuse_scalar_option_storage():
    x = np.random.default_rng(513).normal(size=(55, 5))
    plan = [(np.arange(25), np.arange(27, 55))]
    options = np.array([1.e-5, 1.e-5, .01, .08])

    def folds():
        yield from plan
        options.fill(1.)

    expected = rust.GraphicalLassoCV(cv=plan, tol=1.e-5, enet_tol=1.e-5, alphas=[.01, .08]).fit(x)
    tol, inner, *grid = (value.reshape(()) for value in np.split(options, len(options)))
    actual = rust.GraphicalLassoCV(cv=folds(), tol=tol, enet_tol=inner, alphas=grid).fit(x)
    assert_array_equal(actual.precision_, expected.precision_)
    for key, values in expected.cv_results_.items():
        assert_array_equal(actual.cv_results_[key], values)


@pytest.mark.parametrize("bad", [
    [], [None], [(0, 1, 2)], [([], [2])], [([1], [])], [([0, 1], [1, 3])],
    [([0, 0], [1])], [([0], [1, 1])], [([-1], [1])], [([0], [191])],
    [([.5], [1])], [([0], [[1]])], [([True], [2])],
])
def test_rejected_refit_keeps_previous_model_and_scores(bad, data):
    x, y, _ = data
    model = rust.LassoCV(cv=3, alphas=(.1, .01)).fit(x, y)
    pred, path = model.predict(x), model.mse_path_.copy()
    with pytest.raises(ValueError):
        model.set_params(cv=bad).fit(x, y)
    assert_array_equal(model.predict(x), pred)
    assert_array_equal(model.mse_path_, path)


def test_group_routing_for_search_stacking_and_encoding(data):
    x, y, _ = data
    groups = np.arange(len(x)) // 12
    splits = list(GroupKFold(3).split(x, y, groups))
    for make, result in [
        (lambda cv: rust.GridSearchCV(rust.Ridge(), {"alpha": [.1, 1.]}, cv=cv),
         lambda m: m.cv_results_["mean_test_score"]),
        (lambda cv: rust.StackingRegressor([("ridge", rust.Ridge())], cv=cv),
         lambda m: m.predict(x)),
    ]:
        expected = make(splits).fit(x, y)
        fit = make(GroupKFold(3)).fit(x, y, groups=groups)
        assert_allclose(result(fit), result(expected))
        lazy = make(_lazy_pairs(splits, len(x), bool)).fit(x, y)
        assert_allclose(result(lazy), result(expected))
    categories = np.round(x[:, :2])
    expected = rust.TargetEncoder(cv=splits).fit_transform(categories, y)
    fit = rust.TargetEncoder(cv=GroupKFold(3)).fit_transform(categories, y, groups=groups)
    assert_allclose(fit, expected)
    with pytest.raises(ValueError, match="group"):
        rust.RidgeCV(cv=GroupKFold(3)).fit(x, y, groups=groups[:-1])


def _reuse_folds(masks=False):
    train, test = np.zeros((2, 6 if masks else 3), dtype=bool if masks else np.intp)
    for start in (0, 3):
        if masks:
            train[:] = np.arange(6) // 3 == start // 3
            test[:] = ~train
        else:
            train[:] = np.arange(3) + start
            test[:] = np.arange(3) + 3 - start
        yield train, test


@pytest.mark.parametrize("masks", [False, True])
@pytest.mark.parametrize("randomized", [False, True])
def test_search_owns_each_fold_before_resuming_the_splitter(masks, randomized):
    x = np.arange(6.)[:, None]
    y = np.array([0., 1., 3., 2., 4., 3.])
    groups = np.arange(6) // 3
    grid = {"alpha": [.1, 1., 10.]}
    query = [[-1.], [6.]]
    explicit = [(a.copy(), b.copy()) for a, b in _reuse_folds(masks)]
    # The pinned search also aliases the generator, so give it independent rows.
    expected = GridSearchCV(lm.Ridge(), grid, cv=explicit).fit(x, y)
    assert expected.best_params_ == {"alpha": 10.}
    assert expected.best_score_ == pytest.approx(-1.12946, abs=5e-6)

    class Splitter:
        calls = 0

        def split(self, X, target, *, groups):
            self.calls += 1
            assert X is x and target is y
            assert_array_equal(groups, [0, 0, 0, 1, 1, 1])
            return _reuse_folds(masks)

    splitter = Splitter()
    plan = [([0, 1, 2], [3, 4, 5]), ([3, 4, 5], [0, 1, 2])]
    for cv in (explicit, _reuse_folds(masks), splitter, _lazy_pairs(plan, len(x), bool if masks else np.intp)):
        if randomized:
            search = rust.RandomizedSearchCV(rust.Ridge(), grid, cv=cv, n_iter=3, random_state=0)
        else:
            search = rust.GridSearchCV(rust.Ridge(), grid, cv=cv)
        search.fit(x, y, groups=groups if cv is splitter else None)
        assert search.best_params_ == expected.best_params_
        order = [grid["alpha"].index(p["alpha"]) for p in search.cv_results_["params"]]
        assert_allclose(search.cv_results_["mean_test_score"], expected.cv_results_["mean_test_score"][order])
        assert_allclose(search.predict(query), expected.predict(query), atol=1e-13)
    assert splitter.calls == 1


def test_search_keeps_strided_row_order_and_omitted_rows():
    seen = []

    class Trace(rust.Ridge):
        def fit(self, x, y):
            seen.append(x[:, 0].tolist())
            return super().fit(x, y)

        def score(self, x, y):
            seen.append(x[:, 0].tolist())
            return super().score(x, y)

    def gaps():
        indices = np.empty((2, 3), dtype=np.int32)
        for start in (0, 1):
            indices[:] = np.arange(6).reshape(2, 3) + start
            yield indices[0, ::-1], indices[1, :0:-1]
        indices.fill(0)  # Even the last pair must be owned before exhaustion.

    x = np.arange(8.)[:, None]
    rust.GridSearchCV(Trace(), {"alpha": [1.]}, cv=gaps(), refit=False).fit(x, x[:, 0])
    assert seen == [[2, 1, 0], [5, 4], [3, 2, 1], [6, 5]]


def _lazy_pairs(plan, n, dtype):
    # One strided work array, shared by both sides and by all folds.
    buf = np.empty(n * 2, dtype=dtype)[::-2]

    def pair(rows):
        for indices in rows:
            if dtype == bool:
                buf[:] = False
                buf[indices] = True
                yield buf
            else:
                buf[:len(indices)] = indices
                yield buf[:len(indices)]
        buf.fill(0)  # The call checking that the pair has no third item.

    for fold in plan:
        yield pair(fold)
    buf.fill(0)  # Exhausting the outer iterator must also be harmless.


@pytest.mark.parametrize("dtype", [bool, np.int16, np.intp, np.uintp])
def test_a_lazy_pair_owns_each_side_before_asking_for_the_other(dtype):
    x = np.arange(6.)[:, None]
    y = np.array([0., 1., 3., 2., 4., 3.])
    plan = [([0, 1, 2], [3, 4, 5]), ([3, 4, 5], [0, 1, 2])]
    alphas = [.1, 1., 10.]
    grid = rust.GridSearchCV(rust.Ridge(), {"alpha": alphas}, cv=_lazy_pairs(plan, 6, dtype)).fit(x, y)
    native = rust.RidgeCV(alphas=alphas, cv=_lazy_pairs(plan, 6, dtype)).fit(x, y)
    assert native.alpha_ == grid.best_params_["alpha"] == 10.
    for i, (a, b) in enumerate(plan):
        scores = [lm.Ridge(alpha).fit(x[a], y[a]).score(x[b], y[b]) for alpha in alphas]
        assert_allclose(grid.cv_results_[f"split{i}_test_score"], scores, atol=1e-12)
    assert native.best_score_ == pytest.approx(grid.best_score_)
    encoded = rust.TargetEncoder(cv=_lazy_pairs(plan, 6, dtype), target_type="continuous", smooth=0.)
    assert_allclose(encoded.fit_transform(x, y)[:, 0], [3.] * 3 + [4. / 3.] * 3)


def test_refinements_replay_strided_lazy_pairs_with_gaps(data):
    x = data[0][:48, :4]
    plan = [(a[::-1], b[::-1]) for a, b in TimeSeriesSplit(3, gap=2).split(x)]
    opts = dict(alphas=4, n_refinements=3)
    expected = rust.GraphicalLassoCV(cv=plan, **opts).fit(x)
    actual = rust.GraphicalLassoCV(cv=_lazy_pairs(plan, len(x), np.intp), **opts).fit(x)
    for name, scores in expected.cv_results_.items():
        assert_array_equal(actual.cv_results_[name], scores)


def test_classifiers_and_selectors_replay_the_original_folds(data):
    x, y, _ = data
    x, y = x[:48, :4], (y[:48] > 0).astype(int)
    plan = list(ms.StratifiedKFold(3, shuffle=True, random_state=7).split(x, y))
    classifier = rust.LogisticRegression()
    for model, read in [
        (rust.CalibratedClassifierCV(classifier, method="isotonic"), lambda m: m.predict_proba(x)),
        (rust.StackingClassifier([("p", classifier)]), lambda m: m.predict_proba(x)),
        (rust.TunedThresholdClassifierCV(classifier, thresholds=[.25, .5, .75], store_cv_results=True),
         lambda m: m.cv_results_["scores"]),
        (rust.RFECV(rust.RidgeClassifier()), lambda m: m.cv_results_["mean_test_score"]),
        (rust.SequentialFeatureSelector(classifier), lambda m: m.get_support()),
    ]:
        expected = read(model.set_params(cv=plan).fit(x, y)).copy()
        for dtype in (bool, np.intp):
            model.set_params(cv=_lazy_pairs(plan, len(x), dtype)).fit(x, y)
            assert_array_equal(read(model), expected)


@pytest.mark.parametrize("dtype", [np.intp, np.uintp])
def test_native_split_accepts_unaligned_integer_views(dtype):
    x = np.arange(12.)[:, None]
    y = np.sin(x[:, 0])
    rows = np.ndarray((12,), dtype=dtype, buffer=bytearray(1 + 12 * np.dtype(dtype).itemsize), offset=1)
    rows[:] = np.arange(12)
    train, test = rows[::2], rows[::-2]
    assert not train.flags.aligned and not test.flags.aligned
    expected = rust.RidgeCV(cv=[(train.copy(), test.copy())]).fit(x, y)
    actual = rust.RidgeCV(cv=[(train, test)]).fit(x, y)
    assert actual.best_score_ == expected.best_score_
    assert actual.alpha_ == expected.alpha_


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
def test_pairwise_search_keeps_only_training_columns_in_each_fold(name, data):
    x, y, _ = data
    x, y = x[:24, :4], y[:24]
    gram = x @ x.T
    grid = {"reg__alpha": [.25, 1., 10.]}
    opts = dict(n_iter=2, random_state=3) if name == "RandomizedSearchCV" else {}
    reference = Pipeline([("center", KernelCenterer()), ("reg", lm.Ridge())])
    pipeline = rust.Pipeline([("center", rust.KernelCenterer()), ("reg", rust.Ridge())])
    expected = getattr(ms, name)(reference, grid, cv=3, **opts)
    actual = getattr(rust, name)(pipeline, grid, cv=3, **opts)
    # The outer splitter must slice the kernel before the inner search sees it.
    scores = ms.cross_val_score(actual, gram, y, cv=3, error_score="raise")
    assert_allclose(scores, ms.cross_val_score(expected, gram, y, cv=3), rtol=0, atol=1e-12)
    expected.fit(gram, y)
    actual.fit(gram, y)
    assert actual.best_params_ == expected.best_params_
    query = (x[:5] + .3) @ x.T
    assert_allclose(actual.predict(query), expected.predict(query), rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="square"):
        actual.fit(gram[:, :-1], y)
    assert_allclose(actual.predict(query), expected.predict(query), rtol=0, atol=1e-12)


@pytest.mark.parametrize("estimator", [KernelRidge, rust.KernelRidge], ids=["sklearn", "rust"])
def test_search_slices_by_candidate_even_when_the_input_is_square(data, estimator):
    x, y, _ = data
    gram, y = x[:24] @ x[:24].T, y[:24]
    rows = np.arange(24)
    folds = [(rows[::2][::-1], rows[1::2]), (rows % 3 != 0, rows % 3 == 0)]
    grid = {"kernel": ["linear", "precomputed"]}
    expected = GridSearchCV(KernelRidge(), grid, cv=folds).fit(gram, y)
    actual = rust.GridSearchCV(estimator(), grid, cv=iter(folds)).fit(gram, y)
    for i in range(2):
        key = f"split{i}_test_score"
        assert_allclose(actual.cv_results_[key], expected.cv_results_[key], rtol=0, atol=1e-12)


@pytest.mark.parametrize("search", [rust.GridSearchCV, rust.RandomizedSearchCV])
@pytest.mark.parametrize("freeze", [rust.FrozenEstimator, FrozenEstimator])
def test_only_trainable_candidate_indexes_gram_columns_by_fold(data, search, freeze):
    x, y, _ = data
    gram, y = x[:18] @ x[:18].T, y[:18]
    trainable = rust.KernelRidge(kernel="precomputed")
    # A different response was learned on all 18 references before this split.
    external = clone(trainable).fit(gram, x[:18, 0])
    frozen = freeze(external)
    model = rust.Pipeline([("skip", Pipeline([("off", "passthrough")])), ("reg", trainable)])
    assert get_tags(model).input_tags.pairwise
    train, test = np.arange(18)[::2][::-1], np.arange(18)[1::2]
    opts = {} if search is rust.GridSearchCV else dict(n_iter=2, random_state=3)
    fit = search(model, {"reg": [frozen, trainable]}, cv=[(train, test)], **opts).fit(gram, y)
    local = clone(trainable).fit(gram[train][:, train], y[train])
    assert_allclose(fit.cv_results_["split0_test_score"],
                    [external.score(gram[test], y[test]), local.score(gram[test][:, train], y[test])])
    assert get_tags(external).input_tags.pairwise


@pytest.mark.parametrize("freeze", [rust.FrozenEstimator, FrozenEstimator])
def test_outer_validation_and_thresholds_keep_external_distance_columns(freeze):
    refs = np.array([-3., -1., 2., 4.])
    base = KNeighborsClassifier(3, metric="precomputed").fit(
        abs(refs[:, None] - refs), [7, 7, 31, 31])
    x = np.arange(-6., 6.)
    distances, y = abs(x[:, None] - refs), np.where(x > 0, 31, 7)
    pipe = Pipeline([("locked", freeze(base))])
    search = rust.GridSearchCV(pipe, {}, cv=2)
    assert not get_tags(search).input_tags.pairwise
    assert_array_equal(ms.cross_val_predict(search, distances, y, cv=3), base.predict(distances))
    cuts = [.5, .25, .75]
    tuned = rust.TunedThresholdClassifierCV(
        pipe, thresholds=cuts, cv=3, scoring="accuracy", store_cv_results=True,
    ).fit(distances, y)
    p = base.predict_proba(distances)[:, 1]
    assert_allclose(tuned.cv_results_["scores"], [np.mean(np.where(p >= t, 31, 7) == y) for t in cuts])


def test_sklearn_folds_use_the_current_kernel_ridge_setting(data):
    x, y, _ = data
    x, y = x[:24], y[:24]
    model = rust.KernelRidge()
    expected = ms.cross_val_predict(KernelRidge(), x, y, cv=3)
    for kernel, inputs in [("precomputed", x @ x.T), ("linear", x)]:
        model.set_params(kernel=kernel)
        predictions = ms.cross_val_predict(model, inputs, y, cv=3)
        assert_allclose(predictions, expected, rtol=0, atol=1e-12)


def test_threshold_uses_test_by_train_kernel_for_the_holdout(data):
    x, y, _ = data
    gram, y = x[:24] @ x[:24].T, (y[:24] > 0).astype(int)
    train, test = np.arange(15)[::-1], np.arange(15, 24)
    model = rust.Pipeline([("center", rust.KernelCenterer()), ("clf", rust.RidgeClassifier())])
    thresholds = [-.25, 0., .25]
    tuned = rust.TunedThresholdClassifierCV(
        model, thresholds=thresholds, cv=[(train, test)], scoring="accuracy",
        refit=False, store_cv_results=True,
    ).fit(gram, y)
    model.fit(gram[train][:, train], y[train])
    query = gram[test][:, train]
    margins = model.decision_function(query)
    scores = [np.mean((margins >= t) == y[test]) for t in thresholds]
    assert_allclose(tuned.cv_results_["scores"], scores, atol=1e-15)
    assert_array_equal(tuned.predict(query), margins >= thresholds[np.argmax(scores)])


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("storage", [sparse.csr_matrix, sparse.csc_array, sparse.coo_array])
@pytest.mark.parametrize("grouped", [False, True])
def test_search_keeps_sparse_folds_and_refit(name, storage, grouped, data):
    x, y, _ = data
    design = storage(x)
    grid = {"alpha": [.1, 1., 10.]}
    opts = dict(n_iter=2, random_state=3) if name == "RandomizedSearchCV" else {}
    groups = np.arange(len(x)) // 12 if grouped else None
    cv = GroupKFold(3) if grouped else 3

    class SparseRidge(rust.Ridge):
        def fit(self, X, y):
            assert sparse.issparse(X)
            return super().fit(X, y)

        def score(self, X, y):
            assert sparse.issparse(X)
            return super().score(X, y)

    # Use the dense direct solve as an independent check of the sparse path.
    expected = getattr(ms, name)(lm.Ridge(), grid, cv=cv, **opts).fit(x, y, groups=groups)
    actual = getattr(rust, name)(SparseRidge(), grid, cv=cv, **opts).fit(design, y, groups=groups)
    assert actual.best_params_ == expected.best_params_
    assert actual.best_index_ == expected.best_index_
    assert actual.n_splits_ == expected.n_splits_ == 3
    assert_array_equal(actual.cv_results_["rank_test_score"], expected.cv_results_["rank_test_score"])
    for field in ("split0", "split1", "split2", "mean", "std"):
        key = f"{field}_test_score"
        assert_allclose(actual.cv_results_[key], expected.cv_results_[key], rtol=1e-12, atol=1e-12)
    assert_allclose(actual.predict(design), expected.predict(x), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("storage", [np.asarray, sparse.coo_array])
def test_search_without_targets_preserves_splitter_input_and_scores(name, storage):
    # Each group contains one copy of the same cube.
    x = np.tile(np.indices((2, 2, 2)).reshape(3, -1).T.astype(float), (3, 1))
    design = storage(x)
    groups = np.repeat(np.arange(3), 8)
    grid = {"n_clusters": [1, 2, 3]}
    opts = dict(n_iter=2, random_state=42) if name == "RandomizedSearchCV" else {}

    class Splitter:
        def split(self, X, y, groups):
            assert X is design and y is None
            return GroupKFold(3).split(X, groups=groups)

    class WithoutTarget(rust.KMeans):
        def fit(self, X):
            return super().fit(X)

        def score(self, X):
            return super().score(X)

    expected = getattr(ms, name)(KMeans(random_state=33), grid, cv=GroupKFold(3), **opts)
    actual = getattr(rust, name)(WithoutTarget(random_state=33), grid, cv=Splitter(), **opts)
    expected.fit(x, groups=groups)
    actual.fit(design, groups=groups)
    assert actual.best_params_ == expected.best_params_
    for i in range(3):
        key = f"split{i}_test_score"
        assert_allclose(actual.cv_results_[key], expected.cv_results_[key], rtol=0, atol=1e-12)
    assert actual.score(design) == pytest.approx(expected.score(x), abs=1e-12)


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
def test_search_checks_sample_counts_even_without_refit(name):
    class NeverFit(rust.Ridge):
        def fit(self, X, y):
            pytest.fail("inconsistent samples reached a fit")

    opts = dict(n_iter=1, random_state=0) if name == "RandomizedSearchCV" else {}
    model = getattr(rust, name)(NeverFit(), {}, refit=False, cv=2, **opts)
    for x in (np.eye(6), sparse.eye(6)):
        for n in (5, 7):
            with pytest.raises(ValueError, match="samples"):
                model.fit(x, np.arange(n))


@pytest.mark.parametrize("storage", [sparse.csr_array, sparse.csc_matrix, sparse.coo_matrix])
@pytest.mark.parametrize("refit", [False, True])
def test_threshold_tuning_keeps_sparse_rows_and_owns_its_fit(storage, refit, data):
    x, target, _ = data
    y = (target > 0).astype(int)
    splits = windows(x)
    if not refit:
        splits = splits[:1]
    opts = dict(cv=splits, scoring="accuracy", thresholds=[.15, .35, .5, .65, .85], refit=refit)
    expected = ms.TunedThresholdClassifierCV(rust.LogisticRegression(), **opts).fit(x, y)

    class SparseLogit(rust.LogisticRegression):
        def fit(self, X, y):
            assert sparse.issparse(X)
            return super().fit(X, y)

    design = storage(x)
    template = SparseLogit().fit(storage(x[:, :1]), 1 - y)
    before = template.predict(x[:, :1])
    actual = rust.TunedThresholdClassifierCV(template, **opts).fit(design, y)
    assert actual.estimator_ is not template
    assert_array_equal(template.predict(x[:, :1]), before)
    assert actual.best_threshold_ == expected.best_threshold_
    # Recount on independently fitted dense folds. The reference rounds
    # intermediate additions, while the tuner rounds only the final mean.
    scores = []
    for train, test in splits:
        model = rust.LogisticRegression().fit(x[train], y[train])
        labels = model.predict_proba(x[test])[:, 1] >= expected.best_threshold_
        scores.append(Fraction(np.mean(labels == y[test])))
    assert actual.best_score_ == float(sum(scores) / len(splits))
    np.testing.assert_array_max_ulp(actual.best_score_, expected.best_score_, maxulp=1)
    assert_array_equal(actual.predict(design), expected.predict(x))
    with pytest.raises(ValueError, match="samples"):
        actual.fit(design, np.append(y, 0))
    assert_array_equal(actual.predict(design), expected.predict(x))


@pytest.mark.parametrize("base", [rust.LogisticRegression, rust.RidgeClassifier])
@pytest.mark.parametrize("storage", [np.asarray, sparse.coo_array])
def test_prefit_threshold_only_scores_the_new_holdout(base, storage, data):
    x, target, _ = data
    y = (target > 0).astype(int)

    class TrainOnce(base):
        def fit(self, X, y):
            if hasattr(self, "classes_"):
                pytest.fail("tuning refitted the supplied classifier")
            return super().fit(X, y)

    model = TrainOnce().fit(x[:100], y[:100])
    holdout = storage(x[100:160])
    opts = dict(cv="prefit", refit=False, thresholds=17, scoring="accuracy", store_cv_results=True)
    expected = ms.TunedThresholdClassifierCV(model, **opts).fit(holdout, y[100:160])
    actual = rust.TunedThresholdClassifierCV(model, **opts).fit(holdout, y[100:160])
    assert actual.estimator_ is model
    assert actual.best_threshold_ == expected.best_threshold_
    assert_allclose(actual.cv_results_["scores"], expected.cv_results_["scores"], atol=1e-14)
    assert_array_equal(actual.predict(x[160:]), expected.predict(x[160:]))


def test_prefit_threshold_requires_a_fitted_binary_model_and_no_refit():
    x = np.arange(12.)[:, None]
    y = (x[:, 0] >= 6).astype(int)
    base = rust.RidgeClassifier()
    model = rust.TunedThresholdClassifierCV(base, cv="prefit", scoring="accuracy")
    with pytest.raises(ValueError, match="refit"):
        model.fit(x, y)
    with pytest.raises(NotFittedError):
        model.set_params(refit=False).fit(x, y)
    base.fit(x, y)
    model.fit(x[:4], y[:4])  # A holdout can contain just one of the two training labels.
    before = model.predict(x)
    with pytest.raises(ValueError, match="labels"):
        model.fit(x, y + 1)
    assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("masks", [False, True])
def test_cross_fitted_target_means_use_the_original_partition(masks):
    x = np.array([["a"], ["b"], ["a"]] * 2)
    y = np.array([1., 2., 3., 7., 8., 9.])
    model = rust.TargetEncoder(cv=_reuse_folds(masks), target_type="continuous", smooth=0.)
    assert_allclose(model.fit_transform(x, y)[:, 0], [8., 8., 8., 2., 2., 2.])
    assert_allclose(model.transform([["a"], ["b"]])[:, 0], [5., 5.])


@pytest.mark.parametrize("bad", [
    [], [None], [([1],)], [(0, 1, 2)], [([], [2])], [([0], [])],
    [([0], [True])], [([0], [False] * 6)], [([1.5], [2])], [([-1], [2])], [([0], [6])],
])
def test_search_rejects_invalid_external_folds_before_fitting(bad):
    class NeverFit(rust.Ridge):
        def fit(self, x, y):
            pytest.fail("invalid folds must be rejected before any training")

    with pytest.raises(ValueError):
        rust.GridSearchCV(NeverFit(), {"alpha": [1.]}, cv=iter(bad), refit=False).fit(
            np.arange(6.)[:, None], np.arange(6.))
