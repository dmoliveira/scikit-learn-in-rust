"""Independent memberships use signed Ridge responses and exact row accuracy."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse
from sklearn import linear_model as ref
from sklearn.base import get_tags
from sklearn.model_selection import GroupKFold, KFold
from sklearn.utils.class_weight import compute_sample_weight

import sklearn_rust as rust


@pytest.fixture
def indicators():
    rng = np.random.default_rng(162)
    x = rng.normal(size=(73, 7))
    x[rng.random(x.shape) < .65] = 0.
    y = (x @ rng.normal(size=(7, 4)) > [.2, .5, -.4, .1]).astype(np.int64)
    y[:, 3] = 1
    return x, y, rng.uniform(.2, 3., size=len(x))


@pytest.mark.parametrize("name", ["RidgeClassifier", "RidgeClassifierCV"])
@pytest.mark.parametrize("balance", [None, "balanced"])
@pytest.mark.parametrize("intercept", [True, False])
def test_signed_memberships_match_sklearn_and_survive_reload(
        indicators, name, balance, intercept, restore):
    x, y, weights = indicators
    params = dict(class_weight=balance, fit_intercept=intercept)
    if name.endswith("CV"):
        params.update(alphas=[.2, 2., 82.], store_cv_results=True)
    expected = getattr(ref, name)(**params).fit(x, y, sample_weight=weights)
    for rows in [np.asarray, sparse.coo_matrix, sparse.csr_array]:
        model = getattr(rust, name)(**params).fit(rows(x), y, weights)
        tags = get_tags(model)
        assert tags.classifier_tags.multi_label and not tags.target_tags.multi_output
        for fit in (model, restore(model)):
            assert_array_equal(fit.classes_, np.arange(y.shape[1]))
            assert_allclose(fit.coef_, expected.coef_, atol=1e-9, rtol=1e-9)
            assert_allclose(fit.intercept_, expected.intercept_, atol=1e-9, rtol=1e-9)
            assert_allclose(fit.decision_function(rows(x)), expected.decision_function(x),
                            atol=1e-9, rtol=1e-9)
            assert_array_equal(fit.predict(rows(x)), expected.predict(x))
            assert_allclose(fit.score(x, y, weights), expected.score(x, y, sample_weight=weights))
            if name.endswith("CV"):
                assert fit.alpha_ == expected.alpha_
                assert_allclose(fit.best_score_, expected.best_score_, atol=1e-9)
                assert_allclose(fit.cv_results_, expected.cv_results_, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("groups", [False, True])
def test_integer_and_group_folds_use_weighted_subset_accuracy(indicators, groups):
    x, y, w = indicators
    alphas = [.2, 4., 15.]
    ids = np.arange(len(x)) % 9 if groups else None
    splitter = GroupKFold(3) if groups else KFold(3)
    splits = list(splitter.split(x, y, ids))
    model = rust.RidgeClassifierCV(alphas=alphas, cv=splitter if groups else 3,
                                   class_weight="balanced")
    model.fit(sparse.csr_array(x), y, sample_weight=w, groups=ids)
    weights = w * compute_sample_weight("balanced", y)
    scores = []
    for a in alphas:
        values = []
        for train, test in splits:
            m = ref.RidgeClassifier(alpha=a).fit(x[train], y[train], sample_weight=weights[train])
            hits = np.all(m.predict(x[test]) == y[test], axis=1)
            values.append(np.average(hits, weights=weights[test]))
        scores.append(np.mean(values))
    assert_allclose(model.scores_[:, 0], scores, atol=1e-12, rtol=1e-12)
    assert model.alpha_ == alphas[np.argmax(scores)]


@pytest.mark.parametrize("name", ["RidgeClassifier", "RidgeClassifierCV"])
def test_two_indicator_columns_are_distinct_from_binary_classification(name, restore):
    x = np.array([[-2.], [-1.], [1.], [2.]])
    y = np.array([[0, 1], [0, 1], [1, 0], [1, 0]])
    m = getattr(rust, name)(fit_intercept=False)
    for dtype in (bool, np.uint8, np.float64):
        m.fit(x, y.astype(dtype))
        saved = restore(m)
        assert saved.decision_function(x).shape == (4, 2)
        assert_array_equal(saved.predict(x), y)
        assert_array_equal(saved.predict([[0.]]), [[0, 0]])
        assert saved.score(x, y) == 1.
    changed = y.copy()
    changed[0] = 1
    assert m.score(x, changed, [3, 1, 1, 1]) == .5
    m.fit(x, ["a", "a", "b", "b"])
    assert m.decision_function(x).shape == (4,)
    assert_array_equal(m.predict(x), ["a", "a", "b", "b"])
    assert_array_equal(saved.predict(x), y)


def test_invalid_indicators_do_not_mutate_state_or_consume_one_shot_folds(indicators):
    x, y, w = indicators
    model = rust.RidgeClassifierCV(store_cv_results=True).fit(x, y)
    before = model.predict(x), model.cv_results_.copy()
    model.set_params(cv=KFold(3).split(x), store_cv_results=False)
    for bad in [y[:, :0], y[:-1], y[None], y * 2, y + 1j, y + .5, np.full(y.shape, np.nan)]:
        with pytest.raises(ValueError):
            model.fit(x, bad)
        with pytest.raises(ValueError):
            model.score(x, bad)
    with pytest.raises(ValueError, match="class_weight"):
        model.set_params(class_weight={0: 2}).fit(x, y)
    assert_array_equal(model.predict(x), before[0])
    assert_array_equal(model.cv_results_, before[1])
    model.set_params(class_weight=None).fit(x, y, w)
    assert not hasattr(model, "cv_results_")
    assert_array_equal(model.scores_, rust.RidgeClassifierCV(cv=3).fit(x, y, w).scores_)
