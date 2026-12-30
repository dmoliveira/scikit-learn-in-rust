"""Shared partitions, output-specific vocabularies, and one bootstrap per tree."""
from copy import deepcopy
import pickle

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse
from sklearn import ensemble, tree
from sklearn.base import clone, get_tags
from sklearn.exceptions import DataConversionWarning
from sklearn.metrics import accuracy_score, r2_score

import sklearn_rust as rust


FORESTS = ("RandomForest", "ExtraTrees")
FAMILIES = ("DecisionTree", "ExtraTree", *FORESTS)


def estimator(family, task, *, reference=False, **kwargs):
    module = ensemble if family in FORESTS else tree
    if family in FORESTS:
        kwargs.setdefault("n_estimators", 5)
        kwargs.setdefault("bootstrap", False)
    return getattr(module if reference else rust, family + task)(
        max_features=None, random_state=13, **kwargs)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("task", ["Classifier", "Regressor"])
def test_all_outputs_vote_for_a_single_partition(family, task):
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = np.array([[0, 0, 4], [0, 1, 5], [1, 0, 4], [1, 1, 5]])
    opts = dict(max_depth=1)
    fit = estimator(family, task, **opts).fit(sparse.csc_matrix(x), y)
    ref = estimator(family, task, reference=True, **opts).fit(x, y)
    assert get_tags(fit).target_tags.multi_output
    assert get_tags(fit).target_tags.single_output
    assert fit.n_outputs_ == ref.n_outputs_ == 3
    assert_array_equal(fit.feature_importances_, [0., 1.])
    assert_array_equal(fit.predict(x), ref.predict(x))
    for saved in [deepcopy(fit), pickle.loads(pickle.dumps(fit))]:
        query = sparse.csr_array(x)
        assert_array_equal(saved.apply(query), fit.apply(x))
        assert_array_equal(saved.predict(query), ref.predict(x))
        if task == "Classifier":
            assert get_tags(saved).classifier_tags.multi_label
            assert isinstance(saved.n_classes_, type(ref.n_classes_))
            assert_array_equal(saved.n_classes_, [2, 2, 2])
            assert isinstance(saved.classes_, list)
            p = saved.predict_proba(query)
            logs = saved.predict_log_proba(query)
            assert isinstance(p, list) and isinstance(logs, list)
            assert len(p) == len(logs) == len(saved.classes_) == 3
            for j, expected in enumerate(ref.predict_proba(x)):
                assert_array_equal(saved.classes_[j], ref.classes_[j])
                assert_allclose(p[j], expected)
                assert_allclose(np.exp(logs[j]), expected)
            with pytest.raises(ValueError, match="multiclass-multioutput"):
                saved.score(query, y)
        else:
            w = np.array([1., 2., 3., 0.])
            assert_allclose(saved.score(query, y, w), ref.score(x, y, w))


@pytest.mark.parametrize("family", FORESTS)
def test_tiny_balanced_rows_keep_their_weight_and_bootstrap_membership(family):
    x = sparse.csr_matrix(np.arange(4.)[:, None])
    y = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
    a = 2. ** -537
    w = [a * a, a, a, 1.]
    opts = dict(bootstrap=True, n_estimators=64, oob_score=True)
    fit = estimator(family, "Classifier", class_weight="balanced", **opts).fit(x, y, w)
    # All four effective weights are 1/4 after multiplying the two factors.
    control = estimator(family, "Classifier", **opts).fit(x, y)
    assert_array_equal(fit.apply(x), control.apply(x))
    assert_array_equal(fit.oob_counts_, control.oob_counts_)
    assert_array_equal(fit.oob_decision_function_, control.oob_decision_function_)
    assert_array_equal(fit.predict_proba(x), control.predict_proba(x))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mode", ["balanced", [{7: 2.}, {3: .5}, {2: 3.}]])
def test_each_class_weight_uses_its_original_column(family, mode):
    x = np.zeros((6, 2))
    y = np.array([[7,3,2], [5,3,2], [7,3,9], [9,3,9], [7,3,9], [7,3,9]])
    w = np.arange(1., 7.)
    fit = estimator(family, "Classifier", class_weight=mode).fit(x, y, w)
    ref = estimator(family, "Classifier", reference=True, class_weight=mode).fit(x, y, w)
    assert_array_equal(fit.n_classes_, [3, 1, 2])
    for a, b in zip(fit.predict_proba(x), ref.predict_proba(x)):
        assert_allclose(a, b, rtol=1e-13)
    for bad in [{7: 1.}, [{}], [None, {}, {}], [{99: 1.}, {}, {}]]:
        with pytest.raises(ValueError, match="class_weight"):
            clone(fit).set_params(class_weight=bad).fit(x, y)


@pytest.mark.parametrize("family", FAMILIES)
def test_mixed_labels_and_integer_keys_survive_column_encoding(family):
    x = np.arange(4.)[:, None]
    hi = 2**63
    y = [[hi, "cat"], [hi, "cat"], [hi+1, "dog"], [hi+1, "dog"]]
    model = estimator(family, "Classifier").fit(x, y)
    assert_array_equal(model.classes_[0], np.asarray([hi, hi+1], dtype=object))
    assert_array_equal(model.predict(x), np.asarray(y, dtype=object))
    with pytest.raises(ValueError):
        model.fit(x, [[hi, 0], [hi, 1], [hi+1, 1.5], [hi+1, 2]])
    assert_array_equal(model.predict(x), np.asarray(y, dtype=object))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("task", ["Classifier", "Regressor"])
def test_successful_refits_change_output_shape_and_invalid_refits_preserve_it(family, task):
    x = np.arange(32.)[:, None]
    y = np.column_stack([x[:, 0] % 2, x[:, 0] > 12]).astype(int)
    model = estimator(family, task, max_depth=2).fit(x, y)
    pred = model.predict(x)
    assert pred.shape == y.shape
    w = np.arange(len(y))
    score = accuracy_score if task == "Classifier" else r2_score
    assert_allclose(model.score(x, y, w), score(y, pred, sample_weight=w))
    for bad in [y[:-1], y[:, :0], y[:, :, None], y.astype(complex), y * np.nan]:
        with pytest.raises(ValueError):
            model.fit(x, bad)
        assert_array_equal(model.predict(x), pred)
        assert model.n_outputs_ == 2
    with pytest.raises(ValueError):
        model.fit(x, y, w[:-1])
    if family in FORESTS:
        with pytest.warns(DataConversionWarning):
            model.fit(x, y[:, :1])
    else:
        model.fit(x, y[:, :1])
    assert model.n_outputs_ == 1
    assert model.predict(x).shape == (len(x),)
    if task == "Classifier":
        assert model.n_classes_ == 2
        assert model.predict_proba(x).shape == (len(x), 2)
    assert_array_equal(model.fit(x, y).predict(x), pred)


@pytest.mark.parametrize("family", FORESTS)
@pytest.mark.parametrize("task", ["Classifier", "Regressor"])
def test_sparse_bootstrap_oob_shapes_and_scores(family, task):
    rng = np.random.default_rng(162)
    x = rng.integers(-2, 3, size=(128, 6)).astype(float)
    rows = sparse.csr_array(x)
    y = np.column_stack([x[:, 0] < 1, x[:, 1] == 0, x[:, 2] > -1]).astype(int)
    options = dict(n_estimators=37, max_depth=4, bootstrap=True, oob_score=True, max_samples=.5)
    if task == "Classifier":
        options["class_weight"] = "balanced_subsample"
    model = estimator(family, task, **options)
    w = rng.integers(1, 3, len(x))
    dense = clone(model).fit(x, y, w)
    model.fit(rows, y, w)
    assert_array_equal(model.apply(x), dense.apply(rows))
    assert_array_equal(model.oob_counts_, dense.oob_counts_)
    assert model.oob_counts_.min() > 0
    if task == "Classifier":
        p = model.oob_decision_function_
        assert p.shape == (len(y), 2, 3)
        assert_allclose(p.sum(axis=1), 1.)
        assert_array_equal(p, dense.oob_decision_function_)
        assert_allclose(model.oob_score_, accuracy_score(y, p.argmax(axis=1)))
        with pytest.raises(ValueError, match="multiclass-multioutput"):
            model.fit(x, np.column_stack([y, np.arange(len(y)) % 3]))
        with pytest.raises(ValueError, match="same number of classes"):
            model.fit(x, np.column_stack([y, np.zeros(len(y))]))
    else:
        assert_array_equal(model.oob_prediction_, dense.oob_prediction_)
        assert model.oob_prediction_.shape == y.shape
        assert_allclose(model.oob_score_, r2_score(y, model.oob_prediction_))
    model.set_params(oob_score=False).fit(x, y[:, 0])
    for name in ("oob_score_", "oob_counts_", "oob_decision_function_", "oob_prediction_"):
        assert not hasattr(model, name)
