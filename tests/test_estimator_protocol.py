"""Estimator protocol checks: parameters, tags and label validation against scikit-learn."""
import inspect
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import sklearn_rust as rust

pytest.importorskip("sklearn")
from sklearn import ensemble, linear_model, multioutput, naive_bayes, preprocessing
from sklearn.base import get_tags
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.utils import all_estimators
from sklearn.utils.validation import check_is_fitted

REFERENCE = dict(all_estimators())


@pytest.mark.parametrize("family", ["DecisionTree", "ExtraTree", "RandomForest", "ExtraTrees", "GradientBoosting"])
@pytest.mark.parametrize("kind", ["Classifier", "Regressor"])
def test_tree_signatures_expose_reference_defaults_and_calling_conventions(family, kind):
    name = family + kind
    cls = getattr(rust, name)
    actual = inspect.signature(cls).parameters
    expected = inspect.signature(REFERENCE[name]).parameters
    for key, parameter in actual.items():
        assert parameter.kind == expected[key].kind
        assert parameter.default == expected[key].default


@pytest.mark.parametrize("name", [
    "LogisticRegression", "LogisticRegressionCV", "RidgeClassifier", "RidgeClassifierCV",
    "DecisionTreeClassifier", "ExtraTreeClassifier", "RandomForestClassifier",
    "ExtraTreesClassifier", "SGDClassifier", "Perceptron",
])
def test_class_weight_keys_use_original_labels_and_allow_partial_coverage(name):
    x = np.arange(36.).reshape(-1, 1)
    y = np.repeat([7, 29, 103], 12)
    opts = {"random_state": 7} if name.startswith(("Decision", "Extra", "Random", "SGD", "Perceptron")) else {}
    if name in ("RandomForestClassifier", "ExtraTreesClassifier"):
        opts["n_estimators"] = 3
    if name == "LogisticRegressionCV":
        opts.update(alphas=[1.], cv=2, max_iter=500)
    for cls in (REFERENCE[name], getattr(rust, name)):
        for weights, missing in [({"7": 2., "29": 3.}, [7, 29, 103]), ({29: 3., 19: 2.}, [7, 103])]:
            with pytest.raises(ValueError, match="class_weight") as err:
                cls(class_weight=weights, **opts).fit(x, y)
            assert str(missing) in str(err.value)
        partial = cls(class_weight={29: 3.}, **opts).fit(x, y)
        # Extra keys are ignored when every observed class already has a weight.
        complete = cls(class_weight={7: 1., 29: 3., 103: 1., 19: 0.}, **opts).fit(x, y)
        assert_array_equal(partial.predict(x), complete.predict(x))


@pytest.mark.parametrize("name", ["SGDClassifier", "Perceptron"])
def test_incremental_class_weights_use_declaration_even_when_a_class_is_absent(name):
    x = [[1.], [-1.], [2.]]
    for cls in (REFERENCE[name], getattr(rust, name)):
        model = cls(class_weight={"late": 3.}, shuffle=False)
        model.partial_fit(x, ["now"] * 3, classes=["now", "late"])
        assert_array_equal(model.classes_, ["late", "now"])
        before = model.decision_function(x).copy()
        model.set_params(class_weight={"typo": 3.})
        with pytest.raises(ValueError, match="class_weight"):
            model.partial_fit(x, ["late"] * 3)
        assert_array_equal(model.decision_function(x), before)


def _build(cls, inner, scaler):
    args = {}
    for p in inspect.signature(cls).parameters.values():
        if p.name in ("estimator", "base_estimator"):
            args[p.name] = inner()
        elif p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        elif p.name in ("estimators", "steps"):
            args[p.name] = [("inner", inner())]
        elif p.name == "transformer_list":
            args[p.name] = [("scale", scaler())]
        elif p.name == "transformers":
            args[p.name] = [("keep", "passthrough", [0])]
        elif p.name in ("param_grid", "param_distributions"):
            args[p.name] = {}
        else:
            args[p.name] = None
    return cls(**args)


def test_shared_scalar_defaults_match_reference():
    """Check public defaults, including sentinels resolved only during fit."""
    scalar = (type(None), str, int, float)
    differences = []
    for name in sorted(set(rust.__all__) & REFERENCE.keys()):
        ours = _build(getattr(rust, name), rust.Ridge, rust.StandardScaler).get_params(deep=False)
        signature = inspect.signature(getattr(rust, name))
        assert signature.parameters.keys() == ours.keys(), f"{name}{signature} vs {list(ours)}"
        ref = _build(REFERENCE[name], linear_model.Ridge, preprocessing.StandardScaler).get_params(deep=False)
        for key in sorted(ours.keys() & ref.keys()):
            a, b = ours[key], ref[key]
            if isinstance(a, scalar) and isinstance(b, scalar) and not np.array_equal(a, b):
                if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
                    continue
                differences.append(f"{name}.{key}: {a!r} vs {b!r}")
    # Omission keeps the former Rust sampling and seeded predictions.
    assert differences == ["IsolationForest.bootstrap: True vs False"], "\n".join(differences)


def _api_gaps():
    """Compare instances: FunctionTransformer exposes names only when configured."""
    for name in set(rust.__all__) & REFERENCE.keys():
        ours = _build(getattr(rust, name), rust.Ridge, rust.StandardScaler)
        ref = _build(REFERENCE[name], linear_model.Ridge, preprocessing.StandardScaler)
        missing = sorted(ref.get_params(deep=False).keys() - ours.get_params(deep=False).keys())
        if hasattr(ref, "get_feature_names_out") and not hasattr(ours, "get_feature_names_out"):
            missing.append("get_feature_names_out()")
        if missing:
            family = REFERENCE[name].__module__.split(".")[1]
            yield " ".join([f"{family}.{name}", *missing])


def test_reference_api_gaps():
    # Removing a parameter from both __init__ and get_params must also fail
    # for estimators that have not reached full parameter coverage yet.
    assert len(set(rust.__all__) & REFERENCE.keys()) == 207
    expected = Path(__file__).with_name("fixtures") / "estimator_gaps.txt"
    actual = sorted(_api_gaps())
    assert actual == expected.read_text().splitlines()


@pytest.mark.parametrize("name", ["MinCovDet", "EllipticEnvelope", "NeighborhoodComponentsAnalysis"])
def test_seed_checked_before_initialization(name):
    x = np.random.default_rng(174).normal(size=(64, 3))
    y = np.arange(len(x)) % 2
    model = getattr(rust, name)()
    for seed in (-1, 2**32, 5.5):
        with pytest.raises(ValueError):
            REFERENCE[name](random_state=seed).fit(x, y)
        with pytest.raises(ValueError, match="random_state|32-bit seed"):
            model.set_params(random_state=seed).fit(x, y)


def test_native_random_state_advances_on_fit_and_is_cloned_independently():
    from sklearn.base import clone
    x = np.random.default_rng(174).normal(size=(512, 8))
    y = x[:, 0] - x[:, 3]
    stream = np.random.RandomState(20)
    control = np.random.RandomState(20)
    tree = rust.ExtraTreeRegressor(max_depth=3, random_state=stream)
    independent = clone(tree)
    first = tree.fit(x, y).apply(x)
    second = tree.fit(x, y).apply(x)
    assert not np.array_equal(first, second)
    assert_array_equal(independent.fit(x, y).apply(x), first)
    control.randint(2**32, size=2, dtype=np.int64)
    assert stream.randint(2**32) == control.randint(2**32)


def test_import_does_not_load_sklearn():
    code = "import sys, sklearn_rust; print('sklearn' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def _capabilities(estimator):
    tags = get_tags(estimator)
    return {
        "estimator_type": tags.estimator_type,
        "target_required": tags.target_tags.required,
        "positive_target": tags.target_tags.positive_only,
        "one_d_labels": tags.target_tags.one_d_labels,
        "two_d_labels": tags.target_tags.two_d_labels,
        "single_output": tags.target_tags.single_output,
        "multi_output": tags.target_tags.multi_output,
        "transformer": tags.transformer_tags is not None,
        "preserves_dtype": tags.transformer_tags.preserves_dtype if tags.transformer_tags else None,
        "classifier": tags.classifier_tags is not None,
        "multi_label": tags.classifier_tags.multi_label if tags.classifier_tags else None,
        "multi_class": tags.classifier_tags.multi_class if tags.classifier_tags else None,
        "regressor": tags.regressor_tags is not None,
        "requires_fit": tags.requires_fit,
        "one_d_array": tags.input_tags.one_d_array,
        "two_d_array": tags.input_tags.two_d_array,
        "three_d_array": tags.input_tags.three_d_array,
        "positive_input": tags.input_tags.positive_only,
        "string": tags.input_tags.string,
        "categorical": tags.input_tags.categorical,
        "dict": tags.input_tags.dict,
        "sparse": tags.input_tags.sparse,
        "pairwise": tags.input_tags.pairwise,
        "allow_nan": tags.input_tags.allow_nan,
    }


@pytest.mark.parametrize("name", sorted(n for n in rust.__all__ if n in REFERENCE))
def test_tags_match_reference(name):
    for inner in ("LogisticRegression", "Ridge"):
        ours = _capabilities(_build(getattr(rust, name), getattr(rust, inner), rust.StandardScaler))
        if name in ("BaggingClassifier", "BaggingRegressor"):
            # The port always bags CART. Injecting a linear estimator only
            # on the reference side changes its missing-value capability.
            expected = _capabilities(REFERENCE[name]())
        else:
            expected = _capabilities(_build(REFERENCE[name], getattr(linear_model, inner), preprocessing.StandardScaler))
        assert ours == expected, inner


@pytest.mark.parametrize("name", [
    "CategoricalNB", "MultinomialNB", "ComplementNB", "NMF", "MiniBatchNMF", "LatentDirichletAllocation",
])
def test_positive_input_tags_match_zero_and_negative_observations(name):
    from scipy import sparse

    cls = getattr(rust, name)
    classifier = name.endswith("NB")
    model = cls() if classifier else cls(n_components=2, max_iter=3, random_state=7)
    tags = get_tags(model)
    assert tags.input_tags.positive_only and not tags.target_tags.positive_only
    x = np.array([[1., 2.], [2., 1.], [3., 4.], [0., 4.], [1., 0.]])
    y = [-1, -1, 3, 3, 3] if classifier else None
    for make in (np.asarray, sparse.csr_array) if tags.input_tags.sparse else (np.asarray,):
        fit = model.fit(make(x), y)
        respond = fit.predict if classifier else fit.transform
        assert np.isfinite(respond(make(x))).all()
        bad = x.copy()
        bad[0, 1] = -1.
        with pytest.raises(ValueError):
            respond(make(bad))
        with pytest.raises(ValueError):
            model.fit(make(bad), y)


def test_label_and_feature_tags_match_the_inputs_consumed():
    for cls in (rust.LabelEncoder, rust.LabelBinarizer):
        labels = ["b", "a", "b"]
        enc = cls()
        tags = get_tags(enc)
        assert tags.target_tags.one_d_labels and not tags.input_tags.two_d_array
        assert_array_equal(enc.inverse_transform(enc.fit_transform(labels)), labels)
    iso = rust.IsotonicRegression().fit([0., 1., 2.], [0., 1., 4.])
    inputs = get_tags(iso).input_tags
    assert inputs.one_d_array and not inputs.two_d_array
    assert_allclose(iso.transform([0.5, 1.5]), [0.5, 2.5])
    with pytest.raises(ValueError):
        iso.predict([[1., 2.]])
    means = rust.TargetEncoder(smooth=0., target_type="continuous")
    assert get_tags(means).input_tags.categorical
    means.fit([["a"], ["b"], ["b"]], [0., 1., 3.])
    assert_allclose(means.transform([["b"], ["a"]]), [[2.], [0.]])


def test_fixed_dictionary_supports_inference_before_fit():
    x = np.array([[3., 1.], [1., 2.]])
    model = rust.SparseCoder(dictionary=np.eye(2), transform_n_nonzero_coefs=2)
    assert not get_tags(model).requires_fit
    check_is_fitted(model)
    assert_allclose(model.inverse_transform(model.transform(x)), x)
    with pytest.raises(NotFittedError):
        check_is_fitted(rust.DictionaryLearning())


@pytest.mark.parametrize("name", [
    "LinearRegression", "Ridge", "Lars", "LassoLars", "OrthogonalMatchingPursuit",
    "KernelRidge", "TransformedTargetRegressor", "MultiTaskElasticNet", "MultiTaskElasticNetCV",
    "MultiTaskLasso", "MultiTaskLassoCV", "ElasticNet", "Lasso", "RANSACRegressor",
])
def test_regressor_target_shape_tags_match_actual_fits(name):
    from scipy import sparse

    rng = np.random.default_rng(162)
    x = rng.normal(size=(45, 5))
    y = x[:, [3, 0]] + [1., 3.]
    model = getattr(rust, name)(**({"random_state": 42} if name == "RANSACRegressor" else {}))
    tags = get_tags(model).target_tags
    expected = get_tags(REFERENCE[name]()).target_tags
    assert tags.multi_output == expected.multi_output is True
    assert tags.single_output == expected.single_output

    formats = (np.asarray, sparse.csr_array) if get_tags(model).input_tags.sparse else (np.asarray,)
    for storage in formats:
        train, query = storage(x), storage(x[::4])
        result = model.fit(train, y).predict(query)
        assert result.shape == (len(y[::4]), 2)
        if name in ("LinearRegression", "Ridge", "KernelRidge", "TransformedTargetRegressor"):
            # The default sparse Ridge cutoff is looser than the Rust solve.
            options = {"solver": "lsqr", "tol": 1e-13} if name == "Ridge" else {}
            reference = REFERENCE[name](**options).fit(train, y).predict(query)
            assert_allclose(result, reference, atol=1e-7, rtol=1e-7)
        assert np.isfinite(model.score(train, y))
        if tags.single_output:
            assert model.fit(train, y[:, 0]).predict(query).shape == (len(y[::4]),)
        else:
            with pytest.raises(ValueError, match="target matrix"):
                model.fit(train, y[:, 0])


def test_target_regressor_multi_output_tag_follows_the_current_base():
    x = np.arange(8.)[:, None]
    y = np.hstack((x + 1., 8. - x))
    model = rust.TransformedTargetRegressor()
    assert get_tags(model).target_tags.multi_output
    assert model.fit(x, y).predict(x).shape == y.shape
    model.set_params(regressor=rust.HuberRegressor())
    assert not get_tags(model).target_tags.multi_output
    with pytest.raises(ValueError, match="target vector"):
        model.fit(x, y)
    assert model.predict(x).shape == y.shape


@pytest.mark.parametrize("name,minimum", [("PoissonRegressor", 0.), ("GammaRegressor", .01)])
def test_glm_positive_target_tags_allow_negative_features(name, minimum):
    x = [[-1.], [0.], [1.]]
    y = [minimum, 2., 4.]
    model = getattr(rust, name)()
    tags = get_tags(model)
    assert tags.target_tags.positive_only == get_tags(REFERENCE[name]()).target_tags.positive_only is True
    assert not tags.input_tags.positive_only
    assert (model.fit(x, y).predict(x) > 0.).all()
    with pytest.raises(ValueError, match="invalid targets"):
        model.fit(x, [-1., 2., 4.])
    if minimum:
        with pytest.raises(ValueError, match="invalid targets"):
            model.fit(x, [0., 2., 4.])


@pytest.mark.parametrize("wrap", [
    lambda inner: rust.GridSearchCV(inner, {}),
    lambda inner: rust.RandomizedSearchCV(inner, {}),
    lambda inner: rust.TunedThresholdClassifierCV(inner),
    lambda inner: rust.Pipeline([("model", inner)]),
    lambda inner: rust.FrozenEstimator(inner),
    lambda inner: rust.SelfTrainingClassifier(inner),
    lambda inner: rust.FixedThresholdClassifier(inner),
    lambda inner: rust.CalibratedClassifierCV(inner),
], ids=["GridSearchCV", "RandomizedSearchCV", "TunedThresholdClassifierCV",
        "Pipeline", "FrozenEstimator", "SelfTrainingClassifier", "FixedThresholdClassifier",
        "CalibratedClassifierCV"])
def test_meta_estimators_report_inner_sparse_support(wrap):
    assert get_tags(wrap(rust.LogisticRegression())).input_tags.sparse
    assert get_tags(wrap(rust.DecisionTreeClassifier())).input_tags.sparse
    assert not get_tags(wrap(rust.HistGradientBoostingClassifier())).input_tags.sparse


@pytest.mark.parametrize("wrap", [rust.FixedThresholdClassifier, rust.TunedThresholdClassifierCV])
def test_threshold_wrappers_only_advertise_binary_classification(wrap):
    assert not get_tags(wrap(rust.LogisticRegression())).classifier_tags.multi_class


def test_multioutput_classifier_pipeline_keeps_input_width_and_label_sets():
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.neighbors import KNeighborsClassifier

    x = [[0., 5.], [1., 5.], [2., 5.], [3., 5.]]
    y = [[7, 2], [7, 8], [42, 2], [42, 8]]
    q = [[0.9, 1e6], [2.2, -1e6]]
    pipeline = rust.Pipeline([("keep", rust.VarianceThreshold()),
                              ("vote", rust.KNeighborsClassifier(1))])
    assert not hasattr(pipeline, "classes_")
    ref = multioutput.MultiOutputClassifier(
        make_pipeline(VarianceThreshold(), KNeighborsClassifier(1))
    ).fit(x, y)
    model = rust.MultiOutputClassifier(pipeline).fit(x, y)
    assert_array_equal(model.predict(q), ref.predict(q))
    for i, fitted in enumerate(model.estimators_):
        assert_array_equal(fitted.classes_, ref.classes_[i])
        assert fitted.n_features_in_ == 2
        assert fitted.named_steps["vote"].n_features_in_ == 1
    assert_array_equal(model.predict_proba(q), ref.predict_proba(q))
    assert not hasattr(pipeline, "classes_")


def test_pipeline_and_frozen_status_follow_the_wrapped_estimator():
    classifier = rust.RidgeClassifier()
    pipeline = rust.Pipeline([("model", classifier), ("skip", "passthrough")])
    frozen = rust.FrozenEstimator(pipeline)
    for wrapper in (pipeline, frozen):
        with pytest.raises(NotFittedError):
            check_is_fitted(wrapper)
    classifier.fit([[0.], [1.]], [3, 7])
    check_is_fitted(frozen)
    check_is_fitted(pipeline)
    check_is_fitted(rust.Pipeline([("skip", "passthrough")]))
    assert not hasattr(pipeline, "classes_")
    assert not hasattr(rust.Pipeline([]), "n_features_in_")
    assert not hasattr(rust.Pipeline([("reg", rust.Ridge())]), "classes_")


def test_frozen_logistic_copy_preserves_untrained_state_and_shared_identity(restore):
    # During reconstruction __getattr__ can run before estimator is set.
    model = rust.LogisticRegression()
    frozen = rust.FrozenEstimator(model)
    copied, inner = restore((frozen, model))
    assert copied.estimator is inner and inner is not model
    with pytest.raises(NotFittedError):
        copied.fit([[0.], [1.]], [0, 1])
    inner.fit([[-2.], [-1.], [1.], [2.]], [0, 0, 1, 1])
    assert_array_equal(copied.predict([[-3.], [3.]]), [0, 1])
    with pytest.raises(NotFittedError):
        check_is_fitted(frozen)


def test_missing_fit_is_catchable_and_learned_bayes_attributes_are_absent():
    with pytest.raises(NotFittedError):
        rust.Ridge().predict([[1.]])
    with pytest.raises(NotFittedError):
        rust.TSNE().get_feature_names_out()
    with pytest.raises(NotFittedError):
        rust.DictionaryLearning().transform([[1.]])
    for cls in (rust.BernoulliNB, rust.CategoricalNB, rust.ComplementNB, rust.MultinomialNB):
        model = cls()
        fields = ["class_count_", "class_log_prior_"]
        fields += ["n_categories_"] if cls is rust.CategoricalNB else ["feature_log_prob_", "feature_count_"]
        assert not any(hasattr(model, field) for field in fields)
        model.fit([[1, 0], [0, 1]], [5, 9])
        assert all(hasattr(model, field) for field in fields)


@pytest.mark.parametrize("name", [
    "StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler", "Binarizer", "Normalizer",
])
def test_one_to_one_feature_names_follow_the_fitted_width(name):
    x = np.array([[1., 2., 3.], [4., 5., 6.]])
    for model in (REFERENCE[name](), getattr(rust, name)()):
        with pytest.raises(NotFittedError):
            model.get_feature_names_out()
        model.fit(x)
        names = ["height", "温度", "height"]
        assert_array_equal(model.get_feature_names_out(names), np.array(names, dtype=object), strict=True)
        generated = np.array(["x0", "x1", "x2"], dtype=object)
        assert_array_equal(model.get_feature_names_out(), generated, strict=True)
        for wrong in (["a", "b"], ["a", "b", "c", "d"]):
            with pytest.raises(ValueError):
                model.get_feature_names_out(wrong)
        model.fit(x[:, :1])
        assert_array_equal(model.get_feature_names_out(), ["x0"])
        with pytest.raises(ValueError):
            model.get_feature_names_out(names)


@pytest.mark.parametrize("name", ["StandardScaler", "MinMaxScaler", "MaxAbsScaler"])
def test_incremental_scaler_names_survive_rejected_width(name):
    scaler = getattr(rust, name)().partial_fit([[1., 2.], [3., 4.]])
    with pytest.raises(ValueError):
        scaler.partial_fit([[0.]])
    assert_array_equal(scaler.get_feature_names_out(["b", "a"]), ["b", "a"])
    assert_array_equal(scaler.get_feature_names_out(), ["x0", "x1"])


@pytest.mark.parametrize("name,options", [
    ("DictionaryLearning", dict(n_components=3, max_iter=2, random_state=4)),
    ("SparseCoder", dict(dictionary=np.eye(3, 5))),
    ("MiniBatchDictionaryLearning", dict(n_components=3, max_iter=2, random_state=4)),
    ("MiniBatchSparsePCA", dict(n_components=3, max_iter=2, random_state=4)),
    ("LatentDirichletAllocation", dict(n_components=3, max_iter=2, random_state=4)),
    ("Nystroem", dict(n_components=3, random_state=4)),
    ("RBFSampler", dict(n_components=3, random_state=4)),
    ("SkewedChi2Sampler", dict(n_components=3, random_state=4)),
    ("PolynomialCountSketch", dict(n_components=3, random_state=4)),
    ("KernelCenterer", {}),
])
def test_component_names_check_input_width_and_label_transformed_columns(name, options):
    x = np.random.default_rng(167).uniform(.1, 1., (12, 5))
    if name == "KernelCenterer":
        x = x @ x.T
    features = [f"col_{i}" for i in range(x.shape[1])]
    model, ref = getattr(rust, name)(**options), REFERENCE[name](**options)
    for estimator in (ref, model):
        with pytest.raises(NotFittedError):
            estimator.get_feature_names_out()
        estimator.fit(x)
        for wrong in (features[:-1], features + ["extra"]):
            with pytest.raises(ValueError):
                estimator.get_feature_names_out(wrong)
    names = ref.get_feature_names_out(features)
    assert_array_equal(model.get_feature_names_out(features), names, strict=True)
    assert_array_equal(model.get_feature_names_out(), names, strict=True)
    assert len(names) == model.transform(x[:2]).shape[1]
    with pytest.raises(ValueError):
        model.get_feature_names_out(np.asarray(features)[:, None])


@pytest.mark.parametrize("name", ["MiniBatchDictionaryLearning", "MiniBatchSparsePCA", "MiniBatchNMF"])
def test_mini_batch_names_follow_fitted_components_until_refit(name):
    x = np.random.default_rng(331).uniform(.1, 1., (13, 5))
    options = dict(n_components=3, max_iter=3, random_state=7)
    model = getattr(rust, name)(**options).fit(x)
    ref = REFERENCE[name](**options).fit(x)
    if name == "MiniBatchNMF":
        model.partial_fit(x[:5])
        ref.partial_fit(x[:5])
    for step in (model, ref):
        step.set_params(n_components=2)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert len(model.get_feature_names_out()) == model.transform(x[:1]).shape[1] == 3
    for step in (model, ref):
        step.fit(x[:, :4])
        with pytest.raises(ValueError):
            step.get_feature_names_out(list("abcde"))
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert len(model.get_feature_names_out()) == model.transform(x[:1, :4]).shape[1] == 2


@pytest.mark.parametrize("name,options", [
    ("KNeighborsTransformer", dict(n_neighbors=3)),
    ("RadiusNeighborsTransformer", dict(radius=.5)),
    ("Isomap", dict(n_neighbors=6)),
    ("LocallyLinearEmbedding", dict(n_neighbors=6)),
    ("NeighborhoodComponentsAnalysis", dict(n_components=2, init="identity", max_iter=2)),
])
def test_neighborhood_names_use_training_rows_or_fitted_coordinates(name, options):
    x = np.random.default_rng(167).normal(size=(24, 5))
    y = np.arange(len(x)) % 3
    invalid = x[:12, :4].copy()
    invalid[3, -1] = np.inf
    features = ["a", "b", "c", "d", "e"]
    model, ref = getattr(rust, name)(**options), REFERENCE[name](**options)
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    for n in (21, 15):
        model.fit(x[:n], y[:n])
        ref.fit(x[:n], y[:n])
        expected = ref.get_feature_names_out(features)
        assert expected.shape == (model.transform(x[-3:]).shape[1],)
        with pytest.raises(ValueError) as upstream:
            ref.get_feature_names_out(features[:-1])
        with pytest.raises(ValueError) as actual:
            model.get_feature_names_out(features[:-1])
        assert str(actual.value) == str(upstream.value)
        with pytest.raises(ValueError, match="one-dimensional"):
            model.get_feature_names_out(np.asarray(features)[:, None])
        if hasattr(model, "n_components"):
            model.set_params(n_components=1)
            ref.set_params(n_components=1)
        with pytest.raises(ValueError):
            model.fit(invalid, y[:len(invalid)])
        assert_array_equal(model.get_feature_names_out(features), expected, strict=True)
        assert_array_equal(model.get_feature_names_out(), expected, strict=True)


@pytest.mark.parametrize("selector", ["RFE", "RFECV"])
@pytest.mark.parametrize("model", ["LogisticRegression", "Ridge"])
def test_recursive_selectors_predict_and_score_held_out_rows(selector, model):
    x = np.array([[0., -2.], [0., -1.], [0., 1.], [0., 2.]] * 2)
    query = np.array([[3., -1.5], [-2., 1.5]])
    classifier = model == "LogisticRegression"
    y = np.where(x[:, 1] > 0, "high", "low") if classifier else 2 * x[:, 1]
    target = ["low", "low"] if classifier else [-3., 3.]
    opts = {"cv": 2} if selector == "RFECV" else {"n_features_to_select": 1}
    expected = REFERENCE[selector](getattr(linear_model, model)(), **opts).fit(x, y)
    actual = getattr(rust, selector)(getattr(rust, model)(), **opts)
    with pytest.raises(ValueError, match="fit"):
        actual.predict(query)
    actual.fit(x, y)
    assert_array_equal(actual.get_support(), [False, True])
    if classifier:
        assert_array_equal(actual.classes_, expected.classes_)
        assert_array_equal(actual.predict(query), expected.predict(query))
    else:
        assert not hasattr(actual, "classes_")
        assert_allclose(actual.predict(query), expected.predict(query))
    assert_allclose(actual.score(query, target), expected.score(query, target))
    with pytest.raises(ValueError):
        actual.predict(query[:, :1])


def test_grid_search_does_not_stratify_multioutput_targets():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(30, 3))
    y = np.column_stack([x[:, 0] > 0, x[:, 1] > 0]).astype(int)
    for ours, ref in ((rust.MultiOutputClassifier(rust.LogisticRegression()),
                       multioutput.MultiOutputClassifier(rust.LogisticRegression())),
                      (rust.ClassifierChain(rust.LogisticRegression()),
                       multioutput.ClassifierChain(rust.LogisticRegression()))):
        search = rust.GridSearchCV(ours, {}, cv=3).fit(x, y)
        expected = cross_val_score(ref, x, y, cv=KFold(3))
        assert_allclose(search.cv_results_["mean_test_score"], [expected.mean()])


def test_cross_val_score_stratifies_classifiers():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    y = np.repeat([0, 1], 30)
    x[y == 1] += 1.5
    model = rust.LogisticRegression()
    assert_array_equal(cross_val_score(model, x, y, cv=3),
                       cross_val_score(model, x, y, cv=StratifiedKFold(3)))


def _stack_members():
    return [("small", rust.Ridge(alpha=0.1)), ("large", rust.Ridge(alpha=10.0))]


@pytest.mark.parametrize("name", ["StackingClassifier", "StackingRegressor"])
def test_stacking_params_match_reference(name):
    members, final = _stack_members(), rust.Ridge()
    ours = getattr(rust, name)(members, final, cv=3)
    ref = getattr(ensemble, name)(members, final, cv=3)
    for deep in (False, True):
        assert ours.get_params(deep=deep) == ref.get_params(deep=deep)


def test_stacking_grid_search_matches_reference():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(45, 4))
    y = x @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(scale=0.3, size=45)
    grid = {"final_estimator__alpha": [0.01, 1.0, 100.0], "small__alpha": [0.1, 5.0]}
    ref = GridSearchCV(ensemble.StackingRegressor(_stack_members(), rust.Ridge(), cv=3), grid, cv=3).fit(x, y)
    for search in (rust.GridSearchCV, GridSearchCV):
        ours = search(rust.StackingRegressor(_stack_members(), rust.Ridge(), cv=3), grid, cv=3).fit(x, y)
        assert list(ours.cv_results_["params"]) == list(ref.cv_results_["params"])
        assert_allclose(ours.cv_results_["mean_test_score"], ref.cv_results_["mean_test_score"], rtol=1e-10)
        assert ours.best_params_ == ref.best_params_


@pytest.mark.parametrize("fit", [
    lambda m, x: m.fit(x, [0.5, 1.5] * 3),
    lambda m, x: m.partial_fit(x, [0.5] * 6, classes=[0.5, 1.5]),
    lambda m, x: m.partial_fit(x, [0, 1, 2] * 2, classes=[0, 1]),
], ids=["continuous-fit", "continuous-classes", "unknown-label"])
def test_gaussian_nb_rejects_labels_like_reference(fit):
    x = np.random.default_rng(2).normal(size=(6, 2))
    with pytest.raises(ValueError):
        fit(naive_bayes.GaussianNB(), x)
    with pytest.raises(ValueError):
        fit(rust.GaussianNB(), x)


def test_gaussian_nb_accepts_integral_float_labels():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(20, 2))
    y = np.where(x[:, 0] > 0, 2.0, 1.0)
    ours, ref = rust.GaussianNB().fit(x, y), naive_bayes.GaussianNB().fit(x, y)
    assert_array_equal(ours.classes_, ref.classes_)
    assert_array_equal(ours.predict(x), ref.predict(x))
