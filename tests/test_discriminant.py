"""Compare Gaussian decision rules and supervised projection geometry."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import covariance, discriminant_analysis as reference
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

import sklearn_rust as rust


def data(k):
    rng = np.random.default_rng(610)
    y = rng.integers(k, size=320)
    x = rng.normal(size=(len(y), 6)) + rng.normal(scale=.55, size=(k, 6))[y]
    x[:, 2] += .55 * x[:, 4]
    x[:, 5] *= 1 + y/4
    query = rng.normal(size=(1051, 6))
    return x[:, ::-1], np.array(["a", "c", "e", "f"])[y], query[:, ::-1]


def compare(model, ref, q):
    assert_array_equal(model.classes_, ref.classes_)
    assert_allclose(model.priors_, ref.priors_)
    assert_allclose(model.means_, ref.means_, atol=1e-12)
    assert_allclose(model.covariance_, ref.covariance_, atol=1e-11)
    assert_array_equal(model.predict(q), ref.predict(q))
    assert_allclose(model.decision_function(q), ref.decision_function(q), atol=1e-10)
    assert_allclose(model.predict_proba(q), ref.predict_proba(q), atol=1e-11)
    assert_allclose(model.predict_log_proba(q), ref.predict_log_proba(q), atol=1e-10)


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("solver,reg", [
    ("svd", None), ("lsqr", None), ("lsqr", "auto"), ("eigen", None),
    ("eigen", .35), ("eigen", "auto"),
])
def test_linear_rule_and_projection(k, solver, reg):
    x, y, q = data(k)
    params = dict(solver=solver, shrinkage=reg, priors=np.arange(1, k+1)/(k*(k+1)/2),
                  store_covariance=True, n_components=min(k-1, 2))
    model = rust.LinearDiscriminantAnalysis(**params).fit(x, y)
    ref = reference.LinearDiscriminantAnalysis(**params).fit(x, y)
    compare(model, ref, q)
    assert_allclose(model.coef_, ref.coef_, atol=1e-10)
    assert_allclose(model.intercept_, ref.intercept_, atol=1e-10)
    for names in (None, list("abcdef")):
        assert_array_equal(model.get_feature_names_out(names), ref.get_feature_names_out(names),
                           strict=True)
    with pytest.raises(ValueError):
        model.get_feature_names_out(["one"])
    if solver == "lsqr":
        with pytest.raises(NotImplementedError):
            model.transform(q)
    else:
        assert_allclose(model.explained_variance_ratio_, ref.explained_variance_ratio_, atol=1e-10)
        # The sign of each SVD or eigenvector is arbitrary.
        z, expected = model.transform(q[:31]), ref.transform(q[:31])
        assert z.shape == expected.shape
        assert_allclose(z @ z.T, expected @ expected.T, atol=1e-9)


def test_lda_names_follow_fitted_rank_and_component_limit():
    # Three classes, but the means differ only along the first axis.
    y = np.repeat(np.arange(3), 4)
    x = np.tile([[0., 1.], [1., 0.], [0., -1.], [-1., 0.]], (3, 1)) + y[:, None] * [3., 0.]
    model = rust.LinearDiscriminantAnalysis()
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    model.fit(x, y)
    assert model.transform(x).shape == (len(x), 1)
    assert_array_equal(model.get_feature_names_out(), ["lineardiscriminantanalysis0"])
    model.set_params(solver="eigen").fit(x, y)
    expected = reference.LinearDiscriminantAnalysis(solver="eigen").fit(x, y)
    model.set_params(n_components=1)
    with pytest.raises(ValueError):
        model.fit(x, y[:-1])
    assert_array_equal(model.get_feature_names_out(), expected.get_feature_names_out())
    model.fit(x, y)
    assert_array_equal(model.get_feature_names_out(), ["lineardiscriminantanalysis0"])


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("solver,reg,shrinkage", [
    ("svd", 0., None), ("svd", .22, None), ("eigen", 0., .3), ("eigen", 0., "auto"),
])
def test_quadratic_rule_and_class_covariances(k, solver, reg, shrinkage):
    x, y, q = data(k)
    params = dict(solver=solver, store_covariance=True, reg_param=reg, shrinkage=shrinkage)
    ref = reference.QuadraticDiscriminantAnalysis(**params).fit(x, y)
    model = rust.QuadraticDiscriminantAnalysis(**params).fit(x, y)
    compare(model, ref, q)
    assert_allclose(model.scalings_, ref.scalings_, atol=1e-11)
    for rotation, scales, cov in zip(model.rotations_, model.scalings_, ref.covariance_, strict=True):
        assert_allclose((rotation * scales) @ rotation.T, cov, atol=1e-11)


@pytest.mark.parametrize("name", ["LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis"])
def test_discriminants_can_reuse_covariance_estimator(name):
    x, y, q = data(4)
    params = dict(solver="eigen", store_covariance=True)
    ref = getattr(reference, name)(**params, covariance_estimator=covariance.OAS()).fit(x, y)
    model = getattr(rust, name)(**params, covariance_estimator=rust.OAS()).fit(x, y)
    compare(model, ref, q)
    with pytest.raises(ValueError):
        clone(model).set_params(shrinkage=.3).fit(x, y)


def test_rank_deficiency_high_dimensional_svd_and_refitting():
    x, y, q = data(4)
    x = np.column_stack([x, 2*x, np.ones(len(x))])[:12]
    y = np.arange(12) % 4
    q = np.column_stack([q, 2*q, np.ones(len(q))])
    lda = rust.LinearDiscriminantAnalysis(store_covariance=True).fit(x, y)
    ref = reference.LinearDiscriminantAnalysis().fit(x, y)
    assert_allclose(lda.predict_proba(q), ref.predict_proba(q), atol=1e-9)
    lda.set_params(store_covariance=False).fit(x, y)
    assert not hasattr(lda, "covariance_")
    with pytest.raises(np.linalg.LinAlgError):
        rust.QuadraticDiscriminantAnalysis().fit(x, y)
    model = rust.QuadraticDiscriminantAnalysis(solver="eigen", shrinkage=.3).fit(x, y)
    assert_allclose(model.predict_proba(q).sum(1), 1., atol=1e-12)
