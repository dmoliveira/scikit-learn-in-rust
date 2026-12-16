use super::{Classes, X, Y, invalid};
use ferrolearn_core::{Fit, Predict, introspection::HasCoefficients};
use ferrolearn_linear::{
    FittedLinearSVC, FittedLinearSVR, FittedNuSVC, FittedNuSVR, FittedOneClassSVM, FittedSVC,
    FittedSVR, LinearKernel, LinearSVC, LinearSVCLoss, LinearSVR, LinearSVRLoss, NuSVC, NuSVR,
    OneClassSVM, PolynomialKernel, RbfKernel, SVC, SVR, SigmoidKernel,
    linear_svc::{
        ClassWeight as LinearWeight, DecisionScores, DualMode, LinearSVCPenalty, MultiClass,
    },
    svm::{ClassWeight, Gamma, SvmDecisionShape, SvmScores},
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use sklearn_rust::{Array2, Axis, svm as native};

mod weighted;

fn ferro<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn gamma(g: Option<f64>, mode: &str) -> PyResult<Gamma<f64>> {
    match g {
        Some(v) => Ok(Gamma::Value(v)),
        None => match mode {
            "scale" => Ok(Gamma::Scale),
            "auto" => Ok(Gamma::Auto),
            _ => Err(invalid("expected 'scale', 'auto', or float gamma")),
        },
    }
}

fn decision_shape(shape: &str) -> PyResult<SvmDecisionShape> {
    match shape {
        "ovr" => Ok(SvmDecisionShape::Ovr),
        "ovo" => Ok(SvmDecisionShape::Ovo),
        _ => Err(invalid("expected 'ovr' or 'ovo'")),
    }
}

fn penalties(c: f64, weights: Y<'_>) -> PyResult<Vec<(usize, f64)>> {
    let weights = weights.as_array();
    if weights.iter().any(|&w| !(w * c).is_finite() || w * c <= 0.) {
        return Err(invalid("expected finite positive C * class_weight"));
    }
    Ok(weights.iter().copied().enumerate().collect())
}

fn scores_to_py<'py>(py: Python<'py>, s: SvmScores<f64>) -> PyResult<Bound<'py, PyAny>> {
    match s {
        SvmScores::Binary(v) => Ok(v.into_pyarray(py).into_any()),
        SvmScores::Multiclass(m) => Ok(m.into_pyarray(py).into_any()),
    }
}

enum SvcKind {
    Linear(FittedSVC<f64, LinearKernel>),
    Rbf(FittedSVC<f64, RbfKernel<f64>>),
    Poly(FittedSVC<f64, PolynomialKernel<f64>>),
    Sigmoid(FittedSVC<f64, SigmoidKernel<f64>>),
}

#[pyclass(frozen)]
pub struct FerroSvc(SvcKind);

macro_rules! svc_dispatch {
    ($self:expr, $m:ident => $body:expr) => {
        match $self {
            SvcKind::Linear($m) => $body,
            SvcKind::Rbf($m) => $body,
            SvcKind::Poly($m) => $body,
            SvcKind::Sigmoid($m) => $body,
        }
    };
}

#[pymethods]
impl FerroSvc {
    #[staticmethod]
    fn weighted<'py>(
        py: Python<'py>,
        x: X<'_>,
        y: Classes<'_>,
        weights: Y<'_>,
        kernel: (&str, usize, Option<f64>, &str, f64),
        settings: (f64, f64, usize, bool, &str, bool),
        squared_norms: Option<Y<'_>>,
    ) -> PyResult<weighted::Fit<'py>> {
        let (name, degree, value, mode, offset) = kernel;
        let (c, tol, limit, shrinking, shape, ties) = settings;
        let g = gamma(value, mode)?;
        let shape = decision_shape(shape)?;
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let weights = weights.as_array().to_vec();
        let mut diagonal = squared_norms.map(|a| a.as_array().to_owned());
        let model = py.detach(|| {
            let mut solver = native::SVC::new(c);
            solver.options.tol = tol;
            if limit > 0 {
                solver.options.max_iter = limit;
            }
            solver.class_weight = native::ClassWeight::Values(weights);
            let gamma = || match g {
                Gamma::Scale => native::KernelOptions::scaled_gamma(&x),
                Gamma::Auto => Ok(1. / x.ncols() as f64),
                Gamma::Value(value) => Ok(value),
            };
            let kernel = match name {
                "linear" => native::Kernel::Linear,
                "rbf" => native::Kernel::Rbf(gamma()?),
                "sigmoid" => native::Kernel::Sigmoid {
                    gamma: gamma()?,
                    coef0: offset,
                },
                "poly" => native::Kernel::Polynomial {
                    gamma: gamma()?,
                    degree: degree.try_into().map_err(|_| "invalid degree")?,
                    coef0: offset,
                },
                _ => return Err("unknown weighted kernel"),
            };
            if let Some(d) = &mut diagonal {
                match kernel {
                    native::Kernel::Linear => {}
                    native::Kernel::Polynomial {
                        gamma,
                        degree,
                        coef0,
                    } => d.mapv_inplace(|v| (gamma * v + coef0).powi(degree as i32)),
                    native::Kernel::Sigmoid { gamma, coef0 } => {
                        d.mapv_inplace(|v| (gamma * v + coef0).tanh())
                    }
                    _ => return Err("unexpected norms for kernel"),
                }
            }
            solver.with_kernel(kernel).fit_with_reference_updates(
                &x,
                &y,
                shrinking,
                diagonal.as_ref(),
            )
        });
        weighted::parameters(py, model.map_err(invalid)?, &y, shape, ties)
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        kernel: &str,
        c: f64,
        degree: usize,
        gamma_val: Option<f64>,
        gamma_mode: &str,
        coef0: f64,
        shrinking: bool,
        probability: bool,
        tol: f64,
        max_iter: usize,
        decision_function_shape: &str,
        break_ties: bool,
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let g = gamma(gamma_val, gamma_mode)?;
        let shape = decision_shape(decision_function_shape)?;
        let weight = match weights {
            Some(w) => ClassWeight::Explicit(penalties(c, w)?),
            None => ClassWeight::None,
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let kind = match kernel {
            "linear" => py
                .detach(|| {
                    SVC::new(LinearKernel)
                        .with_c(c)
                        .with_class_weight(weight)
                        .with_shrinking(shrinking)
                        .with_probability(probability)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .with_decision_function_shape(shape)
                        .with_break_ties(break_ties)
                        .fit(&x, &y)
                })
                .map(SvcKind::Linear),
            "rbf" => py
                .detach(|| {
                    SVC::new(RbfKernel { gamma: g })
                        .with_c(c)
                        .with_class_weight(weight)
                        .with_shrinking(shrinking)
                        .with_probability(probability)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .with_decision_function_shape(shape)
                        .with_break_ties(break_ties)
                        .fit(&x, &y)
                })
                .map(SvcKind::Rbf),
            "poly" => py
                .detach(|| {
                    SVC::new(PolynomialKernel {
                        degree,
                        gamma: g,
                        coef0,
                    })
                    .with_c(c)
                    .with_class_weight(weight)
                    .with_shrinking(shrinking)
                    .with_probability(probability)
                    .with_tol(tol)
                    .with_max_iter(max_iter)
                    .with_decision_function_shape(shape)
                    .with_break_ties(break_ties)
                    .fit(&x, &y)
                })
                .map(SvcKind::Poly),
            "sigmoid" => py
                .detach(|| {
                    SVC::new(SigmoidKernel { gamma: g, coef0 })
                        .with_c(c)
                        .with_class_weight(weight)
                        .with_shrinking(shrinking)
                        .with_probability(probability)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .with_decision_function_shape(shape)
                        .with_break_ties(break_ties)
                        .fit(&x, &y)
                })
                .map(SvcKind::Sigmoid),
            _ => return Err(invalid("unknown kernel")),
        }
        .map_err(ferro)?;
        Ok(Self(kind))
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        let pred = py
            .detach(|| svc_dispatch!(&self.0, m => m.predict(&x)))
            .map_err(ferro)?;
        Ok(pred.into_pyarray(py))
    }

    fn predict_proba<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        let proba = py
            .detach(|| svc_dispatch!(&self.0, m => m.predict_proba(&x)))
            .map_err(ferro)?;
        Ok(proba.into_pyarray(py))
    }

    fn decision_function<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array().to_owned();
        let s = py
            .detach(|| svc_dispatch!(&self.0, m => m.decision_function(&x)))
            .map_err(ferro)?;
        scores_to_py(py, s)
    }

    fn support<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        svc_dispatch!(&self.0, m => m.support().to_vec().into_pyarray(py))
    }

    fn support_vectors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        svc_dispatch!(&self.0, m => m.support_vectors().to_owned().into_pyarray(py))
    }

    fn dual_coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        svc_dispatch!(&self.0, m => m.dual_coef().into_pyarray(py))
    }

    fn intercept<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        svc_dispatch!(&self.0, m => m.intercept().into_pyarray(py))
    }

    fn n_support<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        svc_dispatch!(&self.0, m => m.n_support().into_iter().map(|v| v as i32).collect::<Vec<_>>().into_pyarray(py))
    }

    fn coef<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        svc_dispatch!(&self.0, m => m.coef().map(|c| c.into_pyarray(py)))
    }
}

enum SvrKind {
    Linear(FittedSVR<f64, LinearKernel>),
    Rbf(FittedSVR<f64, RbfKernel<f64>>),
    Poly(FittedSVR<f64, PolynomialKernel<f64>>),
    Sigmoid(FittedSVR<f64, SigmoidKernel<f64>>),
}

#[pyclass(frozen)]
pub struct FerroSvr(SvrKind);

#[pymethods]
impl FerroSvr {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        kernel: &str,
        c: f64,
        epsilon: f64,
        degree: usize,
        gamma_val: Option<f64>,
        gamma_mode: &str,
        coef0: f64,
        shrinking: bool,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Self> {
        let g = gamma(gamma_val, gamma_mode)?;
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let kind = match kernel {
            "linear" => py
                .detach(|| {
                    SVR::new(LinearKernel)
                        .with_c(c)
                        .with_epsilon(epsilon)
                        .with_shrinking(shrinking)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .fit(&x, &y)
                })
                .map(SvrKind::Linear),
            "rbf" => py
                .detach(|| {
                    SVR::new(RbfKernel { gamma: g })
                        .with_c(c)
                        .with_epsilon(epsilon)
                        .with_shrinking(shrinking)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .fit(&x, &y)
                })
                .map(SvrKind::Rbf),
            "poly" => py
                .detach(|| {
                    SVR::new(PolynomialKernel {
                        degree,
                        gamma: g,
                        coef0,
                    })
                    .with_c(c)
                    .with_epsilon(epsilon)
                    .with_shrinking(shrinking)
                    .with_tol(tol)
                    .with_max_iter(max_iter)
                    .fit(&x, &y)
                })
                .map(SvrKind::Poly),
            "sigmoid" => py
                .detach(|| {
                    SVR::new(SigmoidKernel { gamma: g, coef0 })
                        .with_c(c)
                        .with_epsilon(epsilon)
                        .with_shrinking(shrinking)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .fit(&x, &y)
                })
                .map(SvrKind::Sigmoid),
            _ => return Err(invalid("unknown kernel")),
        }
        .map_err(ferro)?;
        Ok(Self(kind))
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        let pred = py
            .detach(|| match &self.0 {
                SvrKind::Linear(m) => m.predict(&x),
                SvrKind::Rbf(m) => m.predict(&x),
                SvrKind::Poly(m) => m.predict(&x),
                SvrKind::Sigmoid(m) => m.predict(&x),
            })
            .map_err(ferro)?;
        Ok(pred.into_pyarray(py))
    }
}

#[pyclass(frozen)]
pub struct FerroLinearSvc(FittedLinearSVC<f64>);

#[pymethods]
impl FerroLinearSvc {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        c: f64,
        loss: &str,
        penalty: &str,
        fit_intercept: bool,
        intercept_scaling: f64,
        tol: f64,
        max_iter: usize,
        weights: Option<Y<'_>>,
        dual: Option<bool>,
        multi_class: &str,
    ) -> PyResult<Self> {
        let loss = match loss {
            "hinge" => LinearSVCLoss::Hinge,
            "squared_hinge" => LinearSVCLoss::SquaredHinge,
            _ => return Err(invalid("expected 'hinge' or 'squared_hinge'")),
        };
        let penalty = match penalty {
            "l1" => LinearSVCPenalty::L1,
            "l2" => LinearSVCPenalty::L2,
            _ => return Err(invalid("expected 'l1' or 'l2'")),
        };
        let weight = match weights {
            Some(w) => LinearWeight::Explicit(penalties(c, w)?),
            None => LinearWeight::None,
        };
        let dual = match dual {
            Some(true) => DualMode::True,
            Some(false) => DualMode::False,
            None => DualMode::Auto,
        };
        let multi_class = match multi_class {
            "ovr" => MultiClass::Ovr,
            "crammer_singer" => MultiClass::CrammerSinger,
            _ => return Err(invalid("expected multi_class='ovr' or 'crammer_singer'")),
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            LinearSVC::new()
                .with_c(c)
                .with_loss(loss)
                .with_penalty(penalty)
                .with_class_weight(weight)
                .with_dual(dual)
                .with_multi_class(multi_class)
                .with_fit_intercept(fit_intercept)
                .with_intercept_scaling(intercept_scaling)
                .with_tol(tol)
                .with_max_iter(max_iter)
                .fit(&x, &y)
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn decision_function<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array().to_owned();
        let d = py.detach(|| self.0.decision_function(&x)).map_err(ferro)?;
        match d {
            DecisionScores::Binary(v) => Ok(v.into_pyarray(py).into_any()),
            DecisionScores::Multiclass(m) => Ok(m.into_pyarray(py).into_any()),
        }
    }

    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let vecs = self.0.weight_vectors();
        let rows = vecs.len();
        let cols = self.0.n_features_in();
        let mut out = Array2::zeros((rows, cols));
        for (i, v) in vecs.iter().enumerate() {
            out.row_mut(i).assign(v);
        }
        out.into_pyarray(py)
    }

    fn intercept<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.intercepts().to_vec().into_pyarray(py)
    }

    fn n_iter(&self) -> usize {
        self.0.n_iter()
    }
}

#[pyclass(frozen)]
pub struct FerroLinearSvr(FittedLinearSVR<f64>);

#[pymethods]
impl FerroLinearSvr {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        c: f64,
        epsilon: f64,
        loss: &str,
        fit_intercept: bool,
        intercept_scaling: f64,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Self> {
        let loss = match loss {
            "epsilon_insensitive" => LinearSVRLoss::EpsilonInsensitive,
            "squared_epsilon_insensitive" => LinearSVRLoss::SquaredEpsilonInsensitive,
            _ => return Err(invalid("unknown LinearSVR loss")),
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            LinearSVR::new()
                .with_c(c)
                .with_epsilon(epsilon)
                .with_loss(loss)
                .with_fit_intercept(fit_intercept)
                .with_intercept_scaling(intercept_scaling)
                .with_tol(tol)
                .with_max_iter(max_iter)
                .fit(&x, &y)
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.coefficients().to_owned().into_pyarray(py)
    }

    fn intercept<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec![self.0.intercept()].into_pyarray(py)
    }
}

enum NuSvcKind {
    Linear(FittedNuSVC<f64, LinearKernel>),
    Rbf(FittedNuSVC<f64, RbfKernel<f64>>),
    Poly(FittedNuSVC<f64, PolynomialKernel<f64>>),
    Sigmoid(FittedNuSVC<f64, SigmoidKernel<f64>>),
}

#[pyclass(frozen)]
pub struct FerroNuSvc(NuSvcKind);

#[pymethods]
impl FerroNuSvc {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        kernel: &str,
        nu: f64,
        degree: usize,
        gamma_val: Option<f64>,
        gamma_mode: &str,
        coef0: f64,
        probability: bool,
        tol: f64,
        max_iter: usize,
        decision_function_shape: &str,
        break_ties: bool,
    ) -> PyResult<Self> {
        let g = gamma(gamma_val, gamma_mode)?;
        let shape = decision_shape(decision_function_shape)?;
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let kind = match kernel {
            "linear" => py
                .detach(|| {
                    NuSVC::new(LinearKernel)
                        .with_nu(nu)
                        .with_decision_function_shape(shape)
                        .with_break_ties(break_ties)
                        .with_probability(probability)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .fit(&x, &y)
                })
                .map(NuSvcKind::Linear),
            "rbf" => py
                .detach(|| {
                    NuSVC::new(RbfKernel { gamma: g })
                        .with_nu(nu)
                        .with_decision_function_shape(shape)
                        .with_break_ties(break_ties)
                        .with_probability(probability)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .fit(&x, &y)
                })
                .map(NuSvcKind::Rbf),
            "poly" => py
                .detach(|| {
                    NuSVC::new(PolynomialKernel {
                        degree,
                        gamma: g,
                        coef0,
                    })
                    .with_nu(nu)
                    .with_decision_function_shape(shape)
                    .with_break_ties(break_ties)
                    .with_probability(probability)
                    .with_tol(tol)
                    .with_max_iter(max_iter)
                    .fit(&x, &y)
                })
                .map(NuSvcKind::Poly),
            "sigmoid" => py
                .detach(|| {
                    NuSVC::new(SigmoidKernel { gamma: g, coef0 })
                        .with_nu(nu)
                        .with_decision_function_shape(shape)
                        .with_break_ties(break_ties)
                        .with_probability(probability)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .fit(&x, &y)
                })
                .map(NuSvcKind::Sigmoid),
            _ => return Err(invalid("unknown kernel")),
        }
        .map_err(ferro)?;
        Ok(Self(kind))
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        let pred = py
            .detach(|| match &self.0 {
                NuSvcKind::Linear(m) => m.predict(&x),
                NuSvcKind::Rbf(m) => m.predict(&x),
                NuSvcKind::Poly(m) => m.predict(&x),
                NuSvcKind::Sigmoid(m) => m.predict(&x),
            })
            .map_err(ferro)?;
        Ok(pred.into_pyarray(py))
    }

    fn decision_function<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array().to_owned();
        let s = py
            .detach(|| match &self.0 {
                NuSvcKind::Linear(m) => m.decision_function(&x),
                NuSvcKind::Rbf(m) => m.decision_function(&x),
                NuSvcKind::Poly(m) => m.decision_function(&x),
                NuSvcKind::Sigmoid(m) => m.decision_function(&x),
            })
            .map_err(ferro)?;
        scores_to_py(py, s)
    }

    fn predict_proba<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        let proba = py
            .detach(|| match &self.0 {
                NuSvcKind::Linear(m) => m.predict_proba(&x),
                NuSvcKind::Rbf(m) => m.predict_proba(&x),
                NuSvcKind::Poly(m) => m.predict_proba(&x),
                NuSvcKind::Sigmoid(m) => m.predict_proba(&x),
            })
            .map_err(ferro)?;
        Ok(proba.into_pyarray(py))
    }

    fn support<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        match &self.0 {
            NuSvcKind::Linear(m) => m.support().to_vec().into_pyarray(py),
            NuSvcKind::Rbf(m) => m.support().to_vec().into_pyarray(py),
            NuSvcKind::Poly(m) => m.support().to_vec().into_pyarray(py),
            NuSvcKind::Sigmoid(m) => m.support().to_vec().into_pyarray(py),
        }
    }

    fn support_vectors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        match &self.0 {
            NuSvcKind::Linear(m) => m.support_vectors().to_owned().into_pyarray(py),
            NuSvcKind::Rbf(m) => m.support_vectors().to_owned().into_pyarray(py),
            NuSvcKind::Poly(m) => m.support_vectors().to_owned().into_pyarray(py),
            NuSvcKind::Sigmoid(m) => m.support_vectors().to_owned().into_pyarray(py),
        }
    }

    fn dual_coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        match &self.0 {
            NuSvcKind::Linear(m) => m.dual_coef().into_pyarray(py),
            NuSvcKind::Rbf(m) => m.dual_coef().into_pyarray(py),
            NuSvcKind::Poly(m) => m.dual_coef().into_pyarray(py),
            NuSvcKind::Sigmoid(m) => m.dual_coef().into_pyarray(py),
        }
    }

    fn intercept<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        match &self.0 {
            NuSvcKind::Linear(m) => m.intercept().into_pyarray(py),
            NuSvcKind::Rbf(m) => m.intercept().into_pyarray(py),
            NuSvcKind::Poly(m) => m.intercept().into_pyarray(py),
            NuSvcKind::Sigmoid(m) => m.intercept().into_pyarray(py),
        }
    }

    fn n_support<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        match &self.0 {
            NuSvcKind::Linear(m) => m
                .n_support()
                .into_iter()
                .map(|v| v as i32)
                .collect::<Vec<_>>()
                .into_pyarray(py),
            NuSvcKind::Rbf(m) => m
                .n_support()
                .into_iter()
                .map(|v| v as i32)
                .collect::<Vec<_>>()
                .into_pyarray(py),
            NuSvcKind::Poly(m) => m
                .n_support()
                .into_iter()
                .map(|v| v as i32)
                .collect::<Vec<_>>()
                .into_pyarray(py),
            NuSvcKind::Sigmoid(m) => m
                .n_support()
                .into_iter()
                .map(|v| v as i32)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        }
    }

    fn coef<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        match &self.0 {
            NuSvcKind::Linear(m) => m.coef().map(|c| c.into_pyarray(py)),
            NuSvcKind::Rbf(m) => m.coef().map(|c| c.into_pyarray(py)),
            NuSvcKind::Poly(m) => m.coef().map(|c| c.into_pyarray(py)),
            NuSvcKind::Sigmoid(m) => m.coef().map(|c| c.into_pyarray(py)),
        }
    }
}

enum NuSvrKind {
    Linear(FittedNuSVR<f64, LinearKernel>),
    Rbf(FittedNuSVR<f64, RbfKernel<f64>>),
    Poly(FittedNuSVR<f64, PolynomialKernel<f64>>),
    Sigmoid(FittedNuSVR<f64, SigmoidKernel<f64>>),
}

#[pyclass(frozen)]
pub struct FerroNuSvr(NuSvrKind);

#[pymethods]
impl FerroNuSvr {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        kernel: &str,
        nu: f64,
        c: f64,
        degree: usize,
        gamma_val: Option<f64>,
        gamma_mode: &str,
        coef0: f64,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Self> {
        let g = gamma(gamma_val, gamma_mode)?;
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let kind = match kernel {
            "linear" => py
                .detach(|| {
                    NuSVR::new(LinearKernel)
                        .with_nu(nu)
                        .with_c(c)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .fit(&x, &y)
                })
                .map(NuSvrKind::Linear),
            "rbf" => py
                .detach(|| {
                    NuSVR::new(RbfKernel { gamma: g })
                        .with_nu(nu)
                        .with_c(c)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .fit(&x, &y)
                })
                .map(NuSvrKind::Rbf),
            "poly" => py
                .detach(|| {
                    NuSVR::new(PolynomialKernel {
                        degree,
                        gamma: g,
                        coef0,
                    })
                    .with_nu(nu)
                    .with_c(c)
                    .with_tol(tol)
                    .with_max_iter(max_iter)
                    .fit(&x, &y)
                })
                .map(NuSvrKind::Poly),
            "sigmoid" => py
                .detach(|| {
                    NuSVR::new(SigmoidKernel { gamma: g, coef0 })
                        .with_nu(nu)
                        .with_c(c)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .fit(&x, &y)
                })
                .map(NuSvrKind::Sigmoid),
            _ => return Err(invalid("unknown kernel")),
        }
        .map_err(ferro)?;
        Ok(Self(kind))
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        let pred = py
            .detach(|| match &self.0 {
                NuSvrKind::Linear(m) => m.predict(&x),
                NuSvrKind::Rbf(m) => m.predict(&x),
                NuSvrKind::Poly(m) => m.predict(&x),
                NuSvrKind::Sigmoid(m) => m.predict(&x),
            })
            .map_err(ferro)?;
        Ok(pred.into_pyarray(py))
    }
}

enum OneClassKind {
    Linear(FittedOneClassSVM<f64, LinearKernel>),
    Rbf(FittedOneClassSVM<f64, RbfKernel<f64>>),
    Poly(FittedOneClassSVM<f64, PolynomialKernel<f64>>),
    Sigmoid(native::OneClassSVMFit),
}

#[pyclass(frozen)]
pub struct FerroOneClassSvm(OneClassKind);

#[pymethods]
impl FerroOneClassSvm {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        kernel: &str,
        nu: f64,
        degree: usize,
        gamma_val: Option<f64>,
        gamma_mode: &str,
        coef0: f64,
        tol: f64,
        max_iter: isize,
        shrinking: bool,
    ) -> PyResult<Self> {
        let g = gamma(gamma_val, gamma_mode)?;
        let x = x.as_array().to_owned();
        if max_iter < -1 {
            return Err(invalid("max_iter must be at least -1"));
        }
        if kernel == "sigmoid" {
            // FerroLearn skips nonpositive curvature without changing the
            // working set. Use the bounded native pair solver instead.
            return py.detach(|| {
                let gamma = match g {
                    Gamma::Scale => native::KernelOptions::scaled_gamma(&x).map_err(invalid)?,
                    Gamma::Auto => 1. / x.ncols() as f64,
                    Gamma::Value(value) => value,
                };
                let mut solver = native::OneClassSVM::new(nu)
                    .with_kernel(native::Kernel::Sigmoid { gamma, coef0 });
                solver.options.tol = tol;
                if max_iter >= 0 {
                    solver.options.max_iter = max_iter as usize;
                }
                solver
                    .fit(&x)
                    .map(|m| Self(OneClassKind::Sigmoid(m)))
                    .map_err(invalid)
            });
        }
        let max_iter = max_iter.max(0) as usize;
        let kind = match kernel {
            "linear" => py
                .detach(|| {
                    OneClassSVM::new(LinearKernel)
                        .with_nu(nu)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .with_shrinking(shrinking)
                        .fit(&x, &())
                })
                .map(OneClassKind::Linear),
            "rbf" => py
                .detach(|| {
                    OneClassSVM::new(RbfKernel { gamma: g })
                        .with_nu(nu)
                        .with_tol(tol)
                        .with_max_iter(max_iter)
                        .with_shrinking(shrinking)
                        .fit(&x, &())
                })
                .map(OneClassKind::Rbf),
            "poly" => py
                .detach(|| {
                    OneClassSVM::new(PolynomialKernel {
                        degree,
                        gamma: g,
                        coef0,
                    })
                    .with_nu(nu)
                    .with_tol(tol)
                    .with_max_iter(max_iter)
                    .with_shrinking(shrinking)
                    .fit(&x, &())
                })
                .map(OneClassKind::Poly),
            _ => return Err(invalid("unknown kernel")),
        }
        .map_err(ferro)?;
        Ok(Self(kind))
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<isize>>> {
        let x = x.as_array().to_owned();
        let pred = py.detach(|| {
            match &self.0 {
                OneClassKind::Linear(m) => m.predict(&x),
                OneClassKind::Rbf(m) => m.predict(&x),
                OneClassKind::Poly(m) => m.predict(&x),
                OneClassKind::Sigmoid(m) => {
                    return m
                        .predict(&x)
                        .map(|v| v.mapv(|n| n as isize))
                        .map_err(invalid);
                }
            }
            .map_err(ferro)
        })?;
        Ok(pred.into_pyarray(py))
    }

    fn decision_function<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        let d = py.detach(|| {
            match &self.0 {
                OneClassKind::Linear(m) => m.decision_function(&x),
                OneClassKind::Rbf(m) => m.decision_function(&x),
                OneClassKind::Poly(m) => m.decision_function(&x),
                OneClassKind::Sigmoid(m) => return m.decision_function(&x).map_err(invalid),
            }
            .map_err(ferro)
        })?;
        Ok(d.into_pyarray(py))
    }

    fn status(&self) -> Option<(usize, bool)> {
        let OneClassKind::Sigmoid(m) = &self.0 else {
            return None;
        };
        Some((m.model.status.n_iter, m.model.status.converged))
    }

    fn offset(&self) -> f64 {
        match &self.0 {
            OneClassKind::Linear(m) => m.offset(),
            OneClassKind::Rbf(m) => m.offset(),
            OneClassKind::Poly(m) => m.offset(),
            OneClassKind::Sigmoid(m) => m.offset(),
        }
    }

    fn support<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        match &self.0 {
            OneClassKind::Linear(m) => m.support(),
            OneClassKind::Rbf(m) => m.support(),
            OneClassKind::Poly(m) => m.support(),
            OneClassKind::Sigmoid(m) => m.model.support.clone().into(),
        }
        .into_pyarray(py)
    }

    fn dual_coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        match &self.0 {
            OneClassKind::Linear(m) => m.dual_coef(),
            OneClassKind::Rbf(m) => m.dual_coef(),
            OneClassKind::Poly(m) => m.dual_coef(),
            OneClassKind::Sigmoid(m) => m.model.dual_coef.clone().insert_axis(Axis(0)),
        }
        .into_pyarray(py)
    }
}
