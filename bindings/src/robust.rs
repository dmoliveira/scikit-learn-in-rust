use super::{Classes, Linear, X, Y, features::Input, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{
    Axis,
    csr::Features,
    linear_model::{
        HuberRegressor, LinearModel, LinearRegression, MultiLinearModel, QuantileRegressor,
        RANSACRegressor, RansacLoss, TheilSenOptions, TheilSenRegressor,
    },
    svm::{ClassWeight, LinearOptions, LinearSVC, LinearSVCFit},
};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Responses(pub(super) MultiLinearModel);

type Parameters<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);
type Mask<'py> = Bound<'py, PyArray1<bool>>;

#[pymethods]
impl Responses {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    fn parameters<'py>(&self, py: Python<'py>) -> Parameters<'py> {
        (self.0.coef.to_pyarray(py), self.0.intercept.to_pyarray(py))
    }

    #[staticmethod]
    fn svc(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        loss: (f64, bool),
        solver: (bool, f64, f64, usize),
        class_weight: Option<Y<'_>>,
        sample_weight: Option<Y<'_>>,
    ) -> PyResult<(Self, usize, f64, bool)> {
        let (c, squared) = loss;
        let (fit_intercept, intercept_scaling, tol, max_iter) = solver;
        let cfg = LinearSVC {
            squared,
            class_weight: class_weight.map_or(ClassWeight::Uniform, |w| {
                ClassWeight::Values(w.as_array().to_vec())
            }),
            options: LinearOptions {
                c,
                fit_intercept,
                intercept_scaling,
                tol,
                max_iter,
                ..Default::default()
            },
        };
        let y = y.as_array().to_owned();
        let w = sample_weight.map(|w| w.as_array().to_owned());
        let fit = py
            .detach(|| match w {
                Some(w) => cfg.fit_with_sample_weight(x.view(), &y, &w),
                None => cfg.fit(x.view(), &y),
            })
            .map_err(invalid)?;
        let steps = fit.status.iter().map(|s| s.n_iter).max().unwrap_or(0);
        let violation = fit.status.iter().map(|s| s.violation).fold(0., f64::max);
        let converged = fit.status.iter().all(|s| s.converged);
        // Only the fitted hyperplanes are needed after training.
        let model = MultiLinearModel {
            coef: fit.coef,
            intercept: fit.intercept,
        };
        Ok((Self(model), steps, violation, converged))
    }

    fn decision_svc<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| LinearSVCFit::decision_primal(x.view(), &self.0.coef, &self.0.intercept))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

pub(super) fn response(
    py: Python<'_>,
    model: MultiLinearModel,
    single: bool,
) -> PyResult<Bound<'_, PyAny>> {
    if single {
        if model.coef.nrows() != 1 {
            return Err(invalid("expected a single response"));
        }
        let m = LinearModel {
            coef: model.coef.index_axis_move(Axis(0), 0),
            intercept: model.intercept[0],
        };
        Ok(Linear(m).into_pyobject(py)?.into_any())
    } else {
        Ok(Responses(model).into_pyobject(py)?.into_any())
    }
}

#[pyfunction]
pub fn least_squares<'py>(
    py: Python<'py>,
    x: &Input,
    y: X<'_>,
    single: bool,
    settings: (bool, f64, bool),
    w: Option<Y<'_>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (intercept, tol, positive) = settings;
    let y = y.as_array().to_owned();
    let w = w.map(|w| w.as_array().to_owned());
    let model = py
        .detach(|| {
            if positive {
                let Features::Dense(x) = x.view() else {
                    return Err("positive least squares requires dense input");
                };
                if !tol.is_finite() || tol < 0. {
                    return Err("expected finite nonnegative tolerance");
                }
                LinearRegression.solve_positive(x, y.view(), w.as_ref(), intercept)
            } else {
                LinearRegression.solve(x.view(), y.view(), w.as_ref(), intercept, tol)
            }
        })
        .map_err(invalid)?;
    response(py, model, single)
}

type Huber<'py> = (Linear, f64, Mask<'py>, usize, bool, f64, f64);

#[pyfunction]
pub fn huber<'py>(
    py: Python<'py>,
    x: &Input,
    y: Y<'_>,
    settings: (f64, f64, bool, usize, f64),
    w: Option<Y<'_>>,
    previous: Option<&Linear>,
) -> PyResult<Huber<'py>> {
    let (epsilon, alpha, fit_intercept, max_iter, tol) = settings;
    let cfg = HuberRegressor {
        epsilon,
        alpha,
        fit_intercept,
        max_iter,
        tol,
    };
    let y = y.as_array().to_owned();
    let w = w.map(|w| w.as_array().to_owned());
    let start = previous.map(|m| &m.0);
    let fit = py
        .detach(|| cfg.fit_from(x.view(), &y, w.as_ref(), start))
        .map_err(invalid)?;
    Ok((
        Linear(fit.model),
        fit.scale,
        fit.outliers.into_pyarray(py),
        fit.n_iter,
        fit.converged,
        fit.gradient_norm,
        fit.loss,
    ))
}

type Quantile<'py> = (Linear, usize, bool, f64, Bound<'py, PyArray1<f64>>, f64);

#[pyfunction]
pub fn quantile_regression<'py>(
    py: Python<'py>,
    x: &Input,
    y: Y<'_>,
    settings: (f64, f64, bool, usize, f64),
    w: Option<Y<'_>>,
) -> PyResult<Quantile<'py>> {
    let (quantile, alpha, fit_intercept, max_iter, tol) = settings;
    let cfg = QuantileRegressor {
        quantile,
        alpha,
        fit_intercept,
        max_iter,
        tol,
    };
    let y = y.as_array().to_owned();
    let w = w.map(|w| w.as_array().to_owned());
    let fit = py
        .detach(|| match w {
            Some(ref w) => cfg.fit_with_sample_weight(x.view(), &y, w),
            None => cfg.fit(x.view(), &y),
        })
        .map_err(invalid)?;
    Ok((
        Linear(fit.model),
        fit.n_iter,
        fit.converged,
        fit.objective,
        fit.dual.into_pyarray(py),
        fit.max_violation,
    ))
}

type Sampling = (Option<usize>, Option<f64>, bool, bool, f64, u32);
type Stopping = (usize, Option<usize>, Option<usize>, f64, f64);
type Consensus<'py> = (Bound<'py, PyAny>, Mask<'py>, f64, usize, usize, usize);

#[pyfunction]
pub fn ransac<'py>(
    py: Python<'py>,
    x: &Input,
    y: X<'_>,
    single: bool,
    sampling: Sampling,
    stopping: Stopping,
    w: Option<Y<'_>>,
) -> PyResult<Consensus<'py>> {
    let (min_samples, residual_threshold, squared, fit_intercept, tol, seed) = sampling;
    let (max_trials, max_skips, stop_n_inliers, stop_score, stop_probability) = stopping;
    let loss = if squared {
        RansacLoss::SquaredError
    } else {
        RansacLoss::AbsoluteError
    };
    let cfg = RANSACRegressor {
        min_samples,
        residual_threshold,
        max_trials,
        max_skips: max_skips.unwrap_or(usize::MAX),
        stop_n_inliers: stop_n_inliers.unwrap_or(usize::MAX),
        stop_score,
        stop_probability,
        loss,
        fit_intercept,
        tol,
        seed,
    };
    let y = y.as_array().to_owned();
    let w = w.map(|w| w.as_array().to_owned());
    let fit = py
        .detach(|| cfg.fit_multiple(x.view(), &y, w.as_ref()))
        .map_err(invalid)?;
    Ok((
        response(py, fit.model, single)?,
        fit.inlier_mask.into_pyarray(py),
        fit.residual_threshold,
        fit.n_trials,
        fit.n_skips_no_inliers,
        fit.n_skips_invalid_data,
    ))
}

#[pyfunction]
pub fn theil_sen(
    py: Python<'_>,
    x: X<'_>,
    y: Y<'_>,
    population: usize,
    seed: u32,
    settings: (bool, Option<usize>, usize, f64),
) -> PyResult<(Linear, usize, f64, usize, bool)> {
    let cfg = TheilSenRegressor {
        max_subpopulation: population,
        seed: seed.into(),
    };
    let (fit_intercept, n_subsamples, max_iter, tol) = settings;
    let options = TheilSenOptions {
        fit_intercept,
        n_subsamples,
        max_iter,
        tol,
        permutation: true,
    };
    let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
    let fit = py
        .detach(|| cfg.fit_with_options(&x, &y, options))
        .map_err(invalid)?;
    Ok((
        Linear(fit.model),
        fit.n_subpopulation,
        fit.breakdown,
        fit.n_iter,
        fit.converged,
    ))
}
