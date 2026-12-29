//! Native C-SVC and nu-SVC share the same support expansion and voting.
use super::{Classes, Y, features::Input, invalid, kernels, state};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{
    Axis, Labels, Matrix, Vector,
    svm::{ClassWeight, Kernel, NuSVC, SVC, SVCFit},
};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct KernelSvc(SVCFit);

type Fit<'py> = (
    KernelSvc,
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray1<f64>>,
    bool,
);

fn parameters<'py>(py: Python<'py>, model: SVCFit, y: &Labels) -> PyResult<Fit<'py>> {
    let k = model.classes.len();
    if model.classes.iter().copied().ne(0..k) {
        return Err(invalid("expected consecutive class codes"));
    }
    // One support column per original row, grouped by class and then
    // training position, even when several pairs use the same row.
    let mut support: Vec<_> = model
        .models
        .iter()
        .flat_map(|pair| pair.support.iter().copied())
        .collect();
    support.sort_unstable_by_key(|&i| (y[i], i));
    support.dedup();
    let mut positions = vec![0; y.len()];
    let mut counts = vec![0i32; k];
    for (j, &id) in support.iter().enumerate() {
        positions[id] = j;
        counts[y[id]] += 1;
    }
    // Public binary margins favor the second class, but multiclass
    // one-vs-one margins favor the first class of each pair.
    let sign = if k == 2 { 1. } else { -1. };
    let mut dual = Matrix::zeros((k - 1, support.len()));
    let mut bias = Vec::with_capacity(model.models.len());
    let pairs = (0..k).flat_map(|a| (a + 1..k).map(move |b| (a, b)));
    for (pair, (a, b)) in model.models.iter().zip(pairs) {
        bias.push(sign * pair.intercept);
        for (&id, &value) in pair.support.iter().zip(&pair.dual_coef) {
            let row = if y[id] == a { b - 1 } else { a };
            dual[[row, positions[id]]] = sign * value;
        }
    }
    let steps: Vec<_> = model.models.iter().map(|m| m.status.n_iter).collect();
    let gaps: Vec<_> = model.models.iter().map(|m| m.status.violation).collect();
    let converged = model.models.iter().all(|m| m.status.converged);
    Ok((
        KernelSvc(model),
        support.into_pyarray(py),
        counts.into_pyarray(py),
        dual.into_pyarray(py),
        bias.into_pyarray(py),
        steps.into_pyarray(py),
        gaps.into_pyarray(py),
        converged,
    ))
}

fn kernel_diagonal(kernel: Option<Kernel>, norms: &mut Option<Vector>) -> sklearn_rust::Result<()> {
    if let Some(d) = norms {
        match kernel {
            Some(Kernel::Linear) => {}
            Some(Kernel::Polynomial {
                gamma,
                degree,
                coef0,
            }) => d.mapv_inplace(|v| (gamma * v + coef0).powi(degree as i32)),
            Some(Kernel::Sigmoid { gamma, coef0 }) => {
                d.mapv_inplace(|v| (gamma * v + coef0).tanh())
            }
            _ => return Err("unexpected norms for kernel"),
        }
    }
    Ok(())
}

#[pymethods]
impl KernelSvc {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    fn fit<'py>(
        py: Python<'py>,
        x: &Input,
        y: Classes<'_>,
        kernel: kernels::Options,
        solver: kernels::Solver,
        penalties: (f64, Y<'_>, Option<Y<'_>>),
        squared_norms: Option<Y<'_>>,
    ) -> PyResult<Fit<'py>> {
        let (c, factors, weights) = penalties;
        let cfg = SVC {
            c,
            class_weight: ClassWeight::Values(factors.as_array().to_vec()),
            options: kernels::solver_options(x, kernel, solver)?,
        };
        let y = y.as_array().to_owned();
        let w = weights.map(|v| v.as_array().to_owned());
        let mut diagonal = squared_norms.map(|a| a.as_array().to_owned());
        let model = py
            .detach(|| {
                kernel_diagonal(cfg.options.kernel, &mut diagonal)?;
                cfg.fit_with_weighted_reference_updates(
                    x.view(),
                    &y,
                    w.as_ref(),
                    solver.2,
                    diagonal.as_ref(),
                )
            })
            .map_err(invalid)?;
        parameters(py, model, &y)
    }

    #[staticmethod]
    fn nu<'py>(
        py: Python<'py>,
        x: &Input,
        y: Classes<'_>,
        kernel: kernels::Options,
        solver: kernels::Solver,
        mass: (f64, Option<Y<'_>>),
        squared_norms: Option<Y<'_>>,
    ) -> PyResult<Fit<'py>> {
        let (nu, weights) = mass;
        let cfg = NuSVC {
            nu,
            class_weight: ClassWeight::Uniform,
            options: kernels::solver_options(x, kernel, solver)?,
        };
        let y = y.as_array().to_owned();
        let w = weights.map(|v| v.as_array().to_owned());
        let mut diagonal = squared_norms.map(|a| a.as_array().to_owned());
        let model = py
            .detach(|| {
                kernel_diagonal(cfg.options.kernel, &mut diagonal)?;
                cfg.fit_with_reference_updates(
                    x.view(),
                    &y,
                    w.as_ref(),
                    solver.2,
                    diagonal.as_ref(),
                )
            })
            .map_err(invalid)?;
        parameters(py, model, &y)
    }

    fn decision_function<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        ovo: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let binary = self.0.classes.len() == 2;
        let scores = py
            .detach(|| {
                if !binary && ovo {
                    self.0.pairwise_decision_function(x.view()).map(|m| -m)
                } else {
                    self.0.decision_function(x.view())
                }
            })
            .map_err(invalid)?;
        if binary {
            Ok(scores
                .index_axis_move(Axis(1), 0)
                .into_pyarray(py)
                .into_any())
        } else {
            Ok(scores.into_pyarray(py).into_any())
        }
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        ties: bool,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let labels = py
            .detach(|| {
                if ties && self.0.classes.len() > 2 {
                    let votes = self.0.decision_function(x.view())?;
                    Ok(votes.map_axis(Axis(1), |row| {
                        (1..row.len()).fold(0, |a, b| if row[b] > row[a] { b } else { a })
                    }))
                } else {
                    self.0.predict(x.view())
                }
            })
            .map_err(invalid)?;
        Ok(labels.into_pyarray(py))
    }
}
