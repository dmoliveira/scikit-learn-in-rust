//! The native C-SVC solver recovers a KKT interval even when every
//! support vector is at its class bound. Averaging their residuals does
//! not give a valid intercept in general.
use super::{SvmDecisionShape, X, invalid, native};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{Axis, Labels, Matrix};

#[pyclass(frozen)]
pub(super) struct WeightedSvc {
    model: native::SVCFit,
    shape: SvmDecisionShape,
    ties: bool,
}

pub(super) type Fit<'py> = (
    WeightedSvc,
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
);

pub(super) fn parameters<'py>(
    py: Python<'py>,
    model: native::SVCFit,
    y: &Labels,
    shape: SvmDecisionShape,
    ties: bool,
) -> PyResult<Fit<'py>> {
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
    Ok((
        WeightedSvc { model, shape, ties },
        support.into_pyarray(py),
        counts.into_pyarray(py),
        dual.into_pyarray(py),
        bias.into_pyarray(py),
    ))
}

#[pymethods]
impl WeightedSvc {
    fn decision_function<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array().to_owned();
        let binary = self.model.classes.len() == 2;
        let scores = py
            .detach(|| {
                if !binary && self.shape == SvmDecisionShape::Ovo {
                    self.model.pairwise_decision_function(&x).map(|m| -m)
                } else {
                    self.model.decision_function(&x)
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

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        if self.ties && self.shape == SvmDecisionShape::Ovo {
            return Err(invalid("break_ties must be False with 'ovo'"));
        }
        let x = x.as_array().to_owned();
        let labels = py
            .detach(|| {
                if self.ties && self.model.classes.len() > 2 {
                    let votes = self.model.decision_function(&x)?;
                    Ok(votes.map_axis(Axis(1), |row| {
                        (1..row.len()).fold(0, |a, b| if row[b] > row[a] { b } else { a })
                    }))
                } else {
                    self.model.predict(&x)
                }
            })
            .map_err(invalid)?;
        Ok(labels.into_pyarray(py))
    }
}
