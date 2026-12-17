//! Keep the finite streaming path and its v1 `count` record. Only a sparse
//! or incomplete training batch needs the separate `counts` representation.
use super::{
    X,
    features::{MissingInput, Storage, output},
    invalid, state,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{
    Matrix, Result, Vector,
    preprocessing::{ObservedStandardScaler, StandardScaler},
};
use std::{borrow::Cow, sync::OnceLock};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
enum Moments {
    Complete(StandardScaler),
    Observed(ObservedStandardScaler),
}

// Diagnose only a rejected finite-path call. NaNs can be handled by the
// observed scaler, which also checks the remaining values for infinity.
fn needs_observed(x: &Matrix) -> Result<bool> {
    match x.iter().find(|v| !v.is_finite()) {
        Some(v) if v.is_infinite() => Err("X must not contain infinity"),
        first => Ok(first.is_some()),
    }
}

impl Moments {
    fn mean(&self) -> &Vector {
        match self {
            Self::Complete(fit) => fit.mean(),
            Self::Observed(fit) => fit.mean(),
        }
    }

    fn observed(&self) -> Cow<'_, ObservedStandardScaler> {
        match self {
            Self::Complete(fit) => Cow::Owned(fit.clone().into()),
            Self::Observed(fit) => Cow::Borrowed(fit),
        }
    }

    fn fit(batch: &Storage<true>) -> Result<Self> {
        match batch {
            Storage::Sparse(x) => ObservedStandardScaler::fit_sparse(x).map(Self::Observed),
            Storage::Dense(x) => match StandardScaler::fit(x) {
                Err(_) if needs_observed(x)? => ObservedStandardScaler::fit(x).map(Self::Observed),
                result => result.map(Self::Complete),
            },
        }
    }

    fn update(&mut self, batch: &Storage<true>) -> Result<()> {
        // Finite updates and in-place transforms validate before writing.
        // Only scan for missing readings if that path declined the input.
        if let (Self::Complete(fit), Storage::Dense(x)) = (&mut *self, batch) {
            let result = fit.partial_fit(x);
            if result.is_ok() || !needs_observed(x)? {
                return result;
            }
        }
        let add = |fit: &mut ObservedStandardScaler| match batch {
            Storage::Dense(x) => fit.partial_fit(x),
            Storage::Sparse(x) => fit.partial_fit_sparse(x),
        };
        match self {
            Self::Observed(fit) => add(fit),
            Self::Complete(fit) => {
                let mut promoted = fit.clone().into();
                add(&mut promoted)?;
                *self = Self::Observed(promoted);
                Ok(())
            }
        }
    }

    fn dense(&self, mut x: Matrix, center: bool, scale: bool, inverse: bool) -> Result<Matrix> {
        if let Self::Complete(fit) = self {
            let result = if inverse {
                fit.inverse_transform_inplace_with(&mut x, center, scale)
            } else {
                fit.transform_inplace_with(&mut x, center, scale)
            };
            if result.is_ok() || !needs_observed(&x)? {
                return result.map(|()| x);
            }
        }
        if inverse {
            self.observed().inverse_transform_with(&x, center, scale)
        } else {
            self.observed().transform_with(&x, center, scale)
        }
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub(super) struct Scale {
    moments: Moments,
    // Rounding a narrow query should not recompute every variance and
    // square root. Only the moments belong in the restart record.
    #[serde(skip)]
    divisors: OnceLock<Vector>,
}

impl From<Moments> for Scale {
    fn from(moments: Moments) -> Self {
        Self {
            moments,
            divisors: OnceLock::new(),
        }
    }
}

#[pymethods]
impl Scale {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self::from(self.moments.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(py: Python<'_>, x: &MissingInput) -> PyResult<Self> {
        py.detach(|| Moments::fit(&x.0))
            .map(Self::from)
            .map_err(invalid)
    }

    fn update(&mut self, py: Python<'_>, x: &MissingInput) -> PyResult<()> {
        py.detach(|| self.moments.update(&x.0)).map_err(invalid)?;
        self.divisors.take();
        Ok(())
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        with_mean: bool,
        with_std: bool,
        inverse: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        let out = py
            .detach(|| self.moments.dense(x, with_mean, with_std, inverse))
            .map_err(invalid)?;
        Ok(out.into_pyarray(py))
    }

    fn transform_sparse<'py>(
        &self,
        py: Python<'py>,
        x: &MissingInput,
        with_std: bool,
        inverse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Storage::Sparse(x) = &x.0 else {
            return Err(invalid("expected sparse input"));
        };
        let out = py
            .detach(|| {
                if x.shape().1 != self.moments.mean().len() {
                    return Err("feature count mismatch");
                }
                if !with_std {
                    Ok(x.clone())
                } else if inverse {
                    self.moments.observed().inverse_transform_sparse(x)
                } else {
                    self.moments.observed().transform_sparse(x)
                }
            })
            .map_err(invalid)?;
        output(py, out, true)
    }

    fn counts(&self) -> Vec<usize> {
        match &self.moments {
            Moments::Complete(fit) => vec![fit.count()],
            Moments::Observed(fit) => fit.counts().to_vec(),
        }
    }

    // Lower-precision queries need fresh copies of the fitted units before
    // rounding each operation. Avoid boxing a Python float per feature.
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.moments.mean().to_pyarray(py)
    }

    fn scale<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.divisors
            .get_or_init(|| match &self.moments {
                Moments::Complete(fit) => fit.scale(),
                Moments::Observed(fit) => fit.scale(),
            })
            .to_pyarray(py)
    }

    fn variance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        match &self.moments {
            Moments::Complete(fit) => fit.variance(),
            Moments::Observed(fit) => fit.variance(),
        }
        .into_pyarray(py)
    }
}
