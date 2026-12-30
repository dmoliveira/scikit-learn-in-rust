use super::{X, Y, invalid, state};
use numpy::{IntoPyArray, PyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::cross_decomposition::{
    CCA, CrossSvd, PLSCanonical, PLSRegression, PLSSVD, PlsAlgorithm, PlsModel, PlsOptions,
};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Projection {
    Direct(Box<CrossSvd>),
    Deflated(Box<PlsModel>),
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Paired(Projection);

impl Paired {
    fn model(&self) -> PyResult<&PlsModel> {
        match &self.0 {
            Projection::Deflated(m) => Ok(m),
            Projection::Direct(_) => Err(invalid("PLSSVD only supports projection")),
        }
    }
}

#[pymethods]
impl Paired {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: X<'_>,
        kind: &str,
        settings: (usize, bool, usize, f64),
        algorithm: &str,
    ) -> PyResult<Self> {
        let (n_components, scale, max_iter, tol) = settings;
        let options = PlsOptions {
            n_components,
            scale,
            max_iter,
            tol,
        };
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| {
            let fit = match kind {
                "svd" => {
                    let m = PLSSVD {
                        n_components,
                        scale,
                    }
                    .fit(&x, &y)?;
                    return Ok(Self(Projection::Direct(Box::new(m))));
                }
                "regression" => PLSRegression { options }.fit(&x, &y)?,
                "cca" => CCA { options }.fit(&x, &y)?,
                "canonical" => {
                    let algorithm = match algorithm {
                        "nipals" => PlsAlgorithm::Nipals,
                        "svd" => PlsAlgorithm::Svd,
                        _ => return Err("expected nipals or svd"),
                    };
                    PLSCanonical { options, algorithm }.fit(&x, &y)?
                }
                _ => return Err("unknown paired estimator"),
            };
            Ok(Self(Projection::Deflated(Box::new(fit))))
        })
        .map_err(invalid)
    }
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let (x, y, wx, wy) = match &self.0 {
            Projection::Direct(m) => (&m.x, &m.y, &m.x_weights, &m.y_weights),
            Projection::Deflated(m) => {
                for (name, block) in [("x", &m.x), ("y", &m.y)] {
                    out.set_item(format!("{name}_loadings_"), block.loadings.to_pyarray(py))?;
                    out.set_item(format!("{name}_rotations_"), block.rotations.to_pyarray(py))?;
                }
                out.set_item("n_iter_", &m.iterations)?;
                (&m.x.scaling, &m.y.scaling, &m.x.weights, &m.y.weights)
            }
        };
        for (prefix, block, weights) in [("x", x, wx), ("y", y, wy)] {
            out.set_item(format!("_{prefix}_mean"), block.mean.to_pyarray(py))?;
            out.set_item(format!("_{prefix}_std"), block.scale.to_pyarray(py))?;
            out.set_item(format!("{prefix}_weights_"), weights.to_pyarray(py))?;
        }
        Ok(out)
    }
    fn scores<'py>(&self, py: Python<'py>, targets: bool) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.model()?;
        Ok(if targets { &m.y } else { &m.x }.scores.to_pyarray(py))
    }
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.model()?;
        Ok(py.detach(|| m.coefficients()).into_pyarray(py))
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        a: X<'_>,
        targets: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let a = a.as_array().to_owned();
        let z = py
            .detach(|| match &self.0 {
                Projection::Direct(m) if targets => m.transform_targets(&a),
                Projection::Direct(m) => m.transform(&a),
                Projection::Deflated(m) if targets => m.y.transform(&a),
                Projection::Deflated(m) => m.transform(&a),
            })
            .map_err(invalid)?;
        Ok(z.into_pyarray(py))
    }
    fn inverse<'py>(
        &self,
        py: Python<'py>,
        z: X<'_>,
        targets: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.model()?;
        let block = if targets { &m.y } else { &m.x };
        let z = z.as_array().to_owned();
        Ok(py
            .detach(|| block.inverse_transform(&z))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.model()?;
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| m.predict(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    #[pyo3(signature = (x, y, sample_weight=None))]
    fn score(
        &self,
        py: Python<'_>,
        x: X<'_>,
        y: X<'_>,
        sample_weight: Option<Y<'_>>,
    ) -> PyResult<f64> {
        let m = self.model()?;
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        let w = sample_weight.map(|w| w.as_array().to_owned());
        py.detach(|| match w {
            Some(w) => m.score_with_sample_weight(&x, &y, &w),
            None => m.score(&x, &y),
        })
        .map_err(invalid)
    }
}
