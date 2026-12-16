use super::{
    Y,
    features::{Input, output},
    invalid, state,
};
use numpy::{IntoPyArray, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    csr::Features,
    preprocessing::{
        PowerMap, PowerMethod, PowerTransformer, QuantileMap, QuantileOutput, QuantileTransformer,
    },
};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Marginals(Map);

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Map {
    Ranks(QuantileMap),
    Powers(PowerMap),
}

#[pymethods]
impl Marginals {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    fn quantile(
        py: Python<'_>,
        x: &Input,
        settings: (usize, &str, bool, Option<usize>, u32),
        weight: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (n_quantiles, name, ignore_implicit_zeros, subsample, seed) = settings;
        let output_distribution = match name {
            "normal" => QuantileOutput::Normal,
            "uniform" => QuantileOutput::Uniform,
            _ => return Err(invalid("expected uniform or normal output")),
        };
        let cfg = QuantileTransformer {
            n_quantiles,
            output_distribution,
            ignore_implicit_zeros,
            subsample,
            seed,
        };
        let weight = weight.map(|w| w.as_array().to_owned());
        py.detach(|| match (x.view(), weight.as_ref()) {
            (x, None) => cfg.fit(x),
            (Features::Dense(x), Some(w)) => cfg.fit_with_sample_weight(x, w),
            (Features::Sparse(_), Some(_)) => Err("sample weights require dense quantile input"),
        })
        .map(Map::Ranks)
        .map(Self)
        .map_err(invalid)
    }

    #[staticmethod]
    fn power(py: Python<'_>, x: &Input, name: &str, standardize: bool) -> PyResult<Self> {
        let method = match name {
            "box-cox" => PowerMethod::BoxCox,
            "yeo-johnson" => PowerMethod::YeoJohnson,
            _ => return Err(invalid("expected box-cox or yeo-johnson")),
        };
        let Features::Dense(x) = x.view() else {
            return Err(invalid("power transformations require dense data"));
        };
        py.detach(|| {
            PowerTransformer {
                method,
                standardize,
            }
            .fit(x)
        })
        .map(Map::Powers)
        .map(Self)
        .map_err(invalid)
    }

    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        match &self.0 {
            Map::Powers(m) => out.set_item("lambdas_", m.lambdas().to_pyarray(py))?,
            Map::Ranks(m) => {
                out.set_item("n_quantiles_", m.references().len())?;
                out.set_item("quantiles_", m.quantiles().to_pyarray(py))?;
                out.set_item("references_", m.references().to_pyarray(py))?;
            }
        }
        Ok(out)
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        inverse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        match x.view() {
            Features::Dense(x) => {
                let z = py
                    .detach(|| match (&self.0, inverse) {
                        (Map::Powers(m), false) => m.transform(x),
                        (Map::Powers(m), true) => m.inverse_transform(x),
                        (Map::Ranks(m), false) => m.transform(x),
                        (Map::Ranks(m), true) => m.inverse_transform(x),
                    })
                    .map_err(invalid)?;
                Ok(z.into_pyarray(py).into_any())
            }
            Features::Sparse(x) => {
                let Map::Ranks(m) = &self.0 else {
                    return Err(invalid("power transformations require dense data"));
                };
                let z = py
                    .detach(|| {
                        if inverse {
                            m.inverse_transform_sparse(x)
                        } else {
                            m.transform_sparse(x)
                        }
                    })
                    .map_err(invalid)?;
                output(py, z, true)
            }
        }
    }
}
