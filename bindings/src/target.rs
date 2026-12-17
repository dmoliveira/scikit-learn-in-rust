use super::{Classes, X, Y, invalid, state};
use numpy::{IntoPyArray, PyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::preprocessing::{TargetEncoder, TargetMap, TargetType};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct TargetMeans(TargetMap);

type Fitted<'py> = (TargetMeans, Option<Bound<'py, PyArray2<f64>>>);

#[pymethods]
impl TargetMeans {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    fn fit<'py>(
        py: Python<'py>,
        x: X<'_>,
        y: Y<'_>,
        settings: (&str, Option<f64>, usize, bool, u32, bool),
        categories: Option<Vec<Vec<f64>>>,
        folds: Option<Classes<'_>>,
    ) -> PyResult<Fitted<'py>> {
        let (kind, smooth, cv, shuffle, seed, training) = settings;
        let target_type = match kind {
            "auto" => TargetType::Auto,
            "continuous" => TargetType::Continuous,
            "binary" => TargetType::Binary,
            "multiclass" => TargetType::Multiclass,
            _ => return Err(invalid("unknown target type")),
        };
        let cfg = TargetEncoder {
            categories,
            target_type,
            smooth,
            cv,
            shuffle,
            seed,
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let folds = folds.map(|f| f.as_array().to_owned());
        let (model, z) = py
            .detach(|| {
                if !training {
                    return cfg.fit(&x, &y).map(|m| (m, None));
                }
                let fit = match &folds {
                    Some(ids) => cfg.fit_transform_with_folds(&x, &y, ids),
                    None => cfg.fit_transform(&x, &y),
                };
                fit.map(|(m, z)| (m, Some(z)))
            })
            .map_err(invalid)?;
        Ok((Self(model), z.map(|a| a.into_pyarray(py))))
    }

    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let m = &self.0;
        let kind = match m.target_type() {
            TargetType::Continuous => "continuous",
            TargetType::Binary => "binary",
            TargetType::Multiclass => "multiclass",
            TargetType::Auto => unreachable!(),
        };
        out.set_item("target_type_", kind)?;
        if m.target_type() == TargetType::Multiclass {
            out.set_item("target_mean_", m.target_mean().to_pyarray(py))?;
        } else {
            out.set_item("target_mean_", m.target_mean()[0])?;
        }
        let tables = m
            .encodings()
            .iter()
            .flat_map(|a| a.columns())
            .map(|col| col.to_pyarray(py))
            .collect::<Vec<_>>();
        out.set_item("encodings_", tables)?;
        out.set_item(
            "categories_",
            m.categories()
                .iter()
                .map(|v| v.as_slice().to_pyarray(py))
                .collect::<Vec<_>>(),
        )?;
        out.set_item(
            "classes_",
            (!m.classes().is_empty()).then(|| m.classes().to_pyarray(py)),
        )?;
        Ok(out)
    }

    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        let z = py.detach(|| self.0.transform(&x)).map_err(invalid)?;
        Ok(z.into_pyarray(py))
    }
}
