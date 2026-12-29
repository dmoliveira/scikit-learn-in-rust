use super::{Classes, Y, features::Input, forest, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::ensemble::{
    BaggingClassifier, BaggingOptions, BaggingRegressor, FittedBaggingClassifier,
    FittedBaggingRegressor,
};

type Settings = (usize, Option<usize>, usize, bool, bool, u32, Option<f64>);

fn options(
    (n_estimators, rows, cols, bootstrap, bootstrap_features, random_state, fraction): Settings,
) -> (BaggingOptions, Option<f64>) {
    (
        BaggingOptions {
            n_estimators,
            max_samples: rows,
            max_features: Some(cols),
            bootstrap,
            bootstrap_features,
            random_state,
        },
        fraction,
    )
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Class(FittedBaggingClassifier),
    Number(FittedBaggingRegressor),
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Bagging(Model);

#[pymethods]
impl Bagging {
    #[staticmethod]
    #[pyo3(signature = (x, y, settings, w, oob_score=false))]
    fn classifier(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        settings: Settings,
        w: Option<Y<'_>>,
        oob_score: bool,
    ) -> PyResult<(Self, usize)> {
        let (options, fraction) = options(settings);
        let cfg = BaggingClassifier {
            options,
            ..Default::default()
        };
        let y = y.as_array().to_owned();
        let w = w.map(|a| a.as_array().to_owned());
        py.detach(|| {
            if oob_score {
                cfg.fit_with_oob(x.view(), &y, w.as_ref(), fraction)
            } else {
                cfg.fit_with_sampling(x.view(), &y, w.as_ref(), fraction)
            }
        })
        .map(|(fit, count)| (Self(Model::Class(fit)), count))
        .map_err(invalid)
    }

    #[staticmethod]
    #[pyo3(signature = (x, y, settings, w, oob_score=false))]
    fn regressor(
        py: Python<'_>,
        x: &Input,
        y: Y<'_>,
        settings: Settings,
        w: Option<Y<'_>>,
        oob_score: bool,
    ) -> PyResult<(Self, usize)> {
        let (options, fraction) = options(settings);
        let cfg = BaggingRegressor {
            options,
            ..Default::default()
        };
        let y = y.as_array().to_owned();
        let w = w.map(|a| a.as_array().to_owned());
        py.detach(|| {
            if oob_score {
                cfg.fit_with_oob(x.view(), &y, w.as_ref(), fraction)
            } else {
                cfg.fit_with_sampling(x.view(), &y, w.as_ref(), fraction)
            }
        })
        .map(|(fit, count)| (Self(Model::Number(fit)), count))
        .map_err(invalid)
    }

    fn oob<'py>(&self, py: Python<'py>) -> Option<forest::Oob<'py>> {
        let held = match &self.0 {
            Model::Class(m) => m.out_of_bag.as_ref(),
            Model::Number(m) => m.out_of_bag.as_ref(),
        };
        held.map(|o| forest::oob_arrays(py, o))
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        Ok(match &self.0 {
            Model::Class(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Number(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
        })
    }

    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Class(m) = &self.0 else {
            return Err(invalid("expected a classifier"));
        };
        Ok(py
            .detach(|| m.predict_proba(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn subsets<'py>(&self, py: Python<'py>) -> Vec<Option<Bound<'py, PyArray1<usize>>>> {
        let indices = |ids: Option<&[usize]>| ids.map(|a| a.to_vec().into_pyarray(py));
        match &self.0 {
            Model::Class(m) => m.feature_subsets().map(indices).collect(),
            Model::Number(m) => m.feature_subsets().map(indices).collect(),
        }
    }

    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }
}
