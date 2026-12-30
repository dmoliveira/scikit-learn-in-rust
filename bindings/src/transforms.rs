use super::{
    X,
    features::{Input, MissingInput, Storage, output, sparse_output},
    invalid, state,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{
    feature_selection::{VarianceMask, VarianceThreshold},
    impute::{
        ChainedImputation, Imputation, ImputationOrder, IterativeImputer, KNNImputer,
        MissingIndicator, NeighborImputation, SimpleImputer, Strategy,
    },
};

fn strategy(name: &str, fill: f64) -> PyResult<Strategy> {
    match name {
        "mean" => Ok(Strategy::Mean),
        "median" => Ok(Strategy::Median),
        "most_frequent" => Ok(Strategy::MostFrequent),
        "constant" => Ok(Strategy::Constant(fill)),
        _ => Err(invalid(
            "expected 'mean', 'median', 'most_frequent' or 'constant'",
        )),
    }
}

type OutputColumns<'py> = (Bound<'py, PyArray1<usize>>, Bound<'py, PyArray1<usize>>);

fn columns<'py>(py: Python<'py>, values: &[usize], flags: &[usize]) -> OutputColumns<'py> {
    (values.to_pyarray(py), flags.to_pyarray(py))
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Impute(Imputation);
#[pymethods]
impl Impute {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, name, keep_empty_features, add_indicator=false, marker=f64::NAN, fill_value=0.))]
    fn new(
        py: Python<'_>,
        x: &MissingInput,
        name: &str,
        keep_empty_features: bool,
        add_indicator: bool,
        marker: f64,
        fill_value: f64,
    ) -> PyResult<Self> {
        let rule = SimpleImputer {
            strategy: strategy(name, fill_value)?,
            keep_empty_features,
        };
        py.detach(|| match &x.0 {
            Storage::Dense(x) => rule.fit_with_marker(x, marker, add_indicator),
            Storage::Sparse(x) => rule.fit_sparse_with_marker(x, marker, add_indicator),
        })
        .map(Self)
        .map_err(invalid)
    }
    fn statistics(&self) -> Vec<f64> {
        self.0.statistics().to_vec()
    }
    fn indicator(&self) -> Option<Indicator> {
        self.0.indicator().cloned().map(Indicator)
    }
    fn output_columns<'py>(&self, py: Python<'py>) -> OutputColumns<'py> {
        columns(py, self.0.retained_features(), self.0.indicator_features())
    }
    fn transform<'py>(&self, py: Python<'py>, x: &MissingInput) -> PyResult<Bound<'py, PyAny>> {
        match &x.0 {
            Storage::Dense(x) => {
                let z = py.detach(|| self.0.transform(x)).map_err(invalid)?;
                Ok(z.into_pyarray(py).into_any())
            }
            Storage::Sparse(x) => {
                let width = self.0.retained_features().len() + self.0.indicator_features().len();
                let parts = py.detach(|| self.0.sparse_parts(x)).map_err(invalid)?;
                sparse_output(py, (x.shape().0, width), parts)
            }
        }
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Chain(ChainedImputation);

#[pymethods]
impl Chain {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, initial, order, settings, bounds, flags, marker=f64::NAN, fill_value=0.))]
    fn fit<'py>(
        py: Python<'py>,
        x: X<'_>,
        initial: &str,
        order: &str,
        settings: (usize, f64, Option<usize>, u32),
        bounds: (f64, f64),
        flags: (bool, bool, bool),
        marker: f64,
        fill_value: f64,
    ) -> PyResult<(Self, Bound<'py, PyArray2<f64>>)> {
        let (max_iter, tol, n_nearest_features, seed) = settings;
        let (min_value, max_value) = bounds;
        let (skip_complete, keep_empty_features, add_indicator) = flags;
        let order = match order {
            "ascending" => ImputationOrder::Ascending,
            "descending" => ImputationOrder::Descending,
            "roman" => ImputationOrder::LeftToRight,
            "arabic" => ImputationOrder::RightToLeft,
            "random" => ImputationOrder::Random,
            _ => return Err(invalid("unknown imputation order")),
        };
        let cfg = IterativeImputer {
            initial_strategy: strategy(initial, fill_value)?,
            max_iter,
            tol,
            n_nearest_features,
            seed,
            min_value,
            max_value,
            skip_complete,
            keep_empty_features,
            add_indicator,
            order,
        };
        let x = x.as_array().to_owned();
        let (model, filled) = py
            .detach(|| cfg.fit_transform_with_marker(&x, marker))
            .map_err(invalid)?;
        Ok((Self(model), filled.into_pyarray(py)))
    }
    fn diagnostics(&self) -> (usize, bool, usize, Vec<f64>) {
        (
            self.0.n_iter,
            self.0.converged,
            self.0.sequence().len(),
            self.0.initial_statistics().to_vec(),
        )
    }
    fn indicator(&self) -> Option<Indicator> {
        self.0.indicator().cloned().map(Indicator)
    }
    fn output_columns<'py>(&self, py: Python<'py>) -> OutputColumns<'py> {
        columns(py, self.0.retained_features(), self.0.indicator_features())
    }
    fn steps(&self) -> Vec<(usize, Vec<usize>, super::Linear)> {
        self.0
            .sequence()
            .iter()
            .map(|s| {
                (
                    s.feature,
                    s.predictors.clone(),
                    super::Linear(s.model.clone()),
                )
            })
            .collect()
    }
    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.transform(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct NeighborFill(NeighborImputation);

#[pymethods]
impl NeighborFill {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, n_neighbors, weights, keep_empty_features, add_indicator, marker=f64::NAN))]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_neighbors: usize,
        weights: &str,
        keep_empty_features: bool,
        add_indicator: bool,
        marker: f64,
    ) -> PyResult<Self> {
        let cfg = KNNImputer {
            n_neighbors,
            weights: super::neighbors::weighting(weights)?,
            keep_empty_features,
            add_indicator,
        };
        let x = x.as_array().to_owned();
        py.detach(|| cfg.fit_owned_with_marker(x, marker))
            .map(Self)
            .map_err(invalid)
    }
    fn indicator(&self) -> Option<Indicator> {
        self.0.indicator().cloned().map(Indicator)
    }
    fn output_columns<'py>(&self, py: Python<'py>) -> OutputColumns<'py> {
        columns(py, self.0.retained_features(), self.0.indicator_features())
    }
    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.transform(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Indicator(MissingIndicator);

#[pymethods]
impl Indicator {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, all, strict, marker=f64::NAN))]
    fn new(
        py: Python<'_>,
        x: &MissingInput,
        all: bool,
        strict: bool,
        marker: f64,
    ) -> PyResult<Self> {
        py.detach(|| match &x.0 {
            Storage::Dense(x) => MissingIndicator::fit_with_marker(x, marker, all, strict),
            Storage::Sparse(x) => MissingIndicator::fit_sparse_with_marker(x, marker, all, strict),
        })
        .map(Self)
        .map_err(invalid)
    }
    fn features(&self) -> Vec<usize> {
        self.0.features().to_vec()
    }
    fn output_columns<'py>(&self, py: Python<'py>) -> OutputColumns<'py> {
        columns(py, &[], self.0.features())
    }
    fn transform<'py>(&self, py: Python<'py>, x: &MissingInput) -> PyResult<Bound<'py, PyAny>> {
        match &x.0 {
            Storage::Dense(x) => {
                let flags = py
                    .detach(|| self.0.transform(x).map(|z| z.mapv(|v| v != 0.)))
                    .map_err(invalid)?;
                Ok(flags.into_pyarray(py).into_any())
            }
            Storage::Sparse(x) => {
                let shape = (x.shape().0, self.0.features().len());
                let parts = py
                    .detach(|| {
                        self.0.sparse_parts(x).map(|(offsets, indices, values)| {
                            (offsets, indices, vec![true; values.len()])
                        })
                    })
                    .map_err(invalid)?;
                sparse_output(py, shape, parts)
            }
        }
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Variance(VarianceMask);
#[pymethods]
impl Variance {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(py: Python<'_>, x: &MissingInput, threshold: f64) -> PyResult<Self> {
        let rule = VarianceThreshold(threshold);
        py.detach(|| match &x.0 {
            Storage::Dense(x) => rule.fit(x),
            Storage::Sparse(x) => rule.fit_sparse(x),
        })
        .map(Self)
        .map_err(invalid)
    }
    fn variances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.variances().to_pyarray(py)
    }
    fn indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        self.0.indices().to_pyarray(py)
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &MissingInput,
        inverse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        match &x.0 {
            Storage::Dense(x) => {
                let z = py
                    .detach(|| {
                        if inverse {
                            self.0.inverse_transform(x)
                        } else {
                            self.0.transform(x)
                        }
                    })
                    .map_err(invalid)?;
                Ok(z.into_pyarray(py).into_any())
            }
            Storage::Sparse(x) => {
                let z = py
                    .detach(|| {
                        if inverse {
                            self.0.inverse_transform_sparse(x)
                        } else {
                            self.0.transform_sparse(x)
                        }
                    })
                    .map_err(invalid)?;
                output(py, z, true)
            }
        }
    }
}
use sklearn_rust::preprocessing::{
    Binarizer, MaxAbsScaler, MinMaxScaler, Norm, Normalizer, RobustOptions, RobustScaler,
};

#[derive(FromPyObject)]
pub enum Rows<'py> {
    Dense(X<'py>),
    Compressed(PyRef<'py, Input>),
}

#[pyfunction]
pub fn row_transform<'py>(
    py: Python<'py>,
    x: Rows<'_>,
    mode: &str,
    threshold: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let normalize = match mode {
        "binary" => None,
        "l1" => Some(Normalizer(Norm::L1)),
        "l2" => Some(Normalizer(Norm::L2)),
        "max" => Some(Normalizer(Norm::Max)),
        _ => return Err(invalid("invalid norm")),
    };
    match x {
        Rows::Dense(x) => {
            let mut out = x.as_array().to_owned();
            py.detach(|| match normalize {
                Some(rule) => rule.transform_inplace(&mut out),
                None => Binarizer(threshold).transform_inplace(&mut out),
            })
            .map_err(|reason| match reason {
                "X must be finite" => invalid("X must be finite (no NaN or infinity)"),
                _ => invalid(reason),
            })?;
            Ok(out.into_pyarray(py).into_any())
        }
        Rows::Compressed(x) => {
            let Storage::Sparse(rows) = &x.0 else {
                return Err(invalid("expected compressed rows"));
            };
            let out = py
                .detach(|| match normalize {
                    Some(rule) => Ok(rule.transform_sparse(rows)),
                    None => Binarizer(threshold).transform_sparse(rows),
                })
                .map_err(invalid)?;
            output(py, out, true)
        }
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Scaler(Kind);

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Kind {
    Range(MinMaxScaler),
    MaxAbs(MaxAbsScaler),
    Robust(RobustScaler),
}

const DENSE_ONLY: &str = "MinMaxScaler does not accept sparse input";

#[pymethods]
impl Scaler {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, kind, feature_range=(0., 1.)))]
    fn new(
        py: Python<'_>,
        x: &MissingInput,
        kind: &str,
        feature_range: (f64, f64),
    ) -> PyResult<Self> {
        py.detach(|| match (kind, &x.0) {
            ("max_abs", Storage::Dense(x)) => MaxAbsScaler::fit(x).map(Kind::MaxAbs),
            ("max_abs", Storage::Sparse(x)) => MaxAbsScaler::fit_sparse(x).map(Kind::MaxAbs),
            ("range", Storage::Dense(x)) => {
                MinMaxScaler::fit_with_range(x, feature_range).map(Kind::Range)
            }
            ("robust", Storage::Dense(x)) => RobustScaler::fit(x).map(Kind::Robust),
            ("robust", Storage::Sparse(_)) => Err("cannot center sparse matrices"),
            ("range", Storage::Sparse(_)) => Err(DENSE_ONLY),
            _ => Err("unknown scaler"),
        })
        .map(Self)
        .map_err(invalid)
    }

    /// Sparse training data arrives as CSR of the transpose, one feature per row.
    #[staticmethod]
    fn robust(
        py: Python<'_>,
        x: &MissingInput,
        with_centering: bool,
        with_scaling: bool,
        quantile_range: (f64, f64),
        unit_variance: bool,
        itemsize: usize,
    ) -> PyResult<Self> {
        let round: fn(f64) -> f64 = match itemsize {
            2 => |v| half::f16::from_f64(v).to_f64(),
            4 => |v| f64::from(v as f32),
            8 => std::convert::identity,
            _ => return Err(invalid("expected a floating-point input precision")),
        };
        let options = RobustOptions {
            with_centering,
            with_scaling,
            quantile_range,
            unit_variance,
        };
        py.detach(|| match &x.0 {
            Storage::Dense(x) => options.fit_with_rounding(x, round),
            Storage::Sparse(columns) => options.fit_sparse_columns_with_rounding(columns, round),
        })
        .map(|model| Self(Kind::Robust(model)))
        .map_err(invalid)
    }

    #[pyo3(signature = (x, feature_range=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        x: &MissingInput,
        feature_range: Option<(f64, f64)>,
    ) -> PyResult<()> {
        py.detach(|| match (&mut self.0, &x.0) {
            (Kind::MaxAbs(m), Storage::Dense(x)) => m.partial_fit(x),
            (Kind::MaxAbs(m), Storage::Sparse(x)) => m.partial_fit_sparse(x),
            (Kind::Range(m), Storage::Dense(x)) => {
                m.partial_fit_with_range(x, feature_range.unwrap_or(m.feature_range()))
            }
            (Kind::Range(_), Storage::Sparse(_)) => Err(DENSE_ONLY),
            (Kind::Robust(_), _) => Err("robust scaling requires a complete training set"),
        })
        .map_err(invalid)
    }

    fn stats(&self) -> Vec<Vec<f64>> {
        match &self.0 {
            Kind::Range(m) => vec![
                m.data_min().to_vec(),
                m.data_max().to_vec(),
                m.scale().to_vec(),
                m.offset().to_vec(),
            ],
            Kind::MaxAbs(m) => vec![m.max_abs().to_vec(), m.scale().to_vec()],
            Kind::Robust(m) => vec![m.center().to_vec(), m.scale().to_vec()],
        }
    }

    #[pyo3(signature = (x, inverse, clip=false, feature_range=(0., 1.), *, columns=false))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &MissingInput,
        inverse: bool,
        clip: bool,
        feature_range: (f64, f64),
        columns: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        match &x.0 {
            Storage::Dense(x) => {
                let z = py
                    .detach(|| match (&self.0, inverse) {
                        (Kind::Range(m), false) => {
                            m.transform_with(x, clip.then_some(feature_range))
                        }
                        (Kind::Range(m), true) => m.inverse_transform(x),
                        (Kind::MaxAbs(m), false) => m.transform_with(x, clip),
                        (Kind::MaxAbs(m), true) => m.inverse_transform(x),
                        (Kind::Robust(m), false) => m.transform(x),
                        (Kind::Robust(m), true) => m.inverse_transform(x),
                    })
                    .map_err(invalid)?;
                Ok(z.into_pyarray(py).into_any())
            }
            Storage::Sparse(x) => {
                let z = py
                    .detach(|| match (&self.0, inverse) {
                        (Kind::MaxAbs(m), false) => m.transform_sparse_with(x, clip),
                        (Kind::MaxAbs(m), true) => m.inverse_transform_sparse(x),
                        (Kind::Robust(m), _) if columns => m.scale_sparse_columns(x, inverse),
                        (Kind::Robust(m), false) => m.transform_sparse(x),
                        (Kind::Robust(m), true) => m.inverse_transform_sparse(x),
                        (Kind::Range(_), _) => Err(DENSE_ONLY),
                    })
                    .map_err(invalid)?;
                output(py, z, true)
            }
        }
    }
}
