use super::{Classes, RandomState, Y, features::Input, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{
    Labels, Vector,
    csr::Features,
    neural_network::{
        Activation, Layer, MLPClassifier, MLPRegressor, MlpClassifierFit, MlpOptions,
        MlpRegressorFit, MlpSchedule, MlpSolver, MlpTraining,
    },
};

type Options<'a> = (
    Vec<usize>,
    &'a str,
    f64,
    f64,
    usize,
    usize,
    f64,
    usize,
    bool,
    RandomState<'a>,
);
type Solver<'a> = (&'a str, &'a str, f64, f64, bool, f64, f64, f64, Option<f64>);

fn settings(
    (
        sizes,
        activation,
        alpha,
        learning_rate,
        batch_size,
        max_iter,
        tol,
        n_iter_no_change,
        shuffle,
        seed,
    ): Options<'_>,
    (solver, schedule, power, momentum, nesterov, beta_1, beta_2, epsilon, validation_fraction): Solver<'_>,
    x: &Input,
    target: &Target,
    weights: Option<&Vector>,
    fitted: Option<&[Layer]>,
) -> PyResult<(MlpOptions, MlpTraining)> {
    let activation = match activation {
        "identity" => Activation::Identity,
        "relu" => Activation::Relu,
        "tanh" => Activation::Tanh,
        "logistic" => Activation::Logistic,
        _ => return Err(invalid("unknown MLP activation")),
    };
    let schedule = match schedule {
        "constant" => MlpSchedule::Constant,
        "invscaling" => MlpSchedule::InverseScaling(power),
        "adaptive" => MlpSchedule::Adaptive,
        _ => return Err(invalid("unknown MLP learning rate schedule")),
    };
    let solver = match solver {
        "sgd" => MlpSolver::Sgd {
            momentum,
            nesterov,
            schedule,
        },
        "adam" => MlpSolver::Adam {
            beta_1,
            beta_2,
            epsilon,
        },
        _ => return Err(invalid("expected solver='sgd' or 'adam'")),
    };
    let mut options = MlpOptions {
        hidden_layer_sizes: sizes,
        activation,
        alpha,
        learning_rate,
        batch_size,
        max_iter,
        tol: Some(tol),
        n_iter_no_change,
        shuffle,
        seed: 0,
    };
    let training = MlpTraining {
        solver,
        validation_fraction,
        binary_logit: true,
    };
    options.seed = match seed {
        RandomState::Integer(seed) => seed,
        RandomState::Stream(stream) => {
            options.validate().map_err(invalid)?;
            training.validate().map_err(invalid)?;
            // Integer seeds need no extra scan. For a live stream, check
            // the same owned values that training will use before drawing.
            let (rows, width) = x.view().shape();
            if let Some(layers) = fitted
                && !layers
                    .iter()
                    .map(|l| l.weights.nrows())
                    .eq(std::iter::once(width).chain(options.hidden_layer_sizes.iter().copied()))
            {
                return Err(invalid(
                    "changing MLP input or layer sizes requires a new fit",
                ));
            }
            if let Features::Dense(values) = x.view()
                && values.iter().any(|v| !v.is_finite())
            {
                return Err(invalid("X must be finite"));
            }
            match target {
                Target::Values(y) if y.len() != rows || y.iter().any(|v| !v.is_finite()) => {
                    return Err(invalid("expected one finite target per sample"));
                }
                Target::Classes(y, _) if y.len() != rows => {
                    return Err(invalid("expected one label per sample"));
                }
                _ => {}
            }
            if let Some(w) = weights {
                if w.len() != rows || w.iter().any(|v| !v.is_finite()) {
                    return Err(invalid("expected one finite weight per sample"));
                }
                if w.iter().all(|&v| v == 0.) {
                    return Err(invalid("sample weights must not all be zero"));
                }
                if !w.sum().is_finite() {
                    return Err(invalid("sample weight overflow"));
                }
            }
            stream
                .call_method1("randint", (0, 1u64 << 32, stream.py().None(), "int64"))?
                .extract()?
        }
    };
    Ok((options, training))
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Classifier(MlpClassifierFit),
    Regressor(MlpRegressorFit),
}

enum Target {
    Classes(Labels, usize),
    Values(Vector),
}

fn target(y: &Bound<'_, PyAny>, classes: Option<usize>) -> PyResult<Target> {
    Ok(if let Some(k) = classes {
        Target::Classes(y.extract::<Classes<'_>>()?.as_array().to_owned(), k)
    } else {
        Target::Values(y.extract::<Y<'_>>()?.as_array().to_owned())
    })
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(try_from = "Model")]
pub struct Mlp(Model);

impl TryFrom<Model> for Mlp {
    type Error = &'static str;

    fn try_from(model: Model) -> Result<Self, Self::Error> {
        // Python owns the labels; the native classifier indexes that array.
        if let Model::Classifier(fit) = &model
            && !fit.classes().iter().copied().eq(0..fit.classes().len())
        {
            return Err("invalid MLP class indices");
        }
        Ok(Self(model))
    }
}

impl Mlp {
    fn layers(&self) -> &[Layer] {
        match &self.0 {
            Model::Classifier(fit) => fit.layers(),
            Model::Regressor(fit) => fit.layers(),
        }
    }
}

#[pymethods]
impl Mlp {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: &Bound<'_, PyAny>,
        classes: Option<usize>,
        weights: Option<Y<'_>>,
        options: Options<'_>,
        solver: Solver<'_>,
    ) -> PyResult<Self> {
        let y = target(y, classes)?;
        let w = weights.map(|w| w.as_array().to_owned());
        let (options, training) = settings(options, solver, x, &y, w.as_ref(), None)?;
        py.detach(|| match y {
            Target::Classes(y, k) => MLPClassifier { options }
                .fit_with_classes(
                    x.view(),
                    &y,
                    &(0..k).collect::<Vec<_>>(),
                    w.as_ref(),
                    training,
                )
                .map(Model::Classifier),
            Target::Values(y) => MLPRegressor { options }
                .fit_with_training(x.view(), &y, w.as_ref(), training)
                .map(Model::Regressor),
        })
        .map(Self)
        .map_err(invalid)
    }

    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        py: Python<'_>,
        x: &Input,
        y: &Bound<'_, PyAny>,
        weights: Option<Y<'_>>,
        options: Options<'_>,
        solver: Solver<'_>,
        partial: bool,
    ) -> PyResult<usize> {
        // The Python loss curve is an editable report. Count the native
        // prefix under the same borrow as the update, without copying it.
        let (classes, previous) = match &self.0 {
            Model::Classifier(fit) => (Some(fit.classes().len()), fit.loss_curve().len()),
            Model::Regressor(fit) => (None, fit.loss_curve().len()),
        };
        let y = target(y, classes)?;
        let w = weights.map(|w| w.as_array().to_owned());
        let (options, training) =
            settings(options, solver, x, &y, w.as_ref(), Some(self.layers()))?;
        py.detach(|| match (&mut self.0, y) {
            (Model::Classifier(fit), Target::Classes(y, _)) => {
                if partial {
                    fit.partial_fit(x.view(), &y, w.as_ref(), &options)
                } else {
                    fit.refit(x.view(), &y, w.as_ref(), &options, training)
                }
            }
            (Model::Regressor(fit), Target::Values(y)) => {
                if partial {
                    fit.partial_fit(x.view(), &y, w.as_ref(), &options)
                } else {
                    fit.refit(x.view(), &y, w.as_ref(), &options, training)
                }
            }
            _ => Err("incompatible MLP response"),
        })
        .map_err(invalid)?;
        Ok(previous)
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        match &self.0 {
            Model::Classifier(fit) => Ok(py
                .detach(|| fit.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any()),
            Model::Regressor(fit) => Ok(py
                .detach(|| fit.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any()),
        }
    }

    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Classifier(fit) = &self.0 else {
            return Err(invalid("probabilities require an MLP classifier"));
        };
        Ok(py
            .detach(|| fit.predict_proba(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn history(&self) -> (Vec<f64>, Vec<f64>, usize) {
        match &self.0 {
            Model::Classifier(fit) => (
                fit.loss_curve().to_vec(),
                fit.validation_scores().to_vec(),
                fit.samples_seen(),
            ),
            Model::Regressor(fit) => (
                fit.loss_curve().to_vec(),
                fit.validation_scores().to_vec(),
                fit.samples_seen(),
            ),
        }
    }

    #[getter]
    fn coefs<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray2<f64>>> {
        self.layers()
            .iter()
            .map(|l| l.weights.to_pyarray(py))
            .collect()
    }

    #[getter]
    fn intercepts<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray1<f64>>> {
        self.layers()
            .iter()
            .map(|l| l.biases.to_pyarray(py))
            .collect()
    }
}
