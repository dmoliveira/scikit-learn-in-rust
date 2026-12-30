use super::{Classes, X, Y, features::Input, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{
    Array2, Labels, Matrix, Vector,
    neural_network::{
        Activation, Layer, MLPClassifier, MLPRegressor, MlpClassifierFit, MlpMultiRegressorFit,
        MlpMultilabelFit, MlpOptions, MlpRegressorFit, MlpSchedule, MlpSolver, MlpTraining,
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
    u32,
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
    Ok((
        MlpOptions {
            hidden_layer_sizes: sizes,
            activation,
            alpha,
            learning_rate,
            batch_size,
            max_iter,
            tol: Some(tol),
            n_iter_no_change,
            shuffle,
            seed,
        },
        MlpTraining {
            solver,
            validation_fraction,
            binary_logit: true,
        },
    ))
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Classifier(MlpClassifierFit),
    Regressor(MlpRegressorFit),
    Multilabel(MlpMultilabelFit),
    Multiple(MlpMultiRegressorFit),
}

enum Target {
    Classes(Labels, usize),
    Values(Vector),
    Indicators(Array2<usize>),
    Responses(Matrix),
}

fn target(y: &Bound<'_, PyAny>, classes: Option<usize>) -> PyResult<Target> {
    Ok(if let Some(k) = classes {
        if let Ok(labels) = y.extract::<PyReadonlyArray2<'_, usize>>() {
            if labels.as_array().ncols() != k {
                return Err(invalid("expected one class per indicator column"));
            }
            Target::Indicators(labels.as_array().to_owned())
        } else {
            Target::Classes(y.extract::<Classes<'_>>()?.as_array().to_owned(), k)
        }
    } else if let Ok(values) = y.extract::<X<'_>>() {
        Target::Responses(values.as_array().to_owned())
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
    fn state(&self) -> (&[Layer], &[f64], &[f64], usize) {
        macro_rules! state {
            ($fit:ident) => {
                (
                    $fit.layers(),
                    $fit.loss_curve(),
                    $fit.validation_scores(),
                    $fit.samples_seen(),
                )
            };
        }
        match &self.0 {
            Model::Classifier(fit) => state!(fit),
            Model::Regressor(fit) => state!(fit),
            Model::Multilabel(fit) => state!(fit),
            Model::Multiple(fit) => state!(fit),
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
        let (options, training) = settings(options, solver)?;
        let y = target(y, classes)?;
        let w = weights.map(|w| w.as_array().to_owned());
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
            Target::Indicators(y) => MLPClassifier { options }
                .fit_multilabel_with_training(x.view(), &y, w.as_ref(), training)
                .map(Model::Multilabel),
            Target::Responses(y) => MLPRegressor { options }
                .fit_multiple_with_training(x.view(), &y, w.as_ref(), training)
                .map(Model::Multiple),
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
    ) -> PyResult<()> {
        let (options, training) = settings(options, solver)?;
        let classes = match &self.0 {
            Model::Classifier(fit) => Some(fit.classes().len()),
            Model::Multilabel(fit) => Some(fit.n_outputs()),
            Model::Regressor(_) | Model::Multiple(_) => None,
        };
        let y = target(y, classes)?;
        let w = weights.map(|w| w.as_array().to_owned());
        macro_rules! update {
            ($fit:ident, $y:ident) => {
                if partial {
                    $fit.partial_fit(x.view(), &$y, w.as_ref(), &options)
                } else {
                    $fit.refit(x.view(), &$y, w.as_ref(), &options, training)
                }
            };
        }
        py.detach(|| match (&mut self.0, y) {
            (Model::Classifier(fit), Target::Classes(y, _)) => update!(fit, y),
            (Model::Regressor(fit), Target::Values(y)) => update!(fit, y),
            (Model::Multilabel(fit), Target::Indicators(y)) => update!(fit, y),
            (Model::Multiple(fit), Target::Responses(y)) => update!(fit, y),
            _ => Err("incompatible MLP response"),
        })
        .map_err(invalid)
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        macro_rules! predict {
            ($fit:ident) => {
                Ok(py
                    .detach(|| $fit.predict(x.view()))
                    .map_err(invalid)?
                    .into_pyarray(py)
                    .into_any())
            };
        }
        match &self.0 {
            Model::Classifier(fit) => predict!(fit),
            Model::Regressor(fit) => predict!(fit),
            Model::Multilabel(fit) => predict!(fit),
            Model::Multiple(fit) => predict!(fit),
        }
    }

    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| match &self.0 {
                Model::Classifier(fit) => fit.predict_proba(x.view()),
                Model::Multilabel(fit) => fit.predict_proba(x.view()),
                _ => Err("probabilities require an MLP classifier"),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn history(&self) -> (Vec<f64>, Vec<f64>, usize) {
        let (_, losses, scores, samples) = self.state();
        (losses.to_vec(), scores.to_vec(), samples)
    }

    #[getter]
    fn coefs<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray2<f64>>> {
        self.state()
            .0
            .iter()
            .map(|l| l.weights.to_pyarray(py))
            .collect()
    }

    #[getter]
    fn intercepts<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray1<f64>>> {
        self.state()
            .0
            .iter()
            .map(|l| l.biases.to_pyarray(py))
            .collect()
    }
}
