//! Fit and continuation share the same minibatch loop. Only the start of a
//! call determines which state (order, optimizer and RNG) to retain.
use super::{Batch, MlpOptions, MlpTraining, Network, Optimizer, Targets, batch};
use crate::{
    Axis, Matrix, Result, Vector, csr::Features, finite_matrix, holdout, mt19937::Mt19937,
    patience::Patience,
};

pub(super) enum Resume<'a> {
    /// Uninterrupted native continuation, including the last permutation.
    Continue,
    /// A new one-epoch call, with the existing velocity or Adam moments.
    Partial(&'a MlpOptions),
    /// Start a new optimizer at the fitted weights.
    Refit(&'a MlpOptions, MlpTraining),
}

impl Network {
    pub(super) fn fit(
        x: Features<'_>,
        y: Targets<'_>,
        weights: Option<&Vector>,
        outputs: usize,
        options: &MlpOptions,
        training: MlpTraining,
    ) -> Result<Self> {
        options.validate()?;
        training.validate()?;
        let (n, width) = x.shape();
        batch::validate(x, width)?;
        y.validate(n, outputs, weights)?;
        let mut previous = width;
        for &next in options.hidden_layer_sizes.iter().chain([&outputs]) {
            if previous
                .checked_mul(next)
                .is_none_or(|v| v > isize::MAX as usize / size_of::<f64>())
            {
                return Err("MLP layer dimensions overflow");
            }
            previous = next;
        }
        let mut model = Self::new(width, outputs, options, training);
        model.train(x, y, weights, f64::NEG_INFINITY)?;
        Ok(model)
    }

    pub(super) fn resume(
        &mut self,
        x: Features<'_>,
        y: Targets<'_>,
        weights: Option<&Vector>,
        mode: Resume<'_>,
    ) -> Result<()> {
        batch::validate(x, self.layers[0].weights.nrows())?;
        y.validate(x.shape().0, self.outputs(), weights)?;
        let mut next = self.clone();
        let mut best = f64::NEG_INFINITY;
        if let Resume::Partial(options) | Resume::Refit(options, _) = mode {
            options.validate()?;
            if options.hidden_layer_sizes != self.options.hidden_layer_sizes {
                return Err("changing MLP layer sizes requires a new fit");
            }
            next.options = options.clone();
            next.order.clear();
            next.rng = Mt19937::new(options.seed);
            if let Resume::Refit(_, training) = mode {
                training.validate()?;
                if training.binary_logit != self.training.binary_logit {
                    return Err("changing MLP output layout requires a new fit");
                }
                next.training = training;
                next.optimizer =
                    Optimizer::new(training.solver, options.learning_rate, &next.layers);
                if training.validation_fraction.is_some() {
                    // A Python warm fit competes with every prior validation
                    // score, even without a patience counter. Native Continue
                    // instead selects the best epoch on its fresh split.
                    best = self.validation_scores.iter().copied().fold(best, f64::max);
                }
            } else {
                next.training.validation_fraction = None;
                next.options.max_iter = 1;
            }
            if options.tol != self.options.tol
                || self.training.validation_fraction != next.training.validation_fraction
            {
                next.patience = options.tol.map(Patience::new);
            }
        }
        next.train(x, y, weights, best)?;
        *self = next;
        Ok(())
    }

    fn train(
        &mut self,
        x: Features<'_>,
        y: Targets<'_>,
        weights: Option<&Vector>,
        mut best: f64,
    ) -> Result<()> {
        let rows = x.shape().0;
        let held = if let Some(fraction) = self.training.validation_fraction {
            self.order = (0..rows).collect();
            // sklearn stratifies a single binary output, not a multiclass
            // indicator matrix. Initialization has already advanced the RNG.
            let classes = match y {
                Targets::Classes(labels) if self.layers.last().unwrap().weights.ncols() == 1 => {
                    Some((labels, 1 + *labels.iter().max().unwrap()))
                }
                _ => None,
            };
            let held = holdout::split(&mut self.order, classes, fraction, &mut self.rng)?;
            if held.len() < 2 {
                return Err("the validation set is too small");
            }
            held
        } else {
            if self.options.shuffle && self.order.len() != rows {
                self.order = (0..rows).collect();
            }
            Vec::new()
        };
        let n = rows - held.len();
        let mut best_layers = Vec::new();
        let size = self.options.batch_size;
        for _ in 0..self.options.max_iter {
            // Each optimizer step consumes at least one row. Checking the
            // epoch total before the first step protects both counters.
            let samples = self
                .samples
                .checked_add(n)
                .ok_or("MLP sample count overflow")?;
            let mut total = 0.;
            if self.options.shuffle {
                self.rng.shuffle(&mut self.order);
            }
            for start in (0..n).step_by(size) {
                let range = start..start.saturating_add(size).min(n);
                let count = range.len();
                let (loss, gradients) = if self.options.shuffle || !held.is_empty() {
                    let ids = &self.order[range];
                    batch::selected(x, ids, |b| {
                        self.backprop(b, y, ids.iter().copied(), weights)
                    })
                } else {
                    match x {
                        Features::Dense(x) => {
                            let view = x.slice_axis(Axis(0), range.clone().into());
                            self.backprop(Batch::Dense(view), y, range, weights)
                        }
                        Features::Sparse(x) => {
                            let ids: Vec<_> = range.clone().collect();
                            self.backprop(Batch::Sparse(x, Some(&ids)), y, range, weights)
                        }
                    }
                };
                // Batch loss uses weight mass. Epoch loss always uses row count.
                total += loss * count as f64;
                if !total.is_finite() {
                    return Err("non-finite MLP loss during training");
                }
                self.optimizer.step(&mut self.layers, &gradients);
                if !self.layers.iter().all(super::Layer::is_finite) {
                    return Err("non-finite MLP parameters during training");
                }
            }
            let loss = total / n as f64;
            self.loss_curve.push(loss);
            self.samples = samples;
            let objective = if held.is_empty() {
                loss
            } else {
                let prediction = batch::selected(x, &held, |b| {
                    self.forward(b, y.output(self.outputs()), false)
                        .pop()
                        .unwrap()
                });
                let score = score(&prediction, y, &held, weights)?;
                self.validation_scores.push(score);
                if score > best {
                    best = score;
                    best_layers.clone_from(&self.layers);
                }
                -score
            };
            self.optimizer.end_epoch(self.samples);
            if let Some(patience) = &mut self.patience
                && patience.observe(objective) > self.options.n_iter_no_change
            {
                if !self.optimizer.reduce_rate() {
                    break;
                }
                patience.reset();
            }
        }
        if !held.is_empty() {
            // scikit-learn 1.10.0 updates the previous best arrays in place
            // until a strict improvement saves a copy. With no new record,
            // those arrays contain the last update, not the old parameters.
            if !best_layers.is_empty() {
                self.layers = best_layers;
            }
            // Validation always draws a fresh split. Its subset of row IDs
            // is not a resumable shuffle permutation.
            self.order = Vec::new();
        }
        self.optimizer.check_update()
    }
}

fn score(
    prediction: &Matrix,
    targets: Targets<'_>,
    ids: &[usize],
    weights: Option<&Vector>,
) -> Result<f64> {
    let weight = |i| weights.map_or(1., |w| w[i]);
    let mass: f64 = ids.iter().map(|&i| weight(i)).sum();
    if mass == 0. || !mass.is_finite() || !finite_matrix(prediction.view()) {
        return Err("invalid MLP validation weights or predictions");
    }
    let score = match targets {
        Targets::Classes(labels) => {
            let mut hits = 0.;
            for (&i, row) in ids.iter().zip(prediction.rows()) {
                let class = if row.len() == 1 {
                    usize::from(row[0] > 0.5)
                } else {
                    crate::argmax(row)
                };
                if labels[i] == class {
                    hits += weight(i);
                }
            }
            hits / mass
        }
        Targets::Indicators(y) => {
            let mut hits = 0.;
            for (&i, row) in ids.iter().zip(prediction.rows()) {
                if row
                    .iter()
                    .zip(y.row(i))
                    .all(|(&p, &v)| usize::from(p > 0.5) == v)
                {
                    hits += weight(i);
                }
            }
            hits / mass
        }
        Targets::Regression(y) => r2(y.view(), prediction.column(0), ids, weight, mass),
        Targets::Responses(y) => {
            y.columns()
                .into_iter()
                .zip(prediction.columns())
                .map(|(truth, predicted)| r2(truth, predicted, ids, weight, mass))
                .sum::<f64>()
                / y.ncols() as f64
        }
    };
    if !score.is_finite() {
        return Err("non-finite MLP validation score");
    }
    Ok(score)
}

fn r2(
    y: ndarray::ArrayView1<'_, f64>,
    predicted: ndarray::ArrayView1<'_, f64>,
    ids: &[usize],
    weight: impl Fn(usize) -> f64,
    mass: f64,
) -> f64 {
    let mean = ids.iter().map(|&i| weight(i) * y[i]).sum::<f64>() / mass;
    let mut error = 0.;
    let mut scatter = 0.;
    for (&i, &p) in ids.iter().zip(predicted) {
        error += weight(i) * (y[i] - p).powi(2);
        scatter += weight(i) * (y[i] - mean).powi(2);
    }
    if scatter == 0. {
        f64::from(error == 0.)
    } else {
        1. - error / scatter
    }
}
