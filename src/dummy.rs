//! Training-only baselines. Predictions ignore feature values.
use crate::{
    Labels, Matrix, Result, Vector, argmax, check, preprocessing::quantile, sample_weight,
};
#[cfg(feature = "full")]
pub use ferrolearn_model_sel::dummy::{
    self as backend, DummyClassifierStrategy, DummyRegressorStrategy,
};

fn mass(n: usize, weights: Option<&Vector>) -> Result<f64> {
    if n == 0 {
        return Err("expected nonempty targets");
    }
    sample_weight::check(weights, n, sample_weight::Rules::FINITE_MASS)
}

/// Predict the most common label, with probabilities equal to class frequencies.
pub struct DummyClassifier {
    width: usize,
    classes: Vec<usize>,
    priors: Vector,
}

impl DummyClassifier {
    pub fn fit(x: &Matrix, y: &Labels) -> Result<Self> {
        check(x, x.ncols())?;
        if x.nrows() != y.len() {
            return Err("expected one label per sample");
        }
        let (classes, priors) = Self::distribution(y, None)?;
        Ok(Self {
            width: x.ncols(),
            classes,
            priors,
        })
    }

    /// Compute sorted labels and their probabilities without reading features.
    /// Labels observed only in zero-weight rows still have a column.
    pub fn distribution(y: &Labels, weights: Option<&Vector>) -> Result<(Vec<usize>, Vector)> {
        let total = mass(y.len(), weights)?;
        let mut classes = y.to_vec();
        classes.sort_unstable();
        classes.dedup();
        let mut priors = Vector::zeros(classes.len());
        for (i, label) in y.iter().enumerate() {
            priors[classes.binary_search(label).unwrap()] += weights.map_or(1., |w| w[i]);
        }
        priors /= total;
        Ok((classes, priors))
    }
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn priors(&self) -> &Vector {
        &self.priors
    }
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        check(x, self.width)?;
        Ok(Labels::from_elem(
            x.nrows(),
            self.classes[argmax(self.priors.view())],
        ))
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        Ok(self
            .priors
            .broadcast((x.nrows(), self.classes.len()))
            .unwrap()
            .to_owned())
    }
}

#[derive(Clone, Copy)]
pub enum Statistic {
    Mean,
    Median,
    Quantile(f64),
    Constant(f64),
}

impl Statistic {
    /// Unweighted quantiles interpolate between observations. With sample
    /// weights use the first value reaching the requested cumulative mass.
    pub fn estimate(self, y: &Vector, weights: Option<&Vector>) -> Result<f64> {
        let total = mass(y.len(), weights)?;
        if y.iter().any(|v| !v.is_finite()) {
            return Err("expected finite targets");
        }
        let value = match self {
            Self::Constant(v) => v,
            Self::Mean => weights.map_or_else(|| y.sum(), |w| y.dot(w)) / total,
            Self::Median => percentile(y, weights, 0.5)?,
            Self::Quantile(q) => percentile(y, weights, q)?,
        };
        if !value.is_finite() {
            return Err("baseline overflow; rescale targets");
        }
        Ok(value)
    }
}

fn percentile(y: &Vector, weights: Option<&Vector>, q: f64) -> Result<f64> {
    if !(0.0..=1.).contains(&q) {
        return Err("expected quantile in [0, 1]");
    }
    let Some(w) = weights else {
        let mut sorted = y.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        return Ok(quantile(&sorted, q));
    };
    let mut rows: Vec<_> = y
        .iter()
        .zip(w)
        .filter(|(_, weight)| **weight > 0.)
        .collect();
    rows.sort_unstable_by(|a, b| a.0.total_cmp(b.0));
    let threshold = q * rows.iter().map(|(_, weight)| **weight).sum::<f64>();
    let mut cumulative = 0.;
    for (&value, &weight) in rows {
        cumulative += weight;
        if cumulative >= threshold {
            return Ok(value);
        }
    }
    Err("invalid cumulative sample weight")
}

/// Predict a fixed target or a statistic of the training targets.
pub struct DummyRegressor {
    width: usize,
    constant: f64,
}

impl DummyRegressor {
    pub fn fit(x: &Matrix, y: &Vector, stat: Statistic) -> Result<Self> {
        check(x, x.ncols())?;
        if x.nrows() != y.len() {
            return Err("expected one target per sample");
        }
        Ok(Self {
            width: x.ncols(),
            constant: stat.estimate(y, None)?,
        })
    }
    pub fn constant(&self) -> f64 {
        self.constant
    }
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.width)?;
        Ok(Vector::from_elem(x.nrows(), self.constant))
    }
}
