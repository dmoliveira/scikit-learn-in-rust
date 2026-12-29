use super::{Forest, ForestTarget, Multiple, balance_scale};
use crate::{
    Array2, Axis, Matrix, Result, Vector, argmax,
    csr::Features,
    metrics::native::{RegressionMetric, RegressionStats},
    sample_weight::{self, Rules},
    tree::multiple::{decode, unpack},
};
use ndarray::Slice;
use std::ops::Deref;

impl ForestTarget for Multiple<'_> {
    fn width(self) -> usize {
        match self {
            Self::Numbers(y) => y.ncols(),
            Self::Classes(y, _) => y.width,
        }
    }

    fn score(self, predictions: &Matrix) -> Result<f64> {
        match self {
            Self::Numbers(y) => {
                RegressionStats::from_batch(y, predictions)?.score(RegressionMetric::R2)
            }
            Self::Classes(y, _) => {
                // The codes index the same flattened blocks as the leaf votes.
                let mut correct = 0;
                for (row, codes) in predictions.rows().into_iter().zip(y.codes.rows()) {
                    let mut start = 0;
                    let matched = y.classes.iter().zip(codes).all(|(names, &code)| {
                        let end = start + names.len();
                        let best = start + argmax(row.slice_axis(Axis(0), Slice::from(start..end)));
                        start = end;
                        best == code
                    });
                    correct += usize::from(matched);
                }
                Ok(correct as f64 / predictions.nrows() as f64)
            }
        }
    }

    fn balance(self, weights: &mut Vector, sampled: bool) -> Result<()> {
        let Self::Classes(y, _) = self else {
            return Err("class_weight requires class labels");
        };
        // All marginals must see the original population, including for
        // correlated outputs. A sequential rebalance would change the next one.
        let mut factors = vec![0.; y.width];
        for (row, &w) in y.codes.rows().into_iter().zip(weights.iter()) {
            for &code in row {
                factors[code] += w;
            }
        }
        let mut offset = 0;
        for names in &y.classes {
            let block = &mut factors[offset..offset + names.len()];
            let (total, k) = balance_scale(block, sampled)?;
            for mass in block {
                if *mass > 0. {
                    *mass = total / (k * *mass);
                }
            }
            offset += names.len();
        }
        for (row, w) in y.codes.rows().into_iter().zip(weights.iter_mut()) {
            if *w > 0. {
                *w *= row.iter().map(|&c| factors[c]).product::<f64>();
                if !w.is_finite() || *w <= 0. {
                    return Err("invalid product of class weights; rescale weights");
                }
            }
        }
        if sampled {
            sample_weight::check(Some(weights), weights.len(), Rules::FINITE_MASS)?;
        }
        Ok(())
    }
}

/// Each tree averages impurity across outputs. Prediction averages the
/// per-tree probabilities within each vocabulary before choosing labels.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultiForestClassifier {
    pub(super) forest: Forest,
    pub(super) classes: Vec<Vec<usize>>,
}

/// A forest with shared partitions and a vector of means in every leaf.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultiForestRegressor {
    pub(super) forest: Forest,
    pub(super) outputs: usize,
}

impl Deref for MultiForestClassifier {
    type Target = Forest;
    fn deref(&self) -> &Forest {
        &self.forest
    }
}

impl Deref for MultiForestRegressor {
    type Target = Forest;
    fn deref(&self) -> &Forest {
        &self.forest
    }
}

impl MultiForestClassifier {
    /// One sorted vocabulary per output, including classes omitted from a draw.
    pub fn classes(&self) -> &[Vec<usize>] {
        &self.classes
    }

    fn votes(&self, x: Features<'_>) -> Result<Matrix> {
        self.average(x, self.classes.iter().map(Vec::len).sum())
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array2<usize>> {
        let p = self.votes(x.into())?;
        Ok(decode(&self.classes, p.nrows(), |i| p.row(i)))
    }

    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vec<Matrix>> {
        Ok(unpack(&self.classes, &self.votes(x.into())?))
    }

    pub fn predict_log_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vec<Matrix>> {
        let mut p = self.predict_proba(x)?;
        for block in &mut p {
            block.mapv_inplace(f64::ln);
        }
        Ok(p)
    }

    /// Split the flat out-of-bag vote matrix along the same class boundaries.
    pub fn oob_probabilities(&self) -> Option<Vec<Matrix>> {
        self.out_of_bag
            .as_ref()
            .map(|o| unpack(&self.classes, &o.predictions))
    }
}

impl MultiForestRegressor {
    pub fn n_outputs(&self) -> usize {
        self.outputs
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.average(x.into(), self.outputs)
    }
}
