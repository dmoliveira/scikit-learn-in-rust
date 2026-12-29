use super::{Tree, check_features};
use crate::{Array2, Axis, Matrix, Result, Vector, argmax, csr::Features};
use ndarray::{ArrayView1, Slice};
use rayon::prelude::*;
use std::{borrow::Cow, ops::Deref};

pub(super) fn row_weights(n: usize, weights: Option<&Vector>) -> Cow<'_, Vector> {
    weights.map_or_else(|| Cow::Owned(Vector::ones(n)), Cow::Borrowed)
}

/// A single tree with a probability distribution per output in each leaf.
/// The split criterion is averaged across outputs.
///
/// ```
/// use sklearn_rust::{array, tree::DecisionTreeClassifier};
/// let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
/// let y = array![[0, 0, 4], [0, 1, 5], [1, 0, 4], [1, 1, 5]];
/// let model = DecisionTreeClassifier::new().with_max_depth(Some(1))
///     .fit_multiple(&x, &y, None)?;
/// // The second input feature explains two of the three outputs.
/// assert_eq!(model.feature_importances(), &array![0., 1.]);
/// assert_eq!(model.predict(&x)?, array![[0, 0, 4], [0, 1, 5], [0, 0, 4], [0, 1, 5]]);
/// assert_eq!(model.predict_proba(&x)?[0].row(0), array![0.5, 0.5]);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultiTreeClassifier {
    pub(super) tree: Tree,
    pub(super) classes: Vec<Vec<usize>>,
}

/// A single tree with one weighted mean per output in each leaf.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultiTreeRegressor {
    pub(super) tree: Tree,
    pub(super) outputs: usize,
}

impl Deref for MultiTreeClassifier {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.tree
    }
}

impl Deref for MultiTreeRegressor {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.tree
    }
}

// Each leaf stores the columns consecutively. A label query never needs a
// samples × sum(class counts) allocation, even with large vocabularies.
pub(super) fn decode<'a>(
    classes: &[Vec<usize>],
    rows: usize,
    votes: impl Fn(usize) -> ArrayView1<'a, f64> + Sync,
) -> Array2<usize> {
    let mut result = Array2::zeros((rows, classes.len()));
    result
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .with_min_len(256)
        .enumerate()
        .for_each(|(i, mut row)| {
            let probabilities = votes(i);
            let mut start = 0;
            for (label, names) in row.iter_mut().zip(classes) {
                let end = start + names.len();
                *label = names[argmax(probabilities.slice_axis(Axis(0), Slice::from(start..end)))];
                start = end;
            }
        });
    result
}

pub(super) fn unpack(classes: &[Vec<usize>], values: &Matrix) -> Vec<Matrix> {
    let mut start = 0;
    classes
        .iter()
        .map(|names| {
            let end = start + names.len();
            let block = values
                .slice_axis(Axis(1), Slice::from(start..end))
                .to_owned();
            start = end;
            block
        })
        .collect()
}

impl MultiTreeClassifier {
    /// Vocabularies in target column order. Each vocabulary is sorted.
    pub fn classes(&self) -> &[Vec<usize>] {
        &self.classes
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array2<usize>> {
        let x = x.into();
        check_features(x, self.n_features())?;
        Ok(decode(&self.classes, x.shape().0, |i| {
            self.leaf_at(x, i).1.view()
        }))
    }

    /// One samples-by-classes matrix per output, in `classes()` order.
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vec<Matrix>> {
        let width = self.classes.iter().map(Vec::len).sum();
        Ok(unpack(&self.classes, &self.responses(x.into(), width)?))
    }

    pub fn predict_log_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vec<Matrix>> {
        let mut probabilities = self.predict_proba(x)?;
        for p in &mut probabilities {
            p.mapv_inplace(f64::ln);
        }
        Ok(probabilities)
    }
}

impl MultiTreeRegressor {
    pub fn n_outputs(&self) -> usize {
        self.outputs
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.responses(x.into(), self.outputs)
    }
}
