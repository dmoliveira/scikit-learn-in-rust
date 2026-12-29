//! Multiclass reductions on dense features. Each binary problem is fitted separately
//! using labels 0 and 1. Base learners can parallelize internally; the
//! reductions do not schedule concurrent fits or predictions.
//!
//! ```
//! use sklearn_rust::{array, linear_model::RidgeClassifier, multiclass::OneVsOneClassifier};
//! let x = array![[-2.], [0.], [2.]];
//! let model = OneVsOneClassifier::new(RidgeClassifier::default())
//!     .fit(&x, &array![7, 2, 9])?;
//! assert_eq!(model.predict(&array![[0.]])?, array![2]);
//! # Ok::<_, sklearn_rust::Error>(())
//! ```
//!
//! All single-output `score` methods return accuracy. Class IDs are sorted
//! and need not be contiguous. Responses use a signed decision margin if
//! available, otherwise the probability of class 1. No calibration is applied.
use crate::{
    Array2, Axis, Labels, Matrix, Result, Vector, argmax,
    binary_units::{common_unit, integer},
    check, classes, distance2,
    metrics::native::{accuracy_score, weighted_matches},
    mt19937::Mt19937,
};
use ndarray::ArrayView1;
use num_bigint::{BigInt, Sign};

#[cfg(feature = "full")]
pub mod backend {
    pub use ferrolearn_model_sel::{OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier};
}

mod base;
mod indicators;
mod votes;
pub use base::{BinaryModel, Classifier, ClassifierModel};
pub(crate) use base::{margin, probabilities};
pub use votes::PairwiseVotes;

fn responses<M: ClassifierModel>(
    models: &[BinaryModel<M>],
    width: usize,
    x: &Matrix,
    probability: bool,
) -> Result<Matrix> {
    check(x, width)?;
    let mut out = Matrix::zeros((x.nrows(), models.len()));
    for (mut col, model) in out.columns_mut().into_iter().zip(models) {
        col.assign(&model.response(x, probability)?);
    }
    Ok(out)
}

fn threshold<M: ClassifierModel>() -> f64 {
    if M::HAS_DECISION_FUNCTION { 0. } else { 0.5 }
}

/// Fit one indicator per class, or just the larger class for binary labels.
pub struct OneVsRestClassifier<C> {
    pub estimator: C,
}

pub struct OneVsRestModel<M> {
    classes: Vec<usize>,
    width: usize,
    estimators: Vec<BinaryModel<M>>,
}

impl<C: Classifier> OneVsRestClassifier<C> {
    pub fn new(estimator: C) -> Self {
        Self { estimator }
    }

    /// A single observed class is represented by a constant model.
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<OneVsRestModel<C::Model>> {
        let classes = classes(x, y)?;
        let start = usize::from(classes.len() == 2);
        let estimators = classes[start..]
            .iter()
            .map(|&c| BinaryModel::fit(&self.estimator, x, &y.mapv(|v| usize::from(v == c))))
            .collect::<Result<_>>()?;
        Ok(OneVsRestModel {
            classes,
            width: x.ncols(),
            estimators,
        })
    }

    /// Each 0/1 column is a separate membership, including constant columns.
    pub fn fit_multilabel(
        &self,
        x: &Matrix,
        y: &Array2<usize>,
    ) -> Result<MultilabelModel<C::Model>> {
        check(x, x.ncols())?;
        if y.nrows() != x.nrows() || y.ncols() == 0 || y.iter().any(|&v| v > 1) {
            return Err("expected one nonempty binary indicator row per sample");
        }
        let estimators = y
            .columns()
            .into_iter()
            .map(|col| BinaryModel::fit(&self.estimator, x, &col.to_owned()))
            .collect::<Result<_>>()?;
        Ok(MultilabelModel {
            width: x.ncols(),
            estimators,
        })
    }
}

impl<M: ClassifierModel> OneVsRestModel<M> {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn estimators(&self) -> &[BinaryModel<M>] {
        &self.estimators
    }
    /// One column in the binary case; otherwise one response per class.
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        responses(&self.estimators, self.width, x, !M::HAS_DECISION_FUNCTION)
    }
    /// Binary ties go to the smaller class (strictly above 0 or 0.5).
    /// Multiclass ties go to the first maximum, as in scikit-learn OvR.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self.decision_function(x)?.map_axis(Axis(1), |row| {
            let j = if self.classes.len() == 2 {
                usize::from(row[0] > threshold::<M>())
            } else {
                argmax(row)
            };
            self.classes[j]
        }))
    }
    /// Normalize independent probabilities across classes. An all-zero
    /// row stays zero. Requires probability support from fitted learners.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        let mut p = responses(&self.estimators, self.width, x, true)?;
        if self.classes.len() == 2 {
            return Ok(Matrix::from_shape_fn((x.nrows(), 2), |(i, j)| {
                if j == 0 { 1. - p[[i, 0]] } else { p[[i, 0]] }
            }));
        }
        for mut row in p.rows_mut() {
            let total = row.sum();
            if total > 0. {
                row /= total;
            }
        }
        Ok(p)
    }
    pub fn score(&self, x: &Matrix, y: &Labels) -> Result<f64> {
        accuracy_score(y, &self.predict(x)?)
    }
}

pub struct MultilabelModel<M> {
    width: usize,
    estimators: Vec<BinaryModel<M>>,
}

impl<M: ClassifierModel> MultilabelModel<M> {
    pub fn estimators(&self) -> &[BinaryModel<M>] {
        &self.estimators
    }
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        responses(&self.estimators, self.width, x, !M::HAS_DECISION_FUNCTION)
    }
    pub fn predict(&self, x: &Matrix) -> Result<Array2<usize>> {
        Ok(self
            .decision_function(x)?
            .mapv(|v| usize::from(v > threshold::<M>())))
    }
    /// Marginal probabilities; rows need not sum to one.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        responses(&self.estimators, self.width, x, true)
    }
    /// Subset accuracy: all columns must match for a row to count.
    pub fn score(&self, x: &Matrix, y: &Array2<usize>) -> Result<f64> {
        self.score_indicators(x, y, None)
    }

    /// Fraction of the evaluation weight on completely correct rows.
    pub fn score_with_sample_weight(
        &self,
        x: &Matrix,
        y: &Array2<usize>,
        weights: &Vector,
    ) -> Result<f64> {
        self.score_indicators(x, y, Some(weights))
    }

    fn score_indicators(
        &self,
        x: &Matrix,
        y: &Array2<usize>,
        weights: Option<&Vector>,
    ) -> Result<f64> {
        if y.dim() != (x.nrows(), self.estimators.len()) || y.iter().any(|&v| v > 1) {
            return Err("expected one binary indicator per sample and label");
        }
        let prediction = self.predict(x)?;
        match weights {
            Some(w) => weighted_matches((0..x.nrows()).map(|i| y.row(i) == prediction.row(i)), w),
            None => subset_accuracy(y, &prediction),
        }
    }
}

pub(crate) fn subset_accuracy(y: &Array2<usize>, predicted: &Array2<usize>) -> Result<f64> {
    if y.dim() != predicted.dim() || y.is_empty() {
        return Err("expected matching nonempty label matrices");
    }
    let hits = y
        .rows()
        .into_iter()
        .zip(predicted.rows())
        .filter(|(a, b)| a == b)
        .count();
    Ok(hits as f64 / y.nrows() as f64)
}

/// Train on each pair of classes, preserving training row order.
pub struct OneVsOneClassifier<C> {
    pub estimator: C,
}

pub struct OneVsOneModel<M> {
    classes: Vec<usize>,
    width: usize,
    estimators: Vec<M>,
}

fn pairs(k: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..k).flat_map(move |i| (i + 1..k).map(move |j| (i, j)))
}

impl<C: Classifier> OneVsOneClassifier<C> {
    pub fn new(estimator: C) -> Self {
        Self { estimator }
    }
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<OneVsOneModel<C::Model>> {
        let classes = classes(x, y)?;
        if classes.len() < 2 {
            return Err("one-vs-one requires at least two classes");
        }
        let mut groups = vec![Vec::new(); classes.len()];
        for (i, v) in y.iter().enumerate() {
            groups[classes.binary_search(v).unwrap()].push(i);
        }
        let mut estimators = Vec::new();
        let mut ids = Vec::new();
        for (a, b) in pairs(classes.len()) {
            ids.clear();
            ids.extend_from_slice(&groups[a]);
            ids.extend_from_slice(&groups[b]);
            ids.sort_unstable();
            let target = Labels::from_iter(ids.iter().map(|&i| usize::from(y[i] == classes[b])));
            estimators.push(self.estimator.fit(&x.select(Axis(0), &ids), &target)?);
        }
        Ok(OneVsOneModel {
            classes,
            width: x.ncols(),
            estimators,
        })
    }
}

impl<M: ClassifierModel> OneVsOneModel<M> {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    /// Lexicographic pair order; the larger ID is encoded as 1.
    pub fn estimators(&self) -> &[M] {
        &self.estimators
    }
    /// Add `s / (3 * (|s| + 1))` to each class's vote count, where `s`
    /// sums responses positively for the larger and negatively for the
    /// smaller class. Probability-only models contribute P(1) directly.
    /// For two classes return only the larger class's adjusted vote.
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        let mut votes = PairwiseVotes::new(x.nrows(), self.classes.len())?;
        for model in &self.estimators {
            let labels = model.predict(x)?;
            let scores = if M::HAS_DECISION_FUNCTION {
                margin(model, x)?
            } else {
                probabilities(model, x, 2)?.index_axis_move(Axis(1), 1)
            };
            votes.push(labels.view(), scores.view())?;
        }
        votes.finish()
    }
    /// The confidence correction cannot override a vote lead. Exact ties
    /// between adjusted votes go to the smallest class ID.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self.decision_function(x)?.map_axis(Axis(1), |row| {
            self.classes[if row.len() == 1 {
                usize::from(row[0] > 0.5)
            } else {
                argmax(row)
            }]
        }))
    }
    pub fn score(&self, x: &Matrix, y: &Labels) -> Result<f64> {
        accuracy_score(y, &self.predict(x)?)
    }
}

/// Random error-correcting output codes with `floor(code_size * classes)`
/// bits. Defaults: code size 1.5, NumPy RandomState seed 0.
pub struct OutputCodeClassifier<C> {
    pub estimator: C,
    pub code_size: f64,
    pub random_state: u32,
}

pub struct OutputCodeModel<M> {
    classes: Vec<usize>,
    width: usize,
    code_book: Matrix,
    estimators: Vec<BinaryModel<M>>,
}

/// Draw `floor(classes * code_size)` bits per class, in row order, from
/// NumPy's seeded RandomState stream. Low bits are -1 for margins, 0 for
/// probabilities. Constant columns and duplicate rows are intentional.
pub fn output_code_book(classes: usize, code_size: f64, signed: bool, seed: u32) -> Result<Matrix> {
    let bits = (code_size * classes as f64) as usize;
    if classes == 0 || bits == 0 || bits > isize::MAX as usize / classes / size_of::<f64>() {
        return Err("code size must yield a positive representable bit count");
    }
    let mut rng = Mt19937::new(seed);
    let low = if signed { -1. } else { 0. };
    Ok(Matrix::from_shape_fn((classes, bits), |_| {
        if rng.uniform() > 0.5 { 1. } else { low }
    }))
}

/// Index of the first closest code word for each continuous response row.
/// Compare one word at a time, without materializing pairwise distances.
/// Close or overflowing squared distances are compared in exact binary units.
pub fn decode_output_codes(scores: &Matrix, book: &Matrix) -> Result<Labels> {
    check(book, book.ncols())?;
    check(scores, book.ncols())?;
    let mut out = Labels::zeros(scores.nrows());
    // Allow for the subtractions, squares and sequential additions in both
    // distances. An uncertain comparison must not become a rounded tie.
    let tolerance = 8. * f64::EPSILON * (book.ncols() + 1) as f64;
    for (index, row) in out.iter_mut().zip(scores.rows()) {
        let mut best = distance2(row, book.row(0));
        for (j, code) in book.rows().into_iter().enumerate().skip(1) {
            let d = distance2(row, code);
            let scale = best.max(d);
            let closer = if scale.is_normal() && (best - d).abs() > tolerance * scale {
                d < best
            } else {
                closer_exact(row, code, book.row(*index))
            };
            if closer {
                *index = j;
                best = d;
            }
        }
    }
    Ok(out)
}

fn closer_exact(row: ArrayView1<'_, f64>, a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> bool {
    // Shared coordinates cancel. For the others compare
    // (x - a)^2 - (x - b)^2 = (a - b) (a + b - 2x) without rounding.
    let different = (0..row.len()).filter(|&i| a[i] != b[i]);
    let unit = common_unit(different.clone().flat_map(|i| [row[i], a[i], b[i]])).unwrap();
    let mut delta = BigInt::default();
    for i in different {
        let (u, v) = (integer(a[i], unit), integer(b[i], unit));
        delta += (&u - &v) * (u + v - (integer(row[i], unit) << 1usize));
    }
    delta.sign() == Sign::Minus
}

impl<C: Classifier> OutputCodeClassifier<C> {
    pub fn new(estimator: C) -> Self {
        Self {
            estimator,
            code_size: 1.5,
            random_state: 0,
        }
    }
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<OutputCodeModel<C::Model>> {
        let classes = classes(x, y)?;
        let code_book = output_code_book(
            classes.len(),
            self.code_size,
            C::Model::HAS_DECISION_FUNCTION,
            self.random_state,
        )?;
        let ids = y.mapv(|v| classes.binary_search(&v).unwrap());
        let estimators = code_book
            .columns()
            .into_iter()
            .map(|col| {
                let y = ids.mapv(|i| usize::from(col[i] == 1.));
                BinaryModel::fit(&self.estimator, x, &y)
            })
            .collect::<Result<_>>()?;
        Ok(OutputCodeModel {
            classes,
            width: x.ncols(),
            code_book,
            estimators,
        })
    }
}

impl<M: ClassifierModel> OutputCodeModel<M> {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn estimators(&self) -> &[BinaryModel<M>] {
        &self.estimators
    }
    /// Rows in class order. Signed margins use {-1, 1}, probabilities
    /// use {0, 1}. Constant columns and duplicate words are retained.
    pub fn code_book(&self) -> &Matrix {
        &self.code_book
    }
    /// Continuous responses, one column per bit, before decoding.
    pub fn code_scores(&self, x: &Matrix) -> Result<Matrix> {
        responses(&self.estimators, self.width, x, !M::HAS_DECISION_FUNCTION)
    }
    /// Nearest code word by Euclidean distance, smallest class ID on ties.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        let mut out = decode_output_codes(&self.code_scores(x)?, &self.code_book)?;
        out.mapv_inplace(|j| self.classes[j]);
        Ok(out)
    }
    pub fn score(&self, x: &Matrix, y: &Labels) -> Result<f64> {
        accuracy_score(y, &self.predict(x)?)
    }
}

// Allow reductions to serve as base classifiers in other meta-estimators.
macro_rules! reduction {
    ($config:ident, $model:ident) => {
        impl<C: Classifier> Classifier for $config<C> {
            type Model = $model<C::Model>;
            fn fit(&self, x: &Matrix, y: &Labels) -> Result<Self::Model> {
                self.fit(x, y)
            }
        }
    };
}
reduction!(OneVsRestClassifier, OneVsRestModel);
reduction!(OneVsOneClassifier, OneVsOneModel);
reduction!(OutputCodeClassifier, OutputCodeModel);

impl<M: ClassifierModel> ClassifierModel for OneVsRestModel<M> {
    const HAS_DECISION_FUNCTION: bool = M::HAS_DECISION_FUNCTION;
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict(x)
    }
    fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        self.decision_function(x)
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.predict_proba(x)
    }
}
impl<M: ClassifierModel> ClassifierModel for OneVsOneModel<M> {
    const HAS_DECISION_FUNCTION: bool = true;
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict(x)
    }
    fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        self.decision_function(x)
    }
}
impl<M: ClassifierModel> ClassifierModel for OutputCodeModel<M> {
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict(x)
    }
}
