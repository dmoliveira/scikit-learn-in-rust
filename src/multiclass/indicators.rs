//! Sparse label columns for independent one-vs-rest reductions.
use super::{
    BinaryModel, Classifier, ClassifierModel, MultilabelModel, OneVsRestClassifier, threshold,
};
use crate::{
    Labels, Matrix, Result, Vector, check, csr::CsrMatrix, metrics::native::weighted_matches,
    preprocessing::indicators,
};

fn validate(y: &CsrMatrix, rows: usize) -> Result<()> {
    if y.shape().0 != rows || y.entries().any(|(_, v)| v != 0. && v != 1.) {
        return Err("expected one binary indicator row per sample");
    }
    Ok(())
}

impl<C: Classifier> OneVsRestClassifier<C> {
    /// Fit on dense features and a CSR label matrix, such as the output of
    /// [`MultiLabelBinarizer::transform_sparse`](crate::preprocessing::MultiLabelBinarizer::transform_sparse).
    /// Only the active binary problem needs a dense target vector.
    ///
    /// ```
    /// use sklearn_rust::{array, linear_model::RidgeClassifier,
    ///     multiclass::OneVsRestClassifier, preprocessing::MultiLabelBinarizer};
    /// let names = MultiLabelBinarizer::from_classes(vec!["a", "b", "unused"])?;
    /// let y = names.transform_sparse(&[vec!["a"], vec!["a", "b"]])?;
    /// let x = array![[-1.], [1.]];
    /// let fit = OneVsRestClassifier::new(RidgeClassifier::default())
    ///     .fit_sparse_indicators(&x, &y)?;
    /// let predicted = fit.predict_sparse_indicators(&x)?;
    /// assert_eq!(names.inverse_transform(&predicted)?, [vec!["a"], vec!["a", "b"]]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_sparse_indicators(
        &self,
        x: &Matrix,
        y: &CsrMatrix,
    ) -> Result<MultilabelModel<C::Model>> {
        check(x, x.ncols())?;
        validate(y, x.nrows())?;
        let (n, labels) = y.shape();
        // CSR widths need not fit an array of column offsets or models.
        if labels >= isize::MAX as usize / size_of::<usize>() {
            return Err("too many indicator columns");
        }
        let mut estimators = Vec::new();
        estimators
            .try_reserve_exact(labels)
            .map_err(|_| "too many indicator columns")?;
        let columns = y.transpose();
        let mut target = Labels::zeros(n);
        for j in 0..labels {
            let positive = columns.row(j).filter(|&(_, v)| v == 1.).map(|(i, _)| i);
            let mut count = 0;
            for i in positive {
                target[i] = 1;
                count += 1;
            }
            let model = if count == 0 || count == n {
                BinaryModel::Constant(count == n)
            } else {
                BinaryModel::Fitted(self.estimator.fit(x, &target)?)
            };
            estimators.push(model);
            for (i, _) in columns.row(j) {
                target[i] = 0;
            }
        }
        Ok(MultilabelModel {
            width: x.ncols(),
            estimators,
        })
    }
}

impl<M: ClassifierModel> MultilabelModel<M> {
    /// Return a CSR matrix containing only the positive predictions. Works
    /// with models trained on either dense or sparse indicators.
    pub fn predict_sparse_indicators(&self, x: &Matrix) -> Result<CsrMatrix> {
        check(x, self.width)?;
        let by_label = indicators(self.estimators.len(), x.nrows(), 1., |j, rows| {
            match &self.estimators[j] {
                BinaryModel::Constant(false) => {}
                BinaryModel::Constant(true) => rows.extend(0..x.nrows()),
                model => {
                    let scores = model.response(x, !M::HAS_DECISION_FUNCTION)?;
                    rows.extend(
                        scores
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &v)| (v > threshold::<M>()).then_some(i)),
                    );
                }
            }
            Ok(())
        })?;
        Ok(by_label.transpose())
    }

    /// Fraction of samples whose complete set of labels is correct. Stored
    /// zero entries are equivalent to absent labels.
    pub fn score_sparse_indicators(&self, x: &Matrix, y: &CsrMatrix) -> Result<f64> {
        self.sparse_score(x, y, None)
    }

    /// Weighted subset accuracy without materializing a dense label matrix.
    /// Supply one finite, nonnegative evaluation weight per row with positive,
    /// finite total weight.
    pub fn score_sparse_indicators_with_sample_weight(
        &self,
        x: &Matrix,
        y: &CsrMatrix,
        weights: &Vector,
    ) -> Result<f64> {
        self.sparse_score(x, y, Some(weights))
    }

    fn sparse_score(&self, x: &Matrix, y: &CsrMatrix, weights: Option<&Vector>) -> Result<f64> {
        validate(y, x.nrows())?;
        if y.shape().1 != self.estimators.len() {
            return Err("expected one indicator column per label");
        }
        let prediction = self.predict_sparse_indicators(x)?;
        let matches = (0..x.nrows()).map(|i| {
            y.row(i)
                .filter_map(|(j, v)| (v == 1.).then_some(j))
                .eq(prediction.row_indices(i).iter().copied())
        });
        match weights {
            Some(w) => weighted_matches(matches, w),
            None => Ok(matches.filter(|&correct| correct).count() as f64 / x.nrows() as f64),
        }
    }
}
