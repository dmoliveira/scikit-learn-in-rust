//! Fitted SGD classifier inference for dense rows and dense or CSR batches.
use super::{SgdClassifierFit, SgdLoss};
use crate::{Axis, Labels, Matrix, Result, Vector, csr::Features, logit::binary_probabilities};
use ndarray::{ArrayView1, ArrayViewMut1, linalg::general_mat_vec_mul};

impl SgdClassifierFit {
    // Validate the borrowed view once for all one-vs-rest models. Keep the
    // margins lazy so label prediction needs only the current winner.
    fn scores_one(&self, row: ArrayView1<'_, f64>) -> Result<impl ExactSizeIterator<Item = f64>> {
        if row.is_empty() || row.len() != self.states[0].model().coef.len() {
            return Err("expected non-empty row with matching feature count");
        }
        if !crate::finite_matrix(row.insert_axis(Axis(0))) {
            return Err("X must be finite");
        }
        Ok(self.states.iter().map(move |state| {
            let model = state.model();
            row.dot(&model.coef) + model.intercept
        }))
    }

    /// Return the margins for one borrowed dense row. Binary models return
    /// one margin for `classes()[1]`; multiclass models return one per class
    /// in [`classes`](Self::classes) order.
    pub fn decision_function_one<'a>(&self, row: impl Into<ArrayView1<'a, f64>>) -> Result<Vector> {
        Ok(Vector::from_iter(self.scores_one(row.into())?))
    }

    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        // All one-vs-rest models share a feature space. Check dense input once
        // and use the same matrix-vector product as dot directly in each column.
        if let Features::Dense(a) = x {
            let width = self.states[0].model().coef.len();
            if a.ncols() != width {
                return Err("feature count mismatch");
            }
            crate::check(a, width)?;
        }
        let mut scores = Matrix::zeros((x.shape().0, self.states.len()));
        for (mut out, state) in scores.columns_mut().into_iter().zip(&self.states) {
            let model = state.model();
            match x {
                Features::Dense(a) => {
                    general_mat_vec_mul(1., a, &model.coef, 0., &mut out);
                    out += model.intercept;
                }
                Features::Sparse(_) => out.assign(&model.predict(x)?),
            }
        }
        Ok(scores)
    }

    fn label(&self, mut scores: impl Iterator<Item = f64>) -> usize {
        let mut best = scores.next().unwrap();
        if self.classes.len() == 2 {
            return self.classes[usize::from(best > 0.)];
        }
        let mut winner = self.classes[0];
        for (&class, score) in self.classes[1..].iter().zip(scores) {
            if score > best {
                best = score;
                winner = class;
            }
        }
        winner
    }

    /// Predict a label from a borrowed slice or ndarray row, including
    /// strided views, without allocating a score vector. Ties (including a
    /// zero binary margin) favor the first class in sorted order.
    pub fn predict_one<'a>(&self, row: impl Into<ArrayView1<'a, f64>>) -> Result<usize> {
        Ok(self.label(self.scores_one(row.into())?))
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .decision_function(x)?
            .map_axis(Axis(1), |r| self.label(r.iter().copied())))
    }

    fn probability_link(&self) -> Result<fn(f64) -> [f64; 2]> {
        match self.config.loss {
            SgdLoss::LogLoss => Ok(binary_probabilities),
            SgdLoss::ModifiedHuber => Ok(|v| {
                let p = 0.5 * (v.clamp(-1., 1.) + 1.);
                [1. - p, p]
            }),
            _ => Err("probabilities require log loss or modified Huber"),
        }
    }

    fn normalize(mut row: ArrayViewMut1<'_, f64>) {
        let total = row.sum();
        if total == 0. {
            let p = 1. / row.len() as f64;
            row.fill(p);
        } else {
            row /= total;
        }
    }

    /// Return one probability per class in [`classes`](Self::classes) order
    /// for log loss or modified Huber. Multiclass probabilities normalize
    /// the one-vs-rest estimates, falling back to uniform if all are zero.
    /// To reuse a buffer, see [`predict_proba_one_into`](Self::predict_proba_one_into).
    pub fn predict_proba_one<'a>(&self, row: impl Into<ArrayView1<'a, f64>>) -> Result<Vector> {
        let mut scores = self.scores_one(row.into())?;
        let probabilities = self.probability_link()?;
        if scores.len() == 1 {
            return Ok(Vector::from_iter(probabilities(scores.next().unwrap())));
        }
        let mut out = Vector::from_iter(scores.map(|v| probabilities(v)[1]));
        Self::normalize(out.view_mut());
        Ok(out)
    }

    /// Compute the same probabilities as [`predict_proba_one`](Self::predict_proba_one)
    /// without allocating. The input may be a slice or a strided row. `out` must
    /// have one slot per class in sorted [`classes`](Self::classes) order.
    /// Errors leave `out` untouched.
    pub fn predict_proba_one_into<'a>(
        &self,
        row: impl Into<ArrayView1<'a, f64>>,
        out: &mut [f64],
    ) -> Result<()> {
        if out.len() != self.classes.len() {
            return Err("expected one output per class");
        }
        let mut scores = self.scores_one(row.into())?;
        let probabilities = self.probability_link()?;
        if scores.len() == 1 {
            out.copy_from_slice(&probabilities(scores.next().unwrap()));
        } else {
            for (p, score) in out.iter_mut().zip(scores) {
                *p = probabilities(score)[1];
            }
            Self::normalize(out.into());
        }
        Ok(())
    }

    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let mut scores = self.decision_function(x)?;
        let probabilities = self.probability_link()?;
        if scores.ncols() == 1 {
            let mut out = Matrix::zeros((scores.nrows(), 2));
            for (row, &z) in out
                .as_slice_mut()
                .unwrap()
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&scores)
            {
                *row = probabilities(z);
            }
            return Ok(out);
        }
        scores.mapv_inplace(|v| probabilities(v)[1]);
        for row in scores.rows_mut() {
            Self::normalize(row);
        }
        Ok(scores)
    }
}
