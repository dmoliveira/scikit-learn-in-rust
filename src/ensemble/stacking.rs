//! Learn from out-of-fold predictions, then use full-data refits at inference.
use super::{Predictor, SyncTrainer, Trainer};
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector, check, classes,
    folds::{Fold, Folds},
    kfold,
    parallel::try_map_bounded,
    stratified_kfold, supervised,
};
use ndarray::s;
use std::num::NonZeroUsize;

/// Each base regressor supplies one column to the final estimator.
/// Base and final regressors must return one finite value per sample.
pub struct StackingRegressor {
    /// Unshuffled `KFold`, as for scikit-learn's integer `cv`.
    pub folds: usize,
    pub base: Vec<Trainer<f64>>,
    pub final_estimator: Trainer<f64>,
}

/// One-hot encode hard predictions in sorted class order for each member.
/// Base and final classifiers must predict original training labels.
pub struct StackingClassifier {
    /// Unshuffled `StratifiedKFold`, preserving input order within each split.
    pub folds: usize,
    pub base: Vec<Trainer<usize>>,
    pub final_estimator: Trainer<usize>,
}

/// The fitted base models and the estimator trained on their held-out features.
pub struct Stack<T> {
    models: Vec<Predictor<T>>,
    meta: Predictor<T>,
    width: usize,
    encoding: Box<dyn Encoding<T>>,
}

// The final predictor shares the base response domain, but never needs
// to allocate a feature block just to check its predictions.
trait Encoding<T>: Send + Sync {
    fn columns(&self) -> usize;
    fn block(&self, predictions: Array1<T>) -> Result<Matrix>;
    fn validate(&self, predictions: &Array1<T>) -> Result<()>;

    fn predict(&self, model: &Predictor<T>, x: &Matrix) -> Result<Matrix> {
        let predictions = model(x)?;
        if predictions.len() != x.nrows() {
            return Err("base estimator returned wrong row count");
        }
        self.block(predictions)
    }

    fn held_out(
        &self,
        fold: &Fold<T>,
        train: &impl Fn(&Matrix, &Array1<T>) -> Result<Predictor<T>>,
    ) -> Result<Matrix>
    where
        Self: Sized,
    {
        let model = train(&fold.train, &fold.targets)?;
        self.predict(&model, &fold.test)
    }
}

struct Regression;

impl Encoding<f64> for Regression {
    fn columns(&self) -> usize {
        1
    }

    fn block(&self, predictions: Vector) -> Result<Matrix> {
        self.validate(&predictions)?;
        Ok(predictions.insert_axis(Axis(1)))
    }

    fn validate(&self, predictions: &Vector) -> Result<()> {
        if predictions.iter().any(|v| !v.is_finite()) {
            return Err("non-finite regression prediction");
        }
        Ok(())
    }
}

struct OneHot(Vec<usize>);

impl OneHot {
    fn position(&self, label: &usize) -> Result<usize> {
        self.0
            .binary_search(label)
            .map_err(|_| "unknown class prediction")
    }
}

impl Encoding<usize> for OneHot {
    fn columns(&self) -> usize {
        self.0.len()
    }

    fn block(&self, predictions: Labels) -> Result<Matrix> {
        let mut block = Matrix::zeros((predictions.len(), self.columns()));
        for (i, label) in predictions.iter().enumerate() {
            block[[i, self.position(label)?]] = 1.;
        }
        Ok(block)
    }

    fn validate(&self, predictions: &Labels) -> Result<()> {
        for label in predictions {
            self.position(label)?;
        }
        Ok(())
    }
}

impl<T> Stack<T> {
    /// Features from the full-data refits, in base estimator order. Even on
    /// training rows these differ from the out-of-fold features used to fit
    /// the final estimator.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.transform_bounded(x, NonZeroUsize::MIN)
    }

    /// Evaluate independent base models in batches. The cap includes completed
    /// blocks waiting for earlier models; columns stay in base estimator order.
    /// Choose this separately from the training width, even after a serial fit.
    pub fn transform_bounded(&self, x: &Matrix, width: NonZeroUsize) -> Result<Matrix> {
        check(x, self.width)?;
        let cols = self.encoding.columns();
        let mut out = Matrix::zeros((x.nrows(), cols * self.models.len()));
        if width.get() == 1 {
            for (mut dest, model) in out.axis_chunks_iter_mut(Axis(1), cols).zip(&self.models) {
                dest.assign(&self.encoding.predict(model, x)?);
            }
        } else {
            try_map_bounded(
                self.models.len(),
                width,
                |j| self.encoding.predict(&self.models[j], x),
                |j, block| {
                    out.slice_mut(s![.., j * cols..(j + 1) * cols])
                        .assign(&block)
                },
            )?;
        }
        Ok(out)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Array1<T>> {
        self.predict_bounded(x, NonZeroUsize::MIN)
    }

    /// Use [`Self::transform_bounded`] and apply the final estimator once.
    pub fn predict_bounded(&self, x: &Matrix, width: NonZeroUsize) -> Result<Array1<T>> {
        let predictions = (self.meta)(&self.transform_bounded(x, width)?)?;
        if predictions.len() != x.nrows() {
            return Err("final estimator returned wrong row count");
        }
        self.encoding.validate(&predictions)?;
        Ok(predictions)
    }
}

enum Members<'a, T> {
    Serial(&'a [Trainer<T>]),
    Bounded(&'a [SyncTrainer<T>], NonZeroUsize),
}

fn stack<T: Clone + Sync>(
    x: &Matrix,
    y: &Array1<T>,
    splits: Folds,
    members: Members<'_, T>,
    meta: &Trainer<T>,
    encoding: impl Encoding<T> + 'static,
) -> Result<Stack<T>> {
    let count = match members {
        Members::Serial(base) => base.len(),
        Members::Bounded(base, _) => base.len(),
    };
    if count == 0 {
        return Err("empty ensemble");
    }
    let cols = encoding.columns();
    let mut z = Matrix::zeros((x.nrows(), cols * count));
    let mut place = |j: usize, test: &[usize], block: Matrix| {
        for ((r, c), &v) in block.indexed_iter() {
            z[[test[r], j * cols + c]] = v;
        }
    };
    let mut models = Vec::with_capacity(count);
    match members {
        Members::Serial(base) => {
            // Serial trainers can share local state. Keep their original call order.
            for (j, train) in base.iter().enumerate() {
                splits.visit(x, y, |fold| {
                    place(j, &fold.indices, encoding.held_out(fold, train)?);
                    Ok(())
                })?;
                models.push(train(x, y)?);
            }
        }
        Members::Bounded(base, width) => {
            splits.visit(x, y, |fold| {
                try_map_bounded(
                    count,
                    width,
                    |j| encoding.held_out(fold, &base[j]),
                    |j, block| place(j, &fold.indices, block),
                )
            })?;
            try_map_bounded(
                count,
                width,
                |j| base[j](x, y),
                |_, model| models.push(model),
            )?;
        }
    }
    Ok(Stack {
        models,
        meta: meta(&z, y)?,
        width: x.ncols(),
        encoding: Box::new(encoding),
    })
}

impl StackingRegressor {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<Stack<f64>> {
        Self::train(
            self.folds,
            Members::Serial(&self.base),
            &self.final_estimator,
            x,
            y,
        )
    }

    /// Share one split across independent trainers. Fit at most `parallel_fits`
    /// members at a time, visiting folds in order and doing full-data refits
    /// last. Within a batch, the lowest failing member determines the error.
    /// The final estimator runs once on the caller's thread.
    pub fn fit_bounded(
        folds: usize,
        base: &[SyncTrainer<f64>],
        final_estimator: &Trainer<f64>,
        parallel_fits: NonZeroUsize,
        x: &Matrix,
        y: &Vector,
    ) -> Result<Stack<f64>> {
        Self::train(
            folds,
            Members::Bounded(base, parallel_fits),
            final_estimator,
            x,
            y,
        )
    }

    fn train(
        folds: usize,
        members: Members<'_, f64>,
        meta: &Trainer<f64>,
        x: &Matrix,
        y: &Vector,
    ) -> Result<Stack<f64>> {
        supervised(x, y)?;
        stack(x, y, kfold(x.nrows(), folds)?, members, meta, Regression)
    }
}

impl StackingClassifier {
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Stack<usize>> {
        Self::train(
            self.folds,
            Members::Serial(&self.base),
            &self.final_estimator,
            x,
            y,
        )
    }

    /// Bound independent member fits as in [`StackingRegressor::fit_bounded`].
    /// Uses the same one-hot blocks and stable class order as [`Self::fit`].
    pub fn fit_bounded(
        folds: usize,
        base: &[SyncTrainer<usize>],
        final_estimator: &Trainer<usize>,
        parallel_fits: NonZeroUsize,
        x: &Matrix,
        y: &Labels,
    ) -> Result<Stack<usize>> {
        Self::train(
            folds,
            Members::Bounded(base, parallel_fits),
            final_estimator,
            x,
            y,
        )
    }

    fn train(
        folds: usize,
        members: Members<'_, usize>,
        meta: &Trainer<usize>,
        x: &Matrix,
        y: &Labels,
    ) -> Result<Stack<usize>> {
        let encoding = OneHot(classes(x, y)?);
        stack(x, y, stratified_kfold(y, folds)?, members, meta, encoding)
    }
}
