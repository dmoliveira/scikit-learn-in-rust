//! Mixed numerical/categorical column composition.
//!
//! Unlike scikit-learn's heterogeneous table, [`MixedData`] stores numerical
//! and categorical fields separately. Indices refer to their respective
//! matrices. Branches and their selected columns are emitted in supplied order;
//! unselected columns are dropped. See [`crate::pipeline`] for model composition.
//!
//! Migration: the native `ColumnTransformer` replaces the former root
//! `compose::ColumnTransformer` backend re-export. With `full`, the latter is
//! still available as `BackendColumnTransformer`, or under `backend`.
//! Numerical and categorical columns use separate indices; there is no
//! automatic remainder, categorical imputation or density threshold.
//! All-missing numeric columns are dropped by the underlying imputer.

use crate::{
    Array2, Axis, Matrix, Result,
    csr::{CsrMatrix, Features},
    impute::{Imputation, SimpleImputer, Strategy},
    preprocessing::{DropCategory, OneHotEncoder, StandardScaler},
};
use std::ops::Range;

#[cfg(feature = "full")]
pub use ferrolearn_model_sel::TransformedTargetRegressor as BackendTransformedTargetRegressor;
#[cfg(feature = "full")]
pub use ferrolearn_preprocess::{
    self as backend, ColumnSelector, ColumnTransformer as BackendColumnTransformer, Remainder,
};

mod lineage;
pub mod sampling;
mod target;
pub use lineage::{BranchInverse, ColumnLineage, InputColumn, LostColumn, PartialReconstruction};
pub use target::{FittedTargetRegressor, InverseTransform, StandardTargetScaler, TargetScale};

/// A regressor trained on transformed targets and predicting in original units.
///
/// The transformer implements `FitTransform<Vector, Output = Vector>` and its
/// fitted value also implements `InverseTransform<Vector>`. It is fitted only on
/// training targets. One-dimensional finite targets are supported; there is no
/// automatic inverse-consistency check or default regressor. For several
/// targets, wrap it in [`MultiOutputRegressor`](crate::multioutput::MultiOutputRegressor),
/// which fits a separate transformer and regressor to each column.
/// Under `full`, the previous type is `BackendTransformedTargetRegressor`.
///
/// ```
/// use sklearn_rust::{array, compose::{StandardTargetScaler, TransformedTargetRegressor},
///     linear_model::Ridge};
/// let x = array![[0.], [1.], [2.]];
/// let model = TransformedTargetRegressor::new(StandardTargetScaler, Ridge::new(1.))
///     .fit(&x, &array![10., 12., 14.])?;
/// assert_eq!(model.predict(&array![[3.]])?.len(), 1);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
pub struct TransformedTargetRegressor<T, E> {
    pub transformer: T,
    pub regressor: E,
}

/// Aligned rows of numeric values (NaNs allowed) and categorical values.
/// A side can have zero columns, but both must have the same nonzero row count.
pub struct MixedData<T> {
    pub numerical: Matrix,
    pub categorical: Array2<T>,
}

impl<T> MixedData<T> {
    fn validate(&self) -> Result<()> {
        if self.numerical.nrows() == 0 || self.numerical.nrows() != self.categorical.nrows() {
            return Err("expected aligned, nonempty rows");
        }
        Ok(())
    }
}

/// A branch selects columns from one side of [`MixedData`].
#[derive(Clone, Debug)]
pub enum Column {
    /// Optional NaN imputation followed by optional standard scaling.
    Numerical {
        columns: Vec<usize>,
        impute: Option<Strategy>,
        scale: bool,
    },
    /// One-hot encoding with sorted, training-only categories.
    Categorical {
        columns: Vec<usize>,
        drop: DropCategory,
        ignore_unknown: bool,
    },
}

/// Output storage is explicit rather than determined by a density threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Dense,
    Sparse,
}

/// Owned output that can be borrowed by estimators accepting `Features`.
pub enum Transformed {
    Dense(Matrix),
    Sparse(CsrMatrix),
}

impl Transformed {
    pub fn features(&self) -> Features<'_> {
        match self {
            Self::Dense(x) => x.into(),
            Self::Sparse(x) => x.into(),
        }
    }
    pub fn to_dense(&self) -> Matrix {
        match self {
            Self::Dense(x) => x.clone(),
            Self::Sparse(x) => x.to_dense(),
        }
    }
}

/// An ordered set of branches. Fitting never reads test data.
pub struct ColumnTransformer {
    pub columns: Vec<Column>,
    pub output: Output,
}

enum FittedColumn<T> {
    Numerical {
        columns: Vec<usize>,
        imputer: Option<Imputation>,
        scaler: Option<StandardScaler>,
    },
    Categorical {
        columns: Vec<usize>,
        encoder: OneHotEncoder<T>,
    },
}

pub struct ColumnTransform<T> {
    numerical_width: usize,
    categorical_width: usize,
    columns: Vec<FittedColumn<T>>,
    ranges: Vec<Range<usize>>,
    output: Output,
}

fn check_columns(columns: &[usize], width: usize) -> Result<()> {
    if columns.is_empty() || columns.iter().any(|&j| j >= width) {
        return Err("expected nonempty column selection in range");
    }
    Ok(())
}

impl ColumnTransformer {
    pub fn new(columns: Vec<Column>, output: Output) -> Self {
        Self { columns, output }
    }

    pub fn fit<T: PartialOrd + Clone>(&self, x: &MixedData<T>) -> Result<ColumnTransform<T>> {
        x.validate()?;
        if self.columns.is_empty() {
            return Err("expected at least one branch");
        }
        let mut fitted = Vec::with_capacity(self.columns.len());
        let mut ranges = Vec::with_capacity(self.columns.len());
        let mut start = 0_usize;
        for branch in &self.columns {
            let width;
            let column = match branch {
                Column::Numerical {
                    columns,
                    impute,
                    scale,
                } => {
                    check_columns(columns, x.numerical.ncols())?;
                    let mut values = x.numerical.select(Axis(1), columns);
                    let imputer = match impute {
                        Some(strategy) => {
                            let fitted = SimpleImputer::new(*strategy).fit(&values)?;
                            values = fitted.transform(&values)?;
                            Some(fitted)
                        }
                        None => None,
                    };
                    width = values.ncols();
                    let scaler = if width == 0 {
                        None
                    } else if *scale {
                        Some(StandardScaler::fit(&values)?)
                    } else {
                        // Validate even when neither imputation nor scaling is used.
                        crate::check(&values, values.ncols())?;
                        None
                    };
                    FittedColumn::Numerical {
                        columns: columns.clone(),
                        imputer,
                        scaler,
                    }
                }
                Column::Categorical {
                    columns,
                    drop,
                    ignore_unknown,
                } => {
                    check_columns(columns, x.categorical.ncols())?;
                    let values = x.categorical.select(Axis(1), columns);
                    let encoder = OneHotEncoder::fit_with_options(&values, *drop, *ignore_unknown)?;
                    width = encoder.n_features_out();
                    FittedColumn::Categorical {
                        columns: columns.clone(),
                        encoder,
                    }
                }
            };
            let end = start.checked_add(width).ok_or("feature count overflow")?;
            ranges.push(start..end);
            start = end;
            fitted.push(column);
        }
        Ok(ColumnTransform {
            numerical_width: x.numerical.ncols(),
            categorical_width: x.categorical.ncols(),
            columns: fitted,
            ranges,
            output: self.output,
        })
    }
}

impl<T: PartialOrd + Clone> ColumnTransform<T> {
    /// Fitted half-open ranges in branch order, including empty outputs.
    pub fn output_indices(&self) -> &[Range<usize>] {
        &self.ranges
    }

    pub fn transform(&self, x: &MixedData<T>) -> Result<Transformed> {
        x.validate()?;
        if x.numerical.ncols() != self.numerical_width
            || x.categorical.ncols() != self.categorical_width
        {
            return Err("input feature count mismatch");
        }
        let mut blocks = Vec::with_capacity(self.columns.len());
        for (branch, range) in self.columns.iter().zip(&self.ranges) {
            let block = match branch {
                FittedColumn::Numerical {
                    columns,
                    imputer,
                    scaler,
                } => {
                    let mut values = x.numerical.select(Axis(1), columns);
                    if let Some(imputer) = imputer {
                        values = imputer.transform(&values)?;
                    }
                    if let Some(scaler) = scaler {
                        values = scaler.transform(&values)?;
                    } else if values.ncols() > 0 {
                        crate::check(&values, values.ncols())?;
                    }
                    Transformed::Dense(values)
                }
                FittedColumn::Categorical { columns, encoder } => {
                    let values = x.categorical.select(Axis(1), columns);
                    match self.output {
                        Output::Dense => Transformed::Dense(encoder.transform(&values)?),
                        Output::Sparse if encoder.n_features_out() == 0 => {
                            Transformed::Dense(encoder.transform(&values)?)
                        }
                        Output::Sparse => Transformed::Sparse(encoder.transform_sparse(&values)?),
                    }
                }
            };
            if block.features().shape().1 != range.len() {
                return Err("branch output width differs from training");
            }
            blocks.push(block);
        }
        let rows = x.numerical.nrows();
        let width = self.ranges.last().map_or(0, |r| r.end);
        if width == 0 {
            return Err("transformation produced no features");
        }
        match self.output {
            Output::Dense => {
                let mut out = Matrix::zeros((rows, width));
                for (block, range) in blocks.into_iter().zip(&self.ranges) {
                    let Transformed::Dense(values) = block else {
                        unreachable!("dense branches always produce dense blocks")
                    };
                    out.slice_mut(ndarray::s![.., range.clone()])
                        .assign(&values);
                }
                Ok(Transformed::Dense(out))
            }
            Output::Sparse => {
                let (mut offsets, mut indices, mut values) = (vec![0], Vec::new(), Vec::new());
                for i in 0..rows {
                    for (block, range) in blocks.iter().zip(&self.ranges) {
                        block.features().visit(i, |j, v| {
                            if v != 0. {
                                indices.push(range.start + j);
                                values.push(v);
                            }
                        });
                    }
                    offsets.push(values.len());
                }
                Ok(Transformed::Sparse(CsrMatrix::new(
                    (rows, width),
                    offsets,
                    indices,
                    values,
                )?))
            }
        }
    }
}
