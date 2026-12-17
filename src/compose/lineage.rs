//! A conservative inverse of fitted branches. Column indices always refer
//! to the corresponding side of the original mixed table.
use super::{ColumnTransform, FittedColumn, MixedData, Transformed};
use crate::{Array2, Matrix, Result};
use std::{collections::BTreeMap, ops::Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum InputColumn {
    Numerical(usize),
    Categorical(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchInverse {
    Identity,
    Scale,
    /// An all-zero indicator block may be an ignored unknown category.
    OneHot {
        ignore_unknown: bool,
    },
    /// Imputation cannot distinguish a replacement from an observed value.
    Imputed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnLineage {
    pub inputs: Vec<InputColumn>,
    pub output: Range<usize>,
    pub inverse: BranchInverse,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LostColumn {
    pub input: InputColumn,
    pub reason: &'static str,
}

/// `None` marks an unrecoverable cell. For unknown categories, other
/// rows of the same field can remain recoverable.
pub struct PartialReconstruction<T> {
    pub numerical: Array2<Option<f64>>,
    pub categorical: Array2<Option<T>>,
    pub losses: Vec<LostColumn>,
}

impl<T: PartialOrd + Clone> ColumnTransform<T> {
    /// One record per fitted branch in concatenation order, including
    /// zero-width branches. Imputed widths account for discarded fields.
    pub fn lineage(&self) -> Vec<ColumnLineage> {
        self.columns
            .iter()
            .zip(self.output_indices())
            .map(|(branch, output)| {
                let (inputs, inverse) = match branch {
                    FittedColumn::Numerical {
                        columns,
                        imputer,
                        scaler,
                    } => {
                        let capability = if imputer.is_some() {
                            BranchInverse::Imputed
                        } else if scaler.is_some() {
                            BranchInverse::Scale
                        } else {
                            BranchInverse::Identity
                        };
                        (
                            columns
                                .iter()
                                .copied()
                                .map(InputColumn::Numerical)
                                .collect(),
                            capability,
                        )
                    }
                    FittedColumn::Categorical { columns, encoder } => (
                        columns
                            .iter()
                            .copied()
                            .map(InputColumn::Categorical)
                            .collect(),
                        BranchInverse::OneHot {
                            ignore_unknown: encoder.options().1,
                        },
                    ),
                };
                ColumnLineage {
                    inputs,
                    output: output.clone(),
                    inverse,
                }
            })
            .collect()
    }

    /// Restore all original fields or return the first loss diagnostic.
    /// Scaling is inverted in floating point, not guaranteed bit-for-bit.
    pub fn inverse_transform(&self, data: &Transformed) -> Result<MixedData<T>> {
        let result = self.inverse_partial(data)?;
        if let Some(loss) = result.losses.first() {
            return Err(loss.reason);
        }
        Ok(MixedData {
            numerical: result.numerical.mapv(Option::unwrap),
            categorical: result.categorical.mapv(Option::unwrap),
        })
    }

    /// Explicitly request partial results. One-hot blocks stay sparse when
    /// the input is CSR; the recovered input fields are dense. Repeated selections have no
    /// authoritative branch; never silently choose one of the copies.
    pub fn inverse_partial(&self, data: &Transformed) -> Result<PartialReconstruction<T>> {
        let layout = self.lineage();
        let (rows, width) = data.features().shape();
        if rows == 0 || width == 0 || width != layout.last().map_or(0, |x| x.output.end) {
            return Err("inverse requires a nonempty matrix with the fitted output width");
        }
        let features = data.features();
        let mut numerical = Array2::from_elem((rows, self.numerical_width), None);
        let mut categorical = Array2::from_elem((rows, self.categorical_width), None);
        let mut uses = BTreeMap::new();
        for &input in layout.iter().flat_map(|b| &b.inputs) {
            *uses.entry(input).or_insert(0) += 1;
        }
        let mut losses = BTreeMap::new();
        for input in (0..self.numerical_width)
            .map(InputColumn::Numerical)
            .chain((0..self.categorical_width).map(InputColumn::Categorical))
        {
            match uses.get(&input) {
                None => {
                    losses.insert(input, "dropped input column");
                }
                Some(1) => (),
                _ => {
                    losses.insert(input, "repeated input selection");
                }
            }
        }
        for (branch, source) in self.columns.iter().zip(layout) {
            match branch {
                FittedColumn::Numerical {
                    columns,
                    imputer,
                    scaler,
                } => {
                    if imputer.is_some() {
                        for input in source.inputs {
                            losses
                                .entry(input)
                                .or_insert("imputation lost the missing-value mask");
                        }
                        continue;
                    }
                    let mut block = Matrix::zeros((rows, columns.len()));
                    for (i, mut row) in block.rows_mut().into_iter().enumerate() {
                        features.visit_block(i, source.output.clone(), |j, v| row[j] = v);
                    }
                    if let Some(scaler) = scaler {
                        scaler.inverse_transform_inplace(&mut block)?;
                    } else {
                        crate::check(&block, columns.len())?;
                    }
                    for (j, &column) in columns.iter().enumerate() {
                        if !losses.contains_key(&source.inputs[j]) {
                            numerical
                                .column_mut(column)
                                .assign(&block.column(j).mapv(Some));
                        }
                    }
                }
                FittedColumn::Categorical { columns, encoder } => {
                    let mut decoded = encoder.decode_block(features, source.output, false)?;
                    for (j, &column) in columns.iter().enumerate() {
                        let input = source.inputs[j];
                        if !losses.contains_key(&input) {
                            for i in 0..rows {
                                let cell = decoded[[i, j]].take();
                                if cell.is_none() {
                                    losses.insert(input, "unknown or ambiguous all-zero category");
                                }
                                categorical[[i, column]] = cell;
                            }
                        }
                    }
                }
            }
        }
        Ok(PartialReconstruction {
            numerical,
            categorical,
            losses: losses
                .into_iter()
                .map(|(input, reason)| LostColumn { input, reason })
                .collect(),
        })
    }
}
