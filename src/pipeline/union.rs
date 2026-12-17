use super::{FeatureUnion, FitTransform, Transform};
use crate::{
    Matrix, Result,
    compose::{MixedData, Transformed},
};
use std::ops::Range;

/// Number of input samples, used to reject branches that alter row count.
pub trait RowCount {
    fn row_count(&self) -> usize;
}
impl RowCount for Matrix {
    fn row_count(&self) -> usize {
        self.nrows()
    }
}
impl<T> RowCount for MixedData<T> {
    fn row_count(&self) -> usize {
        self.numerical.nrows()
    }
}
impl RowCount for Transformed {
    fn row_count(&self) -> usize {
        self.features().shape().0
    }
}

/// A branch result that can be concatenated into a dense matrix.
pub trait DenseBlock {
    fn into_dense(self) -> Matrix;
}
impl DenseBlock for Matrix {
    fn into_dense(self) -> Matrix {
        self
    }
}
impl DenseBlock for Transformed {
    fn into_dense(self) -> Matrix {
        self.to_dense()
    }
}

/// Fitted branches and their training column boundary. Use [`FeatureUnion::fit`]
/// or [`Self::new`] with already fitted branches to establish that boundary.
pub struct FittedFeatureUnion<A, B> {
    pub left: A,
    pub right: B,
    split: usize,
    width: usize,
}

impl<A, B> FeatureUnion<A, B> {
    pub fn new(left: A, right: B) -> Self {
        Self { left, right }
    }

    pub fn fit<X>(&self, x: &X) -> Result<FittedFeatureUnion<A::Fitted, B::Fitted>>
    where
        X: RowCount,
        A: FitTransform<X>,
        B: FitTransform<X>,
        A::Output: DenseBlock,
        B::Output: DenseBlock,
    {
        if x.row_count() == 0 {
            return Err("expected nonempty rows");
        }
        FittedFeatureUnion::new(self.left.fit(x)?, self.right.fit(x)?, x)
    }
}

impl<A, B> FittedFeatureUnion<A, B> {
    /// Establish the output slices from the training rows without refitting
    /// the branches or allocating the combined training matrix.
    pub fn new<X>(left: A, right: B, x: &X) -> Result<Self>
    where
        X: RowCount,
        A: Transform<X>,
        B: Transform<X>,
        A::Output: DenseBlock,
        B::Output: DenseBlock,
    {
        let (a, b) = Self::blocks(&left, &right, x)?;
        let split = a.ncols();
        let width = split
            .checked_add(b.ncols())
            .ok_or("feature count overflow")?;
        if width == 0 {
            return Err("transformation produced no features");
        }
        Ok(Self {
            left,
            right,
            split,
            width,
        })
    }

    /// Half-open output ranges in left-to-right order. Either may be empty.
    pub fn output_indices(&self) -> [Range<usize>; 2] {
        [0..self.split, self.split..self.width]
    }

    fn blocks<X>(left: &A, right: &B, x: &X) -> Result<(Matrix, Matrix)>
    where
        X: RowCount,
        A: Transform<X>,
        B: Transform<X>,
        A::Output: DenseBlock,
        B::Output: DenseBlock,
    {
        let rows = x.row_count();
        let a = left.transform(x)?.into_dense();
        let b = right.transform(x)?.into_dense();
        if rows == 0 || a.nrows() != rows || b.nrows() != rows {
            return Err("branches must preserve nonempty row count");
        }
        Ok((a, b))
    }

    pub fn transform<X>(&self, x: &X) -> Result<Matrix>
    where
        X: RowCount,
        A: Transform<X>,
        B: Transform<X>,
        A::Output: DenseBlock,
        B::Output: DenseBlock,
    {
        let (left, right) = Self::blocks(&self.left, &self.right, x)?;
        if left.ncols() != self.split || right.ncols() != self.width - self.split {
            return Err("branch output width differs from training");
        }
        let mut output = Matrix::zeros((left.nrows(), self.width));
        output
            .slice_mut(ndarray::s![.., ..self.split])
            .assign(&left);
        output
            .slice_mut(ndarray::s![.., self.split..])
            .assign(&right);
        Ok(output)
    }
}

impl<X: RowCount, A: FitTransform<X>, B: FitTransform<X>> FitTransform<X> for FeatureUnion<A, B>
where
    A::Output: DenseBlock,
    B::Output: DenseBlock,
{
    type Output = Matrix;
    type Fitted = FittedFeatureUnion<A::Fitted, B::Fitted>;
    fn fit(&self, x: &X) -> Result<Self::Fitted> {
        FeatureUnion::fit(self, x)
    }
}
impl<X: RowCount, A: Transform<X>, B: Transform<X>> Transform<X> for FittedFeatureUnion<A, B>
where
    A::Output: DenseBlock,
    B::Output: DenseBlock,
{
    type Output = Matrix;
    fn transform(&self, x: &X) -> Result<Matrix> {
        FittedFeatureUnion::transform(self, x)
    }
}
