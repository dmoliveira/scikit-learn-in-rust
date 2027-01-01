use super::{SplineMap, SplineTransformer};
use crate::{Axis, Matrix, Result, Vector, check};
use ndarray::{ArrayView2, ArrayViewMut2, s};

fn width(rows: usize, left: usize, right: usize, pairs: usize) -> Result<usize> {
    left.checked_mul(right)
        .and_then(|k| k.checked_mul(pairs))
        .filter(|&k| rows > 0 && k > 0 && k <= isize::MAX as usize / size_of::<f64>() / rows)
        .ok_or("empty or oversized tensor product")
}

fn fill(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<()> {
    for ((a, b), mut row) in left
        .rows()
        .into_iter()
        .zip(right.rows())
        .zip(out.rows_mut())
    {
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                let value = x * y;
                if !value.is_finite() {
                    return Err("nonfinite tensor product");
                }
                row[i * b.len() + j] = value;
            }
        }
    }
    Ok(())
}

/// Multiply matching rows of two nonempty finite basis blocks. For widths
/// `p` and `q`, column `i * q + j` is left column `i` times right column `j`.
pub fn row_tensor_product(left: &Matrix, right: &Matrix) -> Result<Matrix> {
    if left.nrows() != right.nrows() {
        return Err("tensor product blocks need equal row counts");
    }
    let cols = width(left.nrows(), left.ncols(), right.ncols(), 1)?;
    let mut out = Matrix::zeros((left.nrows(), cols));
    fill(left.view(), right.view(), out.view_mut())?;
    Ok(out)
}

/// Fitted marginal spline bases with selected dense interaction blocks.
pub struct SplineInteractions {
    map: SplineMap,
    pairs: Vec<(usize, usize)>,
    means: Option<Vector>,
    columns: usize,
}

impl SplineTransformer {
    /// Fit marginal splines on finite training rows and select ordered pairs
    /// of distinct input columns. Outputs contain only the requested products,
    /// in pair order, with the right basis index changing fastest.
    ///
    /// With `center=true`, subtract each marginal basis column's training
    /// mean before multiplying. Products can still have nonzero means when
    /// features are correlated. For unregularized linear fits, consider
    /// `include_bias=false` to omit the last basis in each marginal and
    /// avoid redundant columns from bases that sum to one.
    ///
    /// ```
    /// use sklearn_rust::{array, preprocessing::SplineTransformer};
    /// let train = array![[0.,0.],[0.,1.],[1.,0.],[1.,1.]];
    /// let fit = SplineTransformer::new(2, 1).fit_interactions(&train, &[(0,1)], true)?;
    /// assert_eq!(fit.transform(&array![[0.75,0.25]])?,
    ///            array![[-0.0625,0.0625,0.0625,-0.0625]]);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit_interactions(
        &self,
        x: &Matrix,
        pairs: &[(usize, usize)],
        center: bool,
    ) -> Result<SplineInteractions> {
        check(x, x.ncols())?;
        if pairs
            .iter()
            .any(|&(a, b)| a == b || a >= x.ncols() || b >= x.ncols())
        {
            return Err("expected distinct in-range spline feature indices");
        }
        let (_, k) = self.dimensions(x.ncols())?;
        let columns = width(x.nrows(), k, k, pairs.len())?;
        let map = self.fit(x)?;
        let means = if center {
            let means = map
                .transform(x)?
                .mean_axis(Axis(0))
                .ok_or("empty spline training set")?;
            if means.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite spline basis mean");
            }
            Some(means)
        } else {
            None
        };
        Ok(SplineInteractions {
            map,
            pairs: pairs.to_vec(),
            means,
            columns,
        })
    }
}

impl SplineInteractions {
    pub fn n_features_out(&self) -> usize {
        self.columns
    }

    /// Apply the fitted knots and optional training means to finite queries.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.map.knots.len())?;
        let k = self.map.width;
        width(x.nrows(), k, k, self.pairs.len())?;
        let mut basis = self.map.transform(x)?;
        if let Some(means) = &self.means {
            basis -= means;
        }
        let mut out = Matrix::zeros((x.nrows(), self.columns));
        for (&(a, b), block) in self
            .pairs
            .iter()
            .zip(out.axis_chunks_iter_mut(Axis(1), k * k))
        {
            fill(
                basis.slice(s![.., a * k..(a + 1) * k]),
                basis.slice(s![.., b * k..(b + 1) * k]),
                block,
            )?;
        }
        Ok(out)
    }
}
