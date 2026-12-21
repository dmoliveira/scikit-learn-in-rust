use super::{Batch, CentroidInit, Clusters, KMeans, Matrix, Result, Vector};
use ndarray::ArrayView2;

/// An owned training snapshot for callers that cannot lend their rows to
/// [`KMeans::fit_with_options`]. Wide inputs can omit zero padding from the
/// copy. Fitted centers and the stopping rule always use the original width.
pub struct DenseKMeansInput {
    x: Matrix,
    init: CentroidInit,
    width: usize,
    columns: Option<Vec<usize>>,
}

impl DenseKMeansInput {
    /// Copy the rows before releasing the source buffer. Explicit starting
    /// centers may be nonzero outside the training support, so keep all axes.
    pub fn new(x: ArrayView2<'_, f64>, init: CentroidInit) -> Result<Self> {
        if x.is_empty() {
            return Err("expected at least one sample and feature");
        }
        let width = x.ncols();
        let compact = !matches!(init, CentroidInit::Centers(_))
            && x.nrows() >= 1024
            && width >= 256
            && x.is_standard_layout();
        let (x, columns) = if compact && let Some((data, ids)) = strip_padding(x) {
            (data, Some(ids))
        } else {
            (x.to_owned(), None)
        };
        Ok(Self {
            x,
            init,
            width,
            columns,
        })
    }

    /// Fit on this snapshot and return a model for full-width queries.
    pub fn fit(
        &self,
        model: &KMeans,
        weights: Option<&Vector>,
        n_init: Option<usize>,
        tol: f64,
    ) -> Result<Clusters> {
        let batch = Batch::new((&self.x).into(), weights)?;
        let mut fit = model.fit_batch(batch, &self.init, n_init, tol, self.width)?;
        if let Some(columns) = &self.columns {
            let mut full = Matrix::zeros((fit.centers.nrows(), self.width));
            for (&j, col) in columns.iter().zip(fit.centers.columns()) {
                full.column_mut(j).assign(&col);
            }
            fit.centers = full;
        }
        Ok(fit)
    }
}

fn strip_padding(x: ArrayView2<'_, f64>) -> Option<(Matrix, Vec<usize>)> {
    let (n, p) = x.dim();
    let data = x.as_slice()?;
    // Only all-+0.0 columns disappear. Even one nonfinite value, subnormal
    // or negative zero survives the scan. Stop early on ordinary dense data.
    let mut bits = vec![0_u64; p];
    for (i, row) in data.chunks_exact(p).enumerate() {
        for (seen, v) in bits.iter_mut().zip(row) {
            *seen |= v.to_bits();
        }
        if i == 31 && !bits.contains(&0) {
            return None;
        }
    }
    // Keep aligned rows for blocked products, and skip marginal savings.
    let active = bits.iter().filter(|&&v| v != 0).count();
    let width = active.next_multiple_of(16);
    if width == 0 || width + p.div_ceil(64) > p {
        return None;
    }
    let mut remove = p - width;
    let columns: Vec<_> = (0..p)
        .filter(|&j| {
            if remove == 0 || bits[j] != 0 {
                return true;
            }
            remove -= 1;
            false
        })
        .collect();
    let spans: Vec<_> = columns
        .chunk_by(|a, b| a + 1 == *b)
        .map(|run| run[0]..run[0] + run.len())
        .collect();
    let mut values = Vec::with_capacity(n * width);
    for row in data.chunks_exact(p) {
        for span in &spans {
            values.extend_from_slice(&row[span.clone()]);
        }
    }
    Some((Matrix::from_shape_vec((n, width), values).ok()?, columns))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_keeps_the_original_variance_divisor_and_late_values() -> Result<()> {
        let mut x = Matrix::zeros((1024, 320));
        for i in 0..x.nrows() {
            x[[i, 70]] = (i % 11) as f64;
            x[[i, 318]] = (i % 17) as f64 / 5.;
        }
        x[[1023, 0]] = 9.;
        x[[1023, 15]] = -0.;
        let data = DenseKMeansInput::new(x.view(), CentroidInit::Random)?;
        assert_eq!(data.x.dim(), (1024, 16));
        assert_eq!(data.x[[1023, 0]], 9.);
        assert!(data.x[[1023, 1]].is_sign_negative());
        let all = Batch::new((&x).into(), None)?;
        let reduced = Batch::new((&data.x).into(), None)?;
        assert_eq!(
            reduced.tolerance_for_width(0.1, data.width)?,
            all.tolerance(0.1)?
        );
        let model = KMeans::new(4);
        let want = model.fit_with_options(&x, None, &CentroidInit::Random, Some(2), 0.1)?;
        x.fill(f64::NAN);
        let fit = data.fit(&model, None, Some(2), 0.1)?;
        assert_eq!(fit.centers, want.centers);
        assert_eq!(fit.labels, want.labels);
        assert_eq!(fit.iterations, want.iterations);
        assert_eq!(fit.inertia, want.inertia);
        Ok(())
    }
}
