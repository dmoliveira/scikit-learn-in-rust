//! Class medians and the Euclidean shortcut for sparse queries.
use crate::{
    Labels, Matrix, Result,
    csr::{CsrMatrix, Features},
    impute::sparse_median,
};
use rayon::prelude::*;

pub(super) fn medians(x: Features<'_>, rows: &[usize], centers: &mut Vec<f64>) -> Result<()> {
    let count = rows.len();
    match x {
        Features::Dense(x) => {
            let mut values = Vec::with_capacity(count);
            for col in x.columns() {
                values.clear();
                values.extend(rows.iter().map(|&i| col[i]).filter(|&v| v != 0.));
                centers.push(sparse_median(&mut values, count));
            }
        }
        Features::Sparse(x) => {
            // Collect only this class's stored nonzeros. The missing ranks
            // sit between the negative and positive values of each column.
            let width = x.shape().1;
            let mut columns = Vec::new();
            columns
                .try_reserve_exact(width)
                .map_err(|_| "too many features for class medians")?;
            columns.resize_with(width, Vec::new);
            for &i in rows {
                for (j, v) in x.row(i) {
                    if v != 0. {
                        columns[j].push(v);
                    }
                }
            }
            centers.extend(
                columns
                    .into_iter()
                    .map(|mut col| sparse_median(&mut col, count)),
            );
        }
    }
    Ok(())
}

// Find a common power-of-two scale S so that every coordinate is an
// integer in units of 1/S. Doubling S preserves all earlier integers,
// but their magnitudes must still fit, so keep the peak across both inputs.
fn exact_grid(width: usize, values: impl Iterator<Item = f64>) -> bool {
    // Each square, even of a difference, is at most (2 * limit)^2.
    // Therefore every sum of up to width such squares is at most 2^53
    // in scaled units. The scale cap keeps nonzero squares normal.
    let limit = ((1_u64 << 51) / width as u64).isqrt() as f64;
    let mut scale = 1.;
    let mut peak = 0_f64;
    for value in values {
        peak = peak.max(value.abs());
        loop {
            if peak * scale > limit {
                return false;
            }
            let units = value * scale;
            if units == units.trunc() {
                break;
            }
            if scale == (1_u64 << 52) as f64 {
                return false;
            }
            scale *= 2.;
        }
    }
    true
}

// Reuse each center's squared distance to zero only on an exact grid.
pub(super) fn predict(centers: &Matrix, labels: &[usize], x: &CsrMatrix) -> Option<Labels> {
    let (rows, width) = x.shape();
    // Amortize the grid check and norm pass. Leave validation of mismatched
    // shapes and the general floating-point case to the direct scan.
    if rows < 32 || width < 32 || width != centers.ncols() || x.nnz() / rows > width / 8 {
        return None;
    }
    let table = centers.as_slice()?;
    let values = x.entries().map(|(_, v)| v).chain(table.iter().copied());
    if !exact_grid(width, values) {
        return None;
    }
    let norms: Vec<f64> = table
        .chunks_exact(width)
        .map(|center| center.iter().map(|v| v * v).sum())
        .collect();
    let winners = (0..rows)
        .into_par_iter()
        .map(|i| {
            let mut best = f64::INFINITY;
            let mut winner = 0;
            for (k, (&norm, center)) in norms.iter().zip(table.chunks_exact(width)).enumerate() {
                // CSR indices are unique. Replace each square exactly once;
                // both partial sums remain nonnegative and within the bound.
                let mut sum = norm;
                for (j, value) in x.row(i) {
                    let c = center[j];
                    let d = c - value;
                    sum = (sum - c * c) + d * d;
                }
                // Preserve the direct scan's rounded distance and first-ID tie.
                let distance = sum.sqrt();
                if distance < best {
                    best = distance;
                    winner = k;
                }
            }
            labels[winner]
        })
        .collect();
    Some(Labels::from_vec(winners))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neighbors::{NearestCentroid, NearestNeighbors};
    use crate::{Result, csr::Features};

    #[test]
    fn last_fraction_can_invalidate_the_first_square() {
        let limit = (1_u64 << 22) as f64;
        // 128 * (2 * 2^22)^2 = 2^53; one more column exceeds the bound.
        assert!(exact_grid(128, [limit, -limit].into_iter()));
        assert!(!exact_grid(129, [limit, -limit].into_iter()));
        assert!(exact_grid(128, [limit / 512., -1. / 512.].into_iter()));
        for values in [[limit, 0.5], [0.5, limit], [0., f64::from_bits(1)]] {
            assert!(!exact_grid(128, values.into_iter()));
        }
    }

    #[test]
    fn signed_counts_agree_with_the_direct_scan() -> Result<()> {
        for width in [32, 127, 2048] {
            let centers = Matrix::from_shape_fn((9, width), |(i, j)| {
                let value = ((j * 17 + i * 5) % 31) as f64 - 15.;
                value / 512.
            });
            let labels = Labels::from_shape_fn(9, |i| (i + 1) * 37);
            let q = Matrix::from_shape_fn((97, width), |(i, j)| {
                if i % 8 != 0 && j % 37 == i % 37 {
                    (i % 9) as f64 - 4.
                } else {
                    0.
                }
            });
            let queries = Features::from(&q).to_csr()?;
            let direct = NearestNeighbors::new()
                .fit(&centers)?
                .kneighbors_sparse(&queries, Some(1))?;
            let expected = Labels::from_iter(direct.iter().map(|e| labels[e[0].0]));
            assert_eq!(
                predict(&centers, labels.as_slice().unwrap(), &queries),
                Some(expected.clone())
            );
            let model = NearestCentroid::fit(&centers, &labels)?;
            assert_eq!(model.predict_sparse(&queries)?, expected);
        }
        Ok(())
    }

    #[test]
    fn empty_rows_stored_zeros_and_exact_matches_keep_sorted_label_ties() -> Result<()> {
        let mut centers = Matrix::zeros((2, 128));
        centers[[0, 127]] = 1.5;
        centers[[1, 127]] = -1.5;
        let model = NearestCentroid::fit(&centers, &Labels::from_vec(vec![99, 7]))?;
        let queries = CsrMatrix::new(
            (64, 128),
            (0..=64).map(|i| 3 * i / 4).collect(),
            vec![127; 48],
            [-0., 1.5, -1.5].repeat(16),
        )?;
        let expected = Labels::from_vec([7, 7, 99, 7].repeat(16));
        assert_eq!(model.predict_sparse(&queries)?, expected);
        assert_eq!(model.predict(&queries.to_dense())?, expected);
        Ok(())
    }

    #[test]
    fn do_not_cancel_small_differences_in_a_reused_norm() -> Result<()> {
        let mut x = Matrix::zeros((2, 128));
        x.column_mut(0).fill((1_u64 << 36) as f64);
        x[[1, 127]] = 1.;
        let fit = NearestCentroid::fit(&x, &Labels::from_vec(vec![7, 99]))?;
        // Adding one to the first squared term rounds away the separation.
        assert_eq!(x[[1, 0]].powi(2) + 1., x[[1, 0]].powi(2));
        let query = Matrix::from_shape_fn((32, 128), |(i, j)| x[[i % 2, j]]);
        let queries = Features::from(&query).to_csr()?;
        assert!(predict(&x, &[7, 99], &queries).is_none());
        assert_eq!(
            fit.predict_sparse(&queries)?,
            Labels::from_shape_fn(32, |i| [7, 99][i % 2])
        );
        Ok(())
    }
}
