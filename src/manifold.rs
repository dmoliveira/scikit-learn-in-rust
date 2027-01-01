//! Map high-dimensional samples or pairwise dissimilarities to coordinates.
pub use crate::cluster::DistanceMetric;
use crate::{Axis, Matrix, Result, cluster::Distances, csr::Features};
use rayon::prelude::*;

mod isomap;
pub use isomap::{Isomap, IsomapNeighbors, IsomapPathMethod, IsomapProjection};
mod local;
pub use local::{LleMethod, LocalProjection, LocallyLinearEmbedding};
mod scaling;
pub use scaling::{ClassicalMDS, ClassicalMap, MDS, MdsInit, StressMap};
mod spectral;
pub use spectral::{AffinityMatrix, SpectralAffinity, SpectralEmbedding, SpectralLayout};
mod tsne;
pub use tsne::{TSNE, TsneInit, TsneMap, TsneMethod};

#[cfg(feature = "full")]
pub use ferrolearn_decomp as backend;

/// Penalize neighbors in the embedding by their excess rank in feature
/// space. Uses one reusable rank buffer per worker, not a dense n × n array.
pub fn trustworthiness<'a>(
    x: impl Into<Features<'a>>,
    embedding: &Matrix,
    k: usize,
    metric: DistanceMetric,
) -> Result<f64> {
    let d = Distances::new(x.into(), metric)?;
    let n = d.len();
    if embedding.nrows() != n || k == 0 || k >= n.div_ceil(2) {
        return Err("expected matching rows and 0 < n_neighbors < n_samples/2");
    }
    let nearby =
        Distances::new(embedding.into(), DistanceMetric::Euclidean)?.graph(k, f64::INFINITY)?;
    let penalty = nearby
        .par_iter()
        .enumerate()
        .map_init(
            || (Vec::with_capacity(n), vec![0_usize; n]),
            |(row, rank), (i, edges)| {
                row.clear();
                for j in 0..n {
                    if i != j {
                        row.push((d.get(i, j)?, j));
                    }
                }
                row.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                for (r, &(_, j)) in row.iter().enumerate() {
                    rank[j] = r + 1;
                }
                Ok::<_, crate::Error>(
                    edges
                        .iter()
                        .map(|&(j, _)| rank[j].saturating_sub(k) as u128)
                        .sum::<u128>(),
                )
            },
        )
        .sum::<Result<u128>>()?;
    let denom = n as f64 * k as f64 * (2 * n - 3 * k - 1) as f64;
    Ok(1. - 2. * penalty as f64 / denom)
}

// Fix independent sign ambiguities without changing the subspace.
fn orient(z: &mut Matrix) {
    for mut col in z.columns_mut() {
        let pivot = col
            .iter()
            .copied()
            .fold(0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
        if pivot < 0. {
            col *= -1.;
        }
    }
}

fn dissimilarities(x: Features<'_>, metric: DistanceMetric) -> Result<Matrix> {
    let d = Distances::new(x, metric)?;
    let n = d.len();
    let mut out = Matrix::zeros((n, n));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .try_for_each(|(i, mut row)| {
            for j in 0..i {
                row[j] = d.get(i, j)?;
            }
            Ok::<_, crate::Error>(())
        })?;
    for i in 0..n {
        for j in 0..i {
            out[[j, i]] = out[[i, j]];
        }
    }
    Ok(out)
}
