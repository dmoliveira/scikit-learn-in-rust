//! Identical, shuffled HDBSCAN inputs for native and embedded Python workers.
use crate::{Phase, builds::hash_values, data::normal, measure};
use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use sklearn_rust::Matrix;

pub const MIN_CLUSTER: usize = 10;
pub const MIN_SAMPLES: usize = 5;
const CENTERS: [[f64; 2]; 5] = [[-5., -5.], [-5., 5.], [0., 0.], [5., -5.], [5., 5.]];

#[derive(Copy, Clone, Serialize, Deserialize)]
pub struct Job {
    pub rows: usize,
    pub features: usize,
    pub seed: u32,
    pub repeats: usize,
}

#[derive(Serialize, Deserialize)]
pub struct Trial {
    pub prepare: Phase,
    pub fit: Phase,
    pub inputs_sha256: String,
    pub labels: Vec<isize>,
    pub probabilities: Vec<f64>,
    pub versions: Option<String>,
}

impl Job {
    pub fn groups(self) -> Vec<isize> {
        let mut groups = vec![-1; self.rows];
        for (i, g) in groups.iter_mut().skip(self.rows / 20).enumerate() {
            *g = (i % CENTERS.len()) as isize;
        }
        groups.shuffle(&mut StdRng::seed_from_u64(self.seed.into()));
        groups
    }

    pub fn data(self) -> Matrix {
        let groups = self.groups();
        let mut rng = StdRng::seed_from_u64(u64::from(self.seed) + 1);
        Matrix::from_shape_fn((self.rows, self.features), |(i, j)| {
            if groups[i] == -1 {
                rng.random_range(-12.0..12.0)
            } else {
                let center = CENTERS[groups[i] as usize].get(j).copied().unwrap_or(0.);
                center + 0.45 * normal(&mut rng)
            }
        })
    }

    pub fn prepare(self) -> Result<(Phase, Matrix, String)> {
        ensure!(matches!(self.rows, 200 | 1000 | 2000 | 4000) && matches!(self.features, 2 | 10));
        let (prepare, x) = measure(self.rows, self.repeats, || Ok(self.data()))?;
        let digest = hash_values(x.iter().copied());
        Ok((prepare, x, digest))
    }
}
