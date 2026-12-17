//! The paired workers and the pinned comparison use these same readings.
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sklearn_rust::Matrix;

pub const TRAIN: usize = 65_538;
pub const HELD: usize = 4_097;
pub const WIDTH: usize = 17;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Pattern {
    Shuffled,
    Ties,
    Ordered,
}

pub const PATTERNS: [Pattern; 3] = [Pattern::Shuffled, Pattern::Ties, Pattern::Ordered];

pub fn training(pattern: Pattern) -> Matrix {
    let mut rng = StdRng::seed_from_u64(167);
    Matrix::from_shape_fn((TRAIN, WIDTH), |(i, j)| {
        // Include a constant and a large offset. The quarters, their
        // differences and the two middle readings are exactly representable.
        if j == 0 {
            return 3.;
        }
        let tick = match pattern {
            Pattern::Shuffled => rng.random_range(-1_000_000..=1_000_000),
            Pattern::Ordered => i as i32 - 32_768,
            Pattern::Ties if (i + 7 * j) % 13 == 0 => return f64::NAN,
            Pattern::Ties => rng.random_range(-7..=7),
        };
        let origin = if j == 1 { 1e12 } else { j as f64 };
        origin + f64::from(tick) / 16.
    })
}

pub fn probes(inverse: bool) -> Matrix {
    let mut rng = StdRng::seed_from_u64(if inverse { 169 } else { 168 });
    Matrix::from_shape_fn((HELD, WIDTH), |(_, j)| {
        // Odd ticks over 32 never occur in training. Inverse scores come
        // from their own stream, not an encoder under test.
        let tick = rng.random_range(-2048..=2048);
        let origin = if j == 1 && !inverse { 1e12 } else { 0. };
        origin + f64::from(2 * tick + 1) / 32.
    })
}
