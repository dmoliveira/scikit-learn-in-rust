//! Independent reconstruction in integer ticks of 1/2048. Even at the
//! large origin, 2048 × 10^15 fits in i64, and all steps are multiples of
//! 256 ticks. Convert to binary64 only when writing the fingerprint.
use super::{HELD, TRAIN, WIDTH};
use crate::profile_summary::fingerprint::hex;
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

pub(super) struct Grid {
    pub training: String,
    pub stats: String,
    pub raw: String,
    pub scores: String,
    pub clipped: String,
}

fn digest(rows: u64, ticks: impl Fn(u64, u64) -> i64) -> String {
    let mut hash = Sha256::new();
    let mut row = [[0_u8; 8]; WIDTH as usize];
    for i in 0..rows {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (ticks(i, j as u64) as f64 / 2048.).to_le_bytes();
        }
        hash.update(row.as_flattened());
    }
    hex(hash)
}

pub(super) static GRID: LazyLock<Grid> = LazyLock::new(|| {
    let endpoints = |j: u64| match j {
        0 => (3_i64, 3_i64),
        1 => (1_000_000_000_000_000, 1_000_000_000_000_256),
        _ => {
            let radius = [1, 2, 4, 8, 16][j as usize % 5];
            (-radius, radius)
        }
    };
    let scores = |i: u64, j: u64| ((626 * i + 1546 * j + 22) % 4096) as i64 - 1023;
    Grid {
        training: digest(TRAIN, |i, j| {
            let (a, b) = endpoints(j);
            2048 * a + (b - a) * ((146 * i + 62 * j) % 2050) as i64
        }),
        stats: digest(3, |i, j| {
            let (a, b) = endpoints(j);
            [2048 * a, 2048 * b, 2048 / (b - a).max(1)][i as usize]
        }),
        raw: digest(HELD, |i, j| {
            let (a, b) = endpoints(j);
            2048 * a + (b - a).max(1) * scores(i, j)
        }),
        scores: digest(HELD, scores),
        clipped: digest(HELD, |i, j| scores(i, j).clamp(0, 2048)),
    }
});
