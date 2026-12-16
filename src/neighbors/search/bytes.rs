//! For byte-valued inputs the dot-product identity is exact. Check both
//! operands before packing: rounding even one coordinate could change a tie.
use super::{Edge, finish_neighbors, push_neighbor};
use crate::{Matrix, array_all};

pub(super) struct Scan {
    rows: Vec<u8>,
    norms: Vec<u32>,
}

// Even the sum of two squared norms fits: 2 × 1024 × 255² < 2^27.
// Each term of the original direct f64 sum is also an exact integer.
fn products(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u32::from(x) * u32::from(y))
        .sum()
}

#[cfg(not(target_arch = "x86_64"))]
use products as dot;

// The default x86-64 build can use SSE2 paired multiply-adds. Zero-extend
// first: two 255² products fit in the i32 result but not in an i16 lane.
#[cfg(target_arch = "x86_64")]
fn dot(a: &[u8], b: &[u8]) -> u32 {
    use wide::{i16x8, i32x4, u8x16};
    let (a, tail_a) = a.as_chunks::<16>();
    let (b, tail_b) = b.as_chunks::<16>();
    let mut sums = i32x4::ZERO;
    for (&x, &y) in a.iter().zip(b) {
        let x = u8x16::from_array(x);
        let y = u8x16::from_array(y);
        let lo = i16x8::from_u8x16_low(x).dot(i16x8::from_u8x16_low(y));
        let hi = i16x8::from_u8x16_high(x).dot(i16x8::from_u8x16_high(y));
        sums += lo + hi;
    }
    sums.reduce_add() as u32 + products(tail_a, tail_b)
}

impl Scan {
    pub(super) fn pack(train: &Matrix, queries: &Matrix) -> Option<Self> {
        // Small training sets, narrow rows and short batches can spend more
        // time packing than they save. Limit packed rows to 8 MiB and their
        // norms to 512 KiB, shared across the query workers.
        let bytes = |v: f64| v == f64::from(v as u8);
        if queries.nrows() < 32
            || train.nrows() < 128
            || !(64..=1024).contains(&train.ncols())
            || train.len() > 8 * 1024 * 1024
            || !array_all(queries.view(), bytes)
            || !array_all(train.view(), bytes)
        {
            return None;
        }
        let rows: Vec<_> = train.as_slice()?.iter().map(|&v| v as u8).collect();
        let norms = rows
            .chunks_exact(train.ncols())
            .map(|row| dot(row, row))
            .collect();
        Some(Self { rows, norms })
    }

    pub(super) fn nearest(
        &self,
        q: &[u8],
        exclude: Option<usize>,
        k: usize,
        edges: &mut Vec<Edge>,
    ) {
        edges.clear();
        let norm = dot(q, q);
        let mut upper = u32::MAX;
        for (i, (row, &train_norm)) in self.rows.chunks_exact(q.len()).zip(&self.norms).enumerate()
        {
            let squared = norm + train_norm - 2 * dot(row, q);
            // Equal integer distances always lose to earlier row IDs. The
            // square roots of distinct integers in this range cannot round
            // to the same f64, so take roots only for the final neighbors.
            if squared < upper
                && exclude != Some(i)
                && let Some(bound) = push_neighbor(edges, (i, f64::from(squared)), k)
            {
                upper = bound as u32;
            }
        }
        finish_neighbors(edges, k);
        for (_, distance) in edges {
            *distance = distance.sqrt();
        }
    }
}
