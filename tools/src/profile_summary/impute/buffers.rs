//! Reconstruct the fixture by coordinate. Only one dense row is live;
//! explicit zeros still occupy a slot in each compressed representation.
use super::super::fingerprint::{compressed, hex};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

pub(super) const ROWS: usize = 32_768;
pub(super) const WIDTH: usize = 256;

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Layout {
    pub shape: [usize; 2],
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub output_sha256: String,
}

pub(super) struct Fixture {
    pub source: String,
    pub dense_mean: f64,
    pub outputs: [(&'static str, [Layout; 2]); 3],
}

fn rotating(i: usize) -> (usize, f64) {
    (1 + i % (WIDTH - 3), (i % 5) as f64 - 2.)
}

impl Fixture {
    pub fn for_source(archived: bool) -> &'static Self {
        static ORIGINAL: LazyLock<Fixture> = LazyLock::new(|| {
            // The archived dense fit updated a running mean for 8,192
            // triples [1, 1, 4]. Preserve the rounding in its output bytes.
            let mean = (0..3 * (ROWS / 4)).fold(0., |mean, i| {
                let n = (i + 1) as f64;
                mean * (i as f64 / n) + [1., 1., 4.][i % 3] / n
            });
            Fixture::new(mean)
        });
        static COMPENSATED: LazyLock<Fixture> = LazyLock::new(|| Fixture::new(2.));
        if archived { &ORIGINAL } else { &COMPENSATED }
    }

    fn new(dense_mean: f64) -> Self {
        let rows = (0..ROWS).map(|i| {
            [
                (0, [1., f64::NAN, 1., 4.][i % 4]),
                rotating(i),
                (WIDTH - 2, if i % 8 == 0 { f64::NAN } else { 0. }),
                (WIDTH - 1, f64::NAN),
            ]
        });
        let (bytes, source) = compressed(rows, false);
        Self {
            source: hex(source),
            dense_mean,
            outputs: [
                ("mean", outputs(bytes, Some([dense_mean, 2.]))),
                ("median", outputs(bytes, Some([1., 1.]))),
                ("flags", outputs(bytes, None)),
            ],
        }
    }
}

fn outputs(input_bytes: usize, fill: Option<[f64; 2]>) -> [Layout; 2] {
    let (width, stride, dtype) = match fill {
        Some(_) => (WIDTH - 1 + 3, 8, "<f8"),
        None => (3, 1, "|b1"),
    };
    let mut dense = Sha256::new();
    dense.update(format!("{dtype}:({ROWS}, {width}):"));
    let mut columns = vec![Vec::new(); width];
    for i in 0..ROWS {
        let mut row = [0_u8; (WIDTH + 2) * 8];
        let mut put = |col: usize, value: f64| {
            columns[col].push((i, value));
            if fill.is_some() {
                row[8 * col..8 * col + 8].copy_from_slice(&value.to_le_bytes());
            } else {
                row[col] = 1;
            }
        };
        if let Some([_, replacement]) = fill {
            put(0, [1., replacement, 1., 4.][i % 4]);
            let (col, value) = rotating(i);
            put(col, value);
            put(WIDTH - 2, 0.);
        }
        // Drop the all-missing value column but retain its flag on every row.
        if i % 4 == 1 {
            put(width - 3, 1.);
        }
        if i % 8 == 0 {
            put(width - 2, 1.);
        }
        put(width - 1, 1.);
        if let Some([replacement, _]) = fill
            && i % 4 == 1
        {
            row[..8].copy_from_slice(&replacement.to_le_bytes());
        }
        dense.update(&row[..stride * width]);
    }
    let (output_bytes, output_sha256) = compressed(columns, fill.is_none());
    [
        Layout {
            shape: [ROWS, width],
            input_bytes: ROWS * WIDTH * 8,
            output_bytes: ROWS * width * stride,
            output_sha256: hex(dense),
        },
        Layout {
            shape: [ROWS, width],
            input_bytes,
            output_bytes,
            output_sha256: hex(output_sha256),
        },
    ]
}
