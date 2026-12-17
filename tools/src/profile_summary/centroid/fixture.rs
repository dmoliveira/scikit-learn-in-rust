//! Reconstruct the five engines' expected buffers without a model or wheel.
//! Sum class documents as integers and delay division until the very end.
use super::super::fingerprint::{append_compressed, hex};
use anyhow::{Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

const CLASSES: usize = 8;
const TRAIN: usize = 4096;
const QUERY: usize = 512;
const PER_CLASS: i64 = (TRAIN / CLASSES) as i64;
const LABELS: [i64; CLASSES] = [7, 44, 81, 118, 155, 192, 229, 266];
const FRACTION: f64 = 1. / 3.;

pub(super) struct Fixture {
    pub width: usize,
    pub train_nnz: usize,
    pub batch: Query,
    pub off_grid: Query,
    pub single: Query,
    pub exact: String,
    pub previous: String,
    pub error: f64,
    pub sparse_bytes: usize,
    pub dense_bytes: usize,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    pub source: String,
    pub nnz: usize,
    shape: [usize; 2],
    pub decisions: String,
}

// The two widths are fixed by the study, never supplied by the report.
pub(super) static FIXTURES: LazyLock<[Result<Fixture>; 2]> =
    LazyLock::new(|| [128, 2048].map(rebuild));

type Row = Vec<(usize, i64)>;

fn documents(width: usize) -> Vec<Row> {
    let span = (width - 16) / 4;
    let mut rows = Vec::with_capacity(TRAIN + QUERY);
    for group in 0..(TRAIN + QUERY) / CLASSES {
        for position in 0..CLASSES {
            if group >= TRAIN / CLASSES && group % 2 == 1 && position == CLASSES - 1 {
                rows.push(Vec::new());
                continue;
            }
            let topic = (group + 3 * position) % CLASSES;
            let mut row = vec![(topic, 2 + (group % 2) as i64), (8 + group % 8, 2)];
            for (block, count) in [1, 2, 1, 2].into_iter().enumerate() {
                row.push((16 + block * span + (group + block) % span, count));
            }
            rows.push(row);
        }
    }
    rows
}

fn integers(hash: &mut Sha256, values: &[i64]) {
    hash.update(format!("<i8:({},):", values.len()));
    for v in values {
        hash.update(v.to_le_bytes());
    }
}

fn centers(width: usize, values: &[f64]) -> String {
    let mut hash = Sha256::new();
    hash.update(format!("<f8:({CLASSES}, {width}):"));
    for v in values {
        hash.update(v.to_le_bytes());
    }
    hex(hash)
}

fn winners(sums: &[i64], width: usize, queries: &[Row]) -> Result<Vec<i64>> {
    let norms: Vec<i64> = sums
        .chunks_exact(width)
        .map(|row| row.iter().map(|v| v * v).sum())
        .collect();
    let mut labels = Vec::with_capacity(QUERY);
    let mut ties = 0;
    for query in queries {
        // Multiply squared distances by 512² and drop the common query
        // norm. A negative score is valid. Keep the first minimum.
        let scores: [i64; CLASSES] = std::array::from_fn(|c| {
            let dot: i64 = query.iter().map(|&(j, v)| sums[c * width + j] * v).sum();
            norms[c] - 2 * PER_CLASS * dot
        });
        let winner = (0..CLASSES).min_by_key(|&c| scores[c]).unwrap();
        let equal = scores.iter().filter(|&&v| v == scores[winner]).count();
        ensure!(
            equal == if query.is_empty() { CLASSES } else { 1 },
            "unexpected class tie"
        );
        ties += usize::from(equal > 1);
        labels.push(LABELS[winner]);
    }
    ensure!(ties == 32, "wrong number of blank documents");
    Ok(labels)
}

// Check a sufficient scale directly from the integer totals. A third
// cannot become integral even at the largest permitted scale. It changes
// a shared context coordinate, so it adds the same cost to every class.
fn controls(width: usize, sums: &[i64], query: &[Row]) -> Result<()> {
    let peak = sums
        .iter()
        .copied()
        .chain(query.iter().flatten().map(|&(_, v)| v * PER_CLASS))
        .max()
        .unwrap();
    ensure!(
        width as i64 * (2 * peak).pow(2) <= 1 << 53,
        "uncertified count grid"
    );
    ensure!(
        (FRACTION * (1_u64 << 52) as f64).fract() != 0.,
        "expected an off-grid control"
    );
    for class in sums.chunks_exact(width) {
        ensure!(
            class[CLASSES..] == sums[CLASSES..width],
            "context differs by class"
        );
    }
    let mut changes = 0;
    for row in query.iter().filter(|r| !r.is_empty()) {
        ensure!(
            matches!(row.get(1), Some((8..=15, 2))),
            "wrong context term"
        );
        changes += 1;
    }
    ensure!(
        changes == 480 && query[0].len() == 6,
        "wrong query controls"
    );
    Ok(())
}

fn query_buffers(
    training: &Sha256,
    width: usize,
    rows: &[Row],
    labels: &[i64],
    off_grid: bool,
) -> (Query, usize) {
    let mut hash = training.clone();
    let term = |&(j, v): &(usize, i64)| {
        let changed = off_grid && (8..16).contains(&j);
        (j, if changed { FRACTION } else { v as f64 })
    };
    let bytes = append_compressed(
        &mut hash,
        rows.iter().map(|row| row.iter().map(term)),
        false,
    );
    let mut decisions = Sha256::new();
    integers(&mut decisions, &LABELS);
    integers(&mut decisions, &labels[..rows.len()]);
    let check = Query {
        source: hex(hash),
        nnz: rows.iter().map(Row::len).sum(),
        shape: [rows.len(), width],
        decisions: hex(decisions),
    };
    (check, bytes)
}

fn rebuild(width: usize) -> Result<Fixture> {
    let rows = documents(width);
    let (train, query) = rows.split_at(TRAIN);
    let mut counts = [0_i64; CLASSES];
    let mut sums = vec![0_i64; CLASSES * width];
    let mut running = vec![0.; sums.len()];
    let mut targets = Vec::with_capacity(TRAIN);
    let mut dense = vec![0.; width];
    for row in train {
        let class = row[0].0;
        targets.push(LABELS[class]);
        counts[class] += 1;
        dense.fill(0.);
        let offset = class * width;
        for &(j, v) in row {
            sums[offset + j] += v;
            dense[j] = v as f64;
        }
        // Reproduce the *previous* dense running mean, including every
        // zero. Its rounding difference is part of the evidence.
        for (mean, v) in running[offset..offset + width].iter_mut().zip(&dense) {
            *mean += (v - *mean) / counts[class] as f64;
        }
    }
    ensure!(counts == [PER_CLASS; CLASSES], "class count mismatch");
    let exact: Vec<_> = sums.iter().map(|&v| v as f64 / PER_CLASS as f64).collect();
    let error = exact
        .iter()
        .zip(&running)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max);
    ensure!(
        error > 0. && error <= 1e-12,
        "lost the running-mean control"
    );

    controls(width, &sums, query)?;
    let labels = winners(&sums, width, query)?;
    let mut training = Sha256::new();
    let train_bytes = append_compressed(
        &mut training,
        train
            .iter()
            .map(|row| row.iter().map(|&(j, v)| (j, v as f64))),
        false,
    );
    integers(&mut training, &targets);
    let buffers = |rows: &[Row], off_grid| query_buffers(&training, width, rows, &labels, off_grid);
    let (batch, query_bytes) = buffers(query, false);
    Ok(Fixture {
        width,
        train_nnz: train.iter().map(Row::len).sum(),
        batch,
        off_grid: buffers(query, true).0,
        single: buffers(&query[..1], false).0,
        exact: centers(width, &exact),
        previous: centers(width, &running),
        error,
        sparse_bytes: train_bytes + TRAIN * 8 + query_bytes,
        dense_bytes: 8 * (TRAIN + (TRAIN + QUERY) * width),
    })
}
