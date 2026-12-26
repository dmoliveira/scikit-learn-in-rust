//! Numeric cut estimation and feature-major byte storage.
use crate::{Matrix, Result, Vector, mt19937::Mt19937, preprocessing::quantiles};

pub(super) const MISSING: u8 = u8::MAX;
const SAMPLE_LIMIT: usize = 200_000;
// Keep +infinity available as the tree's observed-vs-missing sentinel.
const MAX_CUT: f64 = 1e300;

fn percentile(values: &[f64], q: f64) -> f64 {
    // Called only with more distinct values than bins, so the requested
    // rank always has two neighbors. NumPy interpolates from the upper
    // neighbor even at a non-integer rank (zero times infinity is NaN).
    let rank = q * values.len() as f64;
    let j = rank as usize;
    let (a, b) = (values[j - 1], values[j]);
    if a.is_infinite() || b.is_infinite() {
        let fraction = if rank.fract() == 0. { 0.5 } else { 0. };
        return b - (b - a) * fraction;
    }
    quantiles::landmark(values, 0, q)
}

fn thresholds<T>(
    sorted: &[T],
    limit: usize,
    value: impl Fn(&T) -> f64,
    percentile: impl Fn(f64) -> f64,
) -> Vec<f64> {
    let mut cuts = Vec::new();
    for pair in sorted.windows(2) {
        let (lo, hi) = (value(&pair[0]), value(&pair[1]));
        if lo == hi {
            continue;
        }
        if cuts.len() == limit - 1 {
            // More distinct values than bins. Preserve linspace's order
            // of operations: one ULP can turn a jump into an interior rank.
            let step = 100. / limit as f64;
            cuts.clear();
            cuts.extend(
                (1..limit)
                    .map(|j| percentile(j as f64 * step / 100.))
                    .filter(|v| !v.is_nan()),
            );
            cuts.dedup();
            break;
        }
        // Adjacent floats still have to fall on opposite sides of <=.
        let mid = lo.midpoint(hi);
        if !mid.is_nan() {
            cuts.push(if mid == hi && hi.is_finite() { lo } else { mid });
        }
    }
    // Match the reference order: deduplicate first, then clip.
    for cut in &mut cuts {
        *cut = cut.min(MAX_CUT);
    }
    cuts
}

// Only unweighted draws use this path. A prefix with enough different
// values proves that the full sample needs percentile cuts. Partition at
// those ranks instead of sorting the intervals between them. Both neighbors
// must be in place, including for the infinity rule in `percentile`.
fn sampled_cuts(values: &mut [f64], limit: usize) -> Vec<f64> {
    fn place(values: &mut [f64], base: usize, ranks: &[usize]) {
        if ranks.is_empty() {
            return;
        }
        let mid = ranks.len() / 2;
        let rank = ranks[mid];
        let (left, _, right) = values.select_nth_unstable_by(rank - base, f64::total_cmp);
        place(left, base, &ranks[..mid]);
        place(right, rank + 1, &ranks[mid + 1..]);
    }
    let mut prefix = values[..values.len().min(1024)].to_vec();
    prefix.sort_unstable_by(f64::total_cmp);
    prefix.dedup();
    if prefix.len() <= limit {
        values.sort_unstable_by(f64::total_cmp);
        return thresholds(values, limit, |&v| v, |q| percentile(values, q));
    }
    let step = 100. / limit as f64;
    let mut ranks = Vec::with_capacity(2 * limit);
    for i in 1..limit {
        let j = (i as f64 * step / 100. * values.len() as f64) as usize;
        ranks.extend([j - 1, j]);
    }
    ranks.dedup();
    place(values, 0, &ranks);
    thresholds(&prefix, limit, |&v| v, |q| percentile(values, q))
}

pub(super) struct Bins {
    pub thresholds: Vec<Vec<f64>>,
    // Original row indices, so derivatives need no second copy of X.
    pub columns: Vec<Vec<u8>>,
    // Held-out positions also contain MISSING. Only training rows count.
    pub has_missing: Vec<bool>,
}

impl Bins {
    pub fn fit(
        x: &Matrix,
        weights: Option<&Vector>,
        rows: &[usize],
        limit: usize,
        seed: u32,
    ) -> Result<Self> {
        // Apply weights exactly once when learning cuts: as frequencies
        // in one shared draw, or as masses in each column's exact CDF.
        let mut sample;
        let (fit_rows, weights) = if rows.len() > SAMPLE_LIMIT {
            let mass = weights.map(|w| rows.iter().map(|&i| w[i]).collect());
            sample = quantiles::resample(rows.len(), SAMPLE_LIMIT, mass, &mut Mt19937::new(seed))?;
            for id in &mut sample {
                *id = rows[*id];
            }
            (&sample[..], None)
        } else {
            (rows, weights)
        };
        let mut values = Vec::with_capacity(if weights.is_none() { fit_rows.len() } else { 0 });
        let mut pairs = Vec::with_capacity(if weights.is_some() { fit_rows.len() } else { 0 });
        let mut edges = Vec::with_capacity(x.ncols());
        let mut columns = Vec::with_capacity(x.ncols());
        let mut has_missing = Vec::with_capacity(x.ncols());
        // Gather the sample from a contiguous column, then reuse that
        // column to assign bins. Cap scratch even on much larger inputs.
        let sampled = rows.len() > SAMPLE_LIMIT && x.nrows() <= 2 * SAMPLE_LIMIT;
        let mut buffer = if sampled { vec![0.; x.nrows()] } else { vec![] };
        for col in x.columns() {
            let cuts = if sampled {
                for &i in rows {
                    buffer[i] = col[i];
                }
                values.clear();
                values.extend(fit_rows.iter().map(|&i| buffer[i]).filter(|v| !v.is_nan()));
                sampled_cuts(&mut values, limit)
            } else if let Some(w) = weights {
                pairs.clear();
                pairs.extend(fit_rows.iter().filter_map(|&i| {
                    let v = col[i];
                    (!v.is_nan() && w[i] > 0.).then_some((v, w[i]))
                }));
                quantiles::sort_cdf(&mut pairs);
                thresholds(
                    &pairs,
                    limit,
                    |p| p.0,
                    |q| quantiles::weighted(&pairs, q, true),
                )
            } else {
                values.clear();
                values.extend(fit_rows.iter().map(|&i| col[i]).filter(|v| !v.is_nan()));
                values.sort_unstable_by(f64::total_cmp);
                thresholds(&values, limit, |&v| v, |q| percentile(&values, q))
            };
            // Growth counts every row, including those with zero mass.
            let mut bins = vec![MISSING; x.nrows()];
            let mut missing = false;
            let feature = if sampled {
                ndarray::ArrayView1::from(&buffer)
            } else {
                col
            };
            for &i in rows {
                let v = feature[i];
                if v.is_nan() {
                    missing = true;
                } else {
                    bins[i] = cuts.partition_point(|&c| c < v) as u8;
                }
            }
            edges.push(cuts);
            columns.push(bins);
            has_missing.push(missing);
        }
        Ok(Self {
            thresholds: edges,
            columns,
            has_missing,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "local BenchAtlas matrices; run with benchatlas_bins.py"]
    fn profile_training_bins() -> Result<()> {
        use std::{hint::black_box, time::Instant};
        let path = std::env::var("BENCHATLAS_MATRIX").unwrap();
        let bytes = std::fs::read(path).unwrap();
        let (chunks, tail) = bytes.as_chunks::<8>();
        assert!(tail.is_empty());
        let width: usize = std::env::var("BENCHATLAS_WIDTH").unwrap().parse().unwrap();
        let values = chunks.iter().copied().map(f64::from_le_bytes).collect();
        let x = Matrix::from_shape_vec((chunks.len() / width, width), values).unwrap();
        let rows: Vec<_> = (0..x.nrows()).collect();
        let seed = super::super::HistBoostingSeeds::from_seed(42).split;
        let fit = || Bins::fit(&x, None, &rows, 64, seed);
        let reference = fit()?;
        for _ in 0..6 {
            let start = Instant::now();
            let bins = black_box(fit()?);
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(bins.thresholds, reference.thresholds);
            assert_eq!(bins.columns, reference.columns);
            println!("bin_ms={elapsed}");
        }
        Ok(())
    }

    #[test]
    fn select_matches_sorted_percentiles_including_infinities() {
        for n in [0, 257, 1021, 8191] {
            let mut values: Vec<_> = (0..n)
                .map(|i| match i % 71 {
                    0 => f64::NEG_INFINITY,
                    1 => f64::INFINITY,
                    2 => -0.,
                    3 => 0.,
                    _ => ((i * 313) % 1901) as f64 - 500.,
                })
                .collect();
            let mut sorted = values.clone();
            sorted.sort_unstable_by(f64::total_cmp);
            for limit in 2..=255 {
                let expected = thresholds(&sorted, limit, |&v| v, |q| percentile(&sorted, q));
                let actual = sampled_cuts(&mut values, limit);
                assert_eq!(actual, expected);
                values.rotate_left(n.min(317));
            }
        }
    }

    #[test]
    fn sample_still_counts_zero_weights_but_excludes_validation_rows() -> Result<()> {
        let n = SAMPLE_LIMIT + 15;
        let x = Matrix::from_shape_fn((n, 2), |(i, j)| {
            if i % 907 == 0 {
                f64::NAN
            } else {
                ((i * (j + 1)) % 1021) as f64
            }
        });
        let w = Vector::from_shape_fn(n, |i| (i % 4) as f64);
        let rows: Vec<_> = (7..n).rev().collect();
        let selected = Bins::fit(&x, Some(&w), &rows, 64, 42)?;
        let picks = quantiles::resample(
            rows.len(),
            SAMPLE_LIMIT,
            Some(rows.iter().map(|&i| w[i]).collect()),
            &mut Mt19937::new(42),
        )?;
        for j in 0..2 {
            let mut sorted: Vec<_> = picks
                .iter()
                .map(|&k| x[[rows[k], j]])
                .filter(|v| !v.is_nan())
                .collect();
            sorted.sort_unstable_by(f64::total_cmp);
            let expected = thresholds(&sorted, 64, |&v| v, |q| percentile(&sorted, q));
            assert_eq!(selected.thresholds[j], expected);
            for i in 0..n {
                let v = x[[i, j]];
                let bin = if i < 7 || v.is_nan() {
                    MISSING
                } else {
                    expected.iter().filter(|&&c| c < v).count() as u8
                };
                assert_eq!(selected.columns[j][i], bin);
            }
        }
        Ok(())
    }
}
