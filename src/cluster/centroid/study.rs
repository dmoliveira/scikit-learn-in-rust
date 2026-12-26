use super::{Assignments, Batch, Distances, Matrix, Result, Vector, nearest_labels};
use std::{hint::black_box, time::Instant};

fn fixture(n: usize, p: usize, k: usize) -> (Matrix, Matrix, Vector) {
    // Duplicate the last center. Cluster IDs lower than it win exact ties.
    let centers = Matrix::from_shape_fn((k, p), |(i, j)| (16 * i.min(k - 2) + j % 7) as f64);
    let mut x = Matrix::from_shape_fn((n, p), |(i, j)| {
        centers[[i % (k - 1), j]] + ((19 * i + 13 * j + i * j) % 17) as f64 / 8. - 1.
    });
    x.row_mut(0).assign(&(&centers.row(0) + 8.));
    let repeated = x.row(1).to_owned();
    x.row_mut(2).assign(&repeated);
    let weights = Vector::from_shape_fn(n, |i| {
        if i % 29 == 0 {
            0.
        } else {
            0.5 + (i % 3) as f64
        }
    });
    (x, centers, weights)
}

fn direct(x: &Matrix, centers: &Matrix, weights: &Vector) -> Assignments {
    let rows: Vec<_> = x
        .rows()
        .into_iter()
        .map(|row| {
            let mut best = (0, f64::INFINITY);
            for (i, center) in centers.rows().into_iter().enumerate() {
                let mut sum = 0.;
                for (&v, &c) in row.iter().zip(center) {
                    let d = v - c;
                    sum += d * d;
                }
                if sum < best.1 {
                    best = (i, sum);
                }
            }
            best
        })
        .collect();
    let inertia = rows.iter().zip(weights).map(|(&(_, d), &w)| d * w).sum();
    Assignments { rows, inertia }
}

#[test]
fn dense_assignment_keeps_near_ties_and_the_last_unpadded_center() -> Result<()> {
    let origin = 1e12_f64;
    let x = Matrix::from_shape_fn((65, 33), |(i, j)| {
        if j == 32 && i % 2 == 1 {
            origin.next_up()
        } else {
            origin
        }
    });
    let weights = Vector::ones(x.nrows());
    // The first and final centers straddle a large common offset. One ULP
    // in the final coordinate breaks the tie in favor of the last center.
    for k in [4, 7, 8, 9, 10, 11, 12, 13, 17, 20, 23, 25, 29, 35, 37] {
        let mut centers = Matrix::from_elem((k, x.ncols()), origin + 5.);
        centers.row_mut(0).fill(origin - 1.);
        centers.row_mut(k - 1).fill(origin + 1.);
        let expected = direct(&x, &centers, &weights);
        assert_eq!(expected.rows[0].0, 0);
        assert_eq!(expected.rows[1].0, k - 1);
        let batch = Batch::new((&x).into(), None)?;
        assert_eq!(batch.assign(&centers)?.rows, expected.rows);
        assert_eq!(nearest_labels((&x).into(), &centers)?, expected.labels());
    }
    Ok(())
}

#[test]
fn nonfinite_queries_and_distance_overflow_remain_distinct() {
    for (p, k) in [(1, 2), (3, 4), (15, 3), (257, 10)] {
        let centers = Matrix::zeros((k, p));
        let mut x = Matrix::zeros((1025, p));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
            x[[1024, p - 1]] = bad;
            let err = nearest_labels((&x).into(), &centers).unwrap_err();
            assert!(err.contains(if bad.is_finite() { "overflow" } else { "NaN" }));
        }
        assert!(nearest_labels((&Matrix::zeros((0, p))).into(), &centers).is_err());
    }
}

#[test]
fn dense_lloyd_agrees_with_direct_distances_and_strided_updates() -> Result<()> {
    for p in [32, 784] {
        for k in 7..=10 {
            let (x, centers, weights) = fixture(97, p, k);
            let column_major = x.t().as_standard_layout().into_owned().reversed_axes();
            let plain = Batch::new((&column_major).into(), Some(&weights))?;
            let batch = Batch::new((&x).into(), Some(&weights))?;
            let expected = direct(&x, &centers, &weights);
            let observed = batch.assign(&centers)?;
            assert_eq!(observed.rows, expected.rows);
            assert_eq!(observed.inertia, expected.inertia);
            assert_eq!(observed.rows[0].0, 0);
            assert_eq!(observed.rows[1], observed.rows[2]);
            assert!(observed.rows.iter().all(|&(id, _)| id != k - 1));
            assert_eq!(nearest_labels((&x).into(), &centers)?, expected.labels());
            let (updated, mass) = batch.update(&centers, &observed, None)?;
            assert!(mass[k - 1] > 0.);
            assert_eq!((updated, mass), plain.update(&centers, &expected, None)?);
            let (centers_a, fit_a, iters_a) = batch.lloyd(centers.clone(), 8, 0.)?;
            let (centers_b, fit_b, iters_b) = plain.lloyd(centers, 8, 0.)?;
            assert_eq!(
                (centers_a, fit_a.rows, fit_a.inertia, iters_a),
                (centers_b, fit_b.rows, fit_b.inertia, iters_b)
            );
        }
    }
    Ok(())
}

#[test]
fn wide_lloyd_matches_full_scans_after_empty_cluster_repair() -> Result<()> {
    // Exercise each packing width, including a partial block and padded lanes.
    for (n, k) in [(513, 8), (514, 9), (515, 11), (1027, 17)] {
        let (x, centers, weights) = fixture(n, 257, k);
        let column_major = x.t().as_standard_layout().into_owned().reversed_axes();
        let plain = Batch::new((&column_major).into(), Some(&weights))?;
        let batch = Batch::new((&x).into(), Some(&weights))?;
        let (a, fit, steps) = batch.lloyd(centers.clone(), 12, 0.)?;
        let (b, expected, count) = plain.lloyd(centers, 12, 0.)?;
        assert_eq!(
            (a, fit.rows, fit.inertia, steps),
            (b, expected.rows, expected.inertia, count)
        );
    }
    Ok(())
}

#[test]
fn moving_winners_rescan_on_ties_and_uncertain_norms() -> Result<()> {
    let mut x = Matrix::zeros((515, 256));
    x[[1, 0]] = 1.0_f64.next_up();
    x[[2, 0]] = 1.0_f64.next_down();
    x[[3, 0]] = 1.;
    let weights = Vector::ones(x.nrows());
    let batch = Batch::new((&x).into(), None)?;
    let mut centers = Matrix::from_elem((10, 256), 5.);
    centers.row_mut(0).fill(0.);
    centers[[0, 0]] = 2.;
    centers.row_mut(9).fill(0.);
    let mut assigned = batch.assign(&centers)?;
    let mut lower = super::bounds::workspace(batch, &centers).unwrap();
    // Center 9 starts on top of the origin, then moves beyond its rival.
    // Trying the previous winner is cheap but can no longer certify it.
    for value in [0., 0.25, 1., 2., 3., 1e160, 0., 1e-160] {
        let old = centers.clone();
        centers[[9, 0]] = value;
        let expected = direct(&x, &centers, &weights);
        let changed = assigned.labels() != expected.labels();
        assert_eq!(
            batch.reassign(&centers, &mut assigned, Some((&old, &mut lower)))?,
            changed
        );
        assert_eq!(assigned.rows, expected.rows);
        assert_eq!(assigned.inertia, expected.inertia);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn certified_steps_match_ordered_scans_at_both_stopping_rules() -> Result<()> {
    let x = Matrix::from_shape_fn((2049, 257), |(i, j)| {
        (i % 8) as f64 + ((i * 7 + j * 3) % 23) as f64 / 100.
    });
    let initial = x.select(crate::Axis(0), &[0, 1, 2, 3, 4, 5, 6, 7]);
    let column_major = x.t().as_standard_layout().into_owned().reversed_axes();
    let plain = Batch::new((&column_major).into(), None)?;
    let batch = Batch::new((&x).into(), None)?;
    for (limit, tol, steps) in [(1, 0., 1), (8, 0., 2), (8, 100., 1)] {
        let mut centers = initial.clone();
        let (count, _) = super::products::advance(batch, &mut centers, limit, tol);
        assert_eq!(count, steps);
        let (want, full, n) = plain.lloyd(initial.clone(), limit, tol)?;
        let (got, fit, m) = batch.lloyd(initial.clone(), limit, tol)?;
        assert_eq!((m, n), (steps, steps));
        assert_eq!(centers, want);
        assert_eq!(
            (got, fit.rows, fit.inertia),
            (want, full.rows, full.inertia)
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn uncertain_late_block_discards_partial_sums_and_resumes_at_the_last_mean() -> Result<()> {
    let mut x = Matrix::zeros((3072, 256));
    for i in 0..x.nrows() {
        x[[i, 0]] = (4 * (i % 8)) as f64;
    }
    let means = x.select(crate::Axis(0), &[0, 1, 2, 3, 4, 5, 6, 7]);
    let mut initial = means.clone();
    initial[[0, 0]] = 1.;
    x[[0, 0]] = -2.;
    x[[3064, 0]] = 2.; // Nearest to 1 initially, then tied between 0 and 4.
    let batch = Batch::new((&x).into(), None)?;
    let mut centers = initial.clone();
    assert_eq!(
        super::products::advance(batch, &mut centers, 8, 0.),
        (1, false)
    );
    assert_eq!(centers, means);
    let (got, fit, steps) = batch.lloyd(initial, 8, 0.)?;
    assert_eq!(
        (got, steps, fit.rows[3064], fit.inertia),
        (means, 2, (0, 4.), 8.)
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn prediction_product_keeps_feature_order_and_ambiguous_winners() -> Result<()> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let (mut x, mut centers, _) = fixture(1025, 256, 8);
        centers.row_mut(0).fill(0.);
        centers.row_mut(1).fill(0.);
        centers[[1, 0]] = 2.;
        x.row_mut(0).fill(0.);
        x[[0, 0]] = 1.;
        x.row_mut(1).fill(0.);
        x[[1, 0]] = 1. + f64::EPSILON;
        let mut labels = vec![0; x.nrows()];
        let mut distances = vec![0.; x.nrows()];
        for offset in [0., 1e12] {
            x += offset;
            centers += offset;
            let metric = Distances::for_search((&x).into(), &centers, x.nrows())?;
            assert!(super::products::predict(
                &x,
                &metric,
                &mut labels,
                &mut distances
            ));
            for i in 0..x.nrows() {
                assert_eq!((labels[i], distances[i]), metric.nearest(i));
            }
        }
        x[[1024, 255]] = 1e154;
        let metric = Distances::for_search((&x).into(), &centers, x.nrows())?;
        assert!(!super::products::predict(
            &x,
            &metric,
            &mut labels,
            &mut distances
        ));
        Ok(())
    })
}

#[cfg(target_os = "macos")]
#[test]
fn product_screen_yields_to_repair_cancellation_and_extreme_scales() -> Result<()> {
    for (scale, offset) in [(1., 0.), (1., 1e12), (1e-160, 0.), (1e154, 0.)] {
        let x = Matrix::from_shape_fn((1024, 256), |(i, j)| {
            offset + if j == 0 { (i % 8) as f64 * scale } else { 0. }
        });
        let mut initial = x.select(crate::Axis(0), &[0, 1, 2, 3, 4, 5, 6, 7]);
        if (scale, offset) == (1., 0.) {
            initial[[7, 0]] = 20.; // No ties, but one center has no members.
        }
        let batch = Batch::new((&x).into(), None)?;
        let mut centers = initial.clone();
        assert_eq!(
            super::products::advance(batch, &mut centers, 3, 0.),
            (0, false)
        );
        assert_eq!(centers, initial);
        let (got, fit, _) = batch.lloyd(initial, 3, 0.)?;
        let expected = direct(&x, &got, &Vector::ones(x.nrows()));
        assert_eq!((fit.rows, fit.inertia), (expected.rows, expected.inertia));
    }
    Ok(())
}

fn elapsed_ms(mut phase: impl FnMut()) -> [f64; 5] {
    phase();
    std::array::from_fn(|_| {
        let start = Instant::now();
        phase();
        start.elapsed().as_secs_f64() * 1000.
    })
}

#[test]
#[ignore = "release-mode profiling; run with RAYON_NUM_THREADS=1"]
fn profile_dense_lloyd() -> Result<()> {
    for p in [32, 784] {
        for k in 7..=10 {
            let n = 4096;
            let (x, centers, weights) = fixture(n, p, k);
            let batch = Batch::new((&x).into(), Some(&weights))?;
            let prepare = elapsed_ms(|| {
                black_box(Distances::for_search((&x).into(), &centers, n).unwrap());
            });
            let search = Distances::for_search((&x).into(), &centers, n)?;
            let mut pairs = vec![(0, 0.); n];
            let assign = elapsed_ms(|| {
                for (i, pair) in pairs.iter_mut().enumerate() {
                    *pair = search.nearest(i);
                }
                black_box(&pairs);
            });
            let assigned = batch.assign(&centers)?;
            assert_eq!(pairs, assigned.rows);
            let update = elapsed_ms(|| {
                black_box(batch.update(&centers, &assigned, None).unwrap());
            });
            let predict = elapsed_ms(|| {
                black_box(nearest_labels((&x).into(), &centers).unwrap());
            });
            println!(
                "{{\"rows\":{n},\"features\":{p},\"centers\":{k},\"prepare_ms\":{prepare:?},\
                 \"assign_ms\":{assign:?},\"update_ms\":{update:?},\"predict_ms\":{predict:?}}}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "release-mode profiling; run with RAYON_NUM_THREADS=1"]
fn profile_unit_updates() -> Result<()> {
    // Repair the duplicate start before timing, so sorting distant rows
    // doesn't obscure the cost of the ordinary, unweighted pass.
    for (n, p) in [(60000, 32), (1797, 64), (8192, 128), (4096, 784)] {
        let (x, centers, _) = fixture(n, p, 10);
        let batch = Batch::new((&x).into(), None)?;
        let (centers, assignments, _) = batch.lloyd(centers, 1, 0.)?;
        let update = || batch.update(&centers, &assignments, None);
        let ones = Vector::ones(n);
        let weighted = Batch::new((&x).into(), Some(&ones))?;
        let expected = weighted.update(&centers, &assignments, None)?;
        assert!(expected.1.iter().all(|&mass| mass > 0.));
        assert_eq!(update()?, expected);
        let times = elapsed_ms(|| {
            black_box(update().unwrap());
        });
        println!("{{\"rows\":{n},\"features\":{p},\"centers\":10,\"update_ms\":{times:?}}}");
    }
    Ok(())
}

#[test]
#[ignore = "release-mode profiling; run with RAYON_NUM_THREADS=1"]
fn profile_lloyd_iterations() -> Result<()> {
    use crate::mt19937::Mt19937;

    // Time a sequence of center moves, not just the first assignment. Vary
    // separation to cover both stable winners and overlapping clusters.
    let (n, k) = (2048, 10);
    for p in [32, 128, 784] {
        for separation in [0., 0.3, 2.] {
            let mut rng = Mt19937::new(642);
            let means = Matrix::from_shape_fn((k, p), |_| rng.normal() * separation);
            let x = Matrix::from_shape_fn((n, p), |(i, j)| means[[i % k, j]] + rng.normal());
            let weights = Vector::from_shape_fn(n, |i| (i % 13) as f64 / 4.);
            let batch = Batch::new((&x).into(), Some(&weights))?;
            let start = Matrix::from_shape_fn((k, p), |(i, j)| x[[i, j]]);
            let fit = || batch.lloyd(start.clone(), 12, 0.);
            let (centers, rows, steps) = fit()?;
            let expected = direct(&x, &centers, &weights);
            assert_eq!(rows.rows, expected.rows);
            assert_eq!(rows.inertia, expected.inertia);
            let times = elapsed_ms(|| {
                black_box(fit().unwrap());
            });
            println!(
                "{{\"rows\":{n},\"features\":{p},\"centers\":{k},\"separation\":{separation},\
                 \"steps\":{steps},\"inertia\":{},\"fit_ms\":{times:?}}}",
                rows.inertia
            );
        }
    }
    Ok(())
}
