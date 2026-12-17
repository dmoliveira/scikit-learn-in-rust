use sklearn_rust::{neighbors::*, *};

#[test]
fn squared_cutoffs_precede_rounding_and_work_in_every_layout() -> Result<()> {
    use DistanceMetric::{Euclidean, SquaredEuclidean};
    use SearchAlgorithm::{Brute, KdTree};
    let base = (1u64 << 26) as f64;
    let limit = base * base;
    assert_eq!(limit.sqrt(), (limit + 1.).sqrt());
    let rule = NearestNeighbors::new()
        .with_n_neighbors(2)
        .with_radius(limit);
    // Exercise a narrow tree candidate and a batch eligible for query panels.
    for width in [2, 33] {
        let mut x = Matrix::zeros((129, width));
        x.column_mut(0).fill(base);
        x.column_mut(1).fill(2.);
        x[[0, 1]] = 1.;
        x[[1, 1]] = 0.;
        let q = Matrix::zeros((17, width));
        let sx = csr::Features::from(&x).to_csr()?;
        let sq = csr::Features::from(&q).to_csr()?;
        let ordinary = rule.fit_with_metric(&x, Euclidean)?;
        assert_eq!(
            ordinary.effective_algorithm(),
            if width == 2 { KdTree } else { Brute }
        );
        assert_eq!(
            ordinary.kneighbors(Some(&q), None)?[0],
            [(0, base), (1, base)]
        );
        let dense = rule.fit_with_metric(&x, SquaredEuclidean)?;
        let sparse = rule.fit_sparse_with_metric(&sx, SquaredEuclidean)?;
        assert_eq!(dense.effective_algorithm(), Brute);
        let top = vec![vec![(1, limit), (0, limit + 1.)]; q.nrows()];
        let ball = vec![vec![(1, limit)]; q.nrows()];
        assert_eq!(dense.kneighbors(Some(&q), None)?, top);
        assert_eq!(dense.radius_neighbors(Some(&q), None)?, ball);
        assert_eq!(dense.kneighbors_sparse(&sq, None)?, top);
        assert_eq!(dense.radius_neighbors_sparse(&sq, None)?, ball);
        for rows in [(&q).into(), (&sq).into()] {
            assert_eq!(sparse.kneighbors(Some(rows), None)?, top);
            assert_eq!(sparse.radius_neighbors(Some(rows), None)?, ball);
        }
        assert!(
            rule.fit_owned_with_algorithm(x, SquaredEuclidean, KdTree)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn changing_one_power_reverses_the_winner_and_changes_the_closed_ball() -> Result<()> {
    use DistanceMetric::*;
    let x = array![[3., 0.], [2., 2.]];
    let q = array![[0., 0.]];
    let rule = NearestNeighbors {
        n_neighbors: 1,
        radius: 3.,
    };
    for metric in [Euclidean, Minkowski(2.)] {
        let index = rule.fit_with_metric(&x, metric)?;
        assert_eq!(index.effective_metric(), Euclidean);
        assert_eq!(index.kneighbors(Some(&q), None)?[0], [(1, 8f64.sqrt())]);
        assert_eq!(
            index.radius_neighbors(Some(&q), None)?[0],
            [(1, 8f64.sqrt()), (0, 3.)]
        );
    }
    for metric in [Manhattan, Minkowski(1.)] {
        let index = rule.fit_with_metric(&x, metric)?;
        assert_eq!(index.effective_metric(), Manhattan);
        assert_eq!(index.kneighbors(Some(&q), None)?[0], [(0, 3.)]);
        assert_eq!(index.radius_neighbors(Some(&q), None)?[0], [(0, 3.)]);
        assert!(index.radius_neighbors(Some(&q), Some(3f64.next_down()))?[0].is_empty());
    }
    for metric in [Cosine, Precomputed, Minkowski(3.), Minkowski(f64::NAN)] {
        assert!(rule.fit_with_metric(&x, metric).is_err());
    }
    let huge = rule.fit_with_metric(&array![[f64::MAX, f64::MAX]], Manhattan)?;
    assert!(huge.kneighbors(Some(&q), None).is_err());
    Ok(())
}

#[test]
fn manhattan_search_matches_integer_full_sort_across_pivots_and_duplicate_ids() -> Result<()> {
    let x = Matrix::from_shape_fn((311, 3), |(i, j)| ((i * (j + 3) / (j + 1)) % 7) as f64);
    let index = NearestNeighbors::new().fit_with_metric(&x, DistanceMetric::Manhattan)?;
    let nearest = index.kneighbors(None, Some(13))?;
    let within = index.radius_neighbors(None, Some(2.))?;
    for i in 0..x.nrows() {
        let mut all: Vec<_> = (0..x.nrows())
            .filter(|&j| i != j)
            .map(|j| {
                let d = (0..3)
                    .map(|c| (x[[i, c]] as u32).abs_diff(x[[j, c]] as u32))
                    .sum::<u32>();
                (d, j)
            })
            .collect();
        all.sort_unstable();
        let expected: Vec<_> = all.into_iter().map(|(d, j)| (j, f64::from(d))).collect();
        assert_eq!(nearest[i], expected[..13]);
        assert_eq!(
            within[i],
            expected[..expected.partition_point(|&(_, d)| d <= 2.)]
        );
    }
    Ok(())
}

#[test]
fn manhattan_batches_cannot_use_a_squared_distance_kernel() -> Result<()> {
    // Pad the reversing example to the panel, byte and normalized byte paths.
    for (width, rows, scale) in [(17, 33, 1.), (64, 128, 1.), (64, 1024, 255.)] {
        let mut x = Matrix::from_elem((rows, width), 1.);
        x.row_mut(0).fill(0.);
        x.row_mut(1).fill(0.);
        x[[0, 0]] = 3. / scale;
        x[[1, 0]] = 2. / scale;
        x[[1, 1]] = 2. / scale;
        let q = Matrix::zeros((33, width));
        let index = NearestNeighbors::new().fit_owned_with_metric(x, DistanceMetric::Manhattan)?;
        assert_eq!(
            index.kneighbors(Some(&q), Some(1))?,
            vec![vec![(0, 3. / scale)]; 33]
        );
    }
    Ok(())
}

#[test]
fn nearest_mean_keeps_sparse_ids_and_resolves_ties() -> Result<()> {
    let m = NearestCentroid::fit(&array![[7.], [0.], [9.], [4.]], &array![90, 2, 90, 2])?;
    assert_eq!(m.classes(), &[2, 90]);
    assert_eq!(m.centroids(), &array![[2.], [8.]]);
    assert_eq!(m.predict(&array![[5.], [5.01]])?, array![2, 90]);
    assert!(NearestCentroid::fit(&array![[0.]], &array![0]).is_err());
    Ok(())
}

#[test]
fn distinct_exact_squares_can_round_to_the_same_centroid_distance() -> Result<()> {
    // One dense query in a mostly empty batch. Both squared distances
    // are exactly representable, but comparing them before sqrt picks 99.
    let limit = (1_u64 << 22) as f64;
    let mut centers = Matrix::zeros((2, 128));
    let mut queries = Matrix::zeros((64, 128));
    for j in 0..126 {
        centers.column_mut(j).fill(limit);
        queries[[0, j]] = -limit;
    }
    centers[[0, 127]] = 1.;
    let squared = 126. * (2. * limit).powi(2);
    assert!(squared < squared + 1.);
    assert_eq!(squared.sqrt(), (squared + 1.).sqrt());
    let model = NearestCentroid::fit(&centers, &array![7, 99])?;
    let compressed = csr::Features::from(&queries).to_csr()?;
    let labels = model.predict_sparse(&compressed)?;
    assert_eq!(labels[0], 7);
    assert_eq!(labels[1], 99);
    assert_eq!(labels, model.predict(&queries)?);
    Ok(())
}

#[test]
fn centroid_counts_omitted_zeros_and_preserves_a_small_residual() -> Result<()> {
    use csr::{CsrMatrix, Features};

    // Interleave classes, store one explicit zero, and omit an entire
    // observation of class 7. Its second feature still averages over three.
    let x = CsrMatrix::new(
        (6, 2),
        vec![0, 1, 2, 3, 3, 5, 6],
        vec![0, 1, 0, 0, 1, 1],
        vec![1e16, 3., 1., -1e16, 0., -6.],
    )?;
    let y = array![99, 7, 99, 7, 99, 7];
    let q = array![[0., -1.], [1. / 6., -0.5], [0.25, 0.]];
    let sparse = Features::from(&q).to_csr()?;
    for fit in [
        NearestCentroid::fit_sparse(&x, &y)?,
        NearestCentroid::fit(&x.to_dense(), &y)?,
    ] {
        assert_eq!(fit.classes(), &[7, 99]);
        assert_eq!(fit.centroids(), &array![[0., -1.], [1. / 3., 0.]]);
        assert_eq!(fit.predict(&q)?, array![7, 7, 99]);
        assert_eq!(fit.predict_sparse(&sparse)?, array![7, 7, 99]);
        assert!(fit.predict_sparse(&x.transpose()).is_err());
    }
    assert!(NearestCentroid::fit_sparse(&x, &array![7, 99]).is_err());
    assert!(NearestCentroid::fit_sparse(&x, &Labels::zeros(6)).is_err());
    Ok(())
}

#[test]
fn centroid_mean_survives_both_subtraction_and_sum_overflow() -> Result<()> {
    let m = f64::MAX;
    let x = array![[m, -m, m, m], [m, m, -m, -m]].reversed_axes();
    let y = array![10, 10, 50, 50];
    let sparse = csr::Features::from(&x).to_csr()?;
    for fit in [
        NearestCentroid::fit(&x, &y)?,
        NearestCentroid::fit_sparse(&sparse, &y)?,
    ] {
        assert_eq!(fit.centroids(), &array![[0., m], [m, -m]]);
        // The second center is farther than f64 can represent, even when
        // the first center is an exact match.
        let q = array![[0., m]];
        assert!(fit.predict(&q).is_err());
        assert!(
            fit.predict_sparse(&csr::Features::from(&q).to_csr()?)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn a_subnormal_mean_decides_the_nearest_class() -> Result<()> {
    let unit = f64::from_bits(1);
    let x = array![[4. * unit], [0.], [0.], [0.]];
    let y = array![usize::MAX, 1, usize::MAX, 1];
    let q = array![[0.], [unit], [2. * unit]];
    let compressed = csr::Features::from(&q).to_csr()?;
    for fit in [
        NearestCentroid::fit(&x, &y)?,
        NearestCentroid::fit_sparse(&csr::Features::from(&x).to_csr()?, &y)?,
    ] {
        assert_eq!(fit.centroids(), &array![[0.], [2. * unit]]);
        assert_eq!(fit.predict(&q)?, array![1, 1, usize::MAX]);
        assert_eq!(fit.predict_sparse(&compressed)?, array![1, 1, usize::MAX]);
    }
    Ok(())
}

#[test]
fn centroid_workspace_is_independent_of_the_dense_training_rectangle() -> Result<()> {
    use csr::CsrMatrix;

    // A dense copy would require 20 GB. Only two class rows are retained.
    let n = 50_000;
    let x = CsrMatrix::new((n, n), vec![0; n + 1], vec![], vec![])?;
    let y = Labels::from_shape_fn(n, |i| i % 2);
    let fit = NearestCentroid::fit_sparse(&x, &y)?;
    assert_eq!(fit.centroids().dim(), (2, n));
    let q = CsrMatrix::new((1, n), vec![0, 1], vec![n - 1], vec![1.])?;
    assert_eq!(fit.predict_sparse(&q)?, array![0]);
    let huge = CsrMatrix::new((2, usize::MAX), vec![0; 3], vec![], vec![])?;
    assert!(NearestCentroid::fit_sparse(&huge, &array![1, 2]).is_err());
    Ok(())
}

#[test]
fn exact_matches_override_distant_rows_and_ties_use_original_ids() -> Result<()> {
    let x = array![[1.], [1.], [2.], [3.]];
    let q = array![[1.]];
    let model = KNeighborsClassifier::new()
        .with_n_neighbors(4)
        .with_weights(Weights::Distance)
        .fit(&x, &array![90, 7, 90, 4])?;
    assert_eq!(model.classes(), &[4, 7, 90]);
    assert_eq!(model.predict_proba(&q)?, array![[0., 0.5, 0.5]]);
    assert_eq!(model.predict(&q)?, array![7]);
    let y = array![1., 3., 50., 100.];
    let fit = KNeighborsRegressor::new()
        .with_n_neighbors(4)
        .with_weights(Weights::Distance)
        .fit(&x, &y)?;
    assert_eq!(fit.predict(&q)?, array![2.]);
    assert!(KNeighborsRegressor::new().fit(&x, &y).is_err());
    assert!(fit.predict(&array![[1., 2.]]).is_err());
    Ok(())
}

#[test]
fn top_k_matches_full_sort_across_many_cutoffs() -> Result<()> {
    let train = Matrix::from_shape_fn((1001, 1), |(i, _)| ((1000 - i) % 317) as f64);
    for k in [1, 3, 20, 501, 1001] {
        let index = KNeighborsTransformer(k).fit(&train)?;
        let queries = array![[3.5], [90.], [0.], [400.]];
        for (row, edges) in queries.rows().into_iter().zip(index.transform(&queries)?) {
            let mut all: Vec<_> = train
                .iter()
                .enumerate()
                .map(|(i, x)| (i, (row[0] - x).abs()))
                .collect();
            all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            assert_eq!(edges, &all[..k]);
        }
    }
    Ok(())
}

#[test]
fn wide_query_panels_match_individual_searches_including_ties_and_extreme_norms() -> Result<()> {
    let mut x = Matrix::from_shape_fn((83, 19), |(i, j)| ((i % 17) * (j + 3) % 13) as f64);
    for (i, value) in [1e-200, 2e-200, 1e200, -1e200].into_iter().enumerate() {
        x.row_mut(i).fill(value);
    }
    let index = NearestNeighbors::new().fit(&x)?;
    let queries = x.t().as_standard_layout().into_owned().reversed_axes();
    assert!(queries.as_slice().is_none());
    for k in [1, 5, 32] {
        let batched = index.kneighbors(Some(&queries), Some(k))?;
        let without_self = index.kneighbors(None, Some(k))?;
        for (i, row) in queries.rows().into_iter().enumerate() {
            let q = row.to_owned().insert_axis(Axis(0));
            let mut expected = index.kneighbors(Some(&q), Some(k + 1))?.remove(0);
            assert_eq!(batched[i], expected[..k]);
            expected.retain(|&(id, _)| id != i);
            assert_eq!(without_self[i], expected[..k]);
        }
    }
    // An unrepresentable distance must still be reported after the top-k fills.
    x.row_mut(82).fill(f64::MAX);
    assert!(
        NearestNeighbors::new()
            .fit(&x)?
            .kneighbors(Some(&queries), Some(1))
            .is_err()
    );
    Ok(())
}

#[test]
fn image_panels_keep_scalar_rounding_and_check_the_last_partial_panel() -> Result<()> {
    let pixels = 28 * 28;
    let mut x = Matrix::from_shape_fn((33, pixels), |(i, j)| {
        ((i * 31 + j * 7) % 256) as f64 / 255.
    });
    // The first two squared distances from zero differ by one ulp, but
    // their square roots tie. The earlier row must win even at k = 1.
    for i in 0..2 {
        x.row_mut(i).fill(0.);
        x[[i, 0]] = 1.;
    }
    x[[0, pixels - 1]] = 2_f64.powi(-26);
    let mut q = Matrix::from_shape_fn((pixels, 15), |(j, i)| x[[i + 2, j]]).reversed_axes();
    q.row_mut(14).fill(0.);
    let index = NearestNeighbors::new().fit(&x)?;
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    let scalar = NearestNeighbors::new().fit_owned(strided)?;
    for k in [1, 5] {
        let graph = index.kneighbors(Some(&q), Some(k))?;
        assert_eq!(graph, scalar.kneighbors(Some(&q), Some(k))?);
        assert_eq!(graph[14][0], (0, 1.));
    }
    q.row_mut(14).fill(f64::MAX);
    assert!(index.kneighbors(Some(&q), Some(1)).is_err());
    Ok(())
}

#[test]
fn wide_votes_match_single_queries_for_small_and_large_class_sets() -> Result<()> {
    let x = Matrix::from_shape_fn((113, 23), |(i, j)| ((i * (j + 11)) as f64).cos());
    let mut q = Matrix::from_shape_fn((19, 23), |(i, j)| ((i * j) as f64).sin());
    q.row_mut(8).assign(&x.row(40));
    for count in [3, 47] {
        let y = Labels::from_shape_fn(x.nrows(), |i| 100 + (i % count) * 7);
        for weights in [Weights::Uniform, Weights::Distance] {
            let fit = KNeighborsClassifier::new()
                .with_weights(weights)
                .fit(&x, &y)?;
            let probs = fit.predict_proba(&q)?;
            let labels = fit.predict(&q)?;
            for (i, row) in q.rows().into_iter().enumerate() {
                let one = row.to_owned().insert_axis(Axis(0));
                assert_eq!(probs.row(i), fit.predict_proba(&one)?.row(0));
                assert!((probs.row(i).sum() - 1.).abs() < 1e-12);
                let best = probs.row(i).iter().copied().fold(0., f64::max);
                let winner = probs.row(i).iter().position(|&v| v == best).unwrap();
                assert_eq!(labels[i], fit.classes()[winner]);
            }
        }
    }
    Ok(())
}

#[test]
fn image_search_matches_full_sort_across_layouts_and_panel_tails() -> Result<()> {
    for width in [13, 64, 513, 784] {
        let train = Matrix::from_shape_fn((41, width), |(i, j)| ((i % 17) * (j + 3) % 13) as f64);
        for train_layout in 0..3 {
            let x = match train_layout {
                0 => train.clone(),
                1 => train.t().as_standard_layout().into_owned().reversed_axes(),
                _ => train
                    .slice(ndarray::s![..;-1, ..])
                    .as_standard_layout()
                    .into_owned()
                    .slice_move(ndarray::s![..;-1, ..]),
            };
            if train_layout == 2 {
                assert!(
                    x.strides()[0] < 0,
                    "training layout 2 must have a negative row stride"
                );
            }
            let index = NearestNeighbors::new().fit_owned(x)?;
            for count in [7, 8, 9, 17] {
                let packed = Matrix::from_shape_fn((count, width), |(i, j)| {
                    ((i % 11) * (j + 5) % 13) as f64
                });
                for query_layout in 0..3 {
                    let queries = match query_layout {
                        0 => packed.clone(),
                        1 => packed.t().as_standard_layout().into_owned().reversed_axes(),
                        _ => packed
                            .slice(ndarray::s![..;-1, ..])
                            .as_standard_layout()
                            .into_owned()
                            .slice_move(ndarray::s![..;-1, ..]),
                    };
                    if query_layout == 2 {
                        assert!(
                            queries.strides()[0] < 0,
                            "query layout 2 must have a negative row stride"
                        );
                    }
                    for k in [1, 5, 40] {
                        let found = index.kneighbors(Some(&queries), Some(k))?;
                        for (query, actual) in queries.rows().into_iter().zip(found) {
                            let mut all: Vec<_> = train
                                .rows()
                                .into_iter()
                                .enumerate()
                                .map(|(id, row)| {
                                    let squared = query
                                        .iter()
                                        .zip(row)
                                        .fold(0., |sum, (&a, &b)| sum + (a - b) * (a - b));
                                    (id, squared.sqrt())
                                })
                                .collect();
                            all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                            assert_eq!(actual, all[..k]);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn extreme_but_representable_distances_are_not_exact_matches() -> Result<()> {
    for scale in [1e-200, 1e200] {
        let fit = KNeighborsRegressor::new()
            .with_n_neighbors(2)
            .with_weights(Weights::Distance)
            .fit(&array![[scale], [2. * scale]], &array![0., 3.])?;
        assert!((fit.predict(&array![[0.]])?[0] - 1.).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn ties_radius_boundary_and_distant_log_density() -> Result<()> {
    let x = array![[1.], [-1.], [3.]];
    let q = array![[0.]];
    assert_eq!(
        KNeighborsTransformer(1).fit(&x)?.transform(&q)?[0],
        vec![(0, 1.)]
    );
    assert_eq!(
        RadiusNeighborsTransformer(1.).fit(&x)?.transform(&q)?[0].len(),
        2
    );
    let kde = KernelDensity::fit(&q, 1.)?;
    let log = kde.score_samples(&array![[0.], [100.]])?;
    assert!((log[0] + 0.9189385332046727).abs() < 1e-12);
    assert!((log[0] - log[1] - 5000.).abs() < 1e-10);
    Ok(())
}

#[test]
fn gaussian_exponents_stay_in_bandwidth_units() -> Result<()> {
    let origin = array![[0.]];
    let normal = -0.5 * std::f64::consts::TAU.ln();
    for h in [f64::from_bits(1), 1e-200, 1e-160, 1., 1e200, f64::MAX] {
        let query = array![[0.], [h], [-h]];
        let fit = KernelDensity::fit(&array![[-h]], h)?;
        let scores = fit.score_samples(&query)?;
        for (&score, penalty) in scores.iter().zip([0.5, 2., 0.]) {
            assert!((score - (normal - h.ln() - penalty)).abs() < 2e-13);
        }
    }

    // Squaring would overflow even after division. Half the square fits.
    let fit = KernelDensity::fit(&origin, 1.)?;
    let log = fit.score_samples(&array![[1.6e154], [1.99e154]])?;
    assert!((log[0] / -1.28e308 - 1.).abs() < 1e-15);
    assert_eq!(log[1], f64::NEG_INFINITY);

    // A training point beyond representable log range has zero weight,
    // but still contributes to the denominator.
    for train in [array![[f64::MAX], [0.]], array![[0.], [f64::MAX]]] {
        let fit = KernelDensity::fit(&train, 1.)?;
        assert_eq!(fit.score_samples(&origin)?[0], normal - 2_f64.ln());
    }
    Ok(())
}

#[test]
fn gaussian_tail_weights_accumulate_on_either_side_of_the_peak() -> Result<()> {
    let tail = 20000;
    let expected = (tail as f64 * (-38_f64).exp()).ln_1p()
        - ((tail + 1) as f64).ln()
        - 0.5 * std::f64::consts::TAU.ln();
    for peak in [0, tail / 2, tail] {
        let mut x = Matrix::from_elem((tail + 1, 1), 76_f64.sqrt());
        x[[peak, 0]] = 0.;
        let fit = KernelDensity::fit(&x, 1.)?;
        let log = fit.score_samples(&array![[0.]])?[0];
        assert!((log - expected).abs() < 4e-15);
    }
    Ok(())
}

#[test]
fn nca_separates_neighboring_classes() -> Result<()> {
    let x = array![[-0.3], [-0.2], [0.2], [0.3]];
    let projection = NeighborhoodComponentsAnalysis {
        n_components: 1,
        max_iter: 40,
    }
    .fit(&x, &array![0, 0, 1, 1])?;
    assert!(projection.transform(&x)?[[3, 0]] > 0.3);
    Ok(())
}

#[test]
fn nca_subtracts_large_squared_distances_before_exponentiation() -> Result<()> {
    // For row zero, two hits have d² = a²+1, two misses d² = a²+4.
    // Each outer point has just its opposite-class partner at distance
    // one; other weights round to zero. Only the origin has a gradient.
    let cfg = NeighborhoodComponentsAnalysis {
        n_components: 2,
        max_iter: 1,
    };
    let hit = 1. / (1. + (-3_f64).exp());
    let gradient = 6. * hit * (1. - hit);
    let init = array![[1., 0.], [0., 1.]];
    for a in [64., 1e8, 2_f64.powi(40), 1e155, f64::MAX] {
        let x = array![[0., 0.], [a, 1.], [a, 2.], [-a, 1.], [-a, 2.]];
        let y = array![1, 1, 0, 1, 0];
        let fit = cfg.fit_initialized(&x, &y, &init, 1.)?;
        assert_eq!(fit.n_iter, 0);
        assert!((fit.objective - hit).abs() < 1e-14, "a={a:e}");
        assert!((fit.gradient_norm - gradient).abs() < 1e-14, "a={a:e}");
        let step = cfg.fit(&x, &y)?;
        assert_eq!(step.n_iter, 1);
        // The small control uses the ordinary rounded matrix product.
        let tol = if a == 64. { 2e-12 } else { 0. };
        assert!((step.components[[0, 0]] - 1.).abs() <= tol);
        assert_eq!(step.components[[0, 1]], 0.);
        assert_eq!(step.components[[1, 0]], 0.);
        assert!((step.components[[1, 1]] - 1. - gradient).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn nca_probability_can_round_to_one_before_its_slope_vanishes() -> Result<()> {
    let x = array![[0.], [1.], [8.]];
    let fit = NeighborhoodComponentsAnalysis {
        n_components: 1,
        max_iter: 1,
    }
    .fit(&x, &array![1, 1, 0])?;
    // The third point has no hits. The first two have one hit and one
    // miss, with squared distance gaps 64−1 and 49−1 respectively.
    let slope = |gap: f64| 2. * gap * (-gap).exp() / (1. + (-gap).exp()).powi(2);
    assert_eq!(fit.objective, 2.);
    assert!((fit.gradient_norm / (slope(63.) + slope(48.)) - 1.).abs() < 1e-14);
    Ok(())
}

#[test]
fn nca_mirrored_groups_cancel_even_with_three_distinct_weights() -> Result<()> {
    let a = f64::MAX;
    let x = array![
        [a, 1.],
        [a, 2.],
        [a, 3.],
        [0., 0.],
        [-a, 1.],
        [-a, 2.],
        [-a, 3.]
    ];
    let cfg = NeighborhoodComponentsAnalysis {
        n_components: 2,
        max_iter: 1,
    };
    let y = array![1, 0, 0, 1, 1, 0, 0];
    let fit = cfg.fit_initialized(&x, &y, &Matrix::eye(2), 1.)?;
    // Origin: weights proportional to (1, e^-3, e^-8) on each side.
    // Within each group only the two remaining heights contribute.
    let w = (-3_f64).exp();
    let v = (-8_f64).exp();
    let p = 1. / (1. + w + v);
    let q = 1. / (1. + w);
    assert!((fit.objective - (p + 2. * (0.5 + q))).abs() < 1e-14);
    let derivative = (6. * w + 16. * v) * p * p + 12. * w * q * q;
    assert!((fit.gradient_norm - derivative).abs() < 1e-14);
    let step = cfg.fit(&x, &y)?;
    assert_eq!(step.components.row(0), array![1., 0.]);
    assert_eq!(step.components[[1, 0]], 0.);
    assert!((step.components[[1, 1]] - 1. - derivative).abs() < 1e-14);
    Ok(())
}

#[test]
fn nca_overflowing_distances_cannot_hide_a_neighbor_or_create_one() -> Result<()> {
    let cfg = NeighborhoodComponentsAnalysis {
        n_components: 1,
        max_iter: 3,
    };
    let a = f64::MAX;
    for x in [array![[-a], [a], [-a], [a]], array![[a], [-a], [a], [-a]]] {
        let fit = cfg.fit(&x, &array![0, 1, 0, 1])?;
        assert_eq!((fit.n_iter, fit.objective, fit.gradient_norm), (0, 4., 0.));
    }
    // With no finite squared distances the two closest endpoints still
    // prefer zero, and the center splits its vote between both endpoints.
    let fit = cfg.fit(&array![[a], [0.], [-a]], &array![1, 1, 0])?;
    assert_eq!((fit.n_iter, fit.objective, fit.gradient_norm), (0, 1.5, 0.));
    Ok(())
}

#[test]
fn nca_constant_coordinates_do_not_supply_a_gradient() -> Result<()> {
    let mut x = array![[-2., 0.], [-1., 0.], [0., 0.], [3., 0.], [2., 0.]];
    let y = array![0, 0, 1, 0, 1];
    let cfg = NeighborhoodComponentsAnalysis {
        n_components: 1,
        max_iter: 3,
    };
    let baseline = cfg.fit(&x, &y)?;
    for offset in [2_f64.powi(50), -1e150, f64::MAX] {
        x.column_mut(1).fill(offset);
        let fit = cfg.fit(&x, &y)?;
        assert_eq!(fit.n_iter, baseline.n_iter);
        assert_eq!(fit.objective, baseline.objective);
        assert_eq!(fit.gradient_norm, baseline.gradient_norm);
        assert_eq!(fit.components, baseline.components);
    }
    // Optimizing on differences must not center the reported transform.
    let fit = cfg.fit_initialized(&x, &y, &array![[1., 0.25]], 1e6)?;
    assert_eq!(
        fit.objective,
        cfg.fit_initialized(&x, &y, &array![[1., 0.]], 1e6)?
            .objective
    );
    assert_eq!(fit.transform(&x)?[[0, 0]], 0.25 * f64::MAX);
    assert!(fit.transform(&array![[f64::MAX, f64::MAX]]).is_err());
    Ok(())
}

#[test]
fn kd_tree_matches_full_order_with_self_exclusion_duplicates_and_ties() -> Result<()> {
    let x = Matrix::from_shape_fn((305, 3), |(i, j)| ((i % 150) * (j * 11 + 7) % 37) as f64);
    let index = NearestNeighbors::new()
        .with_n_neighbors(7)
        .with_radius(5.)
        .fit(&x)?;
    let nearest = index.kneighbors(None, None)?;
    let within = index.radius_neighbors(None, None)?;
    for i in 0..x.nrows() {
        let mut all: Vec<_> = (0..x.nrows())
            .filter(|&j| i != j)
            .map(|j| {
                let d = (&x.row(i) - &x.row(j)).mapv(|v| v * v).sum().sqrt();
                (j, d)
            })
            .collect();
        all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        assert_eq!(nearest[i], all[..7]);
        all.retain(|v| v.1 <= 5.);
        assert_eq!(within[i], all);
    }
    assert!(index.kneighbors(None, Some(x.nrows())).is_err());
    let duplicates = index.radius_neighbors(Some(&x), Some(0.))?;
    assert_eq!(
        duplicates[0].len(),
        x.rows().into_iter().filter(|r| *r == x.row(0)).count()
    );
    Ok(())
}

#[test]
fn local_density_compares_training_rows_and_novel_observations() -> Result<()> {
    let x = array![[0.], [0.1], [0.2], [0.4], [6.]];
    let cfg = LocalOutlierFactor::new().with_n_neighbors(2);
    let m = cfg.fit(&x)?;
    assert_eq!(m.training_labels(), array![1, 1, 1, 1, -1]);
    assert!((m.negative_outlier_factor[4] + 30.4).abs() < 1e-6);
    let q = array![[0.15], [4.]];
    assert_eq!(m.predict(&q)?, array![1, -1]);
    assert!((m.score_samples(&q)?[0] + 0.875).abs() < 1e-8);
    let duplicates = cfg.fit(&Matrix::zeros((200, 2)))?;
    assert_eq!(
        duplicates.negative_outlier_factor,
        Vector::from_elem(200, -1.)
    );
    assert!(cfg.with_contamination(0.6).fit(&x).is_err());
    Ok(())
}

#[test]
fn radius_models_handle_empty_balls_boundaries_and_exact_matches() -> Result<()> {
    let x = array![[0.], [0.], [1.], [2.]];
    let y = array![7, 9, 7, 9];
    let q = array![[0.], [1.], [20.]];
    let cfg = RadiusNeighborsClassifier::new().with_weights(Weights::Distance);
    assert!(cfg.fit(&x, &y)?.predict(&q).is_err());
    let model = cfg.with_outlier_label(Some(15)).fit(&x, &y)?;
    assert_eq!(model.predict(&q)?, array![7, 7, 15]);
    assert_eq!(
        model.predict_proba(&q)?,
        array![[0.5, 0.5], [1., 0.], [0., 0.]]
    );
    assert_eq!(model.radius_neighbors(&q)?[1].len(), 4);
    let reg = RadiusNeighborsRegressor::new()
        .with_radius(0.)
        .fit(&x, &array![0., 2., 7., 9.])?;
    let pred = reg.predict(&q)?;
    assert_eq!([pred[0], pred[1]], [1., 7.]);
    assert!(pred[2].is_nan());
    assert!(cfg.with_radius(-1.).fit(&x, &y).is_err());
    Ok(())
}
