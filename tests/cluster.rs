use sklearn_rust::cluster::{AffinityPropagation, Preference};
use sklearn_rust::{
    cluster::{
        BisectingKMeans, BisectingStrategy, CentroidInit, DBSCAN, KMeans, MeanShift,
        MiniBatchKMeans, estimate_bandwidth, get_bin_seeds,
    },
    csr::{CsrMatrix, Features},
    *,
};

#[test]
fn radius_includes_boundary_and_border_does_not_join_components() -> Result<()> {
    // The first sample borders both clusters but has only three neighbors.
    let x = array![
        [0.],
        [1.],
        [1.5],
        [1.5],
        [1.5],
        [-1.],
        [-1.5],
        [-1.5],
        [-1.5],
        [12.]
    ];
    let fit = DBSCAN::new(1.).with_min_samples(4).fit(&x)?;
    assert_eq!(fit.labels, array![0, 0, 0, 0, 0, 1, 1, 1, 1, -1]);
    assert_eq!(fit.n_clusters, 2);
    assert_eq!(fit.core_sample_indices, (1..9).collect::<Vec<_>>());
    assert_eq!(fit.components.dim(), (8, 1));
    let csr = Features::from(&x).to_csr()?;
    let sparse = DBSCAN::new(1.).with_min_samples(4).partition(&csr, None)?;
    assert_eq!(sparse.labels, fit.labels);
    assert_eq!(sparse.core_sample_indices, fit.core_sample_indices);
    assert_eq!(sparse.n_clusters, 2);
    let none = DBSCAN::new(0.1).fit(&x)?;
    assert_eq!(none.n_clusters, 0);
    assert_eq!(none.components.dim(), (0, 1));
    Ok(())
}

#[test]
fn inhibitory_weight_and_extreme_geometry() -> Result<()> {
    let x = array![[0., 0.], [3., 4.], [100., 0.]];
    let cfg = DBSCAN::new(5.).with_min_samples(2);
    assert_eq!(cfg.fit_predict(&x)?, array![0, 0, -1]);
    assert_eq!(
        cfg.fit_with_sample_weight(&x, &array![2., -1., 3.])?.labels,
        array![-1, -1, 0]
    );
    assert_eq!(
        cfg.fit_with_sample_weight(&x, &array![0., 0., 0.]).err(),
        Some("sample weights must not all be zero")
    );
    for scale in [1e-200, 1e200] {
        let q = array![[0., 0., 1e300], [scale, scale, 1e300]];
        let csr = Features::from(&q).to_csr()?;
        let rule = DBSCAN::new(scale).with_min_samples(2);
        assert_eq!(rule.fit_predict(&q)?, array![-1, -1]);
        assert_eq!(rule.fit_predict(&csr)?, array![-1, -1]);
    }
    assert!(DBSCAN::new(0.).fit(&x).is_err());
    Ok(())
}

#[test]
fn sparse_radius_includes_empty_rows_and_counts_negative_neighbors() -> Result<()> {
    // The two origins differ only in storage. (3,4) touches both and
    // (6,8), but the origins cannot see the inhibitory weight at (6,8).
    let x = CsrMatrix::new(
        (5, 2),
        vec![0, 0, 1, 3, 5, 6],
        vec![0, 0, 1, 0, 1, 1],
        vec![-0., 3., 4., 6., 8., 100.],
    )?;
    let rule = DBSCAN::new(5.).with_min_samples(3);
    let plain = rule.partition(&x, None)?;
    assert_eq!(plain.labels, array![0, 0, 0, 0, -1]);
    assert_eq!(plain.core_sample_indices, [0, 1, 2]);
    let w = array![1., 1., 1., -3., 0.];
    let signed = rule.partition(&x, Some(&w))?;
    assert_eq!(signed.labels, array![0, 0, 0, -1, -1]);
    assert_eq!(signed.core_sample_indices, [0, 1]);
    assert_eq!(
        signed.labels,
        rule.fit_with_sample_weight(&x.to_dense(), &w)?.labels
    );
    assert!(rule.partition(&x, Some(&Vector::zeros(5))).is_err());
    assert!(rule.partition(&x, Some(&Vector::ones(4))).is_err());
    assert!(
        rule.partition(&x, Some(&Vector::from_elem(5, f64::MAX)))
            .is_err()
    );
    let outside = DBSCAN::new(5_f64.next_down())
        .with_min_samples(3)
        .partition(&x, None)?;
    assert_eq!(outside.n_clusters, 0);
    assert!(outside.core_sample_indices.is_empty());
    assert_eq!(outside.labels, Array1::from_elem(5, -1));
    Ok(())
}

#[test]
fn zero_storage_does_not_reorder_cancelling_weights() -> Result<()> {
    let rule = DBSCAN::new(1.).with_min_samples(1);
    let w = array![2_f64.powi(54), -2_f64.powi(54), 1.];
    let x = array![[0.], [0.], [-0.]];
    let implicit = Features::from(&x).to_csr()?;
    let explicit = CsrMatrix::new((3, 1), vec![0, 0, 0, 1], vec![0], vec![-0.])?;
    for rows in [Features::from(&x), (&implicit).into(), (&explicit).into()] {
        let fit = rule.partition(rows, Some(&w))?;
        assert_eq!(fit.core_sample_indices, [0, 1, 2]);
        assert_eq!(fit.labels, array![0, 0, 0]);
    }
    Ok(())
}

#[test]
fn sparse_zero_cut_cannot_split_a_chain_that_reaches_zero_at_the_boundary() -> Result<()> {
    // In each group the first coordinate reaches zero via the middle row.
    // The two other coordinates separate groups, including negative values.
    let x = array![
        [0., 0., 0.],
        [1., 0., 0.],
        [2., 0., 0.],
        [0., -4., 0.],
        [1., -4., 0.],
        [2., -4., 0.],
        [0., 0., 4.],
        [1., 0., 4.],
        [2., 0., 4.]
    ];
    for scale in [1e-200, 1., 1e200] {
        let rows = &x * scale;
        let csr = Features::from(&rows).to_csr()?;
        let rule = DBSCAN::new(scale).with_min_samples(3);
        let result = rule.partition(&csr, None)?;
        assert_eq!(result.core_sample_indices, [1, 4, 7]);
        assert_eq!(result.labels, array![0, 0, 0, 1, 1, 1, 2, 2, 2]);
        assert_eq!(result.labels, rule.fit_predict(&rows)?);
    }
    Ok(())
}

#[test]
fn magnitude_gap_preserves_an_inhibitory_neighbor_exactly_at_the_radius() -> Result<()> {
    // At 2 the negative point still touches 1, keeping its mass at 2.
    // Move it one ulp outward and 1 becomes core. Column 1, not column 0,
    // is the widest; the last two rows also test the 1-to-8 separation.
    let weights = array![2., 1., -1., 1., 2.];
    let rule = DBSCAN::new(1.).with_min_samples(3);
    for sign in [-1., 1.] {
        for edge in [2_f64.next_down(), 2., 2_f64.next_up()] {
            let rows = array![
                [0., 1.],
                [sign, 1.],
                [sign * edge, 1.],
                [sign, 8.],
                [sign, 9.]
            ];
            let csr = Features::from(&rows).to_csr()?;
            let strided = rows.t().as_standard_layout().to_owned().reversed_axes();
            for data in [Features::from(&rows), (&strided).into(), (&csr).into()] {
                let fit = rule.partition(data, Some(&weights))?;
                let core: &[usize] = if edge <= 2. {
                    &[0, 3, 4]
                } else {
                    &[0, 1, 3, 4]
                };
                assert_eq!(fit.core_sample_indices, core);
                assert_eq!(fit.labels, array![0, 0, -1, 1, 1]);
            }
        }
    }
    Ok(())
}

#[test]
fn dbscan_needs_no_workspace_per_unobserved_feature_or_neighbor_pair() -> Result<()> {
    let (n, p) = (20_000, 1_000_000_000);
    let x = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        vec![p - 1; n],
        (0..n).map(|i| (i / 2) as f64).collect(),
    )?;
    let fit = DBSCAN::new(0.5).with_min_samples(2).partition(&x, None)?;
    assert_eq!(fit.n_clusters, n / 2);
    assert_eq!(fit.core_sample_indices.len(), n);
    assert_eq!(fit.labels, Array1::from_shape_fn(n, |i| (i / 2) as isize));
    Ok(())
}

#[test]
fn separated_clouds_and_degenerate_rows() -> Result<()> {
    let x = array![[0., 0.], [0., 2.], [8., 0.], [8., 2.]];
    let m = KMeans::new(2).fit(&x)?;
    assert_eq!(m.inertia, 4.);
    assert_eq!(m.labels[0], m.labels[1]);
    assert_ne!(m.labels[0], m.labels[2]);
    assert_eq!(m.labels, m.predict(&x)?);
    let same = Matrix::ones((5, 2));
    assert_eq!(KMeans::new(3).fit(&same)?.inertia, 0.);
    assert!(KMeans::new(0).fit(&x).is_err());
    Ok(())
}

#[test]
fn greedy_seeding_ranks_trials_even_when_every_square_rounds_to_zero() -> Result<()> {
    // Seed 2 starts at 1, then draws 0 and 4 (probabilities 1/10 and
    // 9/10). The second trial leaves one unit of loss instead of nine.
    let u = 2_f64.powi(-700);
    let x = array![[0.], [u], [4. * u]];
    let csr = Features::from(&x).to_csr()?;
    for rows in [Features::from(&x), Features::from(&csr)] {
        let mini = MiniBatchKMeans {
            seed: 2,
            reassignment_ratio: 0.,
            ..MiniBatchKMeans::new(2)
        }
        .partial_fit(rows)?;
        assert_eq!(mini.centers(), &array![[0.5 * u], [4. * u]]);
        assert_eq!(mini.labels, Some(array![0, 0, 1]));
        assert_eq!(mini.inertia, Some(0.));
    }
    Ok(())
}

#[test]
fn greedy_seeding_distinguishes_equal_rounded_trial_costs() -> Result<()> {
    // Seed 1 starts at zero, then draws h before u. Both have initial
    // mass w*u² = v*h². Adding h leaves w*u²; adding u leaves only
    // v*(h-u)², strictly less even though h-u rounds to h.
    let cfg = KMeans {
        seed: 1,
        max_iter: 1,
        ..KMeans::new(2)
    };
    for (u, h, w, v) in [
        (1., 2_f64.powi(60), 2_f64.powi(120), 1.),
        (
            f64::from_bits(1),
            2_f64.powi(-550),
            2_f64.powi(950),
            2_f64.powi(-98),
        ),
    ] {
        let x = array![[0.], [u], [h]];
        let csr = Features::from(&x).to_csr()?;
        for rows in [Features::from(&x), Features::from(&csr)] {
            let fit = cfg.fit_with_sample_weight(rows, &array![w, w, v])?;
            assert_eq!(fit.centers, array![[0.], [u]]);
            assert_eq!(fit.labels, array![0, 1, 1]);
        }
    }
    Ok(())
}

#[test]
fn the_third_seed_can_win_by_one_tiny_square() -> Result<()> {
    // Seed 31 picks the origin and the high point, then tries the left
    // endpoint twice before the right. Covering the right endpoint
    // leaves a cost of w rather than w*(1+u²). The last axis is constant.
    let u = f64::from_bits(1);
    let h = f64::MAX;
    let x = array![[-1., 0., h], [0., 0., h], [1., u, h], [0., 128., h]];
    let csr = Features::from(&x).to_csr()?;
    for rows in [Features::from(&x), Features::from(&csr)] {
        for w in [1., u] {
            let fit = KMeans {
                seed: 31,
                max_iter: 1,
                ..KMeans::new(3)
            }
            .fit_with_sample_weight(rows, &Vector::from_elem(4, w))?;
            assert_eq!(fit.labels, array![0, 0, 2, 1]);
            assert_eq!(
                fit.centers,
                array![[-0.5, 0., h], [0., 128., h], [1., u, h]]
            );
        }
    }
    Ok(())
}

#[test]
fn greedy_seeding_keeps_the_first_draw_on_a_true_tie() -> Result<()> {
    // Seed 1 starts in the middle, then draws +u before -u. Either
    // endpoint leaves exactly one uncovered point at squared distance 2u².
    let u = 2_f64.powi(-700);
    let x = array![[-u, u], [0., 0.], [u, -u]];
    let csr = Features::from(&x).to_csr()?;
    for rows in [Features::from(&x), Features::from(&csr)] {
        let fit = MiniBatchKMeans {
            seed: 1,
            reassignment_ratio: 0.,
            ..MiniBatchKMeans::new(2)
        }
        .partial_fit(rows)?;
        assert_eq!(fit.centers() / u, array![[-0.5, 0.5], [1., -1.]]);
        assert_eq!(fit.labels, Some(array![0, 0, 1]));
    }
    Ok(())
}

#[test]
fn tiny_and_normal_squares_share_the_same_draw() -> Result<()> {
    // Seed 1 starts at zero. The far point is 2^29 times farther away,
    // but its mass is half that of the near point. Both are tried, in
    // that order. The near point wins and takes the far point with it.
    let u = 2_f64.powi(-539);
    let x = array![[0.], [u], [2_f64.powi(-510)]];
    let w = 2_f64.powi(59);
    let weights = array![w, w, 1.];
    let cfg = KMeans {
        seed: 1,
        max_iter: 1,
        ..KMeans::new(2)
    };
    let csr = Features::from(&x).to_csr()?;
    for rows in [Features::from(&x), Features::from(&csr)] {
        let fit = cfg.fit_with_sample_weight(rows, &weights)?;
        assert_eq!(fit.centers / u, array![[0.], [1. + 2_f64.powi(-30)]]);
        assert_eq!(fit.labels, array![0, 1, 1]);
    }
    Ok(())
}

#[test]
fn subnormal_weights_keep_the_first_draw_and_later_positive_mass() -> Result<()> {
    let tiny = f64::from_bits(1);
    let cfg = MiniBatchKMeans {
        reassignment_ratio: 0.,
        ..MiniBatchKMeans::new(2)
    };
    // The first uniform is 0.5488...: pick the middle of three equal
    // weights. Rounding the target to two subnormal units picks the last.
    let fit =
        cfg.partial_fit_with_sample_weight(&array![[0.], [1.], [4.]], &Vector::from_elem(3, tiny))?;
    assert_eq!(fit.centers(), &array![[0.5], [4.]]);

    // Once zero has been drawn, the only positive contribution is
    // 2^-3222. A large distance with zero weight must not set the scale.
    let x = array![[0.], [tiny], [2_f64.powi(500)]];
    let fit = cfg.partial_fit_with_sample_weight(&x, &array![1., tiny, 0.])?;
    assert_eq!(fit.centers(), &array![[0.], [tiny]]);
    assert_eq!(fit.counts(), &array![1., tiny]);
    Ok(())
}

#[test]
fn weighted_seeding_keeps_three_pairs_when_the_sampling_units_change() -> Result<()> {
    // Seed 0 picks 1, -7 and 7. After one Lloyd update each center must
    // be the midpoint of its pair, regardless of the common weight.
    let cfg = KMeans {
        max_iter: 1,
        ..KMeans::new(3)
    };
    for (scale, weight) in [(255, 509), (-262, -594)] {
        let unit = 2_f64.powi(scale);
        let x = array![[-8.], [-7.], [0.], [1.], [7.], [8.]] * unit;
        let w = Vector::from_elem(6, 2_f64.powi(weight));
        let csr = Features::from(&x).to_csr()?;
        for rows in [Features::from(&x), Features::from(&csr)] {
            let fit = cfg.fit_with_sample_weight(rows, &w)?;
            assert_eq!(fit.centers / unit, array![[0.5], [-7.5], [7.5]]);
            assert_eq!(fit.labels, array![1, 1, 0, 0, 2, 2]);
            assert_eq!(fit.inertia, 1.5 * unit * unit * w[0]);
        }
    }
    Ok(())
}

#[test]
fn mini_batch_seeds_the_only_remaining_positive_mass() -> Result<()> {
    let tiny = 2_f64.powi(-250);
    let x = array![[0.], [tiny], [2_f64.powi(500)]];
    let w = array![2_f64.powi(800), 2_f64.powi(-650), 0.];
    // After drawing row zero, only row one has positive mass (2^-1150).
    // Neither the first row's weight nor the last row's distance matters.
    let model = MiniBatchKMeans {
        reassignment_ratio: 0.,
        ..MiniBatchKMeans::new(2)
    }
    .partial_fit_with_sample_weight(&x, &w)?;
    assert_eq!(model.centers(), &array![[0.], [tiny]]);
    assert_eq!(model.inertia, Some(0.));
    Ok(())
}

#[test]
fn seeding_can_compare_overflowing_trials_but_inertia_must_fit() -> Result<()> {
    // Even the best pair of seeds leaves at least one overflowing
    // weighted distance. A third center gives an exact fit.
    let x = array![[0.], [1.], [4.]] * 2_f64.powi(400);
    let w = Vector::from_elem(3, 2_f64.powi(300));
    let fit = KMeans::new(3).fit_with_sample_weight(&x, &w)?;
    assert_eq!(fit.inertia, 0.);
    assert_eq!(fit.centers.select(Axis(0), &fit.labels.to_vec()), x);
    assert_eq!(
        KMeans::new(2).fit_with_sample_weight(&x, &w).err(),
        Some("inertia overflow; rescale X or weights")
    );
    let extreme = array![[0.], [f64::MAX]];
    let init = CentroidInit::KMeansPlusPlus;
    let bad = KMeans::new(2).fit_with_options(&extreme, None, &init, None, 0.);
    assert_eq!(
        bad.err(),
        Some("expected finite squared distances for k-means++")
    );
    Ok(())
}

#[test]
fn kmeans_rejects_seeds_that_do_not_fit_in_32_bits() -> Result<()> {
    let x = array![[0., 0.], [0., 2.], [8., 0.], [8., 2.]];
    // 1 << 32 used to fold onto seed 1, so distinct seeds gave one model.
    for seed in [1_u64 << 32, (1_u64 << 32) | 1, u64::MAX] {
        let cfg = KMeans {
            seed,
            ..KMeans::new(2)
        };
        assert_eq!(cfg.fit(&x).err(), Some("expected 32-bit seed"));
    }
    let cfg = KMeans {
        seed: u64::from(u32::MAX),
        ..KMeans::new(2)
    };
    assert_eq!(cfg.fit(&x)?.inertia, 4.);
    Ok(())
}

#[test]
fn lloyd_matches_strided_search_through_reassignments_and_ties() -> Result<()> {
    for p in [1, 2, 3, 7] {
        let x = Matrix::from_shape_fn((2049, p), |(i, j)| {
            1e10 + ((i * (3 + j) + 11 * j) % 53) as f64
        });
        let strided = x.t().as_standard_layout().into_owned().reversed_axes();
        let init = CentroidInit::Centers(x.select(Axis(0), &[0, 1, 2]));
        let weights = Vector::from_shape_fn(x.nrows(), |i| (i % 7) as f64);
        for max_iter in [1, 100] {
            let cfg = KMeans {
                max_iter,
                ..KMeans::new(3)
            };
            let fit = |data: &Matrix| cfg.fit_with_options(data, Some(&weights), &init, None, 0.);
            let mut model = fit(&x)?;
            let reference = fit(&strided)?;
            assert_eq!(model.centers, reference.centers);
            assert_eq!(model.iterations, reference.iterations);
            assert_eq!(model.inertia, reference.inertia);
            assert_eq!(model.labels, model.predict(&x)?);
            assert_eq!(model.labels, model.predict(&strided)?);
            assert_eq!(model.labels, reference.labels);
            model.centers.row_mut(0).fill(1e10);
            model.centers.row_mut(1).fill(1e10 + 2.);
            model.centers.row_mut(2).fill(1e10 + 3.);
            assert_eq!(
                model.predict(&Matrix::from_elem((1, p), 1e10 + 1.))?,
                array![0]
            );
            assert!(model.predict(&Matrix::from_elem((1, p), f64::MAX)).is_err());
        }
    }
    Ok(())
}

#[test]
fn weighted_lloyd_repairs_empty_centers_and_scores_held_out_rows() -> Result<()> {
    let x = array![[0., 0.], [0., 2.], [8., 0.], [8., 2.], [100., 100.]];
    let weights = array![1., 3., 3., 1., 0.];
    let sparse = Features::from(&x).to_csr()?;
    let init = CentroidInit::Centers(Matrix::zeros((2, 2)));
    let fit = KMeans::new(2).fit_with_options(&sparse, Some(&weights), &init, None, 0.)?;
    assert_eq!(fit.centers, array![[0., 1.5], [8., 0.5]]);
    assert_eq!(fit.inertia, 6.);
    assert_eq!(fit.score_with_sample_weight(&x, &weights)?, -6.);
    let query = array![[0., 0.5], [8., 2.5]];
    assert_eq!(fit.predict(&query)?, array![0, 1]);
    assert_eq!(fit.score(&query)?, -5.);
    assert_eq!(fit.transform(&query)?.diag(), array![1., 2.]);
    Ok(())
}

#[test]
fn lloyd_keeps_distinct_centers_when_weighted_coordinates_vanish() -> Result<()> {
    let cfg = KMeans {
        max_iter: 1,
        ..KMeans::new(2)
    };
    for (unit, weight) in [
        (2_f64.powi(-250), 2_f64.powi(-850)),
        (2_f64.powi(-500), 2_f64.powi(800)),
        (1., f64::from_bits(1)),
    ] {
        let x = array![[0.], [2.], [10.], [12.]] * unit;
        let csr = Features::from(&x).to_csr()?;
        let w = Vector::from_elem(4, weight);
        for rows in [Features::from(&x), Features::from(&csr)] {
            let fit = |b| {
                let init = CentroidInit::Centers(array![[0.], [b * unit]]);
                cfg.fit_with_options(rows, Some(&w), &init, None, 0.)
            };
            let model = fit(10.)?;
            assert_eq!(model.centers / unit, array![[1.], [11.]]);
            assert_eq!(model.labels, array![0, 0, 1, 1]);
            // Two identical seeds move the furthest point to the empty
            // cluster, leaving the mean of 0, 2 and 10 in the first one.
            assert_eq!(fit(0.)?.centers / unit, array![[4.], [12.]]);
        }
    }
    Ok(())
}

#[test]
fn center_units_retain_subnormal_coordinates_and_small_weight_shares() -> Result<()> {
    let tiny = f64::from_bits(1);
    let x = array![[f64::MAX, tiny], [f64::MAX, tiny]];
    let init = CentroidInit::Centers(array![[f64::MAX, tiny]]);
    let cfg = KMeans::new(1);
    for w in [tiny, 0.5, 2_f64.powi(1022)] {
        let model = cfg.fit_with_options(&x, Some(&array![w, w]), &init, None, 0.)?;
        assert_eq!(model.centers, array![[f64::MAX, tiny]]);
        assert_eq!(model.inertia, 0.);
    }
    // The light row's share rounds to zero, but its contribution to the
    // center is 2^(-600 + 500 - 800), which is exactly representable.
    let x = array![[0.], [2_f64.powi(500)]];
    let w = array![2_f64.powi(800), 2_f64.powi(-600)];
    let init = CentroidInit::Centers(array![[0.]]);
    let model = cfg.fit_with_options(&x, Some(&w), &init, None, 0.)?;
    assert_eq!(model.centers, array![[2_f64.powi(-900)]]);
    Ok(())
}

#[test]
fn mini_batch_keeps_counts_in_the_original_weight_units() -> Result<()> {
    let x = 2_f64.powi(50);
    let w = 2_f64.powi(975);
    let cfg = MiniBatchKMeans {
        init: CentroidInit::Centers(array![[x]]),
        reassignment_ratio: 0.,
        ..MiniBatchKMeans::new(1)
    };
    // The weighted coordinates overflow, but neither distance nor mass does.
    let mut model = cfg.partial_fit_with_sample_weight(&array![[x]], &array![w])?;
    model.partial_fit_with_sample_weight(&array![[x + 2.]], &array![w])?;
    assert_eq!(model.centers(), &array![[x + 1.]]);
    assert_eq!(model.counts(), &array![2. * w]);
    assert_eq!(model.inertia, Some(w));
    let huge = array![2_f64.powi(1023)];
    let same = array![[x + 1.]];
    model.partial_fit_with_sample_weight(&same, &huge)?;
    let before = model.counts().clone();
    assert!(model.partial_fit_with_sample_weight(&same, &huge).is_err());
    assert_eq!(model.counts(), &before);
    assert_eq!(model.centers(), &same);
    assert_eq!(model.n_steps, 3);
    Ok(())
}

#[test]
fn nearby_centers_do_not_merge_after_a_common_translation() -> Result<()> {
    let base = 2_f64.powi(52);
    let centers = array![[base + 2.], [base + 3.]];
    let x = centers.select(Axis(0), &[0, 1, 0, 1, 0, 1]);
    let sparse = Features::from(&x).to_csr()?;
    let init = CentroidInit::Centers(centers.clone());
    let cfg = KMeans {
        max_iter: 1,
        ..KMeans::new(2)
    };
    for rows in [Features::from(&x), Features::from(&sparse)] {
        let model = cfg.fit_with_options(rows, None, &init, None, 0.)?;
        assert_eq!(model.centers, centers);
        assert_eq!(model.labels, array![0, 1, 0, 1, 0, 1]);
        assert_eq!(model.inertia, 0.);
    }
    Ok(())
}

#[test]
fn lloyd_stops_at_the_same_variance_threshold_after_translation() -> Result<()> {
    // Variance is 83/4. The first step moves the second center from 2 to 6,
    // so its squared shift of 16 exceeds 0.75 * (83/4) but not 0.8 * (83/4).
    for offset in [0., 2_f64.powi(52)] {
        let x = array![[0.], [2.], [4.], [12.]] + offset;
        let csr = Features::from(&x).to_csr()?;
        let init = CentroidInit::Centers(array![[offset], [offset + 2.]]);
        for rows in [Features::from(&x), Features::from(&csr)] {
            let fit = |tol| KMeans::new(2).fit_with_options(rows, None, &init, None, tol);
            let model = fit(0.75)?;
            assert_eq!(model.iterations, 2);
            assert_eq!(model.centers - offset, array![[1.], [8.]]);
            assert_eq!(model.labels, array![0, 0, 0, 1]);
            assert_eq!(fit(0.8)?.iterations, 1);
        }
    }
    Ok(())
}

#[test]
fn lloyd_compares_tiny_shifts_before_rounding_the_limit_up() -> Result<()> {
    // In units of the smallest subnormal, the first squared shift is
    // 16 and the limit is 0.75 * 20.75 = 15.5625, which rounds to 16.
    let unit = 2_f64.powi(-537);
    let x = array![[0.], [2.], [4.], [12.]] * unit;
    let csr = Features::from(&x).to_csr()?;
    let init = CentroidInit::Centers(array![[0.], [2. * unit]]);
    for rows in [Features::from(&x), Features::from(&csr)] {
        let fit = KMeans::new(2).fit_with_options(rows, None, &init, None, 0.75)?;
        assert_eq!(fit.iterations, 2);
        assert_eq!(fit.centers / unit, array![[1.], [8.]]);
        assert_eq!(fit.labels, array![0, 0, 0, 1]);
    }
    // A separate stationary cluster makes the variance normal. Multiplying
    // by the smallest tolerance would now round 11.25²/8 up to 16.
    let mut rows = Matrix::zeros((8, 2));
    rows.slice_mut(ndarray::s![..4, ..1]).assign(&x);
    rows.slice_mut(ndarray::s![4.., 1]).fill(11.25);
    let init = CentroidInit::Centers(rows.select(Axis(0), &[0, 1, 4]));
    let fit = KMeans::new(3).fit_with_options(&rows, None, &init, None, f64::from_bits(1))?;
    assert_eq!(fit.labels, array![0, 0, 0, 1, 2, 2, 2, 2]);
    Ok(())
}

#[test]
fn zero_tolerance_requires_an_unchanged_center() -> Result<()> {
    // The first center moves by -1/5, switching 4 to the other cluster.
    // The next update switches 3 too. Squaring the first move gives zero.
    let unit = 2_f64.powi(-537);
    let x = array![[-4.], [-3.], [-1.], [3.], [4.], [8.]] * unit;
    let csr = Features::from(&x).to_csr()?;
    let init = CentroidInit::Centers(array![[0.], [8. * unit]]);
    for rows in [Features::from(&x), Features::from(&csr)] {
        for tol in [0., f64::from_bits(1)] {
            let fit = KMeans::new(2).fit_with_options(rows, None, &init, None, tol)?;
            assert_eq!(fit.labels, array![0, 0, 0, 1, 1, 1]);
        }
    }
    Ok(())
}

#[test]
fn bisecting_compares_the_full_shift_with_an_absolute_limit() -> Result<()> {
    // Seed 2 starts at 2 and 0. The first mean moves to 3.5, giving
    // a squared shift of 2.25, strictly greater than the limit of 2.
    for unit in [1., 2_f64.powi(-537)] {
        let x = array![[0.], [1.], [2.], [3.], [8.]] * unit;
        let csr = Features::from(&x).to_csr()?;
        for rows in [Features::from(&x), Features::from(&csr)] {
            let fit = BisectingKMeans {
                seed: 2,
                tol: 2. * unit * unit,
                ..BisectingKMeans::new(2)
            }
            .fit(rows)?;
            assert_eq!(fit.labels, array![1, 1, 1, 0, 0]);
        }
    }
    Ok(())
}

#[test]
fn a_positive_mini_batch_tolerance_cannot_round_to_disabled() -> Result<()> {
    // In unscaled units, the squared shifts on draws 2, 3 and 4 are
    // 49/16, 121/144 and 1225/6084. Only the last is below 0.2075.
    for unit in [1., 2_f64.powi(-537)] {
        let x = array![[0.], [2.], [4.], [12.]] * unit;
        let csr = Features::from(&x).to_csr()?;
        let cfg = MiniBatchKMeans {
            init: CentroidInit::Centers(array![[0.], [2. * unit]]),
            tol: 0.01,
            batch_size: 4,
            max_iter: 6,
            max_no_improvement: None,
            reassignment_ratio: 0.,
            ..MiniBatchKMeans::new(2)
        };
        for rows in [Features::from(&x), Features::from(&csr)] {
            let model = cfg.fit(rows)?;
            assert_eq!(model.n_steps, 4);
            assert_eq!(model.counts(), &array![3., 13.]);
            assert_eq!(model.labels, Some(array![0, 0, 1, 1]));
        }
    }
    // The variance is one squared unit even when the unit itself is
    // subnormal. The second draw moves the mean by less than one unit.
    let unit = f64::from_bits(1);
    let x = array![[0.], [2.], [0.], [2.]] * unit;
    let cfg = MiniBatchKMeans {
        init: CentroidInit::Centers(array![[0.]]),
        batch_size: 4,
        max_iter: 7,
        max_no_improvement: None,
        reassignment_ratio: 0.,
        ..MiniBatchKMeans::new(1)
    };
    for (tol, steps) in [(0., 7), (1., 2)] {
        let fit = MiniBatchKMeans { tol, ..cfg.clone() }.fit(&x)?;
        assert_eq!(fit.n_steps, steps);
    }
    Ok(())
}

#[test]
fn tolerance_ignores_constant_features_and_scales_finite_variances() -> Result<()> {
    // A constant first column contributes nothing. In the second column
    // the sum of squared deviations is 2^1024, but the variance is 2^1022.
    let high = 2_f64.powi(512);
    let centers = array![[f64::MAX, 0.], [f64::MAX, high]];
    let x = centers.select(Axis(0), &[0, 1, 0, 1]);
    let csr = Features::from(&x).to_csr()?;
    let init = CentroidInit::Centers(centers.clone());
    for rows in [Features::from(&x), Features::from(&csr)] {
        let model = KMeans::new(2).fit_with_options(rows, None, &init, None, 1e-4)?;
        assert_eq!(model.centers, centers);
        assert_eq!(model.inertia, 0.);
        let online = MiniBatchKMeans {
            init: init.clone(),
            tol: 1e-4,
            reassignment_ratio: 0.,
            ..MiniBatchKMeans::new(2)
        };
        let model = online.fit(rows)?;
        assert_eq!(model.centers(), &centers);
        assert_eq!(model.n_steps, 2);
    }
    Ok(())
}

#[test]
fn tolerance_can_bring_an_overflowing_variance_back_in_range() -> Result<()> {
    // Half the rows have a first coordinate of 2^516. Its contribution
    // to the average variance is 2^1029. The other feature moves by 4.
    let high = 2_f64.powi(516);
    let centers = array![[0., 0.], [0., 2.], [high, 4.5]];
    let mut x = centers.select(Axis(0), &[2, 2, 2, 2, 0, 1, 1, 1]);
    x[[6, 1]] = 4.;
    x[[7, 1]] = 12.;
    let csr = Features::from(&x).to_csr()?;
    let init = CentroidInit::Centers(centers);
    for rows in [Features::from(&x), Features::from(&csr)] {
        let fit = |tol| KMeans::new(3).fit_with_options(rows, None, &init, None, tol);
        // Compare the first squared shift (16) with limits of 8 and 32.
        assert_eq!(fit(f64::MIN_POSITIVE / 16.)?.iterations, 2);
        assert_eq!(fit(f64::MIN_POSITIVE / 4.)?.iterations, 1);
        assert!(fit(1.).is_err());
    }
    Ok(())
}

#[test]
fn empty_cluster_repair_counts_donors_before_summing_their_weights() -> Result<()> {
    // The far point's weight rounds away both unit weights in the total.
    // Removing it leaves two positive rows, so the second move is legal too.
    let x = array![[0.], [2.], [10.], [20.]];
    let csr = Features::from(&x).to_csr()?;
    let init = CentroidInit::Centers(Matrix::zeros((3, 1)));
    let weights = array![1., 1., 2_f64.powi(60), 0.];
    let cfg = KMeans {
        max_iter: 1,
        ..KMeans::new(3)
    };
    for rows in [Features::from(&x), Features::from(&csr)] {
        let model = cfg.fit_with_options(rows, Some(&weights), &init, None, 0.)?;
        assert_eq!(model.centers, array![[0.], [10.], [2.]]);
        assert_eq!(model.labels, array![0, 2, 1, 1]);
        assert_eq!(model.inertia, 0.);
    }
    Ok(())
}

#[test]
fn relocating_a_distant_point_retains_the_donors_small_coordinate() -> Result<()> {
    let x = array![[3.], [2_f64.powi(60)]];
    let init = CentroidInit::Centers(Matrix::zeros((2, 1)));
    let cfg = KMeans {
        max_iter: 1,
        ..KMeans::new(2)
    };
    for w in [1., f64::from_bits(1), 2_f64.powi(870)] {
        let model = cfg.fit_with_options(&x, Some(&array![w, w]), &init, None, 0.)?;
        assert_eq!(model.centers, x);
        assert_eq!(model.inertia, 0.);
    }
    // The light row needs its own weight units once the heavy row moves.
    let w = array![f64::from_bits(1), 2_f64.powi(870)];
    let model = cfg.fit_with_options(&x, Some(&w), &init, None, 0.)?;
    assert_eq!(model.centers, x);
    Ok(())
}

#[test]
fn online_offsets_keep_the_prior_mass_and_implicit_zeros() -> Result<()> {
    let x = 2_f64.powi(52);
    let first = array![[x + 3., 4.]];
    let next = array![[x + 4., 0.], [x + 5., 2.], [x + 6., 2.]];
    let csr = Features::from(&next).to_csr()?;
    let cfg = MiniBatchKMeans {
        init: CentroidInit::Centers(first.clone()),
        reassignment_ratio: 0.,
        ..MiniBatchKMeans::new(1)
    };
    for rows in [Features::from(&next), Features::from(&csr)] {
        let mut model = cfg.partial_fit_with_sample_weight(&first, &array![3.])?;
        model.partial_fit(rows)?;
        assert_eq!(model.centers(), &array![[x + 4., 16. / 6.]]);
        assert_eq!(model.counts(), &array![6.]);
    }
    Ok(())
}

#[test]
fn partial_fit_matches_weighted_means_and_rejects_bad_batches_atomically() -> Result<()> {
    let cfg = MiniBatchKMeans {
        init: CentroidInit::Centers(array![[0., 0.], [8., 0.]]),
        reassignment_ratio: 0.,
        ..MiniBatchKMeans::new(2)
    };
    let a = array![[0., 1.], [2., 1.], [7., 0.], [9., 0.]];
    let mut model = cfg.partial_fit_with_sample_weight(&a, &array![1., 3., 1., 1.])?;
    assert_eq!(model.centers(), &array![[1.5, 1.], [8., 0.]]);
    let b = Features::from(&array![[3., 0.]]).to_csr()?;
    model.partial_fit_with_sample_weight(&b, &array![2.])?;
    assert_eq!(model.count(), 5);
    assert_eq!(model.n_steps, 2);
    assert_eq!(model.counts(), &array![6., 2.]);
    assert_eq!(model.centers(), &array![[2., 2. / 3.], [8., 0.]]);
    assert_eq!(model.labels.as_ref(), Some(&array![0]));
    assert_eq!(
        model.inertia,
        Some(-model.score_with_sample_weight(&b, &array![2.])?)
    );
    let before = model.centers().clone();
    assert!(model.partial_fit(&array![[1.]]).is_err());
    assert!(model.partial_fit(&array![[f64::MAX, 0.]]).is_err());
    assert!(
        model
            .partial_fit_with_sample_weight(&a, &array![1., -1., 1., 2.])
            .is_err()
    );
    assert_eq!(model.n_steps, 2);
    assert_eq!(model.centers(), &before);
    assert_eq!(model.counts(), &array![6., 2.]);
    Ok(())
}

#[test]
fn mini_batches_are_seeded_and_use_all_steps_without_early_stopping() -> Result<()> {
    let x = Matrix::from_shape_fn((173, 8), |(i, j)| {
        if i % 3 == j {
            1. + (i % 11) as f64 / 100.
        } else {
            0.
        }
    });
    let w = Vector::from_shape_fn(173, |i| (i % 5) as f64);
    let sparse = Features::from(&x).to_csr()?;
    for init in [CentroidInit::Random, CentroidInit::KMeansPlusPlus] {
        let cfg = MiniBatchKMeans {
            init,
            n_init: Some(3),
            seed: 17,
            batch_size: 21,
            max_iter: 7,
            max_no_improvement: None,
            ..MiniBatchKMeans::new(3)
        };
        let a = cfg.fit_with_sample_weight(&x, &w)?;
        let b = cfg.fit_with_sample_weight(&sparse, &w)?;
        assert_eq!(a.n_steps, 7 * 173 / 21);
        assert_eq!(a.n_iter, Some(7));
        assert_eq!(a.centers(), b.centers());
        assert_eq!(a.counts(), b.counts());
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.labels.as_ref(), Some(&a.predict(&sparse)?));
        assert!((b.inertia.unwrap() + b.score_with_sample_weight(&x, &w)?).abs() < 1e-12);
        assert!(a.inertia.unwrap() < 0.6);
        let stream = MiniBatchKMeans {
            compute_labels: false,
            ..cfg
        }
        .partial_fit(&x)?;
        assert!(stream.inertia.is_none() && stream.labels.is_none());
    }
    Ok(())
}

#[test]
fn sparse_center_distance_keeps_small_unshared_coordinates() -> Result<()> {
    let x = array![[1e12, 1.], [1e12, 2.]];
    let query = Features::from(&array![[1e12, 0.]]).to_csr()?;
    let centers =
        KMeans::new(2).fit_with_options(&x, None, &CentroidInit::Centers(x.clone()), None, 0.)?;
    assert_eq!(centers.transform(&query)?, array![[1., 2.]]);
    assert_eq!(centers.predict(&query)?, array![0]);
    Ok(())
}

#[test]
fn sparse_center_distance_keeps_the_fractional_part_of_an_unshared_square() -> Result<()> {
    // Both squared norms round to 2^52 + 1_000_000. The query shares
    // the first coordinate, so only the second should decide its label.
    let common = 2_f64.powi(26);
    let far = 1000. + 2_f64.powi(-13);
    let x = array![[common, far], [common, 1000.]];
    let init = CentroidInit::Centers(x.clone());
    let query = Features::from(&array![[common, 0.]]).to_csr()?;
    let model = KMeans::new(2).fit_with_options(&x, None, &init, None, 0.)?;
    assert_eq!(model.predict(&query)?, array![1]);
    assert_eq!(model.transform(&query)?, array![[far, 1000.]]);
    let single = KMeans::new(1).fit(&array![[common, far]])?;
    assert_eq!(single.score(&query)?, -(far * far));

    // The first update must average the origin of the second axis with
    // 1000, leaving the slightly more distant center alone.
    let rows = Features::from(&array![[common, far], [common, 1000.], [common, 0.]]).to_csr()?;
    let fit = KMeans {
        max_iter: 1,
        ..KMeans::new(2)
    }
    .fit_with_options(&rows, None, &init, None, 0.)?;
    assert_eq!(fit.centers, array![[common, far], [common, 500.]]);
    assert_eq!(fit.labels, array![0, 0, 1]);
    assert_eq!(fit.inertia, 500_f64.powi(2) + (far - 1000.).powi(2));
    Ok(())
}

#[test]
fn tiny_squared_losses_survive_weighting_and_accumulation() -> Result<()> {
    let u = 2_f64.powi(-900);
    let w = 2_f64.powi(1020);
    let x = array![[-u], [u]];
    let sparse = Features::from(&x).to_csr()?;
    let weights = array![w, w];
    let init = CentroidInit::Centers(array![[0.]]);
    for rows in [Features::from(&x), Features::from(&sparse)] {
        let fit = KMeans::new(1).fit_with_options(rows, Some(&weights), &init, None, 0.)?;
        // Each u² rounds to zero, but 2 × w × u² = 2^-779.
        let expected = 2_f64.powi(-779);
        assert_eq!(fit.inertia, expected);
        assert_eq!(fit.score_with_sample_weight(rows, &weights)?, -expected);
        let online = MiniBatchKMeans {
            init: init.clone(),
            ..MiniBatchKMeans::new(1)
        }
        .partial_fit_with_sample_weight(rows, &weights)?;
        assert_eq!(online.inertia, Some(expected));
        // Ten quarters of the smallest subnormal round to two, ties to even.
        let tiny = Matrix::from_elem((10, 1), 2_f64.powi(-538));
        assert_eq!(fit.score(&tiny)?, -f64::from_bits(2));
        // Here the square itself is normal; the weight makes each term tiny.
        let normal = Matrix::from_elem((10, 1), 2_f64.powi(-400));
        let light = Vector::from_elem(10, 2_f64.powi(-276));
        assert_eq!(
            fit.score_with_sample_weight(&normal, &light)?,
            -f64::from_bits(2)
        );
        // A normal contribution must not absorb four three-quarter ULPs.
        let mut mixed = Matrix::from_elem((5, 1), 2_f64.powi(-537));
        mixed[[0, 0]] = 2_f64.powi(-511);
        let weights = array![1., 0.75, 0.75, 0.75, 0.75];
        assert_eq!(
            fit.score_with_sample_weight(&mixed, &weights)?,
            -(f64::MIN_POSITIVE + f64::from_bits(3))
        );
    }
    Ok(())
}

#[test]
fn tiny_inertia_still_ranks_restarts_splits_and_online_steps() -> Result<()> {
    // Random initialization draws the same indices regardless of scale.
    // At 2^-700 every candidate's *reported* inertia is zero.
    let x = array![[0.], [1.], [2.], [4.], [6.], [8.], [10.], [16.]];
    for u in [1., 2_f64.powi(-700)] {
        let data = &x * u;
        let fit =
            KMeans::new(3).fit_with_options(&data, None, &CentroidInit::Random, Some(6), 0.)?;
        // The last point alone saves more than grouping it with 10.
        assert_eq!(fit.centers, array![[1.75], [8.], [16.]] * u);
        assert_eq!(fit.inertia, 16.75 * u * u);
        // A light weight can underflow even the enlarged squares.
        let weights = Vector::from_elem(data.nrows(), 2_f64.powi(-1000));
        let light = KMeans::new(3).fit_with_options(
            &data,
            Some(&weights),
            &CentroidInit::Random,
            Some(6),
            0.,
        )?;
        assert_eq!(light.labels, fit.labels);

        let split = BisectingKMeans {
            tol: 0.,
            ..BisectingKMeans::new(3)
        }
        .fit(&data)?;
        // The right leaf {8, 10, 16} has more scatter than {0, 1, 2, 4, 6}.
        assert_eq!(split.labels, array![0, 0, 0, 0, 0, 2, 2, 1]);
        let mini = MiniBatchKMeans {
            init: CentroidInit::Random,
            n_init: Some(1),
            batch_size: 4,
            max_no_improvement: Some(3),
            reassignment_ratio: 0.,
            ..MiniBatchKMeans::new(3)
        }
        .fit(&data)?;
        assert_eq!(mini.n_steps, 7);
        assert_eq!(mini.centers(), &(array![[3.0625], [9.75], [16.]] * u));
    }
    Ok(())
}

#[test]
fn donor_order_survives_a_zero_rounded_loss() -> Result<()> {
    let u = 2_f64.powi(-700);
    let x = array![[u], [0.], [2. * u]];
    let sparse = Features::from(&x).to_csr()?;
    for rows in [Features::from(&x), Features::from(&sparse)] {
        let init = CentroidInit::Centers(Matrix::zeros((3, 1)));
        let fit = KMeans::new(3).fit_with_options(rows, None, &init, None, 0.)?;
        assert_eq!(fit.centers, array![[0.], [2. * u], [u]]);
        assert_eq!(fit.labels, array![2, 0, 1]);
        assert_eq!(fit.inertia, 0.);
    }
    Ok(())
}

#[test]
fn distinct_centers_can_have_zero_squared_distance() -> Result<()> {
    // At the smallest spacing even the whole triangle has zero rounded
    // squared length. The common coordinate must cancel before scaling.
    let h = 2_f64.powi(1023);
    for u in [f64::from_bits(1), 2_f64.powi(-540), 2_f64.powi(-538)] {
        let centers = array![[h, 0., 0.], [h, 3. * u, 4. * u]];
        let sparse = Features::from(&centers).to_csr()?;
        let query = array![[h, 2. * u, 2. * u], [h, 0., 0.]];
        let rows = Features::from(&query).to_csr()?;
        for (x, q) in [
            (Features::from(&centers), Features::from(&query)),
            (Features::from(&sparse), Features::from(&rows)),
        ] {
            let init = CentroidInit::Centers(centers.clone());
            let fit = KMeans::new(2).fit_with_options(x, None, &init, None, 0.)?;
            assert_eq!(fit.labels, array![0, 1]);
            assert_eq!(fit.centers, centers);
            assert_eq!(fit.inertia, 0.);
            assert_eq!(fit.transform(x)?, array![[0., 5. * u], [5. * u, 0.]]);
            // Squared lengths 5u² and 8u² can round to the same value.
            assert_eq!(fit.predict(q)?, array![1, 0]);
            let online = MiniBatchKMeans {
                init,
                reassignment_ratio: 0.,
                ..MiniBatchKMeans::new(2)
            }
            .partial_fit(x)?;
            assert_eq!(online.centers(), &centers);
            assert_eq!(online.predict(q)?, array![1, 0]);
            let split = BisectingKMeans::new(2).fit(x)?;
            assert_ne!(split.labels[0], split.labels[1]);
            assert_eq!(split.predict(q)?, array![split.labels[1], split.labels[0]]);
        }
    }
    Ok(())
}

#[test]
fn a_far_observation_moves_the_closer_center_despite_rounded_distances() -> Result<()> {
    let h = 2_f64.powi(60);
    let centers = array![[0.], [1.]];
    let x = array![[0.], [1.], [h]];
    let weights = array![h, h, 1.];
    let init = CentroidInit::Centers(centers);
    let csr = Features::from(&x).to_csr()?;
    for rows in [Features::from(&x), Features::from(&csr)] {
        // h - 1 rounds to h, but h is closer to 1 than to 0. One
        // update puts the second center at 2h / (h + 1), rounding to 2.
        let fit = KMeans {
            max_iter: 1,
            ..KMeans::new(2)
        }
        .fit_with_options(rows, Some(&weights), &init, None, 0.)?;
        assert_eq!(fit.centers, array![[0.], [2.]]);
        // The middle row now really is tied.
        assert_eq!(fit.labels, array![0, 0, 1]);
        assert_eq!(fit.predict(rows)?, fit.labels);
        let online = MiniBatchKMeans {
            init: init.clone(),
            reassignment_ratio: 0.,
            ..MiniBatchKMeans::new(2)
        }
        .partial_fit_with_sample_weight(rows, &weights)?;
        assert_eq!(online.centers(), &fit.centers);
        assert_eq!(online.labels, Some(fit.labels));
    }
    Ok(())
}

#[test]
fn equal_rounded_lengths_do_not_hide_the_nearer_child() -> Result<()> {
    for (small, far) in [(1., 2_f64.powi(500)), (f64::from_bits(1), 2_f64.powi(-600))] {
        // For (q,q), the second squared distance minus the first is
        // 3s² - 2qs. Both lengths round alike for either distant query.
        let x = array![[0., small], [2. * small, 0.]];
        let q = array![[far, far], [-far, -far]];
        let csr = Features::from(&q).to_csr()?;
        let split = BisectingKMeans::new(2).fit(&x)?;
        let fit = KMeans::new(2).fit(&x)?;
        for rows in [Features::from(&q), Features::from(&csr)] {
            assert_eq!(fit.predict(rows)?, array![fit.labels[1], fit.labels[0]]);
            assert_eq!(
                split.predict(rows)?,
                array![split.labels[1], split.labels[0]]
            );
        }
    }
    Ok(())
}

#[test]
fn the_nearest_center_can_be_inside_a_run_of_rounded_ties() -> Result<()> {
    let u = f64::from_bits(1);
    let q = array![[u], [0.], [-u]];
    let csr = Features::from(&q).to_csr()?;
    for h in [1., 2_f64.powi(-600)] {
        // One step past the midpoint selects +h. Its duplicate must not
        // displace it, even when all the original squares round to zero.
        let fit = cluster::Clusters {
            centers: array![[-h], [h], [2. * h], [h]],
            labels: array![0, 1, 2, 3],
            inertia: 0.,
            iterations: 1,
        };
        for rows in [Features::from(&q), Features::from(&csr)] {
            assert_eq!(fit.predict(rows)?, array![1, 0, 0]);
        }
    }
    Ok(())
}

#[test]
fn tied_shared_axes_cancel_before_comparing_the_last_square() -> Result<()> {
    let h = 2_f64.powi(500);
    let u = f64::from_bits(1);
    let fit = cluster::Clusters {
        centers: array![[1., 0.], [0., 1.], [u, 0.]].reversed_axes(),
        labels: array![0, 1],
        inertia: 0.,
        iterations: 1,
    };
    // The first two squares are a permutation, the last is 0 or 2^-2148.
    let q = array![[h, h, 0.], [h, h, u], [0., 0., 0.]];
    let csr = Features::from(&q).to_csr()?;
    for rows in [Features::from(&q), Features::from(&csr)] {
        assert_eq!(fit.predict(rows)?, array![1, 0, 1]);
        assert_eq!(fit.score(rows)?, -4. * h * h);
    }
    Ok(())
}

#[test]
fn sparse_center_pairs_keep_ties_and_the_last_strided_center() -> Result<()> {
    // Both shared squares overflow. Only the middle column matters,
    // whether its zero is stored explicitly or left out of the row.
    let h = 2_f64.powi(512);
    let model = cluster::Clusters {
        centers: array![[h, h, h], [3., 1., -1.], [h, h, h]].reversed_axes(),
        labels: array![0, 1, 2],
        inertia: 0.,
        iterations: 1,
    };
    let rows = CsrMatrix::new(
        (3, 3),
        vec![0, 2, 5, 8],
        vec![0, 2, 0, 1, 2, 0, 1, 2],
        vec![h, h, h, 0., h, h, -1., h],
    )?;
    assert_eq!(model.predict(&rows)?, array![1, 1, 2]);
    assert_eq!(
        model.transform(&rows)?,
        array![[3., 1., 1.], [3., 1., 1.], [4., 2., 0.]]
    );
    assert_eq!(model.score(&rows)?, -2.);
    Ok(())
}

#[test]
fn bisecting_prediction_preserves_the_parent_decision() -> Result<()> {
    // Root centers 2 and 20 split at 11. After splitting the left child,
    // the flat nearest-center boundary between 4 and 20 would be at 12.
    let x = array![[0.], [0.], [4.], [4.], [20.], [20.]];
    let sparse = Features::from(&x).to_csr()?;
    for strategy in [
        BisectingStrategy::BiggestInertia,
        BisectingStrategy::LargestCluster,
    ] {
        let fit = BisectingKMeans {
            strategy,
            n_init: 4,
            ..BisectingKMeans::new(3)
        }
        .fit(&sparse)?;
        assert_eq!(fit.inertia, 0.);
        assert_eq!(fit.labels, fit.predict(&x)?);
        let test = Features::from(&array![[11.5]]).to_csr()?;
        assert_eq!(fit.predict(&test)?[0], fit.labels[4]);
        assert_eq!(fit.leaves.predict(&test)?[0], fit.labels[2]);
        assert_eq!(fit.score(&test)?, -7.5 * 7.5);
    }
    Ok(())
}

#[test]
fn bisections_use_weighted_child_means_and_allow_a_single_root() -> Result<()> {
    let x = array![[0.], [4.], [17.], [21.]];
    let root = BisectingKMeans::new(1).fit(&x)?;
    assert_eq!(root.centers, array![[10.5]]);
    assert_eq!(root.labels, Labels::zeros(4));
    let weights = array![3., 1., 1., 3.];
    let split = BisectingKMeans {
        init: CentroidInit::KMeansPlusPlus,
        ..BisectingKMeans::new(2)
    }
    .fit_with_sample_weight(&x, &weights)?;
    assert_eq!(split.centers[[split.labels[0], 0]], 1.);
    assert_eq!(split.centers[[split.labels[3], 0]], 20.);
    assert_eq!(split.inertia, 24.);
    assert!(BisectingKMeans::new(5).fit(&x).is_err());
    let same = BisectingKMeans::new(4).fit(&Matrix::ones((5, 2)))?;
    assert_eq!(same.inertia, 0.);
    assert_eq!(same.predict(&Matrix::ones((5, 2)))?, same.labels);
    Ok(())
}

#[test]
fn shift_modes_merge_overlapping_seeds_and_leave_remote_rows_unassigned() -> Result<()> {
    let x = array![[0.], [1.], [2.], [8.], [9.], [30.]];
    let cfg = MeanShift {
        seeds: Some(array![[0.], [1.], [1.5], [9.], [100.]]),
        cluster_all: false,
        ..MeanShift::new(1.5)
    };
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.centers(), &array![[1.], [8.5]]);
    assert_eq!(fit.labels, array![0, 0, 0, 1, 1, -1]);
    assert_eq!(fit.predict(&array![[30.], [0.]])?, array![1, 0]);
    assert_eq!(fit.iterations, 2);
    assert!(
        MeanShift {
            seeds: Some(array![[-40.]]),
            ..cfg
        }
        .fit(&x)
        .is_err()
    );
    Ok(())
}

#[test]
fn bandwidth_includes_the_query_and_grid_rounds_half_to_even() -> Result<()> {
    let x = array![[-1.], [0.], [1.], [3.], [4.], [5.]];
    assert_eq!(estimate_bandwidth(&x, 0.5, None, 0)?, 10. / 6.);
    assert_eq!(estimate_bandwidth(&x, 0., None, 0)?, 0.);
    assert_eq!(get_bin_seeds(&x, 2., 3)?, array![[0.], [4.]]);
    let cfg = MeanShift {
        bin_seeding: true,
        min_bin_freq: 3,
        ..MeanShift::new(2.)
    };
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.centers(), &array![[4.], [0.]]);
    let repeated = MeanShift::default().fit(&Matrix::zeros((213, 3)))?;
    assert_eq!(repeated.bandwidth, 0.);
    assert_eq!(repeated.centers().dim(), (1, 3));
    Ok(())
}

#[test]
fn affinity_exemplars_are_real_rows_with_consistent_precomputed_labels() -> Result<()> {
    let x = array![
        [0., 1.],
        [1., 1.],
        [2., 1.],
        [10., 0.],
        [10., 1.],
        [10., 2.]
    ];
    let cfg = AffinityPropagation {
        preference: Preference::Shared(-9.),
        seed: 3,
        ..AffinityPropagation::new()
    };
    let sparse = Features::from(&x).to_csr()?;
    let model = cfg.fit(&sparse)?;
    assert!(model.converged);
    assert_eq!(model.center_indices, vec![1, 4]);
    assert_eq!(model.labels, array![0, 0, 0, 1, 1, 1]);
    assert_eq!(model.predict(&array![[8., 1.], [1., 0.]])?, array![1, 0]);
    assert!(matches!(model.centers(), Some(Features::Sparse(_))));
    let s = Matrix::from_shape_fn((6, 6), |(i, j)| {
        -(&x.row(i) - &x.row(j)).mapv(|v| v * v).sum()
    });
    let from_s = cfg.fit_precomputed(&s)?;
    assert_eq!(from_s.center_indices, model.center_indices);
    assert_eq!(from_s.iterations, model.iterations);
    assert_eq!(from_s.labels, model.labels);
    assert!(from_s.predict(&x).is_err());
    Ok(())
}

#[test]
fn affinity_handles_ties_and_absent_exemplars() -> Result<()> {
    let x = Matrix::ones((4, 2));
    let mut cfg = AffinityPropagation::default();
    assert_eq!(cfg.fit(&x)?.center_indices, vec![0]);
    cfg.preference = Preference::Shared(1.);
    assert_eq!(cfg.fit(&x)?.center_indices, vec![0, 1, 2, 3]);
    cfg.preference = Preference::Shared(-1e5);
    cfg.max_iter = 1;
    let model = cfg.fit(&array![[0.], [2.], [5.]])?;
    assert!(!model.converged);
    assert!(model.center_indices.is_empty());
    assert_eq!(model.predict(&array![[2.]])?, array![-1]);
    assert!(cfg.fit_precomputed(&x).is_err());
    cfg.preference = Preference::PerSample(array![1., 2.]);
    assert!(cfg.fit(&x).is_err());
    Ok(())
}
