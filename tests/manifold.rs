use sklearn_rust::{
    Matrix, Result, array,
    csr::Features,
    manifold::{
        ClassicalMDS, DistanceMetric, Isomap, IsomapNeighbors, LleMethod, LocallyLinearEmbedding,
        MDS, MdsInit,
    },
};

fn distances(z: &Matrix) -> Matrix {
    Matrix::from_shape_fn((z.nrows(), z.nrows()), |(i, j)| {
        (&z.row(i) - &z.row(j)).mapv(|v| v * v).sum().sqrt()
    })
}

#[test]
fn local_maps_are_centered_and_invariant_under_similarity_transforms() -> Result<()> {
    let x = Matrix::from_shape_fn((37, 3), |(i, j)| {
        let t = 0.12 * i as f64 + 0.025 * (i as f64 * 1.43).cos();
        [t.sin(), t.cos(), 0.2 * t + 0.04 * (7. * t).cos()][j]
    });
    let q = array![[0.41, 0.93, 0.11], [-0.5, -0.3, 0.74]];
    for method in [
        LleMethod::Standard,
        LleMethod::Ltsa,
        LleMethod::Hessian,
        LleMethod::Modified,
    ] {
        let cfg = LocallyLinearEmbedding {
            method,
            n_neighbors: 9,
            ..LocallyLinearEmbedding::new(2)
        };
        let fit = cfg.fit(&x)?;
        let z = &fit.embedding;
        assert!(fit.reconstruction_error >= 0. && fit.reconstruction_error < 1.);
        assert!((z.t().dot(z) - Matrix::eye(2)).mapv(f64::abs).sum() < 1e-9);
        assert!(z.columns().into_iter().all(|v| v.sum().abs() < 1e-8));
        let moved = cfg.fit(&(&x * 4. + 8.))?;
        let cross = fit.transform(&q)?.dot(&z.t());
        let shifted = moved.transform(&(&q * 4. + 8.))?.dot(&moved.embedding.t());
        assert!(
            (cross - shifted).iter().all(|a| a.abs() < 1e-6),
            "{method:?}"
        );
    }
    Ok(())
}

#[test]
fn duplicate_neighbors_share_the_interpolation_weight() -> Result<()> {
    let x = array![[0.], [0.], [1.], [1.5], [3.], [6.]];
    let cfg = LocallyLinearEmbedding {
        n_neighbors: 2,
        ..LocallyLinearEmbedding::new(1)
    };
    let fit = cfg.fit(&x)?;
    let z = fit.transform(&array![[0.]])?;
    assert!((z[[0, 0]] - 0.5 * (fit.embedding[[0, 0]] + fit.embedding[[1, 0]])).abs() < 1e-12);
    assert!(
        LocallyLinearEmbedding {
            method: LleMethod::Hessian,
            ..cfg
        }
        .fit(&x)
        .is_err()
    );
    Ok(())
}

#[test]
fn isomap_path_methods_keep_zero_edges_and_component_bridges() -> Result<()> {
    use sklearn_rust::manifold::IsomapPathMethod::*;
    let x = array![[0.], [0.], [1.], [10.], [11.], [20.]];
    for radius in [1., 30.] {
        let cfg = Isomap {
            neighbors: IsomapNeighbors::Radius(radius),
            ..Isomap::new(1)
        };
        for method in [Dijkstra, FloydWarshall, Auto] {
            let fit = cfg.fit_with_path_method(&x, method)?;
            assert_eq!(fit.n_connected_components, if radius == 1. { 3 } else { 1 });
            assert_eq!(fit.dist_matrix, distances(&x));
            assert_eq!(
                fit.dist_matrix,
                cfg.fit_f32_graph_with_path_method(&x, method)?.dist_matrix
            );
        }
    }
    Ok(())
}

#[test]
fn isomap_single_precision_rounds_paths_before_embedding() -> Result<()> {
    let x = array![[0., 0.], [0.1, 0.1], [0.3, 0.2], [0.5, 0.4]];
    let cfg = Isomap {
        neighbors: IsomapNeighbors::Count(2),
        ..Isomap::new(1)
    };
    let rounded = cfg.fit_f32_graph(&x)?;
    let round = |v: f64| f64::from(v as f32);
    assert_eq!(rounded.dist_matrix, cfg.fit(&x)?.dist_matrix.mapv(round));
    assert_eq!(rounded.embedding, rounded.embedding.mapv(round));
    assert_eq!(rounded.eigenvalues, rounded.eigenvalues.mapv(round));
    assert!(cfg.fit_f32_graph(&(&x * 1e25)).is_err());
    Ok(())
}

#[test]
fn isomap_unfolds_a_bent_path_and_attaches_new_rows() -> Result<()> {
    let x = array![
        [0., 0.],
        [1., 0.],
        [2., 0.],
        [2., 1.],
        [2., 2.],
        [1., 2.],
        [0., 2.]
    ];
    let cfg = Isomap {
        neighbors: IsomapNeighbors::Radius(1.),
        ..Isomap::new(1)
    };
    let fit = cfg.fit(&Features::from(&x).to_csr()?)?;
    assert_eq!(fit.n_connected_components, 1);
    assert_eq!(fit.dist_matrix[[0, 6]], 6.);
    assert!(fit.reconstruction_error() < 1e-12);
    assert!(
        (distances(&fit.embedding) - &fit.dist_matrix)
            .mapv(f64::abs)
            .sum()
            < 1e-11
    );
    let q = array![[0.25, 0.], [0.5, 2.]];
    let z = fit.transform(&q)?;
    assert!(((z[[1, 0]] - z[[0, 0]]).abs() - 5.25).abs() < 1e-12);
    assert!(fit.transform(&array![[7., 9.]]).is_err());
    let other = Isomap {
        metric: DistanceMetric::Precomputed,
        ..cfg
    }
    .fit(&distances(&x))?;
    let cross = Matrix::from_shape_fn((2, 7), |(i, j)| {
        (&q.row(i) - &x.row(j)).mapv(|v| v * v).sum().sqrt()
    });
    assert_eq!(other.transform(&cross)?, z);
    assert!(other.transform(&q).is_err());
    Ok(())
}

#[test]
fn isomap_connects_all_component_pairs_and_keeps_duplicate_edges() -> Result<()> {
    let x = array![[0.], [0.], [3.], [4.], [10.], [11.]];
    let model = Isomap {
        neighbors: IsomapNeighbors::Count(1),
        ..Isomap::new(1)
    }
    .fit(&x)?;
    assert_eq!(model.n_connected_components, 3);
    assert_eq!(model.dist_matrix, distances(&x));
    assert!(
        (model.transform(&x)? - &model.embedding)
            .mapv(f64::abs)
            .sum()
            < 1e-11
    );
    Ok(())
}

#[test]
fn principal_coordinates_recover_a_translated_rectangle() -> Result<()> {
    let x = array![[7., -2.], [7., 1.], [11., 1.], [11., -2.]];
    let sparse = Features::from(&x).to_csr()?;
    let fit = ClassicalMDS(3).fit_with_metric(&sparse, DistanceMetric::Euclidean)?;
    assert!((fit.eigenvalues[0] - 16.).abs() < 1e-12);
    assert!((fit.eigenvalues[1] - 9.).abs() < 1e-12);
    assert!(fit.embedding.column(2).iter().all(|&v| v == 0.));
    assert!(
        (distances(&fit.embedding) - distances(&x))
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    let fit = MDS::default().fit(&x)?;
    assert!(fit.stress < 1e-25);
    assert_eq!(fit.iterations, 2);
    Ok(())
}

#[test]
fn guttman_steps_reduce_recomputed_stress_even_with_duplicates() -> Result<()> {
    let x = array![[1., 2.], [3., 7.], [2., 6.], [3., 7.], [1., 0.], [9., 2.]];
    let target = distances(&x);
    let mut init = array![[1.], [0.], [0.], [1.], [1.], [2.]];
    let mut prior = f64::INFINITY;
    for _ in 0..12 {
        let cfg = MDS {
            metric: DistanceMetric::Precomputed,
            init: MdsInit::Coordinates(init),
            max_iter: 1,
            ..MDS::new(1)
        };
        let fit = cfg.fit(&target)?;
        assert!(fit.stress <= prior + 1e-12);
        assert!(fit.embedding.sum().abs() < 1e-12);
        let residual = distances(&fit.embedding) - &target;
        assert!((0.5 * residual.mapv(|v| v * v).sum() - fit.stress).abs() < 1e-12);
        prior = fit.stress;
        init = fit.embedding;
    }
    Ok(())
}

#[test]
fn ordinal_fit_depends_on_ranks_after_first_update() -> Result<()> {
    let x = array![[0., 0.], [1., 0.], [0., 1.], [2., 2.], [2., 3.], [0., 0.]];
    let cfg = MDS {
        init: MdsInit::Random,
        metric_mds: false,
        n_init: 4,
        metric: DistanceMetric::Precomputed,
        seed: 17,
        ..MDS::default()
    };
    let d = distances(&x);
    let fit = cfg.fit(&d)?;
    // Scaling preserves ties, missing pairs, and normalized first disparities.
    let scaled = cfg.fit(&(&d * 8.))?;
    assert_eq!(fit.iterations, scaled.iterations);
    assert!((fit.stress - scaled.stress).abs() < 1e-12);
    assert!(fit.stress.is_finite() && fit.stress < 0.15);
    assert!(
        fit.stress
            <= MDS {
                n_init: 1,
                ..cfg.clone()
            }
            .fit(&d)?
            .stress
    );
    assert!(cfg.fit(&Matrix::zeros((3, 3))).is_err());
    assert!(cfg.fit(&array![[0., 1.], [2., 0.]]).is_err());
    Ok(())
}
