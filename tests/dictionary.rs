use sklearn_rust::{
    Matrix, Result, array,
    decomposition::{CodingAlgorithm, DictionaryLearning, DictionaryMethod, SparseCoding},
};

#[test]
fn rounded_atoms_are_used_for_reconstruction() -> Result<()> {
    use sklearn_rust::decomposition::SparseCoder;
    let x = array![[1., 2.], [3., 5.], [1., -1.]];
    let learned = DictionaryLearning::new(2).fit(&x)?;
    let rounded = learned.components().mapv(|v| f64::from(v as f32));
    let coder = SparseCoder {
        dictionary: learned.components().clone(),
        alpha: 0.1,
    }
    .into_f32_atoms()?;
    let model = learned.into_f32_atoms()?;
    assert_eq!(model.components(), &rounded);
    assert_eq!(coder.dictionary, rounded);
    let codes = array![[0.5, -2.]];
    assert_eq!(model.inverse_transform(&codes)?, codes.dot(&rounded));
    assert_eq!(coder.inverse_transform(&codes)?, codes.dot(&rounded));
    assert!(
        SparseCoder {
            dictionary: array![[f64::MAX]],
            alpha: 1.
        }
        .into_f32_atoms()
        .is_err()
    );
    Ok(())
}

#[test]
fn orthogonal_atoms_distinguish_budget_and_penalty() -> Result<()> {
    use CodingAlgorithm::*;
    let x = array![[-3., 2., 1., -0.1]];
    let d = Matrix::eye(4);
    for (algorithm, expected) in [
        (Omp, array![[-3., 2., 0., 0.]]),
        (Lars, array![[-2., 1., 0., 0.]]),
        (LassoLars, array![[-2.5, 1.5, 0.5, 0.]]),
        (LassoCd, array![[-2.5, 1.5, 0.5, 0.]]),
        (Threshold, array![[-2.5, 1.5, 0.5, 0.]]),
    ] {
        let coding = SparseCoding {
            algorithm,
            alpha: Some(0.5),
            n_nonzero_coefs: Some(2),
            split_sign: true,
            ..Default::default()
        };
        let code = coding.transform(&x, &d)?;
        assert_eq!(code.dim(), (1, 8));
        assert!(code.iter().all(|&v| v >= 0.));
        let prediction = coding.inverse_transform(&code, &d)?;
        assert!((prediction - expected).mapv(f64::abs).sum() < 1e-12);
    }
    Ok(())
}

#[test]
fn reduced_lasso_satisfies_original_feature_space_optimality() -> Result<()> {
    let d = Matrix::from_shape_fn((5, 113), |(i, j)| {
        ((i + 2) as f64 * (j as f64 + 0.3)).cos() / 7.
    });
    let x = Matrix::from_shape_fn((41, 113), |(i, j)| {
        ((7 * i + 11 * j + i * j) % 23) as f64 / 8. - 1.
    });
    for algorithm in [CodingAlgorithm::LassoLars, CodingAlgorithm::LassoCd] {
        for positive in [false, true] {
            let cfg = SparseCoding {
                algorithm,
                positive,
                alpha: Some(0.4),
                ..Default::default()
            };
            let z = cfg.transform(&x, &d)?;
            let correlations = (&x - z.dot(&d)).dot(&d.t());
            assert!(z.iter().any(|&v| v > 0.));
            for (&v, &c) in z.iter().zip(&correlations) {
                if positive {
                    assert!(v >= -1e-10);
                }
                if v.abs() > 1e-10 {
                    assert!((c - 0.4 * v.signum()).abs() < 1e-7);
                } else {
                    assert!(c <= 0.4 + 1e-7 && (positive || c >= -0.4 - 1e-7));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn warm_start_certificate_accounts_for_energy_outside_the_dictionary() -> Result<()> {
    // The orthogonal coordinate contributes 10,000 to the row energy.
    // Row 0's residual is dual feasible with gap ~5e-5, below 1e-4.
    // Row 1 needs rescaling: the omitted coordinate alone costs ~2e-4.
    let x = array![[1.5, 100., 0., 0.], [1.5, 100., 0., 0.]];
    let d = array![[1., 0., 0., 0.]];
    let z = array![[1.00005], [0.9999]];
    let cfg = DictionaryLearning {
        alpha: 0.5,
        method: DictionaryMethod::CoordinateDescent,
        max_iter: 1,
        ..DictionaryLearning::new(1)
    };
    let (_, code) = cfg.fit_transform_with_init(&x, Some((&z, &d)))?;
    assert_eq!(code[[0, 0]], z[[0, 0]]);
    assert!((code[[1, 0]] - 1.).abs() < 1e-12);
    Ok(())
}

#[test]
fn learned_dictionary_tracks_the_joint_objective_and_constraints() -> Result<()> {
    let x = Matrix::from_shape_fn((68, 9), |(i, j)| {
        (1. + (0.1 * i as f64).sin()) * (j % 3) as f64 + ((i + 2 * j) % 5) as f64 / 3.
    });
    for method in [DictionaryMethod::Lars, DictionaryMethod::CoordinateDescent] {
        let positive = method == DictionaryMethod::CoordinateDescent;
        let model = DictionaryLearning {
            method,
            positive_dict: positive,
            coding: SparseCoding {
                algorithm: CodingAlgorithm::LassoCd,
                positive,
                ..Default::default()
            },
            max_iter: 12,
            alpha: 0.2,
            ..DictionaryLearning::new(4)
        };
        let (fit, z) = model.fit_transform(&x)?;
        assert!(fit.n_iter() >= 2);
        let d = fit.components();
        assert!(d.rows().into_iter().all(|r| r.dot(&r) <= 1. + 1e-12));
        if positive {
            assert!(d.iter().chain(z.iter()).all(|&v| v >= 0.));
        }
        let error =
            0.5 * (&x - z.dot(d)).mapv(|r| r * r).sum() + model.alpha * z.mapv(f64::abs).sum();
        assert!((fit.errors.last().unwrap() - error).abs() < 1e-9);
        assert!(error < 0.25 * x.mapv(|v| v * v).sum());
        assert!(fit.errors.windows(2).all(|pair| pair[1] <= pair[0] + 1e-8));
    }
    Ok(())
}

#[test]
fn overcomplete_atom_update_avoids_a_quadratic_gram() -> Result<()> {
    // 20,000² doubles would require 3.2 GB. Only the first two atoms
    // are active; the others must be reinitialized from the same seed.
    let k = 20_000;
    let x = array![[3., 0., 4.], [0., 2., 0.]];
    let mut d = Matrix::zeros((k, 3));
    d[[0, 0]] = 1.;
    d[[1, 1]] = 1.;
    let z = Matrix::zeros((2, k));
    let cfg = DictionaryLearning {
        method: DictionaryMethod::CoordinateDescent,
        max_iter: 1,
        alpha: 0.5,
        seed: 11,
        ..DictionaryLearning::new(k)
    };
    let train = || cfg.fit_transform_with_init(&x, Some((&z, &d)));
    let (model, code) = train()?;
    assert_eq!(code[[0, 0]], 2.5);
    assert_eq!(code[[1, 1]], 1.5);
    assert!(
        (&model.components().row(0) - &array![0.6, 0., 0.8])
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    assert_eq!(model.components(), train()?.0.components());
    assert!(model.components().row(k - 1).sum() > 0.);
    Ok(())
}

#[test]
fn coding_rejects_invalid_controls_and_unpaired_shapes() {
    let x = Matrix::eye(2);
    for cfg in [
        SparseCoding {
            positive: true,
            ..Default::default()
        },
        SparseCoding {
            alpha: Some(f64::NAN),
            ..Default::default()
        },
        SparseCoding {
            n_nonzero_coefs: Some(3),
            ..Default::default()
        },
    ] {
        assert!(cfg.transform(&x, &x).is_err());
    }
    assert!(DictionaryLearning::new(0).fit(&x).is_err());
    assert!(
        DictionaryLearning::new(3)
            .fit_transform_with_init(&x, Some((&x, &x)))
            .is_err()
    );
}
