use sklearn_rust::{
    Matrix, Result, array,
    ensemble::{ProbabilityTrainer, VotingClassifier, hellinger_pool},
    metrics::roc_auc_score,
};

fn trainer(p: Matrix) -> ProbabilityTrainer {
    Box::new(move |_, _| {
        let p = p.clone();
        Ok(Box::new(move |_| Ok(p.clone())))
    })
}

#[test]
fn fitted_and_replayed_predictions_reverse_the_arithmetic_ranking() -> Result<()> {
    let a = array![[0.99, 0.01], [0.62, 0.38]];
    let b = array![[0.21, 0.79], [0.62, 0.38]];
    let models = || vec![trainer(a.clone()), trainer(b.clone())];
    let x = array![[0.], [1.]];
    let y = array![42, 7];
    let arithmetic = VotingClassifier::soft(models()).fit(&x, &y)?;
    let fit = VotingClassifier::hellinger(models())
        .with_weights(vec![f64::MAX; 2])
        .fit(&x, &y)?;
    assert_eq!(fit.classes(), &[7, 42]);
    assert_eq!(fit.transform_soft(&x)?, arithmetic.transform_soft(&x)?);
    let p = hellinger_pool(&[&a, &b], &[1., 1.])?;
    assert_eq!(fit.predict_proba(&x)?, p);
    assert_eq!(fit.predict(&x)?, array![7, 7]);
    assert!((p[[0, 1]] - 0.31646070978301793).abs() < 1e-15);
    let auc = |m: Matrix| roc_auc_score(&y, &m.column(1).to_owned());
    assert_eq!(auc(arithmetic.predict_proba(&x)?)?, 1.);
    assert_eq!(auc(p)?, 0.);
    assert!(
        VotingClassifier::hellinger(models())
            .with_weights(vec![1., -1.])
            .fit(&x, &y)
            .is_err()
    );
    Ok(())
}

#[test]
fn disjoint_support_and_zero_weights() -> Result<()> {
    let a = array![[1., 0., 0.]];
    let b = array![[0., 1., 0.]];
    let c = array![[0., 0., 1.]];
    let pool = |w: &[f64]| hellinger_pool(&[&a, &b, &c], w);
    assert_eq!(pool(&[1.; 3])?, Matrix::from_elem((1, 3), 1. / 3.));
    assert_eq!(pool(&[0., f64::from_bits(1), 0.])?, b);
    assert_eq!(pool(&[1., 2., 0.])?, array![[0.2, 0.8, 0.]]);
    assert_eq!(pool(&[1., 2., 0.])?, pool(&[f64::MAX / 2., f64::MAX, 0.])?);
    Ok(())
}

#[test]
fn seeded_simplexes_match_scalar_means_and_permutations() -> Result<()> {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(1074);
    for k in 1..=16 {
        let mut members = Vec::new();
        for _ in 0..5 {
            let mut p = Matrix::from_shape_fn((37, k), |_| rng.random_range(1..100) as f64);
            for mut row in p.rows_mut() {
                let sum = row.sum();
                row /= sum;
            }
            members.push(p);
        }
        let weights = [1., 0., 5., 7., 3.];
        let refs: Vec<_> = members.iter().collect();
        let actual = hellinger_pool(&refs, &weights)?;
        let same = hellinger_pool(&[refs[0], refs[0]], &[1., 2.])?;
        let reversed: Vec<_> = members
            .iter()
            .rev()
            .map(|p| {
                let mut p = p.clone();
                p.invert_axis(sklearn_rust::Axis(1));
                p
            })
            .collect();
        let other = hellinger_pool(&reversed.iter().collect::<Vec<_>>(), &[3., 7., 5., 0., 1.])?;
        for i in 0..37 {
            let scores: Vec<_> = (0..k)
                .map(|j| {
                    members
                        .iter()
                        .zip(weights)
                        .map(|(p, w)| (w / 16.) * p[[i, j]].sqrt())
                        .sum::<f64>()
                        .powi(2)
                })
                .collect();
            let total: f64 = scores.iter().sum();
            for j in 0..k {
                assert!((actual[[i, j]] - scores[j] / total).abs() < 1e-12);
                assert!((actual[[i, j]] - other[[i, k - 1 - j]]).abs() < 1e-12);
                assert!((same[[i, j]] - members[0][[i, j]]).abs() < 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn reject_invalid_distributions_even_when_weight_is_zero() {
    let a = array![[0.5, 0.5]];
    assert!(hellinger_pool(&[], &[]).is_err());
    for shape in [(0, 2), (1, 0)] {
        assert!(hellinger_pool(&[&Matrix::zeros(shape)], &[1.]).is_err());
    }
    for b in [
        array![[1.]],
        array![[0., 1.], [1., 0.]],
        array![[0., 0.]],
        array![[1.1, -0.1]],
        array![[f64::NAN, 1.]],
    ] {
        assert!(hellinger_pool(&[&a, &b], &[1., 0.]).is_err());
    }
    for w in [
        &[1.][..],
        &[0., 0.],
        &[1., -1.],
        &[1., f64::NAN],
        &[1., f64::INFINITY],
    ] {
        assert!(hellinger_pool(&[&a, &a], w).is_err());
    }
}
