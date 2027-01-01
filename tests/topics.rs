use rayon::ThreadPoolBuilder;
use sklearn_rust::{
    Axis, Matrix, Result, array,
    csr::{CsrMatrix, Features},
    decomposition::{LatentDirichletAllocation, TopicLearning},
};

#[test]
fn single_precision_posterior_updates_are_atomic() -> Result<()> {
    let x = array![[1., 0., 2.], [0., 3., 1.], [4., 2., 1.]];
    let cfg = LatentDirichletAllocation {
        batch_size: 1,
        ..LatentDirichletAllocation::new(2)
    };
    let mut fit = cfg.partial_fit_f32_posterior(&x)?;
    let mut control = fit.clone();
    let mut bad = x.clone();
    bad[[2, 0]] = 1e37;
    assert!(fit.partial_fit_f32_with_config(&bad, cfg).is_err());
    assert_eq!(fit.n_batch_iter(), control.n_batch_iter());
    assert_eq!(fit.components(), control.components());
    fit.partial_fit_f32_with_config(&x, cfg)?;
    control.partial_fit_f32_with_config(&x, cfg)?;
    assert_eq!(fit.components(), control.components());
    assert!(fit.components().iter().all(|&a| a == f64::from(a as f32)));
    Ok(())
}

#[test]
fn one_topic_evidence_is_the_integrated_word_probability() -> Result<()> {
    let x = array![[2., 1., 0.], [0., 0., 0.], [0., 2., 1.]];
    let fit = LatentDirichletAllocation::new(1).fit(&x)?;
    assert_eq!(fit.components(), &array![[3., 4., 2.]]);
    assert_eq!(fit.unnormalized_transform(&x)?, array![[4.], [1.], [4.]]);
    assert_eq!(fit.transform(&x)?, Matrix::ones((3, 1)));
    // Integrate p₁² p₂³ p₃ against Dirichlet(1,1,1):
    // 2! * 2! * 3! * 1! / 8! = 1/1680.
    assert!((fit.score(&x)? + 1680_f64.ln()).abs() < 1e-10);
    assert!((fit.bound().unwrap() - 1680_f64.powf(1. / 6.)).abs() < 1e-11);
    assert!(fit.perplexity(&Matrix::zeros((1, 3))).is_err());
    Ok(())
}

#[test]
fn parallel_blocks_keep_token_mass_and_recover_disjoint_topics() -> Result<()> {
    let x = Matrix::from_shape_fn((519, 8), |(i, j)| {
        if i % 2 == j / 4 {
            (1 + (i + 3 * j) % 7) as f64
        } else {
            0.
        }
    });
    let csr = Features::from(&x).to_csr()?;
    let cfg = LatentDirichletAllocation {
        doc_topic_prior: Some(0.15),
        topic_word_prior: Some(0.3),
        evaluate_every: Some(1),
        max_iter: 14,
        seed: 23,
        ..LatentDirichletAllocation::new(2)
    };
    let pool = |n| ThreadPoolBuilder::new().num_threads(n).build().unwrap();
    let dense = pool(1).install(|| cfg.fit(&x))?;
    let sparse = pool(4).install(|| cfg.fit(&csr))?;
    assert!(sparse.converged());
    assert_eq!(dense.components(), sparse.components());
    assert_eq!(dense.bound(), sparse.bound());
    let counts = sparse.components().sum_axis(Axis(0)) - 0.6;
    assert!((counts - x.sum_axis(Axis(0))).mapv(f64::abs).sum() < 1e-8);
    let query = array![
        [2., 2., 2., 2., 0., 0., 0., 0.],
        [0., 0., 0., 0., 1., 1., 1., 1.],
        [0., 0., 0., 0., 0., 0., 0., 0.]
    ];
    let probs = sparse.transform(&query)?;
    assert!((probs[[0, 0]] - probs[[1, 0]]).abs() > 0.94);
    assert_eq!(probs.row(2), array![0.5, 0.5]);
    Ok(())
}

#[test]
fn failed_late_batch_rolls_back_sampler_and_topic_updates() -> Result<()> {
    let x = array![
        [3., 0., 1.],
        [1., 3., 4.],
        [0., 2., 1.],
        [2., 2., 5.],
        [0., 3., 1.]
    ];
    let cfg = LatentDirichletAllocation {
        learning_method: TopicLearning::Online,
        max_iter: 2,
        batch_size: 2,
        total_samples: 5.,
        max_doc_update_iter: 2,
        seed: 9,
        ..LatentDirichletAllocation::new(3)
    };
    let mut fit = cfg.partial_fit(&x)?;
    let before = fit.components().clone();
    assert!(
        fit.partial_fit(&array![
            [0., 1., 0.],
            [1., 0., 2.],
            [f64::MAX, f64::MAX, 0.]
        ])
        .is_err()
    );
    assert!(fit.partial_fit(&array![[-1., 0., 0.]]).is_err());
    assert!(fit.partial_fit(&array![[1., 2.]]).is_err());
    assert_eq!(fit.components(), &before);
    assert_eq!(fit.n_batch_iter(), 4);
    fit.partial_fit(&Features::from(&x).to_csr()?)?;
    let batch = cfg.fit(&x)?;
    assert_eq!(batch.n_batch_iter(), 7);
    assert_eq!(fit.components(), batch.components());
    assert_eq!(fit.perplexity(&x)?, batch.bound().unwrap());
    Ok(())
}

#[test]
fn unseen_terms_with_underflowing_priors_still_assign_every_token() -> Result<()> {
    let cfg = LatentDirichletAllocation {
        topic_word_prior: Some(1e-4),
        max_iter: 2,
        ..LatentDirichletAllocation::new(2)
    };
    let fit = cfg.fit(&array![[2., 1., 0.], [0., 1., 0.]])?;
    let q = array![[0., 0., 4.]];
    assert_eq!(fit.exp_dirichlet_component().column(2).sum(), 0.);
    assert!((fit.unnormalized_transform(&q)?.sum() - 5.).abs() < 1e-12);
    assert!(fit.score(&q)?.is_finite());
    Ok(())
}

#[test]
fn batch_inference_never_densifies_the_document_matrix() -> Result<()> {
    let n = 20_000;
    let p = 50_000;
    let x = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        (0..n).map(|i| i * 37 % p).collect(),
        vec![2.; n],
    )?;
    let cfg = LatentDirichletAllocation {
        max_iter: 1,
        max_doc_update_iter: 2,
        ..LatentDirichletAllocation::new(2)
    };
    let fit = cfg.fit(&x)?;
    assert!((fit.components().sum() - (p + 2 * n) as f64).abs() < 1e-6);
    assert!(fit.bound().unwrap().is_finite());
    Ok(())
}
