#![cfg(feature = "serde")]

mod checkpoint;
use checkpoint::{Test, reject};
use serde_json::{Value, from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{Matrix, array, csr::Features, decomposition::*};

#[test]
fn projection_saves_the_packed_axes_but_not_the_sparse_query_cache() -> Test {
    let x = Matrix::from_shape_fn((17, 43), |(i, j)| match j {
        0 => 1e10 + i as f64,
        _ => ((i + 3) * (j + 7) % 31) as f64,
    });
    let csr = Features::from(&x).to_csr()?;
    let q = Features::from(&Matrix::ones((1, 43))).to_csr()?;
    let fit = PCA::new(3).with_whiten(true).fit_matrix(&csr)?;
    let cold = to_vec(&fit)?;
    let expected = fit.transform(&q)?;
    assert_eq!(cold, to_vec(&fit)?);
    let saved: Projection = from_slice(&cold)?;
    assert_eq!(saved.components().strides(), fit.components().strides());
    assert_eq!(saved.transform(&q)?, expected);
    reject::<Projection>(
        &to_value(&fit)?,
        &[
            ("/components/1/v", json!(2)),
            ("/centering", json!(false)),
            ("/singular_values/data/1", json!(-1.)),
            ("/explained_variance_ratio/0", Value::Null),
        ],
    );
    let svd = TruncatedSVD::new(2).fit_matrix(&x)?;
    reject::<Projection>(
        &to_value(&svd)?,
        &[("/mean/data/0", json!(1.)), ("/whiten", json!(true))],
    );
    Ok(())
}

#[test]
fn sparse_scores_and_reconstruction_use_different_fitted_matrices() -> Test {
    let x = array![[1., 2., 7.], [3., 1., 8.], [5., 4., 1.], [0., 1., 6.]];
    let query = array![[0., 2., 0.], [3., 1., 0.]];
    let csr = Features::from(&query).to_csr()?;
    let fit = SparsePCA {
        ridge_alpha: 2.,
        max_iter: 4,
        ..SparsePCA::new(2)
    }
    .fit(&x)?;
    let state = to_value(&fit)?;
    let copy: SparseProjection = from_value(state.clone())?;
    let z = fit.transform(&query)?;
    assert_eq!(copy.errors, fit.errors);
    assert_eq!(copy.transform(&query)?, z);
    assert_eq!(copy.transform(&csr)?, fit.transform(&csr)?);
    assert_eq!(copy.inverse_transform(&z)?, fit.inverse_transform(&z)?);
    assert!(copy.transform(&z).is_err());
    assert!(copy.inverse_transform(&query).is_err());
    reject::<SparseProjection>(
        &state,
        &[
            ("/axes/mean", to_value(array![0., 1.])?),
            ("/axes/components/1/dim", json!([1, 6])),
            ("/encoder/1/dim", json!([1, 6])),
            ("/encoder", to_value((false, Matrix::zeros((1, 3))))?),
            ("/errors/0", json!(-1.)),
        ],
    );
    Ok(())
}

#[test]
fn zero_total_variance_can_become_positive_on_the_next_row() -> Test {
    let x = array![[1., 2., 3.], [1., 2., 3.]];
    let mut fit = IncrementalPCA::new(1).fit_matrix(&x)?;
    let state = to_value(&fit)?;
    let mut loaded: StreamingPCA = from_value(state.clone())?;
    assert!(loaded.explained_variance_ratio()[0].is_nan());
    let row = array![[0., 1., 3.]];
    loaded.partial_fit(&row)?;
    fit.partial_fit(&row)?;
    assert_eq!(loaded.n_samples_seen(), 3);
    assert_eq!(
        loaded.explained_variance_ratio(),
        fit.explained_variance_ratio()
    );
    assert_eq!(loaded.transform(&x)?, fit.transform(&x)?);
    reject::<StreamingPCA>(
        &state,
        &[
            ("/moments/count", json!(1)),
            ("/projection/centering", json!(false)),
            ("/projection/explained_variance/data/0", json!(-1.)),
        ],
    );
    Ok(())
}

#[test]
fn whitening_maps_and_gaussian_noise_must_match_the_fitted_coordinates() -> Test {
    let x = array![[1., 2., 3.], [4., 5., 1.], [0., 1., 3.], [2., 3., 1.]];
    let state = to_value(FastICA::new(2).fit(&x)?)?;
    reject::<IndependentSources>(
        &state,
        &[
            ("/whitening", Value::Null),
            ("/whitening/dim", json!([3, 2])),
            ("/whitening/data", json!([0., 0., 0., 1., 2., 3.])),
            ("/mixing/1/data", json!([])),
        ],
    );
    let prewhitened = FastICA {
        whiten: IcaWhiten::None,
        ..Default::default()
    };
    let white = PCA::new(2)
        .with_whiten(true)
        .fit_matrix(&x)?
        .transform(&x)?;
    let state = to_value(prewhitened.fit(&white)?)?;
    reject::<IndependentSources>(
        &state,
        &[("/mixing/1/data/0", json!(8.)), ("/mean/data/0", json!(1.))],
    );
    let fit = FactorAnalysis::new(1).fit(&x)?;
    let state = to_value(&fit)?;
    assert!(state.get("posterior").is_none());
    let restored: FactorModel = from_value(state.clone())?;
    assert_eq!(fit.score_samples(&x)?, restored.score_samples(&x)?);
    reject::<FactorModel>(
        &state,
        &[("/noise/data/1", json!(0.)), ("/loglike", json!([]))],
    );
    Ok(())
}

#[test]
fn nonnegative_dictionaries_and_discounted_totals_share_a_rank() -> Test {
    let x = array![[1., 2., 3.], [2., 1., 4.], [0., 2., 1.]];
    let batch = NMF::new(2).fit(&x)?;
    reject::<NmfModel>(
        &to_value(&batch)?,
        &[
            ("/config/options/n_components", json!(3)),
            ("/config/options/beta_loss", json!(1.)),
            ("/components/1/data/0", json!(-1.)),
        ],
    );
    let fit = MiniBatchNMF::new(2).partial_fit(&x)?;
    reject::<OnlineNmf>(
        &to_value(&fit)?,
        &[
            ("/numerator/dim", json!([2, 3])),
            ("/denominator/data/0", json!(0.)),
            ("/rho", json!(1.01)),
            ("/steps", json!(0)),
            ("/n_iter", json!(1)),
        ],
    );
    Ok(())
}

#[test]
fn topic_clock_and_sampler_restore_together_or_not_at_all() -> Test {
    let x = array![[0., 2., 1.], [4., 1., 0.], [1., 0., 3.]];
    let cfg = LatentDirichletAllocation {
        batch_size: 2,
        ..LatentDirichletAllocation::new(2)
    };
    let fit = cfg.partial_fit(&x)?;
    let mut state = to_value(&fit)?;
    reject::<TopicModel>(
        &state,
        &[
            ("/components/1/data/1", json!(0.)),
            ("/cfg/n_components", json!(3)),
            ("/cfg/batch_size", json!(0)),
            ("/epochs", json!(3)),
            ("/batches", json!(usize::MAX)),
            ("/rng/1", json!(625)),
        ],
    );
    // This pass needs two batches. Failing on the second must not advance
    // the sampler or publish the first batch's posterior.
    state["batches"] = json!(usize::MAX - 2);
    let mut near_limit: TopicModel = from_value(state.clone())?;
    assert!(near_limit.partial_fit(&x).is_err());
    assert_eq!(to_value(near_limit)?, state);
    Ok(())
}
