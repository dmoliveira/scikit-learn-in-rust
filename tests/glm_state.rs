#![cfg(feature = "serde")]

mod checkpoint;
use checkpoint::{Test, reject};
use serde_json::{from_slice, json, to_value, to_vec};
use sklearn_rust::{
    Vector, array,
    csr::Features,
    linear_model::{GammaRegressor, GlmFit, Link, PoissonRegressor, TweedieRegressor},
};

#[test]
fn fitted_response_keeps_the_resolved_link_and_warm_start() -> Test {
    let x = array![[1., 0.], [0., 1.], [2., 1.], [1., -1.]];
    let y = array![1., 2., 4., 1.];
    let w = array![-1., -2., -3., 0.];
    let q = Features::from(&array![[1., 1.], [0., -1.]]).to_csr()?;
    for family in [
        PoissonRegressor::default().into(),
        GammaRegressor::default().into(),
        TweedieRegressor::default(),
        TweedieRegressor {
            power: 1.5,
            ..Default::default()
        },
    ] {
        let model = family.fit_with_sample_weight(&x, &y, &w)?;
        let restored: GlmFit = from_slice(&to_vec(&model)?)?;
        assert_ne!(restored.link, Link::Auto);
        assert_eq!(restored.predict(&q)?, model.predict(&q)?);
        assert_eq!(restored.score(&x, &y)?, model.score(&x, &y)?);
        let resume = |fit: &GlmFit| family.fit_from(&x, &y, None, Some(fit));
        assert_eq!(resume(&restored)?.coef, resume(&model)?.coef);
        reject::<GlmFit>(
            &to_value(&model)?,
            &[
                ("/link", json!("Auto")),
                ("/model/coef", to_value(Vector::zeros(0))?),
                ("/gradient_norm", json!(-1.)),
                ("/loss", json!(-1.)),
            ],
        );
    }
    Ok(())
}
