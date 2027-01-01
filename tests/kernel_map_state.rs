#![cfg(feature = "serde")]

mod checkpoint;
use checkpoint::{Test, reject};
use serde_json::{from_slice, json, to_value, to_vec};
use sklearn_rust::{
    Matrix, Vector, array,
    csr::Features,
    kernel_approximation::{
        PolynomialCountSketch, RBFSampler, RandomFeatures, SkewedChi2Sampler, TensorSketch,
    },
    preprocessing::KernelCenterer,
};

#[test]
fn rounded_fourier_basis_preserves_the_checkpoint_domain() -> Test {
    let x = array![[1., 2.], [3., 0.]];
    let mut map = RBFSampler::default().fit(&x)?;
    map.offsets[0] = std::f64::consts::TAU.next_down();
    let rounded = map.clone().into_f32_basis()?;
    assert_eq!(
        rounded.offsets[0],
        f64::from(std::f32::consts::TAU.next_down())
    );
    assert_eq!(rounded.weights, map.weights.mapv(|x| f64::from(x as f32)));
    let restored: RandomFeatures = from_slice(&to_vec(&rounded)?)?;
    assert_eq!(rounded.transform(&x)?, restored.transform(&x)?);
    map.weights[[0, 0]] = f64::MAX;
    assert!(map.into_f32_basis().is_err());
    Ok(())
}

#[test]
fn fourier_records_distinguish_zero_gamma_from_log_coordinates() -> Test {
    let x = array![[1., 2.], [2., 1.], [3., 4.]];
    let q = array![[3., 5.], [8., 1.]];
    let sparse = Features::from(&q).to_csr()?;
    let rbf = RBFSampler {
        gamma: Some(0.),
        components: 7,
        seed: 17,
    }
    .fit(&x)?;
    let log = SkewedChi2Sampler {
        skew: -0.5,
        components: 7,
        seed: 17,
    }
    .fit(&x)?;
    for model in [&rbf, &log] {
        let saved: RandomFeatures = from_slice(&to_vec(model)?)?;
        assert_eq!(saved.transform(&q)?, model.transform(&q)?);
        assert_eq!(saved.transform(&sparse).is_ok(), model.gamma.is_some());
        assert!(saved.transform(&Matrix::zeros((1, 3))).is_err());
    }
    reject::<RandomFeatures>(
        &to_value(&rbf)?,
        &[
            ("/weights/dim", json!([7, 2])),
            ("/offsets", to_value(array![0.])?),
            ("/offsets/data/0", json!(std::f64::consts::TAU)),
            ("/offsets/data/0", json!(-0.01)),
            ("/gamma", json!(-1.)),
            ("/gamma", json!(null)),
            ("/skew", json!(1.)),
        ],
    );
    Ok(())
}

#[test]
fn sketch_buckets_include_the_constant_only_when_it_is_present() -> Test {
    let x = array![[1., 0.], [0., 3.]];
    let q = Features::from(&array![[0., 0.], [4., 1.]]).to_csr()?;
    for coef0 in [0., 1.5] {
        let model = PolynomialCountSketch {
            degree: 3,
            components: 11,
            seed: 17,
            gamma: 0.8,
            coef0,
        }
        .fit(&x)?;
        let saved: TensorSketch = from_slice(&to_vec(&model)?)?;
        assert_eq!(saved.indices, model.indices);
        assert_eq!(saved.signs, model.signs);
        assert_eq!(saved.transform(&q)?, model.transform(&q)?);
        reject::<TensorSketch>(
            &to_value(&model)?,
            &[
                ("/indices/data/0", json!(11)),
                ("/signs/data/1", json!(0.)),
                ("/signs/dim", json!([1, model.signs.len()])),
                ("/components", json!(0)),
                ("/components", json!(usize::MAX)),
                ("/p", json!(usize::MAX)),
                ("/bias", json!(if coef0 == 0. { 1. } else { 0. })),
                ("/scale", json!(-1.)),
            ],
        );
    }
    Ok(())
}

#[test]
fn a_single_query_is_centered_using_the_training_population() -> Test {
    // Train at 1 and 3; the new value 4 is two units above the training mean.
    let fit = KernelCenterer::fit(&array![[1., 3.], [3., 9.]])?;
    let saved: KernelCenterer = from_slice(&to_vec(&fit)?)?;
    assert_eq!(saved.transform(&array![[4., 12.]])?, array![[-2., 2.]]);
    assert!(saved.transform(&array![[16.]]).is_err());
    reject::<KernelCenterer>(
        &to_value(&fit)?,
        &[
            ("/column_mean", to_value(Vector::zeros(0))?),
            ("/column_mean", to_value(array![f64::MAX, f64::MAX])?),
        ],
    );
    Ok(())
}
