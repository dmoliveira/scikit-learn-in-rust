use sklearn_rust::{
    Matrix, Result, Vector, array,
    neighbors::{Bandwidth::*, DensityKernel::*, KernelDensity},
};
use std::f64::consts::{PI, TAU};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 2e-12, "{actual} != {expected}");
}

#[test]
fn normalized_shapes_at_the_center_halfway_and_on_the_rim() -> Result<()> {
    for (kernel, center, half) in [
        (Gaussian, 1. / TAU.sqrt(), -0.125),
        (Exponential, 0.5, -0.5),
        (TopHat, 0.5, 0.),
        (Epanechnikov, 0.75, 0.75_f64.ln()),
        (Linear, 1., 0.5_f64.ln()),
        (Cosine, PI / 4., -0.5 * 2_f64.ln()),
    ] {
        for h in [1., 1e-200, 1e200, f64::MAX] {
            let model = KernelDensity::fit_with_kernel(&array![[0.]], Fixed(h), kernel, None)?;
            assert_eq!(model.kernel(), kernel);
            let scores = model.score_samples(&array![[0.], [-0.5 * h], [h]])?;
            let peak = center.ln() - h.ln();
            close(scores[0], peak);
            close(scores[1], peak + half);
            match kernel {
                Gaussian => close(scores[2], peak - 0.5),
                Exponential => close(scores[2], peak - 1.),
                _ => {
                    assert_eq!(scores[2], f64::NEG_INFINITY);
                    assert_eq!(model.score(&array![[0.], [h]])?, f64::NEG_INFINITY);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn radial_integrals_in_even_dimensions_and_extreme_exponential_tails() -> Result<()> {
    // 2π ∫₀¹ r cos(πr/2) dr = 4 - 8/π.
    let origin = array![[0., 0.]];
    for (kernel, volume) in [
        (Cosine, 4. - 8. / PI),
        (TopHat, PI),
        (Gaussian, TAU),
        (Exponential, TAU),
        (Epanechnikov, PI / 2.),
        (Linear, PI / 3.),
    ] {
        let model = KernelDensity::fit_with_kernel(&origin, Fixed(3.), kernel, None)?;
        close(model.score(&origin)?, -(9. * volume).ln());
    }
    let m = f64::MAX;
    for h in [f64::from_bits(1), 1e-200, 1e200, m] {
        let fit = KernelDensity::fit_with_kernel(&array![[-h, 0.]], Fixed(h), Exponential, None)?;
        let base = -TAU.ln() - 2. * h.ln();
        let log = fit.score_samples(&array![[0., h], [h, 0.]])?;
        close(log[0], base - 2_f64.sqrt());
        close(log[1], base - 2.);
    }
    let large = KernelDensity::fit_with_kernel(&origin, Fixed(1.), Exponential, None)?;
    assert_eq!(large.score(&array![[m, 0.]])?, -m);
    Ok(())
}

#[test]
fn sample_mass_matches_repetition_and_keeps_a_tiny_isolated_kernel() -> Result<()> {
    let x = array![[0.], [1.], [2.]];
    let repeated = array![[0.], [2.], [2.], [2.]];
    let q = array![[0.], [0.25], [1.75], [2.]];
    for kernel in [Gaussian, Exponential, TopHat, Epanechnikov, Linear, Cosine] {
        let reference = KernelDensity::fit_with_kernel(&repeated, Fixed(1.), kernel, None)?;
        for weights in [array![1., 0., 3.], array![f64::MAX / 3., 0., f64::MAX]] {
            let fit = KernelDensity::fit_with_kernel(&x, Fixed(1.), kernel, Some(&weights))?;
            for (actual, expected) in fit
                .score_samples(&q)?
                .iter()
                .zip(reference.score_samples(&q)?)
            {
                close(*actual, expected);
            }
            close(fit.score(&q)?, reference.score_samples(&q)?.sum());
        }
    }
    let tiny = f64::from_bits(1);
    let weights = array![tiny, 0., f64::MAX];
    let fit = KernelDensity::fit_with_kernel(&x, Fixed(1.), TopHat, Some(&weights))?;
    let scores = fit.score_samples(&x)?;
    close(scores[0], tiny.ln() - f64::MAX.ln() - 2_f64.ln());
    assert_eq!(scores[1], f64::NEG_INFINITY);
    close(scores[2], -2_f64.ln());
    Ok(())
}

#[test]
fn bandwidth_rules_count_input_rows_and_invalid_fits_fail() -> Result<()> {
    let rows = Matrix::zeros((32, 1));
    let mut w = Vector::zeros(32);
    w[0] = 1.;
    for (rule, h) in [(Scott, 0.5), (Silverman, 24_f64.powf(-0.2))] {
        let model = KernelDensity::fit_with_kernel(&rows, rule, Gaussian, Some(&w))?;
        close(model.bandwidth(), h);
        close(model.score(&array![[0.]])?, -(TAU.sqrt() * h).ln());
    }
    let x = array![[1.], [2.]];
    for w in [
        array![0., 0.],
        array![1.],
        array![1., -1.],
        array![1., f64::INFINITY],
        array![f64::NAN, 0.],
    ] {
        assert!(KernelDensity::fit_with_kernel(&x, Scott, Linear, Some(&w)).is_err());
    }
    for h in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(KernelDensity::fit_with_kernel(&x, Fixed(h), Gaussian, None).is_err());
    }
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn density_records_validate_the_kernel_and_weights_and_read_old_gaussians()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_value, json, to_value};
    let x = array![[1.], [2.]];
    let old = KernelDensity::fit(&x, 1.)?;
    let record = to_value(&old)?;
    assert_eq!(record, json!({"train": x, "bandwidth": 1.}));
    assert_eq!(
        from_value::<KernelDensity>(record)?.score(&x)?,
        old.score(&x)?
    );
    let m = KernelDensity::fit_with_kernel(&x, Scott, Cosine, Some(&array![1., 4.]))?;
    let record = to_value(&m)?;
    let saved: KernelDensity = from_value(record.clone())?;
    assert_eq!(saved.kernel(), Cosine);
    assert_eq!(saved.bandwidth(), m.bandwidth());
    assert_eq!(saved.score_samples(&x)?, m.score_samples(&x)?);
    for weights in [array![0., 0.], array![1., -1.], array![1.]] {
        let mut bad = record.clone();
        bad["weights"] = to_value(weights)?;
        assert!(from_value::<KernelDensity>(bad).is_err());
    }
    let mut bad = record;
    bad["kernel"] = json!("unknown");
    assert!(from_value::<KernelDensity>(bad).is_err());
    Ok(())
}
